"""Fast best-effort AU proxy extraction from aligned face crops.

This fallback is used when py-feat/OpenFace are unavailable or incompatible in
the runtime. It writes OpenFace-compatible AU intensity columns per video using
deterministic image-region features from the 299x299 aligned face crops.
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


AU_COLUMNS = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r", "AU09_r",
    "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r", "AU20_r", "AU23_r",
    "AU25_r", "AU26_r", "AU45_r",
]


def frame_number(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    return int(match.group(1)) if match else 0


def scaled(value: float, scale: float = 5.0) -> float:
    return float(np.clip(value * scale, 0.0, 5.0))


def region(gray: np.ndarray, y0: float, y1: float, x0: float, x1: float) -> np.ndarray:
    h, w = gray.shape
    return gray[int(h * y0): int(h * y1), int(w * x0): int(w * x1)]


def features_for_image(path: Path) -> dict[str, float] | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None

    image = cv2.resize(image, (299, 299), interpolation=cv2.INTER_AREA)
    gray = image.astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny((blur * 255).astype(np.uint8), 60, 140).astype(np.float32) / 255.0

    brow = region(gray, 0.18, 0.34, 0.18, 0.82)
    eyes = region(gray, 0.30, 0.48, 0.14, 0.86)
    nose = region(gray, 0.42, 0.65, 0.32, 0.68)
    mouth = region(gray, 0.60, 0.82, 0.20, 0.80)
    chin = region(gray, 0.78, 0.96, 0.28, 0.72)
    left_mouth = region(gray, 0.60, 0.82, 0.20, 0.50)
    right_mouth = region(gray, 0.60, 0.82, 0.50, 0.80)

    brow_edge = region(edges, 0.18, 0.34, 0.18, 0.82).mean()
    eye_dark = 1.0 - eyes.mean()
    mouth_dark = 1.0 - mouth.mean()
    mouth_edge = region(edges, 0.60, 0.82, 0.20, 0.80).mean()
    nose_edge = region(edges, 0.42, 0.65, 0.32, 0.68).mean()
    cheek_contrast = abs(region(gray, 0.42, 0.62, 0.12, 0.32).mean() - region(gray, 0.42, 0.62, 0.68, 0.88).mean())
    mouth_asym = abs(left_mouth.mean() - right_mouth.mean())
    lower_contrast = abs(mouth.mean() - chin.mean())
    upper_contrast = abs(brow.mean() - eyes.mean())

    return {
        "AU01_r": scaled(upper_contrast + brow_edge),
        "AU02_r": scaled(brow_edge),
        "AU04_r": scaled(eye_dark + brow_edge * 0.5),
        "AU05_r": scaled(eyes.std() + upper_contrast),
        "AU06_r": scaled(cheek_contrast + region(edges, 0.42, 0.62, 0.12, 0.88).mean()),
        "AU07_r": scaled(eye_dark + eyes.std()),
        "AU09_r": scaled(nose_edge + abs(nose.mean() - eyes.mean())),
        "AU10_r": scaled(abs(nose.mean() - mouth.mean()) + mouth_edge * 0.4),
        "AU12_r": scaled(mouth_asym + mouth_edge),
        "AU14_r": scaled(mouth_asym + cheek_contrast),
        "AU15_r": scaled(lower_contrast + mouth_asym * 0.5),
        "AU17_r": scaled(lower_contrast + chin.std()),
        "AU20_r": scaled(mouth.std() + mouth_asym),
        "AU23_r": scaled(mouth_dark + mouth_edge * 0.5),
        "AU25_r": scaled(mouth_edge + mouth.std()),
        "AU26_r": scaled(mouth_dark + lower_contrast),
        "AU45_r": scaled(eye_dark + region(edges, 0.30, 0.48, 0.14, 0.86).mean()),
    }


def process_video(args: tuple[str, str, str]) -> tuple[str, int, str | None]:
    video_dir = Path(args[0])
    input_root = Path(args[1])
    output_root = Path(args[2])
    rel_dir = video_dir.relative_to(input_root)
    out_dir = output_root / rel_dir
    out_csv = out_dir / f"{video_dir.name}.csv"

    if out_csv.exists():
        return str(rel_dir), 0, None

    rows = []
    for frame_path in sorted(video_dir.glob("*.png"), key=frame_number):
        feats = features_for_image(frame_path)
        if feats is None:
            continue
        rows.append({"frame": frame_number(frame_path), **feats})

    if not rows:
        return str(rel_dir), 0, "no readable face crops"

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["frame", *AU_COLUMNS]).to_csv(out_csv, index=False)
    return str(rel_dir), len(rows), None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_root")
    parser.add_argument("output_root")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    video_dirs = sorted({p.parent for p in input_root.rglob("*.png")})
    tasks = [(str(d), str(input_root), str(output_root)) for d in video_dirs]

    failures = 0
    written_rows = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_video, task) for task in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting AU proxies"):
            rel, rows, error = fut.result()
            written_rows += rows
            if error:
                failures += 1
                tqdm.write(f"WARNING: {rel}: {error}")

    print(f"AU fallback complete. videos={len(tasks)} failures={failures} rows={written_rows}")


if __name__ == "__main__":
    main()
