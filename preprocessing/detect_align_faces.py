"""Create dlib/Xception-compatible FF++ face crops.

This script intentionally follows the reference Xception preprocessing profile:
dlib face detection, square bounding-box enlargement, 299x299 RGB-compatible
face crops, and explicit quality reporting.
"""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import dlib
from tqdm import tqdm


PROFILE = "dlib_xception299"
FRAME_DONE_MARKER = "_FRAME_EXTRACTION_DONE"

# Per-process dlib detector (initialised once per worker via _init_worker)
_detector: dlib.fhog_object_detector | None = None


def _init_worker() -> None:
    global _detector
    _detector = dlib.get_frontal_face_detector()


def _existing_crop_row(frame_path: Path, crop_path: Path) -> dict[str, object]:
    """Return a report row for a crop that already exists on disk.

    Resumed preprocessing may have valid crops but no corresponding report
    rows, for example after restoring a partial backup.  The crop proves face
    detection succeeded earlier, but the original bbox is not recoverable
    without rerunning dlib, so bbox fields are left empty.
    """
    image = cv2.imread(str(frame_path))
    if image is None:
        raise ValueError(f"Cannot read image: {frame_path}")

    crop = cv2.imread(str(crop_path))
    detected = int(crop is not None)
    height, width = image.shape[:2]
    return {
        "face_profile": PROFILE,
        "detected": detected,
        "num_faces": "",
        "bbox_x": "",
        "bbox_y": "",
        "bbox_size": "",
        "source_width": width,
        "source_height": height,
    }


def _detect_worker(args: tuple) -> dict[str, object] | None:
    """Top-level worker for ProcessPoolExecutor (must be module-level to pickle).

    Returns a row even when a crop is already present in the output root. This
    keeps the report complete after a partial restore or an interrupted run.
    """
    frame_path_str, input_root_str, output_root_str, crop_size, scale, upsample = args
    frame_path = Path(frame_path_str)
    input_root_path = Path(input_root_str)
    output_root_path = Path(output_root_str)
    rel_frame = frame_path.relative_to(input_root_path)
    out_path = output_root_path / rel_frame

    if out_path.exists():
        row = _existing_crop_row(frame_path, out_path)
        row["relative_frame_path"] = str(rel_frame)
        row["relative_face_path"] = str(rel_frame) if row["detected"] else ""
        return row

    row = detect_and_crop(
        detector=_detector,
        image_path=frame_path,
        output_path=out_path,
        crop_size=crop_size,
        scale=scale,
        upsample=upsample,
    )
    row["relative_frame_path"] = str(rel_frame)
    row["relative_face_path"] = str(rel_frame) if row["detected"] else ""
    return row
DEFAULT_CROP_SIZE = 299
DEFAULT_SCALE = 1.3

FACE_REPORT_FIELDS = [
    "relative_frame_path",
    "relative_face_path",
    "face_profile",
    "detected",
    "num_faces",
    "bbox_x",
    "bbox_y",
    "bbox_size",
    "source_width",
    "source_height",
]


def get_bounding_box(
    face: dlib.rectangle,
    width: int,
    height: int,
    scale: float = DEFAULT_SCALE,
    min_size: int | None = None,
) -> tuple[int, int, int]:
    """Return a square crop box matching the reference Xception video script."""
    x1 = face.left()
    y1 = face.top()
    x2 = face.right()
    y2 = face.bottom()
    size_bb = int(max(x2 - x1, y2 - y1) * scale)
    if min_size is not None:
        size_bb = max(size_bb, min_size)

    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    x1 = max(int(center_x - size_bb // 2), 0)
    y1 = max(int(center_y - size_bb // 2), 0)
    size_bb = min(width - x1, size_bb)
    size_bb = min(height - y1, size_bb)
    return x1, y1, size_bb


def select_largest_face(faces: dlib.rectangles) -> dlib.rectangle:
    """Select the largest detected face for FF++ single-subject videos."""
    return max(faces, key=lambda rect: rect.width() * rect.height())


def detect_and_crop(
    detector: dlib.fhog_object_detector,
    image_path: Path,
    output_path: Path,
    crop_size: int,
    scale: float,
    upsample: int,
) -> dict[str, object]:
    """Detect the largest face, crop, resize, save, and return report row."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, upsample)

    row: dict[str, object] = {
        "face_profile": PROFILE,
        "detected": 0,
        "num_faces": len(faces),
        "bbox_x": "",
        "bbox_y": "",
        "bbox_size": "",
        "source_width": width,
        "source_height": height,
    }

    if len(faces) == 0:
        return row

    face = select_largest_face(faces)
    x, y, size = get_bounding_box(face, width, height, scale=scale)
    if size <= 0:
        return row

    crop = image[y : y + size, x : x + size]
    crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), crop)

    row.update(
        {
            "detected": 1,
            "bbox_x": x,
            "bbox_y": y,
            "bbox_size": size,
        }
    )
    return row


def process_frames(
    input_root: str,
    output_root: str,
    crop_size: int = DEFAULT_CROP_SIZE,
    scale: float = DEFAULT_SCALE,
    upsample: int = 1,
    report_csv: str | None = None,
    summary_json: str | None = None,
    workers: int = 1,
) -> None:
    """Process extracted frames and write per-frame quality metadata.

    Resumable: if the report CSV already exists, frames whose relative path
    already appears in it are skipped.  This makes a re-run after a crash or a
    partial restore a fast no-op for already-finished frames.
    """
    input_root_path = Path(input_root)
    output_root_path = Path(output_root)
    report_path = Path(report_csv) if report_csv else output_root_path / "face_detection_report.csv"
    summary_path = (
        Path(summary_json)
        if summary_json
        else output_root_path / "face_detection_summary.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    frame_dirs = [
        marker.parent
        for marker in sorted(input_root_path.rglob(FRAME_DONE_MARKER))
    ]
    all_frame_paths = sorted(
        frame_path
        for frame_dir in frame_dirs
        for frame_path in frame_dir.glob("*.png")
    )

    # Load already-processed relative paths from an existing report CSV so we
    # can skip them on resume.
    already_done: set[str] = set()
    if report_path.exists():
        with report_path.open(newline="") as existing_f:
            reader = csv.DictReader(existing_f)
            for existing_row in reader:
                rel = existing_row.get("relative_frame_path", "")
                if rel:
                    already_done.add(rel)

    frame_paths = [
        fp for fp in all_frame_paths
        if str(fp.relative_to(input_root_path)) not in already_done
    ]

    skipped = len(all_frame_paths) - len(frame_paths)
    if skipped:
        print(f"Resuming: skipping {skipped} already-processed frame(s).")
    print(f"Found {len(frame_paths)} frames to process in {input_root} — using {workers} worker(s)")

    worker_args = [
        (str(fp), input_root, output_root, crop_size, scale, upsample)
        for fp in frame_paths
    ]

    detected = 0
    missed = 0

    # Append to the report if resuming, otherwise create fresh.
    file_mode = "a" if already_done else "w"
    with report_path.open(file_mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FACE_REPORT_FIELDS)
        if file_mode == "w":
            writer.writeheader()

        if worker_args:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
                futures = {pool.submit(_detect_worker, a): a for a in worker_args}
                pbar = tqdm(as_completed(futures), total=len(futures), desc="Detecting faces")
                for fut in pbar:
                    row = fut.result()
                    writer.writerow(row)
                    if row["detected"]:
                        detected += 1
                    else:
                        missed += 1

    total_processed = detected + missed
    summary = {
        "face_profile": PROFILE,
        "crop_size": crop_size,
        "bbox_scale": scale,
        "upsample": upsample,
        "total_frames": len(all_frame_paths),
        "processed_this_run": total_processed,
        "skipped_already_done": skipped,
        "detected": detected,
        "missed": missed,
        "miss_rate": missed / total_processed if total_processed else 0.0,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Done. Detected: {detected}, Missed: {missed} (skipped: {skipped})")
    print(f"Wrote report to {report_path}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create dlib/Xception-compatible face crops from frames."
    )
    parser.add_argument("input_root", help="Root directory with extracted frames")
    parser.add_argument("output_root", help="Root directory for face crops")
    parser.add_argument("--crop-size", type=int, default=DEFAULT_CROP_SIZE)
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    parser.add_argument("--upsample", type=int, default=1)
    parser.add_argument("--report-csv", default=None)
    parser.add_argument("--summary-json", default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count(),
        help="Number of parallel worker processes (default: all CPU cores)",
    )
    args = parser.parse_args()
    process_frames(
        input_root=args.input_root,
        output_root=args.output_root,
        crop_size=args.crop_size,
        scale=args.scale,
        upsample=args.upsample,
        report_csv=args.report_csv,
        summary_json=args.summary_json,
        workers=args.workers,
    )
