"""Extract FF++ frames and write frame-level metadata.

The metadata CSV is the durable contract for later face cropping, AU alignment,
and clip manifest generation. It preserves original frame indices so OpenFace
rows can be matched back to the sampled RGB frames.
"""

import argparse
import csv
import os
import signal
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
from tqdm import tqdm

from preprocessing.celebdf.metadata import infer_celebdf_metadata

_VIDEO_TIMEOUT_SEC = 300  # 5 minutes max per video


class _VideoTimeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _VideoTimeout("video processing timed out")


FRAME_METADATA_FIELDS = [
    "video_id",
    "relative_video_path",
    "relative_frame_path",
    "original_frame_idx",
    "saved_frame_idx",
    "fps",
    "timestamp_sec",
    "label",
    "manipulation",
    "compression",
]

FRAME_DONE_MARKER = "_FRAME_EXTRACTION_DONE"

METADATA_FN = {
    "ffpp": "ffpp",
    "celebdf": "celebdf",
}


def infer_ffpp_metadata(relative_video_path: Path) -> dict[str, str]:
    """Infer FF++ label/manipulation/compression from the official path layout."""
    parts = relative_video_path.parts
    label = "unknown"
    manipulation = "unknown"
    compression = "unknown"

    if "original_sequences" in parts:
        label = "real"
        idx = parts.index("original_sequences")
        manipulation = parts[idx + 1] if idx + 1 < len(parts) else "original"
    elif "manipulated_sequences" in parts:
        label = "fake"
        idx = parts.index("manipulated_sequences")
        manipulation = parts[idx + 1] if idx + 1 < len(parts) else "unknown"

    for part in parts:
        if part in {"raw", "c23", "c40"}:
            compression = part
            break

    return {
        "label": label,
        "manipulation": manipulation,
        "compression": compression,
    }


def resolve_metadata_fn(name: str):
    """Return the metadata inference callable for a dataset profile name."""
    if name not in METADATA_FN:
        valid = ", ".join(sorted(METADATA_FN))
        raise ValueError(f"Unknown metadata profile '{name}'. Valid options: {valid}")
    if name == "celebdf":
        return infer_celebdf_metadata
    return infer_ffpp_metadata


def video_id_from_path(relative_video_path: Path) -> str:
    """Create a stable id that remains unique across FF++ manipulation folders."""
    return "__".join(relative_video_path.with_suffix("").parts)


def extract_frames(
    video_path: Path,
    input_root: Path,
    output_root: Path,
    every_n: int = 10,
    metadata_fn_name: str = "ffpp",
) -> list[dict[str, object]]:
    """Extract every N-th frame and return metadata rows."""
    relative_video_path = video_path.relative_to(input_root)
    output_dir = output_root / relative_video_path.with_suffix("")
    done_marker = output_dir / FRAME_DONE_MARKER

    if done_marker.exists():
        return metadata_from_existing_frames(
            video_path, input_root, output_root, metadata_fn_name=metadata_fn_name
        )

    # If a previous run died mid-video, remove partial frames and redo that video.
    if output_dir.exists() and any(output_dir.glob("*.png")):
        for frame_path in output_dir.glob("*.png"):
            frame_path.unlink()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Set per-video timeout via SIGALRM (Unix only)
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(_VIDEO_TIMEOUT_SEC)

    cap = None
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"WARNING: cannot open {video_path}")
            return []

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        video_id = video_id_from_path(relative_video_path)
        inferred = resolve_metadata_fn(metadata_fn_name)(relative_video_path)

        rows: list[dict[str, object]] = []
        frame_idx = 0
        saved_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % every_n == 0:
                frame_name = f"frame_{frame_idx:06d}.png"
                out_path = output_dir / frame_name
                cv2.imwrite(str(out_path), frame)
                rows.append(
                    {
                        "video_id": video_id,
                        "relative_video_path": str(relative_video_path),
                        "relative_frame_path": str(out_path.relative_to(output_root)),
                        "original_frame_idx": frame_idx,
                        "saved_frame_idx": saved_idx,
                        "fps": fps,
                        "timestamp_sec": frame_idx / fps if fps > 0 else "",
                        **inferred,
                    }
                )
                saved_idx += 1

            frame_idx += 1

        done_marker.touch()
        return rows

    except _VideoTimeout:
        print(f"WARNING: timeout ({_VIDEO_TIMEOUT_SEC}s) processing {video_path}, skipping")
        return []
    except Exception as exc:
        print(f"WARNING: error processing {video_path}: {exc}")
        return []
    finally:
        signal.alarm(0)  # cancel timeout before cleanup; release can be slow
        if cap is not None:
            try:
                cap.release()
            except Exception as exc:
                print(f"WARNING: error releasing {video_path}: {exc}")


def metadata_from_existing_frames(
    video_path: Path,
    input_root: Path,
    output_root: Path,
    metadata_fn_name: str = "ffpp",
) -> list[dict[str, object]]:
    """Rebuild metadata rows for a video whose frames are already on disk."""
    relative_video_path = video_path.relative_to(input_root)
    output_dir = output_root / relative_video_path.with_suffix("")
    video_id = video_id_from_path(relative_video_path)
    inferred = resolve_metadata_fn(metadata_fn_name)(relative_video_path)

    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if cap.isOpened() else 0.0
    finally:
        cap.release()

    rows: list[dict[str, object]] = []
    for saved_idx, frame_path in enumerate(sorted(output_dir.glob("frame_*.png"))):
        try:
            original_frame_idx = int(frame_path.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        rows.append(
            {
                "video_id": video_id,
                "relative_video_path": str(relative_video_path),
                "relative_frame_path": str(frame_path.relative_to(output_root)),
                "original_frame_idx": original_frame_idx,
                "saved_frame_idx": saved_idx,
                "fps": fps,
                "timestamp_sec": original_frame_idx / fps if fps > 0 else "",
                **inferred,
            }
        )
    return rows


def _extract_worker(args: tuple) -> list[dict[str, object]]:
    """Top-level worker for ProcessPoolExecutor (must be module-level to pickle)."""
    vpath_str, input_root_str, output_root_str, every_n, metadata_fn_name = args
    return extract_frames(
        Path(vpath_str),
        Path(input_root_str),
        Path(output_root_str),
        every_n,
        metadata_fn_name=metadata_fn_name,
    )


def process_dataset(
    input_root: str,
    output_root: str,
    every_n: int = 10,
    metadata_csv: str | None = None,
    workers: int = 1,
    metadata_fn_name: str = "ffpp",
) -> None:
    """Walk a dataset directory, extract frames, and write metadata."""
    input_root_path = Path(input_root)
    output_root_path = Path(output_root)
    metadata_path = Path(metadata_csv) if metadata_csv else output_root_path / "frames_metadata.csv"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    video_paths = sorted(input_root_path.rglob("*.mp4"))
    print(f"Found {len(video_paths)} videos in {input_root} — using {workers} worker(s)")

    worker_args = [
        (str(vp), input_root, output_root, every_n, metadata_fn_name) for vp in video_paths
    ]

    total_rows = 0
    with metadata_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FRAME_METADATA_FIELDS)
        writer.writeheader()

        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_extract_worker, a): a for a in worker_args}
            pbar = tqdm(as_completed(futures), total=len(futures), desc="Extracting frames")
            for fut in pbar:
                rows = fut.result()
                writer.writerows(rows)
                total_rows += len(rows)

    print(f"Wrote {total_rows} frame rows to {metadata_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract FF++ frames with metadata.")
    parser.add_argument("input_root", help="Root directory containing .mp4 videos")
    parser.add_argument("output_root", help="Root directory for extracted frames")
    parser.add_argument(
        "--every-n", type=int, default=10, help="Extract every N-th frame"
    )
    parser.add_argument(
        "--metadata-csv",
        default=None,
        help="Output CSV path; defaults to OUTPUT_ROOT/frames_metadata.csv",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count(),
        help="Number of parallel worker processes (default: all CPU cores)",
    )
    parser.add_argument(
        "--metadata-fn",
        choices=sorted(METADATA_FN),
        default="ffpp",
        help="Dataset metadata profile (default: ffpp)",
    )
    args = parser.parse_args()
    process_dataset(
        args.input_root,
        args.output_root,
        args.every_n,
        args.metadata_csv,
        args.workers,
        args.metadata_fn,
    )
