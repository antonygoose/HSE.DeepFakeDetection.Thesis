"""Extract facial action units from pre-extracted face crops using py-feat (GPU-accelerated).

Pipeline notes (py-feat 0.6.2)
------------------------------
py-feat moves its PyTorch models (face/landmark/emotion/identity/facepose) to
the device passed to ``Detector(device=...)``. The AU classifier itself
(``au_model='xgb'``) is HOG+PCA+XGBoost and runs on CPU by design - there is
no GPU AU model in stock py-feat. To make AU extraction actually fast we
therefore have to attack the *other* bottlenecks:

* call ``Detector.detect_image(input_file_list, batch_size=N, output_size=W,
  pin_memory=True)`` so py-feat's internal DataLoader batches images and the
  GPU stops waiting on per-image overhead;
* feed pre-cropped 299x299 faces (output of ``detect_align_faces.py``) so the
  RetinaFace + img2pose detectors run on tiny inputs instead of full-resolution
  frames - this is roughly an order-of-magnitude reduction in FLOPs for
  detection.

py-feat 0.6.2 quirks worth knowing:

* the unified ``Detector.detect()`` API does **not** exist yet -- there are
  only ``detect_image`` / ``detect_video``;
* ``emotion_model=None`` / ``facepose_model=None`` / ``identity_model=None`` is
  rejected with ``ValueError`` - you must pass one of the supported model
  names. That means we always pay for emotion + identity + pose detection too,
  even when we only want AUs. There is no way around this in this version
  short of monkey-patching the package or upgrading;
* ``num_workers > 0`` deadlocks inside the pytorch/pytorch:2.5.1 Docker image
  used on Vast.ai, so the default below is ``0``. Parallelism is achieved by
  running multiple sharded processes (``--num-shards``) instead.

Input layout (default: face crops from ``detect_align_faces.py``)::

    <input_root>/<rel_video_path_no_ext>/<video_stem>_NNNNNN.png

Output layout (one CSV per original video, matches ``openface_au.py``)::

    <output_root>/<rel_video_path_no_ext>/<video_stem>.csv

Columns: ``frame`` (0-based int), ``AU01_r``, ``AU02_r``, ... (OpenFace-compatible naming).

Usage::

    python preprocessing/extract_au.py \\
        /workspace/processed/ffpp_c23_faces_xception299 \\
        /workspace/au/ffpp_c23 \\
        --batch-size 64 \\
        --output-size 299 \\
        --num-shards 4 --shard 0
"""

import argparse
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PANDAS_USE_NUMEXPR", "0")

import pandas as pd
import numpy as np

if not hasattr(np, "ComplexWarning"):
    np.ComplexWarning = RuntimeWarning

try:
    import scipy.stats as _scipy_stats
    import scipy.integrate as _scipy_integrate

    if not hasattr(_scipy_stats, "binom_test") and hasattr(_scipy_stats, "binomtest"):
        def _binom_test(x, n=None, p=0.5, alternative="two-sided"):
            return _scipy_stats.binomtest(
                k=x, n=n, p=p, alternative=alternative
            ).pvalue

        _scipy_stats.binom_test = _binom_test

    if not hasattr(_scipy_integrate, "simps") and hasattr(_scipy_integrate, "simpson"):
        _scipy_integrate.simps = _scipy_integrate.simpson
except Exception:
    pass

from feat import Detector
from tqdm import tqdm


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _rename_au_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename py-feat AU columns (AU01) -> OpenFace-style (AU01_r)."""
    remap = {
        col: f"{col}_r"
        for col in df.columns
        if col.startswith("AU") and not col.endswith("_r") and not col.endswith("_c")
    }
    return df.rename(columns=remap)


def _frame_number_from_path(p: Path) -> int:
    """Extract frame number from filenames like frame_000042.png or video_000042.jpg."""
    m = re.search(r"(\d+)$", p.stem)
    return int(m.group(1)) if m else 0


def _build_video_frame_map(input_root: Path) -> dict[Path, list[Path]]:
    """Return {video_dir: sorted list of frame paths} for every video in the tree."""
    video_frames: dict[Path, list[Path]] = defaultdict(list)
    for ext in ("*.png", "*.jpg"):
        for p in input_root.rglob(ext):
            video_frames[p.parent].append(p)
    return {k: sorted(v, key=_frame_number_from_path) for k, v in video_frames.items()}


def _build_detector(device: str) -> Detector:
    """Build a Detector. py-feat 0.6.2 rejects ``model=None`` so all models load."""
    return Detector(device=device)


def _process_video(
    detector: Detector,
    frame_paths: list[Path],
    *,
    batch_size: int,
    num_workers: int,
    output_size: int | None,
    pin_memory: bool,
    chunk_size: int,
) -> pd.DataFrame | None:
    """Run py-feat over one video's frames in DataLoader-batched chunks."""
    all_rows: list[pd.DataFrame] = []

    for i in range(0, len(frame_paths), chunk_size):
        chunk = frame_paths[i : i + chunk_size]
        chunk_strs = [str(p) for p in chunk]

        result = detector.detect_image(
            input_file_list=chunk_strs,
            output_size=output_size,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        if result is None or len(result) == 0:
            continue

        au_cols = [
            c for c in result.columns
            if c.startswith("AU") and not c.endswith("_c")
        ]
        if not au_cols:
            continue

        rows = result[au_cols].copy().reset_index(drop=True)
        # py-feat returns one row per detected face. With pre-cropped faces
        # this is typically one detection per input image, so we map back to
        # the input frame index positionally. Drop the tail if py-feat dropped
        # any frames where the detector found no face.
        n = min(len(rows), len(chunk))
        rows = rows.iloc[:n].copy()
        rows["frame"] = [_frame_number_from_path(p) for p in chunk[:n]]
        all_rows.append(rows)

    if not all_rows:
        return None

    out_df = pd.concat(all_rows, ignore_index=True)
    out_df = out_df[["frame"] + [c for c in out_df.columns if c != "frame"]]
    return _rename_au_columns(out_df)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract AU features from pre-extracted face crops using py-feat. "
            "Defaults are tuned for the dlib_xception299 face_root layout."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input_root",
        help=(
            "Root directory of input images. Preferred: face crops from "
            "detect_align_faces.py (much faster than full frames)."
        ),
    )
    parser.add_argument("output_root", help="Root directory for per-video AU CSVs")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help=(
            "Per-step batch size handed to py-feat's DataLoader. "
            "Tune up while watching nvidia-smi VRAM usage."
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=(
            "Number of DataLoader workers used by py-feat for parallel image "
            "decoding. Keep at 0 inside pytorch/pytorch:2.5.1 Docker on "
            "Vast.ai - higher values deadlock (see commit c31ba28). For "
            "parallelism use --num-shards instead."
        ),
    )
    parser.add_argument(
        "--output-size",
        type=int,
        default=299,
        help=(
            "Resize each input image to (output-size, output-size), preserving "
            "aspect ratio. Required by py-feat's DataLoader so all images in a "
            "batch share dimensions. Default matches the dlib_xception299 face "
            "crops (299x299), making the resize an effective no-op. Set to 0 "
            "to skip resizing entirely (safe only when every input image "
            "already has identical dimensions)."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2048,
        help=(
            "Number of frames per Detector.detect() call. Bounds the in-memory "
            "Fex DataFrame size between writes; lower it if a single video "
            "OOMs system RAM."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for py-feat inference: 'cuda', 'cpu', or None to auto-detect.",
    )
    parser.add_argument(
        "--no-pin-memory",
        action="store_true",
        help="Disable pinned-memory tensors (useful when running on CPU).",
    )
    parser.add_argument(
        "--shard",
        type=int,
        default=0,
        help="0-based shard index for this process.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of parallel shards.",
    )
    args = parser.parse_args()

    device = args.device or ("cuda" if _cuda_available() else "cpu")
    pin_memory = (device == "cuda") and not args.no_pin_memory
    output_size = args.output_size if args.output_size and args.output_size > 0 else None

    print(
        f"Using device: {device} | batch_size={args.batch_size} "
        f"num_workers={args.num_workers} output_size={output_size} "
        f"pin_memory={pin_memory}"
    )

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    detector = _build_detector(device)

    video_frame_map = _build_video_frame_map(input_root)
    all_video_dirs = sorted(video_frame_map.keys())
    shard_dirs = all_video_dirs[args.shard :: args.num_shards]
    video_frame_map = {d: video_frame_map[d] for d in shard_dirs}
    print(
        f"Found {len(all_video_dirs)} videos under {input_root}, "
        f"shard {args.shard}/{args.num_shards} -> {len(video_frame_map)} videos"
    )

    for video_dir, frame_paths in tqdm(video_frame_map.items(), desc="Extracting AUs"):
        rel_dir = video_dir.relative_to(input_root)
        out_dir = output_root / rel_dir
        out_csv = out_dir / f"{video_dir.name}.csv"

        if out_csv.exists():
            tqdm.write(f"skip (exists): {rel_dir}")
            continue

        if not frame_paths:
            tqdm.write(f"WARNING: no frames in {video_dir}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            out_df = _process_video(
                detector,
                frame_paths,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                output_size=output_size,
                pin_memory=pin_memory,
                chunk_size=args.chunk_size,
            )

            if out_df is None:
                tqdm.write(f"WARNING: no detections for {rel_dir}")
                continue

            out_df.to_csv(out_csv, index=False)

        except Exception as exc:
            tqdm.write(f"ERROR processing {rel_dir}: {exc}")

    print("AU extraction complete.")


if __name__ == "__main__":
    main()
