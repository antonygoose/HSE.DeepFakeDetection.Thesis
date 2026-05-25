"""OpenFace AU CSV loading and frame alignment helpers."""

import re
from pathlib import Path

import numpy as np
import pandas as pd


AU_INTENSITY_RE = re.compile(r"^AU\d+_r$")


def find_openface_csv(au_root: Path, relative_video_path: str) -> Path | None:
    """Find the OpenFace CSV emitted for a raw video path."""
    video_rel = Path(relative_video_path)
    out_dir = au_root / video_rel.with_suffix("")
    preferred = out_dir / f"{video_rel.stem}.csv"
    if preferred.exists():
        return preferred

    csvs = sorted(out_dir.glob("*.csv"))
    return csvs[0] if csvs else None


def load_au_table(au_csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load OpenFace CSV and return AU intensity columns."""
    df = pd.read_csv(au_csv_path)
    df.columns = [column.strip() for column in df.columns]

    au_columns = [column for column in df.columns if AU_INTENSITY_RE.match(column)]
    if not au_columns:
        raise ValueError(f"No OpenFace AU intensity columns found in {au_csv_path}")
    if "frame" not in df.columns:
        raise ValueError(f"Missing OpenFace frame column in {au_csv_path}")

    return df.set_index("frame", drop=False), au_columns


def align_au_to_frames(
    au_df: pd.DataFrame,
    au_columns: list[str],
    frame_indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Align zero-based extracted frame indices to OpenFace frame rows.

    OpenFace frame ids are usually one-based, but the fallback to zero-based
    keeps the pipeline tolerant to generated CSV variants.
    """
    values: list[np.ndarray] = []
    valid: list[bool] = []
    width = len(au_columns)

    for frame_idx in frame_indices:
        row = None
        for candidate in (frame_idx + 1, frame_idx):
            if candidate in au_df.index:
                row = au_df.loc[candidate]
                break

        if row is None:
            values.append(np.zeros(width, dtype=np.float32))
            valid.append(False)
            continue

        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        au_values = row[au_columns].to_numpy(dtype=np.float32)
        values.append(au_values)
        valid.append(bool(np.isfinite(au_values).all()))

    return np.stack(values, axis=0), np.array(valid, dtype=bool)


def add_delta_au(au: np.ndarray) -> np.ndarray:
    """Concatenate first-order AU differences to raw AU intensities."""
    delta = np.zeros_like(au)
    if len(au) > 1:
        delta[1:] = au[1:] - au[:-1]
    return np.concatenate([au, delta], axis=1)
