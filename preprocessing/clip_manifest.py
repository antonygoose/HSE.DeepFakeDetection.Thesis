"""Clip-level manifest row helpers."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_PROFILE = "dlib_xception299"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class ClipBuildResult:
    row: dict[str, object]
    au_raw: np.ndarray


def compact_json(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def contiguous_windows(rows: pd.DataFrame, clip_length: int, stride: int) -> list[pd.DataFrame]:
    """Create fixed-length clip windows from frame-level rows."""
    rows = rows.sort_values("saved_frame_idx")
    if len(rows) < clip_length:
        return []

    return [
        rows.iloc[start : start + clip_length]
        for start in range(0, len(rows) - clip_length + 1, stride)
    ]


def write_au_npz(
    path: Path,
    au_raw: np.ndarray,
    au_model_input: np.ndarray,
    valid_mask: np.ndarray,
    frame_indices: list[int],
    au_columns: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        au=au_raw.astype(np.float32),
        au_model_input=au_model_input.astype(np.float32),
        valid_mask=valid_mask.astype(np.bool_),
        frame_indices=np.array(frame_indices, dtype=np.int32),
        au_columns=np.array(au_columns),
    )


def make_manifest_row(
    *,
    clip_id: str,
    video_id: str,
    split: str,
    label_name: str,
    manipulation: str,
    compression: str,
    relative_video_path: str,
    frame_indices: list[int],
    face_paths: list[str],
    face_profile: str,
    au_csv_path: Path,
    au_feature_path: Path,
    detected_mask: np.ndarray,
    au_valid_mask: np.ndarray,
    joint_valid_mask: np.ndarray,
) -> dict[str, object]:
    """Build one accepted clip manifest row."""
    return {
        "clip_id": clip_id,
        "video_id": video_id,
        "split": split,
        "label": 1 if label_name == "fake" else 0,
        "label_name": label_name,
        "manipulation": manipulation,
        "compression": compression,
        "relative_video_path": relative_video_path,
        "frame_indices": compact_json(frame_indices),
        "face_paths": compact_json(face_paths),
        "face_profile": face_profile,
        "au_csv_path": str(au_csv_path),
        "au_feature_path": str(au_feature_path),
        "valid_frame_count": int(detected_mask.sum()),
        "valid_au_count": int(au_valid_mask.sum()),
        "valid_joint_count": int(joint_valid_mask.sum()),
        "quality_status": "accepted",
    }
