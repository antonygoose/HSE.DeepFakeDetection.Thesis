"""Orchestrate FF++ clip manifest generation."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.clip_manifest import (
    DEFAULT_PROFILE,
    SPLITS,
    contiguous_windows,
    make_manifest_row,
    write_au_npz,
)
from preprocessing.ffpp_splits import load_official_splits, split_for_video
from preprocessing.openface_au import (
    add_delta_au,
    align_au_to_frames,
    find_openface_csv,
    load_au_table,
)


@dataclass(frozen=True)
class ManifestBuildConfig:
    frame_metadata: str
    face_report: str
    au_root: str
    face_root: str
    manifest_root: str
    output_prefix: str = "ffpp_c23"
    splits_dir: str | None = None
    clip_length: int = 16
    stride: int = 16
    min_valid_ratio: float = 1.0
    use_delta_au: bool = False
    face_profile: str = DEFAULT_PROFILE


def load_frame_table(config: ManifestBuildConfig) -> pd.DataFrame:
    frames = pd.read_csv(config.frame_metadata)
    faces = pd.read_csv(config.face_report)
    split_map = load_official_splits(config.splits_dir)
    face_root = Path(config.face_root)

    frames = frames.merge(faces, on="relative_frame_path", how="left")
    frames["detected"] = frames["detected"].fillna(0).astype(int)
    frames["face_profile"] = frames["face_profile"].fillna(config.face_profile)
    frames["relative_face_path"] = frames["relative_face_path"].fillna("")

    crop_rel_paths = frames["relative_frame_path"].astype(str)
    crop_exists = crop_rel_paths.map(lambda rel_path: (face_root / rel_path).exists())
    missing_report_existing_crop = (frames["detected"] == 0) & crop_exists
    if missing_report_existing_crop.any():
        count = int(missing_report_existing_crop.sum())
        print(
            "Recovered "
            f"{count} frame(s) from existing face crops missing in the face report."
        )
        frames.loc[missing_report_existing_crop, "detected"] = 1
        frames.loc[missing_report_existing_crop, "relative_face_path"] = crop_rel_paths[
            missing_report_existing_crop
        ]

    frames["split"] = frames.apply(
        lambda row: split_for_video(row["relative_video_path"], row["video_id"], split_map),
        axis=1,
    )
    return frames


def write_split_manifests(
    manifest_root: Path,
    output_prefix: str,
    manifests: dict[str, list[dict[str, object]]],
) -> None:
    for split in SPLITS:
        rows = manifests[split]
        out_path = manifest_root / f"{output_prefix}_{split}.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"Wrote {len(rows)} rows to {out_path}")


def write_au_stats(
    manifest_root: Path,
    output_prefix: str,
    accepted_train_au: list[np.ndarray],
    au_columns: list[str] | None,
    use_delta_au: bool,
) -> None:
    stats_path = manifest_root / f"{output_prefix}_au_stats.json"
    if accepted_train_au:
        train_au = np.concatenate(accepted_train_au, axis=0)
        stats = {
            "au_columns": au_columns or [],
            "mean": train_au.mean(axis=0).astype(float).tolist(),
            "std": np.maximum(train_au.std(axis=0), 1e-6).astype(float).tolist(),
            "num_train_frames": int(train_au.shape[0]),
            "use_delta_au": use_delta_au,
        }
    else:
        stats = {
            "au_columns": au_columns or [],
            "mean": [],
            "std": [],
            "num_train_frames": 0,
            "use_delta_au": use_delta_au,
        }

    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"Wrote AU stats to {stats_path}")


def write_preprocessing_report(
    manifest_root: Path,
    output_prefix: str,
    config: ManifestBuildConfig,
    counts: Counter[str],
    videos_by_split_label: Counter[tuple[str, str]],
) -> None:
    report = {
        "output_prefix": output_prefix,
        "face_profile": config.face_profile,
        "clip_length": config.clip_length,
        "stride": config.stride,
        "min_valid_ratio": config.min_valid_ratio,
        "use_delta_au": config.use_delta_au,
        "counts": dict(counts),
        "videos_by_split_label": {
            f"{split}:{label}": count
            for (split, label), count in sorted(videos_by_split_label.items())
        },
    }
    report_path = manifest_root / f"{output_prefix}_preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote preprocessing report to {report_path}")


def build_manifests(config: ManifestBuildConfig) -> None:
    manifest_root = Path(config.manifest_root)
    manifest_root.mkdir(parents=True, exist_ok=True)
    au_feature_root = manifest_root / "au_features" / config.output_prefix / config.face_profile
    au_feature_root.mkdir(parents=True, exist_ok=True)

    frames = load_frame_table(config)
    au_root = Path(config.au_root)
    face_root = Path(config.face_root)
    manifests: dict[str, list[dict[str, object]]] = {split: [] for split in SPLITS}
    au_cache: dict[str, tuple[Path | None, pd.DataFrame | None, list[str]]] = {}
    accepted_train_au: list[np.ndarray] = []
    counts: Counter[str] = Counter()
    videos_by_split_label: Counter[tuple[str, str]] = Counter()
    au_columns_seen: list[str] | None = None

    for video_id, video_rows in frames.groupby("video_id", sort=True):
        first = video_rows.iloc[0]
        split = str(first["split"])
        label = str(first["label"])
        relative_video_path = str(first["relative_video_path"])
        videos_by_split_label[(split, label)] += 1
        counts["videos_total"] += 1

        if relative_video_path not in au_cache:
            au_csv = find_openface_csv(au_root, relative_video_path)
            if au_csv is None:
                au_cache[relative_video_path] = (None, None, [])
            else:
                au_df, au_columns = load_au_table(au_csv)
                au_cache[relative_video_path] = (au_csv, au_df, au_columns)

        au_csv_path, au_df, au_columns = au_cache[relative_video_path]
        if au_df is None or au_csv_path is None:
            counts["videos_missing_openface"] += 1
            continue

        if au_columns_seen is None:
            au_columns_seen = au_columns
        elif au_columns_seen != au_columns:
            raise ValueError(f"Inconsistent AU columns for {relative_video_path}")

        windows = contiguous_windows(video_rows, config.clip_length, config.stride)
        for clip_idx, window in enumerate(windows):
            counts["clips_total"] += 1
            frame_indices = [int(value) for value in window["original_frame_idx"].tolist()]
            detected_mask = window["detected"].astype(bool).to_numpy()
            au_raw, au_valid_mask = align_au_to_frames(au_df, au_columns, frame_indices)
            joint_valid_mask = detected_mask & au_valid_mask

            if float(joint_valid_mask.mean()) < config.min_valid_ratio:
                counts["clips_rejected"] += 1
                continue

            clip_id = f"{video_id}__clip_{clip_idx:05d}"
            au_model_input = add_delta_au(au_raw) if config.use_delta_au else au_raw
            au_feature_path = au_feature_root / f"{clip_id}.npz"
            write_au_npz(
                au_feature_path,
                au_raw=au_raw,
                au_model_input=au_model_input,
                valid_mask=joint_valid_mask,
                frame_indices=frame_indices,
                au_columns=au_columns,
            )

            if split == "train":
                accepted_train_au.append(au_raw)

            face_paths = [
                str(face_root / rel_path)
                for rel_path in window["relative_face_path"].tolist()
            ]
            manifests[split].append(
                make_manifest_row(
                    clip_id=clip_id,
                    video_id=video_id,
                    split=split,
                    label_name=label,
                    manipulation=str(first["manipulation"]),
                    compression=str(first["compression"]),
                    relative_video_path=relative_video_path,
                    frame_indices=frame_indices,
                    face_paths=face_paths,
                    face_profile=config.face_profile,
                    au_csv_path=au_csv_path,
                    au_feature_path=au_feature_path,
                    detected_mask=detected_mask,
                    au_valid_mask=au_valid_mask,
                    joint_valid_mask=joint_valid_mask,
                )
            )
            counts["clips_accepted"] += 1

    write_split_manifests(manifest_root, config.output_prefix, manifests)
    write_au_stats(
        manifest_root,
        config.output_prefix,
        accepted_train_au,
        au_columns_seen,
        config.use_delta_au,
    )
    write_preprocessing_report(
        manifest_root,
        config.output_prefix,
        config,
        counts,
        videos_by_split_label,
    )
