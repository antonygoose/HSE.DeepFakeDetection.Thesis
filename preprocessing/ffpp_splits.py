"""FaceForensics++ split helpers."""

import hashlib
import json
from pathlib import Path


SPLITS = ("train", "val", "test")


def deterministic_split(video_id: str) -> str:
    """Fallback split when official FF++ split files are not available."""
    bucket = int(hashlib.sha1(video_id.encode("utf-8")).hexdigest(), 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def load_official_splits(splits_dir: str | None) -> dict[str, str]:
    """Load optional FF++ train/val/test JSON split files."""
    if splits_dir is None:
        return {}

    split_map: dict[str, str] = {}
    split_root = Path(splits_dir)
    for split in SPLITS:
        path = split_root / f"{split}.json"
        if not path.exists():
            continue

        for entry in json.loads(path.read_text()):
            if isinstance(entry, str):
                split_map[entry] = split
            elif isinstance(entry, list) and len(entry) >= 2:
                a = str(entry[0])
                b = str(entry[1])
                split_map.update(
                    {
                        a: split,
                        b: split,
                        f"{a}_{b}": split,
                        f"{b}_{a}": split,
                    }
                )

    return split_map


def split_for_video(relative_video_path: str, video_id: str, split_map: dict[str, str]) -> str:
    """Resolve a video split from official ids or deterministic fallback."""
    stem = Path(relative_video_path).stem
    if stem in split_map:
        return split_map[stem]

    parts = stem.split("_")
    if len(parts) >= 2:
        pair_id = "_".join(parts[:2])
        if pair_id in split_map:
            return split_map[pair_id]

    if parts and parts[0] in split_map:
        return split_map[parts[0]]

    return deterministic_split(video_id)
