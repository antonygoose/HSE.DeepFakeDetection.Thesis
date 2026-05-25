"""Celeb-DF eval split helpers (test-only)."""

from pathlib import Path

EVAL_SPLIT = "test"


def video_stems_from_subset(subset_paths: list[str]) -> list[str]:
    """Return unique video filename stems from subset relative paths."""
    stems: list[str] = []
    seen: set[str] = set()
    for rel_path in subset_paths:
        stem = Path(rel_path).stem
        if stem not in seen:
            seen.add(stem)
            stems.append(stem)
    return stems


def build_test_split_entries(subset_paths: list[str]) -> list[str]:
    """Build test.json entries for ffpp_splits.load_official_splits."""
    return video_stems_from_subset(subset_paths)
