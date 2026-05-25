"""Celeb-DF v2 path-based metadata inference."""

from pathlib import Path

REAL_FOLDERS = {"Celeb-real", "YouTube-real"}
FAKE_FOLDERS = {"Celeb-synthesis"}


def infer_celebdf_metadata(relative_video_path: Path) -> dict[str, str]:
    """Infer label/manipulation/compression from Celeb-DF v2 folder layout."""
    parts = relative_video_path.parts
    label = "unknown"
    manipulation = "unknown"
    compression = "raw"

    for part in parts:
        if part in REAL_FOLDERS:
            label = "real"
            manipulation = part
            break
        if part in FAKE_FOLDERS:
            label = "fake"
            manipulation = "faceswap"
            break

    return {
        "label": label,
        "manipulation": manipulation,
        "compression": compression,
    }
