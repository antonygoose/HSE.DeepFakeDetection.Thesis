"""Balanced mini-subset selection for Celeb-DF v2 eval preprocessing."""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

REAL_FOLDERS = ("Celeb-real", "YouTube-real")
FAKE_FOLDER = "Celeb-synthesis"
DEFAULT_FOLDER_QUOTAS = {
    "Celeb-real": 40,
    "YouTube-real": 40,
    "Celeb-synthesis": 80,
}

ZIP_MP4_RE = re.compile(r".*\.mp4$", re.IGNORECASE)


def normalize_zip_entry(entry: str) -> str | None:
    """Return a Celeb-DF relative mp4 path stripped of archive prefixes."""
    entry = entry.strip().replace("\\", "/")
    if not ZIP_MP4_RE.match(entry):
        return None

    for folder in (*REAL_FOLDERS, FAKE_FOLDER):
        marker = f"/{folder}/"
        idx = entry.find(marker)
        if idx >= 0:
            return entry[idx + 1 :]
        if entry.startswith(f"{folder}/"):
            return entry

    parts = entry.split("/")
    if len(parts) >= 2 and parts[-2] in (*REAL_FOLDERS, FAKE_FOLDER):
        return "/".join(parts[-2:])
    return None


def load_zip_listing(path: Path) -> list[str]:
    """Parse `unzip -l` or plain newline-separated zip entry listings."""
    entries: list[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("Archive:") or line.startswith("----"):
            continue
        if line.startswith("Length") or line.endswith("Name"):
            continue
        token = line.split()[-1] if line.split()[0].isdigit() else line
        rel = normalize_zip_entry(token)
        if rel:
            entries.append(rel)
    return sorted(set(entries))


def load_subset_file(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def group_by_folder(relative_paths: list[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {folder: [] for folder in (*REAL_FOLDERS, FAKE_FOLDER)}
    for rel_path in relative_paths:
        folder = rel_path.split("/", 1)[0]
        if folder in grouped:
            grouped[folder].append(rel_path)
    for folder in grouped:
        grouped[folder] = sorted(set(grouped[folder]))
    return grouped


def select_balanced_subset(
    relative_paths: list[str],
    *,
    folder_quotas: dict[str, int] | None = None,
    seed: int = 42,
) -> list[str]:
    """Pick a balanced subset with fixed per-folder quotas."""
    quotas = folder_quotas or DEFAULT_FOLDER_QUOTAS
    grouped = group_by_folder(relative_paths)
    rng = random.Random(seed)
    selected: list[str] = []

    for folder, quota in quotas.items():
        candidates = grouped.get(folder, [])
        if len(candidates) < quota:
            raise ValueError(
                f"Not enough videos in {folder}: need {quota}, found {len(candidates)}"
            )
        picked = sorted(rng.sample(candidates, quota))
        selected.extend(picked)

    return sorted(selected)


def write_subset(path: Path, subset_paths: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Celeb-DF v2 eval mini subset (balanced, test-only)\n"
        "# Format: relative path inside Celeb-DF v2 archive, one per line\n"
    )
    body = "\n".join(subset_paths) + "\n"
    path.write_text(header + body)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a balanced Celeb-DF v2 eval subset list.")
    parser.add_argument("--source-root", help="Extracted Celeb-DF v2 root containing class folders")
    parser.add_argument("--zip-list", help="Text file from `unzip -l archive.zip`")
    parser.add_argument("--write", required=True, help="Output subset list path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-total", type=int, default=160)
    parser.add_argument("--celeb-real", type=int, default=40)
    parser.add_argument("--youtube-real", type=int, default=40)
    parser.add_argument("--celeb-synthesis", type=int, default=80)
    return parser.parse_args()


def collect_from_source_root(source_root: Path) -> list[str]:
    paths: list[str] = []
    for folder in (*REAL_FOLDERS, FAKE_FOLDER):
        folder_path = source_root / folder
        if not folder_path.is_dir():
            continue
        for video_path in sorted(folder_path.rglob("*.mp4")):
            paths.append(str(video_path.relative_to(source_root)))
    return sorted(set(paths))


def main() -> None:
    args = parse_args()
    if args.celeb_real + args.youtube_real + args.celeb_synthesis != args.target_total:
        raise SystemExit("Folder quotas must sum to --target-total")

    folder_quotas = {
        "Celeb-real": args.celeb_real,
        "YouTube-real": args.youtube_real,
        "Celeb-synthesis": args.celeb_synthesis,
    }

    if args.source_root:
        relative_paths = collect_from_source_root(Path(args.source_root))
    elif args.zip_list:
        relative_paths = load_zip_listing(Path(args.zip_list))
    else:
        raise SystemExit("Provide --source-root or --zip-list")

    subset = select_balanced_subset(
        relative_paths,
        folder_quotas=folder_quotas,
        seed=args.seed,
    )
    out_path = Path(args.write)
    write_subset(out_path, subset)
    print(f"Wrote {len(subset)} videos to {out_path}")


if __name__ == "__main__":
    main()
