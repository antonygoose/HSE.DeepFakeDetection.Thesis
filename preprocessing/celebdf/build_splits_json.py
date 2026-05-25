"""Write Celeb-DF eval test-only split JSON for manifest_builder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from preprocessing.celebdf.splits import build_test_split_entries
from preprocessing.celebdf.subset import load_subset_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Celeb-DF eval test split JSON.")
    parser.add_argument("--subset", required=True, help="Subset list file (one relative mp4 path per line)")
    parser.add_argument("--out-dir", required=True, help="Directory for splits/test.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subset_paths = load_subset_file(Path(args.subset))
    entries = build_test_split_entries(subset_paths)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_path = out_dir / "test.json"
    test_path.write_text(json.dumps(entries, indent=2))
    print(f"Wrote {len(entries)} test entries to {test_path}")


if __name__ == "__main__":
    main()
