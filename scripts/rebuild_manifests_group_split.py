#!/usr/bin/env python3
"""Rebuild FF++ clip manifests with group-level split isolation.

The input is an existing set of clip manifests. The script preserves all clip
rows and file paths, but rewrites the `split` column so every FF++ group belongs
to exactly one split. It is intended for quick leakage-safe visual retraining
without re-running frame, face, or AU preprocessing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path, PurePosixPath
from typing import Any


SPLITS = ("train", "val", "test")
PAIRWISE_SPLITS = (("train", "val"), ("train", "test"), ("val", "test"))


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, item: str) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: str) -> str:
        self.add(item)
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if left_root > right_root:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reassign train/val/test manifests by FF++ group id."
    )
    parser.add_argument("--input-root", required=True, help="Directory containing input manifests.")
    parser.add_argument("--input-prefix", default="ffpp_c23")
    parser.add_argument("--output-root", required=True, help="Directory for rebuilt manifests.")
    parser.add_argument("--output-prefix", default="ffpp_c23_group_safe")
    parser.add_argument(
        "--group-mode",
        choices=("source_component", "pair", "source"),
        default="source_component",
        help=(
            "source_component keeps any connected FF++ source ids together; "
            "pair groups by unordered source-target pair; source groups by first id."
        ),
    )
    parser.add_argument(
        "--ratios",
        nargs=3,
        type=float,
        default=(0.8, 0.1, 0.1),
        metavar=("TRAIN", "VAL", "TEST"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-group-column",
        action="store_true",
        help="Do not add a group_id column to the rebuilt manifests.",
    )
    return parser.parse_args()


def stable_hash(value: str, seed: int) -> int:
    digest = hashlib.sha1(f"{seed}:{value}".encode("utf-8")).hexdigest()
    return int(digest, 16)


def normalize_ratios(values: list[float] | tuple[float, float, float]) -> dict[str, float]:
    if len(values) != 3:
        raise ValueError("--ratios must contain exactly three values.")
    if any(value < 0 for value in values):
        raise ValueError("--ratios values must be non-negative.")
    total = float(sum(values))
    if total <= 0:
        raise ValueError("--ratios must sum to a positive value.")
    return {split: float(value) / total for split, value in zip(SPLITS, values)}


def ffpp_stem(row: dict[str, str]) -> str:
    relative_video_path = row.get("relative_video_path", "")
    if relative_video_path:
        return PurePosixPath(relative_video_path).stem

    video_id = row.get("video_id", "")
    if "__videos__" in video_id:
        return video_id.rsplit("__videos__", 1)[1].split("__", 1)[0]
    return PurePosixPath(video_id).stem


def source_ids_for_row(row: dict[str, str]) -> tuple[str, ...]:
    parts = [part for part in ffpp_stem(row).split("_") if part]
    if len(parts) >= 2:
        return tuple(parts[:2])
    if len(parts) == 1:
        return (parts[0],)
    raise ValueError(f"Cannot parse FF++ source ids from row: {row.get('video_id')}")


def near_duplicate_key(source_ids: tuple[str, ...]) -> str:
    if len(source_ids) >= 2:
        return "pair:" + "_".join(sorted(source_ids[:2]))
    return f"source:{source_ids[0]}"


def load_manifest_rows(input_root: Path, input_prefix: str) -> tuple[list[dict[str, str]], list[str], dict[str, int]]:
    rows: list[dict[str, str]] = []
    fieldnames: list[str] | None = None
    input_counts: dict[str, int] = {}

    for split in SPLITS:
        path = input_root / f"{input_prefix}_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Input manifest not found: {path}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"Manifest has no header: {path}")
            if fieldnames is None:
                fieldnames = list(reader.fieldnames)
            elif fieldnames != list(reader.fieldnames):
                raise ValueError(f"Manifest header mismatch: {path}")
            count = 0
            for row in reader:
                rows.append(dict(row))
                count += 1
            input_counts[split] = count

    if fieldnames is None:
        raise ValueError("No input manifests were loaded.")
    if "split" not in fieldnames:
        raise ValueError("Input manifests must contain a split column.")
    if "video_id" not in fieldnames:
        raise ValueError("Input manifests must contain a video_id column.")
    if "label" not in fieldnames:
        raise ValueError("Input manifests must contain a label column.")
    return rows, fieldnames, input_counts


def group_ids_for_rows(rows: list[dict[str, str]], group_mode: str) -> tuple[dict[int, str], dict[str, list[str]]]:
    source_ids_by_index: dict[int, tuple[str, ...]] = {}
    union_find = UnionFind()
    for index, row in enumerate(rows):
        source_ids = source_ids_for_row(row)
        source_ids_by_index[index] = source_ids
        for source_id in source_ids:
            union_find.add(source_id)
        if group_mode == "source_component" and len(source_ids) >= 2:
            union_find.union(source_ids[0], source_ids[1])

    components: dict[str, list[str]] = defaultdict(list)
    for source_id in sorted(union_find.parent):
        components[union_find.find(source_id)].append(source_id)
    canonical_component = {
        source_id: "component:" + "_".join(sorted(members))
        for members in components.values()
        for source_id in members
    }

    group_ids: dict[int, str] = {}
    group_members: dict[str, list[str]] = defaultdict(list)
    for index, source_ids in source_ids_by_index.items():
        if group_mode == "source_component":
            group_id = canonical_component[source_ids[0]]
        elif group_mode == "pair":
            group_id = near_duplicate_key(source_ids)
        elif group_mode == "source":
            group_id = f"source:{source_ids[0]}"
        else:
            raise ValueError(f"Unsupported group mode: {group_mode}")
        group_ids[index] = group_id
        group_members[group_id].extend(source_ids)

    return group_ids, {key: sorted(set(value)) for key, value in group_members.items()}


def group_statistics(
    rows: list[dict[str, str]], group_ids: dict[int, str]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, int]], Counter[str]]:
    groups: dict[str, dict[str, Any]] = {}
    label_by_group_video: dict[tuple[str, str], str] = {}

    for index, row in enumerate(rows):
        group_id = group_ids[index]
        label = str(int(row["label"]))
        video_id = row["video_id"]
        group = groups.setdefault(
            group_id,
            {
                "indices": [],
                "clips": 0,
                "videos": set(),
                "label_clips": Counter(),
                "label_videos": Counter(),
            },
        )
        group["indices"].append(index)
        group["clips"] += 1
        group["videos"].add(video_id)
        group["label_clips"][label] += 1
        label_by_group_video.setdefault((group_id, video_id), label)

    for (group_id, _video_id), label in label_by_group_video.items():
        groups[group_id]["label_videos"][label] += 1

    total_label_clips: Counter[str] = Counter()
    for group in groups.values():
        total_label_clips.update(group["label_clips"])

    compact_groups: dict[str, dict[str, int]] = {}
    for group_id, group in groups.items():
        compact_groups[group_id] = {
            "clips": int(group["clips"]),
            "videos": int(len(group["videos"])),
            "real_clips": int(group["label_clips"].get("0", 0)),
            "fake_clips": int(group["label_clips"].get("1", 0)),
            "real_videos": int(group["label_videos"].get("0", 0)),
            "fake_videos": int(group["label_videos"].get("1", 0)),
        }
    return groups, compact_groups, total_label_clips


def empty_split_stats() -> dict[str, dict[str, Any]]:
    return {
        split: {
            "clips": 0,
            "videos": 0,
            "groups": 0,
            "label_clips": Counter(),
            "label_videos": Counter(),
        }
        for split in SPLITS
    }


def stats_snapshot(stats: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return deepcopy(stats)


def add_group_to_stats(stats: dict[str, dict[str, Any]], split: str, group: dict[str, Any]) -> None:
    stats[split]["clips"] += int(group["clips"])
    stats[split]["videos"] += len(group["videos"])
    stats[split]["groups"] += 1
    stats[split]["label_clips"].update(group["label_clips"])
    stats[split]["label_videos"].update(group["label_videos"])


def split_loss(
    stats: dict[str, dict[str, Any]],
    ratios: dict[str, float],
    total_clips: int,
    total_videos: int,
    total_groups: int,
    total_label_clips: Counter[str],
) -> float:
    loss = 0.0
    for split in SPLITS:
        split_stats = stats[split]
        loss += abs(split_stats["clips"] - ratios[split] * total_clips) / max(total_clips, 1)
        loss += 0.25 * abs(split_stats["videos"] - ratios[split] * total_videos) / max(total_videos, 1)
        loss += 0.10 * abs(split_stats["groups"] - ratios[split] * total_groups) / max(total_groups, 1)
        for label, label_total in total_label_clips.items():
            label_target = ratios[split] * label_total
            label_count = split_stats["label_clips"].get(label, 0)
            loss += 0.75 * abs(label_count - label_target) / max(label_total, 1)
    return loss


def assign_groups(
    groups: dict[str, dict[str, Any]],
    ratios: dict[str, float],
    total_label_clips: Counter[str],
    seed: int,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    total_clips = sum(int(group["clips"]) for group in groups.values())
    total_videos = sum(len(group["videos"]) for group in groups.values())
    total_groups = len(groups)
    stats = empty_split_stats()
    assignment: dict[str, str] = {}

    ordered_group_ids = sorted(
        groups,
        key=lambda group_id: (-int(groups[group_id]["clips"]), stable_hash(group_id, seed)),
    )
    for group_id in ordered_group_ids:
        group = groups[group_id]
        candidates: list[tuple[float, int, str]] = []
        for split in SPLITS:
            candidate_stats = stats_snapshot(stats)
            add_group_to_stats(candidate_stats, split, group)
            candidates.append(
                (
                    split_loss(
                        candidate_stats,
                        ratios,
                        total_clips,
                        total_videos,
                        total_groups,
                        total_label_clips,
                    ),
                    stable_hash(f"{group_id}:{split}", seed),
                    split,
                )
            )
        _, _, selected_split = min(candidates)
        assignment[group_id] = selected_split
        add_group_to_stats(stats, selected_split, group)

    return assignment, stats


def collect_split_sets(rows: list[dict[str, str]]) -> dict[str, dict[str, set[str]]]:
    split_sets: dict[str, dict[str, set[str]]] = {
        split: {
            "group_ids": set(),
            "video_ids": set(),
            "source_ids": set(),
            "near_duplicate_keys": set(),
            "face_paths": set(),
        }
        for split in SPLITS
    }
    for row in rows:
        split = row["split"]
        source_ids = source_ids_for_row(row)
        split_sets[split]["group_ids"].add(row.get("group_id", ""))
        split_sets[split]["video_ids"].add(row["video_id"])
        split_sets[split]["source_ids"].update(source_ids)
        split_sets[split]["near_duplicate_keys"].add(near_duplicate_key(source_ids))
        face_paths = row.get("face_paths", "")
        if face_paths:
            try:
                split_sets[split]["face_paths"].update(str(path) for path in json.loads(face_paths))
            except json.JSONDecodeError:
                pass
    return split_sets


def overlap_report(split_sets: dict[str, dict[str, set[str]]]) -> dict[str, dict[str, dict[str, Any]]]:
    report: dict[str, dict[str, dict[str, Any]]] = {}
    for left, right in PAIRWISE_SPLITS:
        pair_key = f"{left}_vs_{right}"
        report[pair_key] = {}
        for key_name in ("group_ids", "video_ids", "source_ids", "near_duplicate_keys", "face_paths"):
            overlap = sorted(split_sets[left][key_name] & split_sets[right][key_name])
            report[pair_key][key_name] = {
                "count": len(overlap),
                "examples": overlap[:10],
            }
    return report


def compact_split_stats(stats: dict[str, dict[str, Any]]) -> dict[str, dict[str, int]]:
    compact: dict[str, dict[str, int]] = {}
    for split, split_stats in stats.items():
        compact[split] = {
            "clips": int(split_stats["clips"]),
            "videos": int(split_stats["videos"]),
            "groups": int(split_stats["groups"]),
            "real_clips": int(split_stats["label_clips"].get("0", 0)),
            "fake_clips": int(split_stats["label_clips"].get("1", 0)),
            "real_videos": int(split_stats["label_videos"].get("0", 0)),
            "fake_videos": int(split_stats["label_videos"].get("1", 0)),
        }
    return compact


def write_manifests(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    output_root: Path,
    output_prefix: str,
) -> dict[str, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, str] = {}
    for split in SPLITS:
        path = output_root / f"{output_prefix}_{split}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                if row["split"] == split:
                    writer.writerow(row)
        output_paths[split] = str(path)
    return output_paths


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    ratios = normalize_ratios(args.ratios)

    rows, fieldnames, input_counts = load_manifest_rows(input_root, args.input_prefix)
    group_ids, group_members = group_ids_for_rows(rows, args.group_mode)
    groups, compact_groups, total_label_clips = group_statistics(rows, group_ids)
    assignment, split_stats = assign_groups(groups, ratios, total_label_clips, args.seed)

    if not args.no_group_column and "group_id" not in fieldnames:
        fieldnames = [*fieldnames, "group_id"]

    for index, row in enumerate(rows):
        group_id = group_ids[index]
        row["split"] = assignment[group_id]
        if not args.no_group_column:
            row["group_id"] = group_id

    output_paths = write_manifests(rows, fieldnames, output_root, args.output_prefix)
    overlaps = overlap_report(collect_split_sets(rows))

    warnings: list[str] = []
    for pair_name, pair_report in overlaps.items():
        for key_name, key_report in pair_report.items():
            if key_report["count"] > 0:
                warnings.append(f"{pair_name} has {key_report['count']} overlapping {key_name}")

    top_groups = sorted(
        (
            {
                "group_id": group_id,
                "members": group_members[group_id],
                **stats,
            }
            for group_id, stats in compact_groups.items()
        ),
        key=lambda item: (-int(item["clips"]), item["group_id"]),
    )[:20]

    summary = {
        "input_root": str(input_root),
        "input_prefix": args.input_prefix,
        "input_counts": input_counts,
        "output_root": str(output_root),
        "output_prefix": args.output_prefix,
        "output_paths": output_paths,
        "group_mode": args.group_mode,
        "ratios": ratios,
        "seed": args.seed,
        "totals": {
            "clips": len(rows),
            "videos": len({row["video_id"] for row in rows}),
            "groups": len(groups),
            "real_clips": int(total_label_clips.get("0", 0)),
            "fake_clips": int(total_label_clips.get("1", 0)),
        },
        "splits": compact_split_stats(split_stats),
        "overlaps": overlaps,
        "top_groups_by_clips": top_groups,
        "warnings": warnings,
    }
    summary_path = output_root / f"{args.output_prefix}_group_split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
