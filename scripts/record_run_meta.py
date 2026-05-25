#!/usr/bin/env python3
"""
record_run_meta.py — write run_meta.json into a run directory.

Usage:
    python scripts/record_run_meta.py \\
        --config  <path/to/config.yaml> \\
        --commit  <git-sha>             \\
        --run-dir <path/to/runs/exp_001> \\
        [--field key=value] ...          # repeatable; merged on top of base schema

Output:
    <run-dir>/run_meta.json

The base schema captures everything the spec requires for reproducibility.
Extra --field pairs are merged on top, allowing callers (e.g. inference runs)
to stamp additional fields such as checkpoint, checkpoint_sha256, input_manifest,
or mode=infer without touching this script.
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def _run(cmd: list[str], default: str = "") -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return default


def _read_config(path: str) -> dict:
    try:
        import yaml  # type: ignore
        with open(path) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _dataset_version(data_root: str) -> str:
    version_file = os.path.join(data_root, "manifests", "VERSION")
    try:
        with open(version_file) as f:
            return f.read().strip()
    except OSError:
        return ""


def _gpu_name() -> str:
    out = _run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        default="",
    )
    return out.split("\n")[0].strip() if out else ""


def _git_status_clean(repo_dir: str) -> bool:
    out = _run(["git", "-C", repo_dir, "status", "--porcelain"], default="DIRTY")
    return out == ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Write run_meta.json for an experiment.")
    parser.add_argument("--config",  required=True, help="Path to the experiment YAML config.")
    parser.add_argument("--commit",  required=True, help="Git commit SHA for this run.")
    parser.add_argument("--run-dir", required=True, dest="run_dir",
                        help="Path to the run output directory (run_meta.json is written here).")
    parser.add_argument("--field", action="append", default=[], metavar="KEY=VALUE",
                        help="Extra key=value pairs merged on top of the base schema (repeatable).")
    args = parser.parse_args()

    config_path = os.path.abspath(args.config)
    run_dir = os.path.abspath(args.run_dir)
    os.makedirs(run_dir, exist_ok=True)

    cfg = _read_config(config_path)
    exp_cfg = cfg.get("experiment", {})
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})

    data_root = data_cfg.get("data_root", "/data")
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    meta: dict = {
        "run_id":            os.path.basename(run_dir),
        "mode":              "train",
        "git_commit":        args.commit,
        "git_status_clean":  _git_status_clean(repo_dir),
        "docker_image":      os.environ.get("IMAGE", os.environ.get("DOCKER_IMAGE", "")),
        "config_file":       config_path,
        "config_sha256":     _sha256(config_path),
        "dataset_version":   _dataset_version(data_root),
        "seed":              exp_cfg.get("seed", train_cfg.get("seed", None)),
        "gpu":               _gpu_name(),
        "started_at":        datetime.datetime.utcnow().isoformat() + "Z",
    }

    # Merge extra --field pairs (override base schema keys if needed)
    for pair in args.field:
        if "=" not in pair:
            print(f"WARNING: ignoring malformed --field '{pair}' (expected key=value)", file=sys.stderr)
            continue
        key, _, value = pair.partition("=")
        meta[key.strip()] = value.strip()

    out_path = os.path.join(run_dir, "run_meta.json")
    with open(out_path, "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(f"run_meta.json written to {out_path}")


if __name__ == "__main__":
    main()
