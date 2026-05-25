"""Eval-only Celeb-DF v2 runner for FF++ visual checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix
from torch.utils.data import DataLoader

from train_cross_attention import limit_manifest
from train_visual import (
    ClipFaceDataset,
    VisualXceptionClipClassifier,
    build_transform,
    evaluate,
    git_commit,
    imagenet_pretrained,
    load_config,
    manifest_paths,
    set_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a frozen FF++ visual checkpoint on Celeb-DF v2.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-test-clips", type=int, default=None)
    return parser.parse_args()


def validate_test_only_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "split" in df.columns:
        splits = set(df["split"].astype(str).str.lower().unique().tolist())
        if splits != {"test"}:
            raise ValueError(f"{path} must be test-only, got splits: {sorted(splits)}")
    return df


def load_visual_checkpoint(config: dict[str, Any], device: torch.device) -> VisualXceptionClipClassifier:
    model_cfg = config.get("model", {})
    checkpoint_path = Path(model_cfg["checkpoint"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Visual checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_cfg = checkpoint.get("config") or {}
    checkpoint_model_cfg = checkpoint_cfg.get("model", {})
    metadata = checkpoint.get("metadata") or {}

    backbone = str(
        model_cfg.get("backbone")
        or metadata.get("requested_backbone")
        or checkpoint_model_cfg.get("backbone")
        or "xception"
    )
    model = VisualXceptionClipClassifier(
        backbone_name=backbone,
        pretrained=imagenet_pretrained(model_cfg.get("pretrained", False)),
        num_classes=int(model_cfg.get("num_classes", checkpoint_model_cfg.get("num_classes", 2))),
        dropout=float(model_cfg.get("dropout", checkpoint_model_cfg.get("dropout", 0.2))),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def plot_roc(labels: list[int], probs: list[float], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    try:
        RocCurveDisplay.from_predictions(labels, probs, ax=ax)
    except ValueError:
        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion(labels: list[int], preds: list[int], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["real", "fake"]).plot(ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_plots(run_dir: Path, split: str) -> None:
    prediction_dir = run_dir / "predictions"
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    clip_df = pd.read_csv(prediction_dir / f"{split}_clip_predictions.csv")
    video_df = pd.read_csv(prediction_dir / f"{split}_video_predictions.csv")
    for level, df in [("clip", clip_df), ("video", video_df)]:
        plot_roc(
            df["label"].astype(int).tolist(),
            df["fake_prob"].astype(float).tolist(),
            f"{split} visual {level} ROC",
            plot_dir / f"{split}_visual_{level}_roc.png",
        )
        plot_confusion(
            df["label"].astype(int).tolist(),
            df["prediction"].astype(int).tolist(),
            f"{split} visual {level} confusion",
            plot_dir / f"{split}_visual_{level}_confusion.png",
        )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_dir = Path(args.run_dir)
    for subdir in ["predictions", "features", "plots"]:
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)
    if not (run_dir / "config.yaml").exists():
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    set_seed(int(config.get("experiment", {}).get("seed", 42)))
    start_time = time.monotonic()

    paths = manifest_paths(config)
    test_manifest = paths["test"]
    manifest_df = validate_test_only_manifest(test_manifest)
    data_cfg = config.get("data", {})
    eval_cfg = config.get("evaluation", {})
    device_name = args.device or eval_cfg.get("device", "cuda")
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    use_amp = bool(eval_cfg.get("amp", True)) and device.type == "cuda"
    batch_size = int(args.batch_size or eval_cfg.get("batch_size", 16))
    num_workers = int(args.num_workers if args.num_workers is not None else eval_cfg.get("num_workers", 4))

    dataset_manifest = test_manifest
    if args.max_test_clips is not None:
        limited_df = limit_manifest(pd.read_csv(test_manifest), args.max_test_clips)
        dataset_manifest = run_dir / "test_visual_eval_manifest.csv"
        limited_df.to_csv(dataset_manifest, index=False)
    dataset = ClipFaceDataset(dataset_manifest, build_transform(config, train=False), int(data_cfg.get("clip_length", 16)), None)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    model = load_visual_checkpoint(config, device)
    criterion = nn.CrossEntropyLoss()
    metrics = evaluate(model, loader, criterion, device, use_amp, "test", run_dir=run_dir, export=True)
    write_plots(run_dir, "test")

    output = {
        "metadata": {
            "git_commit": git_commit(),
            "dataset": data_cfg.get("dataset", "celebdf_v2_eval"),
            "test_manifest": str(test_manifest),
            "test_only": True,
            "manifest_rows": int(len(manifest_df)),
            "evaluated_clips": int(len(dataset)),
            "checkpoint": str(config.get("model", {}).get("checkpoint")),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "threshold": 0.5,
            "elapsed_seconds": time.monotonic() - start_time,
        },
        "final": metrics,
    }
    write_json(run_dir / "metrics.json", output)
    print(json.dumps(output["final"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
