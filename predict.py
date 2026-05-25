"""Run pretrained reference Xception inference on an FF++ clip manifest."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.reference_xception import build_reference_transform, load_reference_xception


class FrameDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, transform: Any, max_frames_per_clip: int | None = None) -> None:
        self.items: list[tuple[int, str]] = []
        for row_idx, row in manifest.reset_index(drop=True).iterrows():
            paths = json.loads(row["face_paths"])
            if max_frames_per_clip is not None:
                paths = paths[:max_frames_per_clip]
            for path in paths:
                self.items.append((int(row_idx), path))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[int, torch.Tensor]:
        row_idx, path = self.items[index]
        image = Image.open(path).convert("RGB")
        return row_idx, self.transform(image)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrained FF++ Xception inference.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--reference-repo", default=None)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--max-frames-per-clip", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_manifest(config: dict[str, Any], override: str | None) -> Path:
    if override:
        return Path(override)
    data = config.get("data", {})
    if data.get("test_manifest"):
        return Path(data["test_manifest"])
    prefix = data.get("output_prefix", "ffpp_c23")
    return Path(data.get("manifest_root", "/data/manifests")) / f"{prefix}_test.csv"


def metric_or_none(labels: list[int], probs: list[float], preds: list[int], prefix: str) -> dict[str, float | None]:
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    metrics: dict[str, float | None] = {
        f"{prefix}_f1": float(f1_score(labels, preds, zero_division=0)),
        f"{prefix}_accuracy": float(accuracy_score(labels, preds)),
        f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        f"{prefix}_precision": float(precision_score(labels, preds, zero_division=0)),
        f"{prefix}_recall": float(recall_score(labels, preds, zero_division=0)),
        f"{prefix}_specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        f"{prefix}_tn": int(tn),
        f"{prefix}_fp": int(fp),
        f"{prefix}_fn": int(fn),
        f"{prefix}_tp": int(tp),
        f"{prefix}_num_real": int(sum(label == 0 for label in labels)),
        f"{prefix}_num_fake": int(sum(label == 1 for label in labels)),
        f"{prefix}_pred_real": int(sum(pred == 0 for pred in preds)),
        f"{prefix}_pred_fake": int(sum(pred == 1 for pred in preds)),
    }
    try:
        auc = float(roc_auc_score(labels, probs))
        metrics[f"{prefix}_auc"] = None if math.isnan(auc) else auc
    except ValueError:
        metrics[f"{prefix}_auc"] = None
    return metrics


def best_balanced_threshold(labels: list[int], probs: list[float], prefix: str) -> dict[str, float | None]:
    best_threshold = 0.5
    best_score = -1.0
    for threshold in sorted(set(probs + [0.5])):
        preds = [int(prob >= threshold) for prob in probs]
        score = float(balanced_accuracy_score(labels, preds))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return {
        f"{prefix}_best_balanced_accuracy": best_score,
        f"{prefix}_best_balanced_threshold": best_threshold,
    }


def log_wandb(config: dict[str, Any], run_dir: Path, metrics: dict[str, Any]) -> None:
    if os.environ.get("WANDB_DISABLED", "").lower() in {"1", "true", "yes"}:
        return
    try:
        import wandb
    except ImportError:
        return

    experiment = config.get("experiment", {})
    wandb_cfg = config.get("wandb", {})
    init_kwargs = {
        "project": wandb_cfg.get("project", "hse-deepfake-recognition"),
        "name": wandb_cfg.get("name") or experiment.get("name") or run_dir.name,
        "config": config,
        "dir": str(run_dir),
    }
    if wandb_cfg.get("entity"):
        init_kwargs["entity"] = wandb_cfg["entity"]
    if wandb_cfg.get("mode"):
        init_kwargs["mode"] = wandb_cfg["mode"]

    try:
        run = wandb.init(**init_kwargs)
        run.log({key: value for key, value in metrics.items() if isinstance(value, (int, float))})
        run.summary.update(metrics)
        for artifact_path in [
            run_dir / "metrics.json",
            run_dir / "predictions.csv",
            run_dir / "predictions" / "video_predictions.csv",
        ]:
            if artifact_path.exists():
                run.save(str(artifact_path), base_path=str(run_dir))
        run.finish()
    except Exception as exc:
        if init_kwargs.get("mode") == "offline":
            print(f"WARNING: wandb logging failed: {exc}")
            return
        print(f"WARNING: wandb online logging failed, retrying offline: {exc}")
        init_kwargs["mode"] = "offline"
        try:
            run = wandb.init(**init_kwargs)
            run.log({key: value for key, value in metrics.items() if isinstance(value, (int, float))})
            run.summary.update(metrics)
            run.finish()
        except Exception as offline_exc:
            print(f"WARNING: wandb offline logging failed: {offline_exc}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions").mkdir(parents=True, exist_ok=True)

    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    inference_cfg = config.get("inference", {})

    manifest_path = resolve_manifest(config, args.manifest)
    checkpoint = Path(args.checkpoint or model_cfg.get("visual_checkpoint", "/data/checkpoints/FF++_c23.pth"))
    reference_repo = args.reference_repo or model_cfg.get("reference_repo", "/data/reference/Deepfake-Detection")
    batch_size = args.batch_size or int(inference_cfg.get("batch_size", 64))
    num_workers = args.num_workers if args.num_workers is not None else int(inference_cfg.get("num_workers", 4))
    max_frames = args.max_frames_per_clip or inference_cfg.get("max_frames_per_clip")
    max_clips = args.max_clips or inference_cfg.get("max_clips")

    device_name = args.device or inference_cfg.get("device", "cuda")
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    use_amp = bool(inference_cfg.get("amp", True)) and device.type == "cuda"

    manifest = pd.read_csv(manifest_path)
    if max_clips is not None:
        manifest = manifest.head(int(max_clips)).copy()
    if manifest.empty:
        raise ValueError(f"Manifest has no rows: {manifest_path}")

    transform = build_reference_transform(
        image_size=int(data_cfg.get("image_size", 299)),
        mean=data_cfg.get("normalization", {}).get("mean", [0.5, 0.5, 0.5]),
        std=data_cfg.get("normalization", {}).get("std", [0.5, 0.5, 0.5]),
    )
    model = load_reference_xception(checkpoint=checkpoint, device=device, reference_repo=reference_repo)
    dataset = FrameDataset(manifest, transform=transform, max_frames_per_clip=max_frames)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda")

    logit_sums = torch.zeros((len(manifest), 2), dtype=torch.float64)
    frame_counts = torch.zeros(len(manifest), dtype=torch.int64)
    with torch.no_grad():
        for row_indices, images in tqdm(loader, desc="Scoring frames"):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
            for row_idx, logit in zip(row_indices.tolist(), logits.detach().cpu().double()):
                logit_sums[row_idx] += logit
                frame_counts[row_idx] += 1

    if (frame_counts == 0).any():
        missing = manifest.loc[(frame_counts == 0).numpy(), "clip_id"].tolist()
        raise ValueError(f"Clips without readable frames: {missing[:5]}")

    mean_logits = logit_sums / frame_counts.unsqueeze(1)
    probs = torch.softmax(mean_logits.float(), dim=1).numpy()
    clip_predictions = (probs[:, 1] >= 0.5).astype(int)

    clip_df = manifest[["clip_id", "video_id", "label"]].copy()
    clip_df["label"] = clip_df["label"].astype(int)
    clip_df["real_prob"] = probs[:, 0]
    clip_df["fake_prob"] = probs[:, 1]
    clip_df["prediction"] = clip_predictions
    clip_df["num_frames"] = frame_counts.numpy()
    clip_df.to_csv(run_dir / "predictions.csv", index=False)

    video_df = (
        clip_df.groupby("video_id", as_index=False)
        .agg(label=("label", "first"), mean_fake_prob=("fake_prob", "mean"), num_clips=("clip_id", "count"))
    )
    video_df["prediction"] = (video_df["mean_fake_prob"] >= 0.5).astype(int)
    video_df.to_csv(run_dir / "predictions" / "video_predictions.csv", index=False)

    metrics: dict[str, Any] = {}
    metrics.update(metric_or_none(clip_df["label"].tolist(), clip_df["fake_prob"].tolist(), clip_df["prediction"].tolist(), "clip"))
    metrics.update(best_balanced_threshold(clip_df["label"].tolist(), clip_df["fake_prob"].tolist(), "clip"))
    metrics.update(metric_or_none(video_df["label"].tolist(), video_df["mean_fake_prob"].tolist(), video_df["prediction"].tolist(), "video"))
    metrics.update(best_balanced_threshold(video_df["label"].tolist(), video_df["mean_fake_prob"].tolist(), "video"))
    metrics.update(
        {
            "num_clips": int(len(clip_df)),
            "num_videos": int(len(video_df)),
            "manifest": str(manifest_path),
            "checkpoint": str(checkpoint),
            "reference_repo": str(reference_repo),
            "device": str(device),
        }
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    log_wandb(config, run_dir, metrics)


if __name__ == "__main__":
    main()
