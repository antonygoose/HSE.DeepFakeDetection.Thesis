"""Train cross-attention fusion over frozen CNN embeddings and AU sequences."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from models.cross_attention import EmbeddingAUCrossAttentionFusion
from train_visual import ClipFaceDataset, VisualXceptionClipClassifier, build_transform, evaluate as evaluate_visual


REQUIRED_COLUMNS = {"clip_id", "video_id", "label", "manipulation", "au_feature_path"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN embedding + AU cross-attention fusion.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-train-clips", type=int, default=None)
    parser.add_argument("--max-val-clips", type=int, default=None)
    parser.add_argument("--max-test-clips", type=int, default=None)
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def git_commit() -> str | None:
    env_commit = os.environ.get("GIT_COMMIT")
    if env_commit:
        return env_commit
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def manifest_paths(config: dict[str, Any]) -> dict[str, Path]:
    data = config.get("data", {})
    root = Path(data.get("manifest_root", "/data/manifests"))
    prefix = data.get("output_prefix", "ffpp_c23")
    return {
        "train": Path(data.get("train_manifest", root / f"{prefix}_train.csv")),
        "val": Path(data.get("val_manifest", root / f"{prefix}_val.csv")),
        "test": Path(data.get("test_manifest", root / f"{prefix}_test.csv")),
    }


def limit_manifest(df: pd.DataFrame, max_clips: int | None) -> pd.DataFrame:
    if max_clips is None or len(df) <= int(max_clips):
        return df.copy()
    max_clips = int(max_clips)
    labels = sorted(df["label"].astype(int).unique().tolist())
    if len(labels) < 2:
        return df.head(max_clips).copy()
    base = max_clips // len(labels)
    remainder = max_clips % len(labels)
    selected_indices: list[int] = []
    for offset, label in enumerate(labels):
        take = base + (1 if offset < remainder else 0)
        selected_indices.extend(df.index[df["label"].astype(int) == label].tolist()[:take])
    if len(selected_indices) < max_clips:
        selected = set(selected_indices)
        selected_indices.extend([idx for idx in df.index.tolist() if idx not in selected][: max_clips - len(selected_indices)])
    return df.loc[sorted(selected_indices[:max_clips])].copy()


def read_au_array(path: str | Path, key: str) -> np.ndarray:
    with np.load(path) as payload:
        if key in payload:
            array = payload[key]
        elif "au_model_input" in payload:
            array = payload["au_model_input"]
        else:
            raise KeyError(f"{path} does not contain AU key '{key}' or 'au_model_input'")
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{path} AU array must be 2-D, got shape {array.shape}")
    return array


def compute_normalization(df: pd.DataFrame, key: str) -> dict[str, np.ndarray]:
    total = None
    total_sq = None
    count = 0
    for path in tqdm(df["au_feature_path"].tolist(), desc="fit AU normalization"):
        array = read_au_array(path, key)
        total = array.sum(axis=0, dtype=np.float64) if total is None else total + array.sum(axis=0, dtype=np.float64)
        squared = np.square(array, dtype=np.float64).sum(axis=0)
        total_sq = squared if total_sq is None else total_sq + squared
        count += int(array.shape[0])
    if total is None or total_sq is None or count == 0:
        raise ValueError("Cannot compute AU normalization from an empty training split")
    mean = total / count
    variance = np.maximum(total_sq / count - np.square(mean), 1e-12)
    std = np.sqrt(variance)
    std[std < 1e-6] = 1.0
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def load_embedding_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Visual embedding file not found: {path}")
    with np.load(path, allow_pickle=True) as payload:
        clip_ids = payload["clip_id"].astype(str)
        video_ids = payload["video_id"].astype(str)
        labels = payload["label"].astype(np.int64)
        manipulations = payload["manipulation"].astype(str)
        embeddings = payload["embedding"].astype(np.float32)
        logits = payload["logits"].astype(np.float32)
        fake_prob = payload["fake_prob"].astype(np.float32)
    return pd.DataFrame(
        {
            "clip_id": clip_ids,
            "video_id_embedding": video_ids,
            "label_embedding": labels,
            "manipulation_embedding": manipulations,
            "embedding_index": np.arange(len(clip_ids), dtype=np.int64),
            "cnn_logit_real": logits[:, 0],
            "cnn_logit_fake": logits[:, 1],
            "cnn_fake_prob": fake_prob,
            "_embedding": list(embeddings),
        }
    )


class CrossAttentionDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        embedding_path: str | Path,
        au_key: str,
        mean: np.ndarray,
        std: np.ndarray,
        expected_shape: tuple[int, int],
        max_clips: int | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        df = pd.read_csv(self.manifest_path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"{self.manifest_path} missing required columns: {sorted(missing)}")
        df = limit_manifest(df, max_clips)
        table = load_embedding_table(Path(embedding_path))
        merged = df.merge(table, on="clip_id", how="inner", validate="one_to_one")
        if len(merged) != len(df):
            missing_ids = sorted(set(df["clip_id"].astype(str)) - set(merged["clip_id"].astype(str)))
            raise ValueError(f"Embedding alignment mismatch for {self.manifest_path}; missing {len(missing_ids)} clips")
        label_mismatch = merged["label"].astype(int).to_numpy() != merged["label_embedding"].astype(int).to_numpy()
        if bool(label_mismatch.any()):
            raise ValueError(f"Label mismatch between manifest and embeddings for {self.manifest_path}")
        self.df = merged.reset_index(drop=True)
        self.labels = self.df["label"].astype(int).to_numpy()
        self.au_key = au_key
        self.mean = mean
        self.std = std
        self.expected_shape = expected_shape

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        au = read_au_array(row["au_feature_path"], self.au_key)
        if tuple(au.shape) != self.expected_shape:
            raise ValueError(f"{row['au_feature_path']} has shape {au.shape}, expected {self.expected_shape}")
        au = (au - self.mean) / self.std
        return {
            "visual_embedding": torch.from_numpy(np.asarray(row["_embedding"], dtype=np.float32)),
            "au": torch.from_numpy(au.astype(np.float32)),
            "cnn_logit": torch.tensor(float(row["cnn_logit_fake"]), dtype=torch.float32),
            "cnn_fake_prob": torch.tensor(float(row["cnn_fake_prob"]), dtype=torch.float32),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "clip_id": str(row["clip_id"]),
            "video_id": str(row["video_id"]),
            "manipulation": str(row["manipulation"]),
        }


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels.astype(int), minlength=2)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def make_sampler(dataset: CrossAttentionDataset) -> WeightedRandomSampler:
    weights = class_weights(dataset.labels).numpy()
    sample_weights = weights[dataset.labels.astype(int)]
    return WeightedRandomSampler(sample_weights.tolist(), num_samples=len(sample_weights), replacement=True)


def make_loader(dataset: CrossAttentionDataset, batch_size: int, num_workers: int, train: bool, weighted_sampler: bool, device: torch.device) -> DataLoader:
    sampler = make_sampler(dataset) if train and weighted_sampler else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )


def classification_metrics(labels: list[int], probs: list[float], preds: list[int], prefix: str) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    result: dict[str, Any] = {
        f"{prefix}_accuracy": float(accuracy_score(labels, preds)),
        f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        f"{prefix}_f1": float(f1_score(labels, preds, zero_division=0)),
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
        result[f"{prefix}_auc"] = None if math.isnan(auc) else auc
    except ValueError:
        result[f"{prefix}_auc"] = None
    return result


def video_predictions(clip_df: pd.DataFrame, prob_column: str, logit_columns: list[str] | None = None) -> pd.DataFrame:
    aggregations: dict[str, Any] = {
        "label": ("label", "first"),
        "manipulation": ("manipulation", "first"),
        prob_column: (prob_column, "mean"),
        "num_clips": ("clip_id", "count"),
    }
    for column in logit_columns or []:
        if column in clip_df.columns:
            aggregations[column] = (column, "mean")
    video_df = clip_df.groupby("video_id", as_index=False).agg(**aggregations)
    video_df["prediction"] = (video_df[prob_column] >= 0.5).astype(int)
    return video_df


def metric_bundle(prefix: str, clip_df: pd.DataFrame, video_df: pd.DataFrame, prob_column: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    metrics.update(
        classification_metrics(
            clip_df["label"].astype(int).tolist(),
            clip_df[prob_column].astype(float).tolist(),
            clip_df["prediction"].astype(int).tolist(),
            prefix,
        )
    )
    metrics.update(
        classification_metrics(
            video_df["label"].astype(int).tolist(),
            video_df[prob_column].astype(float).tolist(),
            video_df["prediction"].astype(int).tolist(),
            f"{prefix}_video",
        )
    )
    return metrics


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    split: str,
    run_dir: Path | None = None,
    export: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    model.eval()
    losses: list[float] = []
    labels: list[int] = []
    clip_ids: list[str] = []
    video_ids: list[str] = []
    manipulations: list[str] = []
    cnn_fake_probs: list[float] = []
    cnn_logits: list[float] = []
    logits_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{split} cross-attention eval", leave=False):
            visual = batch["visual_embedding"].to(device, non_blocking=True)
            au = batch["au"].to(device, non_blocking=True)
            cnn_logit = batch["cnn_logit"].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(visual, au, cnn_logit)
                loss = criterion(logits, target)
            losses.extend([float(loss.item())] * int(au.shape[0]))
            labels.extend(target.detach().cpu().tolist())
            clip_ids.extend(batch["clip_id"])
            video_ids.extend(batch["video_id"])
            manipulations.extend(batch["manipulation"])
            cnn_fake_probs.extend(batch["cnn_fake_prob"].detach().cpu().tolist())
            cnn_logits.extend(cnn_logit.detach().cpu().tolist())
            logits_chunks.append(logits.detach().float().cpu().numpy())

    logits_np = np.concatenate(logits_chunks, axis=0)
    probs_np = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy()
    fake_probs = probs_np[:, 1]
    preds = (fake_probs >= 0.5).astype(int)
    clip_df = pd.DataFrame(
        {
            "clip_id": clip_ids,
            "video_id": video_ids,
            "label": labels,
            "manipulation": manipulations,
            "cnn_fake_prob": cnn_fake_probs,
            "cnn_logit_fake": cnn_logits,
            "cross_attention_logit_real": logits_np[:, 0],
            "cross_attention_logit_fake": logits_np[:, 1],
            "cross_attention_real_prob": probs_np[:, 0],
            "cross_attention_fake_prob": fake_probs,
            "prediction": preds,
        }
    )
    video_df = video_predictions(
        clip_df,
        "cross_attention_fake_prob",
        ["cnn_logit_fake", "cross_attention_logit_real", "cross_attention_logit_fake"],
    )
    metrics = {f"{split}_loss": float(np.mean(losses))}
    metrics.update(metric_bundle(split, clip_df, video_df, "cross_attention_fake_prob"))
    if export and run_dir is not None:
        prediction_dir = run_dir / "predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        clip_df.to_csv(prediction_dir / f"{split}_cross_attention_clip_predictions.csv", index=False)
        video_df.to_csv(prediction_dir / f"{split}_cross_attention_video_predictions.csv", index=False)
    return metrics, clip_df, video_df


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    use_amp: bool,
    epoch: int,
) -> dict[str, Any]:
    model.train()
    losses: list[float] = []
    for batch in tqdm(loader, desc=f"epoch {epoch} cross-attention train"):
        visual = batch["visual_embedding"].to(device, non_blocking=True)
        au = batch["au"].to(device, non_blocking=True)
        cnn_logit = batch["cnn_logit"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(visual, au, cnn_logit)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.extend([float(loss.item())] * int(au.shape[0]))
    return {"train_loss": float(np.mean(losses)), "learning_rate": float(optimizer.param_groups[0]["lr"])}


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_score: dict[str, Any] | None, config: dict[str, Any]) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_score": best_score,
            "config": config,
            "git_commit": git_commit(),
        },
        path,
    )


def split_counts(df: pd.DataFrame) -> dict[str, Any]:
    videos = df.groupby("video_id", as_index=False).agg(label=("label", "first"))
    return {
        "clips": int(len(df)),
        "videos": int(len(videos)),
        "clip_counts_by_label": {str(k): int(v) for k, v in df["label"].astype(int).value_counts().sort_index().items()},
        "video_counts_by_label": {str(k): int(v) for k, v in videos["label"].astype(int).value_counts().sort_index().items()},
    }


def export_train_visual_embeddings(config: dict[str, Any], paths: dict[str, Path], run_dir: Path, device: torch.device, use_amp: bool, max_train_clips: int | None, num_workers: int) -> Path:
    model_cfg = config.get("model", {})
    output_path = run_dir / "features" / "train_visual_embeddings.npz"
    if output_path.exists():
        return output_path
    checkpoint_path = Path(model_cfg.get("baseline_checkpoint") or Path(model_cfg["baseline_cnn_run_dir"]) / "best.pt")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {checkpoint_path}")
    print(f"Exporting missing train visual embeddings to {output_path}")
    model = VisualXceptionClipClassifier(
        backbone_name=str(model_cfg.get("visual_backbone", "xception")),
        pretrained=False,
        num_classes=int(model_cfg.get("num_classes", 2)),
        dropout=0.0,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    manifest_path = paths["train"]
    if max_train_clips is not None:
        limited_df = limit_manifest(pd.read_csv(paths["train"]), max_train_clips)
        manifest_path = run_dir / "features" / "train_visual_export_manifest.csv"
        limited_df.to_csv(manifest_path, index=False)
    dataset = ClipFaceDataset(manifest_path, build_transform(config, train=False), int(config.get("data", {}).get("clip_length", 16)), None)
    loader = DataLoader(
        dataset,
        batch_size=max(1, min(16, int(config.get("training", {}).get("visual_export_batch_size", 16)))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    criterion = nn.CrossEntropyLoss()
    evaluate_visual(model, loader, criterion, device, use_amp, "train", run_dir=run_dir, export=True)
    if not output_path.exists():
        raise FileNotFoundError(f"Visual embedding export did not create {output_path}")
    return output_path


def load_cnn_clip_predictions(run_dir: Path, split: str) -> pd.DataFrame:
    path = run_dir / "predictions" / f"{split}_clip_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"CNN prediction file not found: {path}")
    df = pd.read_csv(path)
    required = {"clip_id", "video_id", "label", "manipulation", "fake_prob"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    df = df.copy()
    df["cnn_fake_prob"] = df["fake_prob"].astype(float)
    df["prediction"] = (df["cnn_fake_prob"] >= 0.5).astype(int)
    return df


def plot_roc(labels: list[int], probs: list[float], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(labels, probs, ax=ax)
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


def write_plots(run_dir: Path, split: str, clip_df: pd.DataFrame, video_df: pd.DataFrame) -> None:
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for level, df in [("clip", clip_df), ("video", video_df)]:
        plot_roc(
            df["label"].astype(int).tolist(),
            df["cross_attention_fake_prob"].astype(float).tolist(),
            f"{split} cross-attention {level} ROC",
            plot_dir / f"{split}_cross_attention_{level}_roc.png",
        )
        plot_confusion(
            df["label"].astype(int).tolist(),
            df["prediction"].astype(int).tolist(),
            f"{split} cross-attention {level} confusion",
            plot_dir / f"{split}_cross_attention_{level}_confusion.png",
        )


def write_run_doc(run_dir: Path, metrics: dict[str, Any]) -> None:
    final = metrics.get("final", {})
    lines = [
        "# CNN + AU Cross-Attention Group-Safe Run",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Git commit: `{git_commit()}`",
        f"- Best epoch: `{final.get('best_epoch')}`",
        f"- Best validation video AUC: `{final.get('best_val_video_auc')}`",
        f"- Cross-attention validation video AUC: `{final.get('cross_attention_val_video_auc')}`",
        f"- Cross-attention test video AUC: `{final.get('cross_attention_test_video_auc')}`",
        f"- CNN validation video AUC: `{final.get('cnn_val_video_auc')}`",
        f"- CNN test video AUC: `{final.get('cnn_test_video_auc')}`",
        "",
        "The CNN baseline was kept frozen. AU normalization was fitted on train only.",
        "Checkpoint selection used validation video AUC, with validation video balanced accuracy as a tie-breaker.",
        "Test metrics were computed once from the selected checkpoint.",
        "",
    ]
    (run_dir / "docs").mkdir(parents=True, exist_ok=True)
    (run_dir / "docs" / "cnn_au_cross_attention_group_safe_run.md").write_text("\n".join(lines), encoding="utf-8")


def better_score(candidate: dict[str, Any], incumbent: dict[str, Any] | None) -> bool:
    if incumbent is None:
        return True
    candidate_auc = candidate.get("val_video_auc")
    incumbent_auc = incumbent.get("val_video_auc")
    candidate_auc_value = -1.0 if candidate_auc is None else float(candidate_auc)
    incumbent_auc_value = -1.0 if incumbent_auc is None else float(incumbent_auc)
    if candidate_auc_value != incumbent_auc_value:
        return candidate_auc_value > incumbent_auc_value
    return float(candidate.get("val_video_balanced_accuracy") or -1.0) > float(incumbent.get("val_video_balanced_accuracy") or -1.0)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_dir = Path(args.run_dir)
    for subdir in ["predictions", "plots", "features", "docs"]:
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)
    if not (run_dir / "config.yaml").exists():
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    seed = int(config.get("experiment", {}).get("seed", 42))
    set_seed(seed)
    start_time = time.monotonic()

    paths = manifest_paths(config)
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    training_cfg = config.get("training", {})
    au_key = str(data_cfg.get("au_feature_key", "au_model_input"))
    expected_shape = (int(data_cfg.get("clip_length", 16)), int(data_cfg.get("num_au_features", 34)))
    device_name = args.device or training_cfg.get("device", "cuda")
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    use_amp = bool(training_cfg.get("amp", True)) and device.type == "cuda"
    batch_size = int(args.batch_size or training_cfg.get("batch_size", 512))
    num_workers = int(args.num_workers if args.num_workers is not None else training_cfg.get("num_workers", 4))

    train_df = limit_manifest(pd.read_csv(paths["train"]), args.max_train_clips)
    normalization = compute_normalization(train_df, au_key)
    np.savez_compressed(run_dir / "features" / "au_normalization.npz", mean=normalization["mean"], std=normalization["std"])

    baseline_run_dir = Path(model_cfg["baseline_cnn_run_dir"])
    embedding_paths = {
        "train": export_train_visual_embeddings(config, paths, run_dir, device, use_amp, args.max_train_clips, num_workers),
        "val": baseline_run_dir / "features" / "val_visual_embeddings.npz",
        "test": baseline_run_dir / "features" / "test_visual_embeddings.npz",
    }
    datasets = {
        "train": CrossAttentionDataset(paths["train"], embedding_paths["train"], au_key, normalization["mean"], normalization["std"], expected_shape, args.max_train_clips),
        "val": CrossAttentionDataset(paths["val"], embedding_paths["val"], au_key, normalization["mean"], normalization["std"], expected_shape, args.max_val_clips),
        "test": CrossAttentionDataset(paths["test"], embedding_paths["test"], au_key, normalization["mean"], normalization["std"], expected_shape, args.max_test_clips),
    }
    loaders = {
        "train": make_loader(datasets["train"], batch_size, num_workers, True, bool(training_cfg.get("weighted_sampler", False)), device),
        "val": make_loader(datasets["val"], batch_size, num_workers, False, False, device),
        "test": make_loader(datasets["test"], batch_size, num_workers, False, False, device),
    }

    model = EmbeddingAUCrossAttentionFusion(
        visual_dim=int(model_cfg.get("visual_dim", 2048)),
        au_dim=int(model_cfg.get("au_dim", expected_shape[1])),
        model_dim=int(model_cfg.get("model_dim", 128)),
        num_heads=int(model_cfg.get("attention_heads", 4)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        num_classes=int(model_cfg.get("num_classes", 2)),
        use_cnn_logit_residual=bool(model_cfg.get("use_cnn_logit_residual", True)),
    ).to(device)
    weights = class_weights(datasets["train"].labels).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training_cfg.get("learning_rate", 5e-4)), weight_decay=float(training_cfg.get("weight_decay", 1e-4)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    metrics: dict[str, Any] = {
        "metadata": {
            "git_commit": git_commit(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "class_weights": {"real": float(weights[0].item()), "fake": float(weights[1].item())},
            "manifest_paths": {key: str(value) for key, value in paths.items()},
            "embedding_paths": {key: str(value) for key, value in embedding_paths.items()},
            "splits": {name: split_counts(dataset.df) for name, dataset in datasets.items()},
        },
        "epochs": [],
    }
    write_json(run_dir / "metrics.json", metrics)
    print(json.dumps(metrics["metadata"], indent=2))

    best_score: dict[str, Any] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    total_epochs = int(args.epochs or training_cfg.get("epochs", 12))
    patience = int(training_cfg.get("early_stopping_patience", 3))

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_score = checkpoint.get("best_score")
        best_epoch = int(checkpoint.get("epoch", 0))

    for epoch in range(1, total_epochs + 1):
        train_metrics = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device, use_amp, epoch)
        val_metrics, _, _ = evaluate(model, loaders["val"], criterion, device, use_amp, "val")
        epoch_score = {
            "epoch": epoch,
            "val_video_auc": val_metrics.get("val_video_auc"),
            "val_video_balanced_accuracy": val_metrics.get("val_video_balanced_accuracy"),
        }
        epoch_metrics = {"epoch": epoch, "elapsed_seconds": time.monotonic() - start_time, **train_metrics, **val_metrics}
        metrics["epochs"].append(epoch_metrics)
        metrics["latest"] = epoch_metrics
        if better_score(epoch_score, best_score):
            best_score = epoch_score
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, best_score, config)
        else:
            epochs_without_improvement += 1
        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, best_score, config)
        metrics["best"] = best_score
        write_json(run_dir / "metrics.json", metrics)
        if epochs_without_improvement >= patience:
            print(f"Early stopping after epoch {epoch}: no val_video_auc improvement for {patience} epochs")
            break

    best_path = run_dir / "best.pt"
    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    ca_val_metrics, ca_val_clip, ca_val_video = evaluate(model, loaders["val"], criterion, device, use_amp, "val", run_dir, True)
    ca_test_metrics, ca_test_clip, ca_test_video = evaluate(model, loaders["test"], criterion, device, use_amp, "test", run_dir, True)
    write_plots(run_dir, "val", ca_val_clip, ca_val_video)
    write_plots(run_dir, "test", ca_test_clip, ca_test_video)

    cnn_val_clip = load_cnn_clip_predictions(baseline_run_dir, "val")
    cnn_test_clip = load_cnn_clip_predictions(baseline_run_dir, "test")
    cnn_val_clip = cnn_val_clip[cnn_val_clip["clip_id"].isin(set(ca_val_clip["clip_id"].tolist()))].copy()
    cnn_test_clip = cnn_test_clip[cnn_test_clip["clip_id"].isin(set(ca_test_clip["clip_id"].tolist()))].copy()
    cnn_val_video = video_predictions(cnn_val_clip, "cnn_fake_prob")
    cnn_test_video = video_predictions(cnn_test_clip, "cnn_fake_prob")

    final = {
        **{f"cross_attention_{key}": value for key, value in ca_val_metrics.items()},
        **{f"cross_attention_{key}": value for key, value in ca_test_metrics.items()},
        **metric_bundle("cnn_val", cnn_val_clip, cnn_val_video, "cnn_fake_prob"),
        **metric_bundle("cnn_test", cnn_test_clip, cnn_test_video, "cnn_fake_prob"),
        "best_epoch": best_epoch,
        "best_val_video_auc": None if best_score is None else best_score.get("val_video_auc"),
        "best_val_video_balanced_accuracy": None if best_score is None else best_score.get("val_video_balanced_accuracy"),
        "total_elapsed_seconds": time.monotonic() - start_time,
    }
    metrics["final"] = final
    write_json(run_dir / "metrics.json", metrics)
    write_json(
        run_dir / "checkpoint_metadata.json",
        {
            "git_commit": git_commit(),
            "best_score": best_score,
            "au_normalization": str(run_dir / "features" / "au_normalization.npz"),
            "baseline_cnn_run_dir": str(baseline_run_dir),
            "embedding_paths": {key: str(value) for key, value in embedding_paths.items()},
            "model": model_cfg,
        },
    )
    write_run_doc(run_dir, metrics)
    print(json.dumps(final, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
