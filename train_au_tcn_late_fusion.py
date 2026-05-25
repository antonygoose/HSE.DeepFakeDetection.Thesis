"""Train AU-TCN and validation-selected late fusion with frozen CNN predictions."""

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

from models.au_tcn import AUTCNClassifier


REQUIRED_COLUMNS = {"clip_id", "video_id", "label", "manipulation", "au_feature_path"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AU-TCN and late fusion for FF++ AU features.")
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
        total_sq = (
            np.square(array, dtype=np.float64).sum(axis=0) if total_sq is None else total_sq + np.square(array, dtype=np.float64).sum(axis=0)
        )
        count += int(array.shape[0])
    if total is None or total_sq is None or count == 0:
        raise ValueError("Cannot compute AU normalization from an empty training split")
    mean = total / count
    variance = np.maximum(total_sq / count - np.square(mean), 1e-12)
    std = np.sqrt(variance)
    std[std < 1e-6] = 1.0
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


class AUClipDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        au_key: str,
        mean: np.ndarray | None,
        std: np.ndarray | None,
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
        if df.empty:
            raise ValueError(f"Manifest has no rows: {self.manifest_path}")
        self.df = df.reset_index(drop=True)
        self.labels = self.df["label"].astype(int).to_numpy()
        self.au_key = au_key
        self.mean = mean
        self.std = std
        self.expected_shape = expected_shape

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        array = read_au_array(row["au_feature_path"], self.au_key)
        if tuple(array.shape) != self.expected_shape:
            raise ValueError(f"{row['au_feature_path']} has shape {array.shape}, expected {self.expected_shape}")
        if self.mean is not None and self.std is not None:
            array = (array - self.mean) / self.std
        return {
            "au": torch.from_numpy(array.astype(np.float32)),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "clip_id": str(row["clip_id"]),
            "video_id": str(row["video_id"]),
            "manipulation": str(row["manipulation"]),
        }


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels.astype(int), minlength=2)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def make_sampler(dataset: AUClipDataset) -> WeightedRandomSampler:
    weights = class_weights(dataset.labels).numpy()
    sample_weights = weights[dataset.labels.astype(int)]
    return WeightedRandomSampler(sample_weights.tolist(), num_samples=len(sample_weights), replacement=True)


def make_loader(dataset: AUClipDataset, batch_size: int, num_workers: int, train: bool, weighted_sampler: bool, device: torch.device) -> DataLoader:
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


def evaluate_au(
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
    logits_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{split} AU eval", leave=False):
            au = batch["au"].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(au)
                loss = criterion(logits, target)
            losses.extend([float(loss.item())] * int(au.shape[0]))
            labels.extend(target.detach().cpu().tolist())
            clip_ids.extend(batch["clip_id"])
            video_ids.extend(batch["video_id"])
            manipulations.extend(batch["manipulation"])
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
            "au_logit_real": logits_np[:, 0],
            "au_logit_fake": logits_np[:, 1],
            "au_real_prob": probs_np[:, 0],
            "au_fake_prob": fake_probs,
            "prediction": preds,
        }
    )
    video_df = video_predictions(clip_df, "au_fake_prob", ["au_logit_real", "au_logit_fake"])
    metrics = {f"{split}_loss": float(np.mean(losses))}
    metrics.update(classification_metrics(labels, fake_probs.tolist(), preds.astype(int).tolist(), split))
    metrics.update(
        classification_metrics(
            video_df["label"].astype(int).tolist(),
            video_df["au_fake_prob"].astype(float).tolist(),
            video_df["prediction"].astype(int).tolist(),
            f"{split}_video",
        )
    )
    if export and run_dir is not None:
        prediction_dir = run_dir / "predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        clip_df.to_csv(prediction_dir / f"{split}_au_clip_predictions.csv", index=False)
        video_df.to_csv(prediction_dir / f"{split}_au_video_predictions.csv", index=False)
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
    for batch in tqdm(loader, desc=f"epoch {epoch} AU train"):
        au = batch["au"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(au)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.extend([float(loss.item())] * int(au.shape[0]))
    return {"train_loss": float(np.mean(losses)), "learning_rate": float(optimizer.param_groups[0]["lr"])}


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_metric: float | None, config: dict[str, Any]) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_metric": best_metric,
            "config": config,
            "git_commit": git_commit(),
        },
        path,
    )


def logit(probabilities: pd.Series | np.ndarray, epsilon: float) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), epsilon, 1.0 - epsilon)
    return np.log(clipped / (1.0 - clipped))


def load_cnn_predictions(run_dir: Path, split: str) -> pd.DataFrame:
    path = run_dir / "predictions" / f"{split}_clip_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"CNN prediction file not found: {path}")
    df = pd.read_csv(path)
    required = {"clip_id", "video_id", "label", "manipulation", "fake_prob"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    return df


def fuse_predictions(cnn_df: pd.DataFrame, au_df: pd.DataFrame, alpha: float, epsilon: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    cnn_df = cnn_df[cnn_df["clip_id"].isin(set(au_df["clip_id"].tolist()))].copy()
    au_keep = au_df[["clip_id", "au_fake_prob"]].copy()
    merged = cnn_df.merge(au_keep, on="clip_id", how="inner", validate="one_to_one")
    if len(merged) != len(au_df) or len(merged) != len(cnn_df):
        raise ValueError(f"CNN/AU prediction alignment mismatch: cnn={len(cnn_df)} au={len(au_df)} merged={len(merged)}")
    merged["cnn_fake_prob"] = merged["fake_prob"].astype(float)
    merged["cnn_logit"] = logit(merged["cnn_fake_prob"], epsilon)
    merged["au_logit"] = logit(merged["au_fake_prob"], epsilon)
    merged["fusion_logit"] = float(alpha) * merged["cnn_logit"] + (1.0 - float(alpha)) * merged["au_logit"]
    merged["fusion_fake_prob"] = 1.0 / (1.0 + np.exp(-merged["fusion_logit"]))
    merged["prediction"] = (merged["fusion_fake_prob"] >= 0.5).astype(int)
    columns = [
        "clip_id",
        "video_id",
        "label",
        "manipulation",
        "cnn_fake_prob",
        "au_fake_prob",
        "fusion_fake_prob",
        "prediction",
        "cnn_logit",
        "au_logit",
        "fusion_logit",
    ]
    clip_df = merged[columns].copy()
    video_df = video_predictions(clip_df, "fusion_fake_prob", ["cnn_logit", "au_logit", "fusion_logit"])
    return clip_df, video_df


def select_alpha(cnn_val: pd.DataFrame, au_val: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    fusion_cfg = config.get("fusion", {})
    alpha_min = float(fusion_cfg.get("alpha_min", 0.0))
    alpha_max = float(fusion_cfg.get("alpha_max", 1.0))
    alpha_step = float(fusion_cfg.get("alpha_step", 0.01))
    epsilon = float(fusion_cfg.get("epsilon", 1e-6))
    candidates = np.round(np.arange(alpha_min, alpha_max + alpha_step / 2.0, alpha_step), 10)
    best: dict[str, Any] | None = None
    grid: list[dict[str, Any]] = []
    for alpha in candidates:
        _, video_df = fuse_predictions(cnn_val, au_val, float(alpha), epsilon)
        labels = video_df["label"].astype(int).tolist()
        probs = video_df["fusion_fake_prob"].astype(float).tolist()
        preds = video_df["prediction"].astype(int).tolist()
        try:
            auc = float(roc_auc_score(labels, probs))
        except ValueError:
            auc = float("nan")
        bal_acc = float(balanced_accuracy_score(labels, preds))
        row = {"alpha": float(alpha), "val_video_auc": auc, "val_video_balanced_accuracy": bal_acc}
        grid.append(row)
        score = (-1.0 if math.isnan(auc) else auc, bal_acc, -abs(float(alpha) - 1.0))
        if best is None or score > best["score"]:
            best = {**row, "score": score}
    assert best is not None
    return {"selected_alpha": best["alpha"], "grid": grid, "selection": {k: v for k, v in best.items() if k != "score"}}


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
    plot_roc(
        clip_df["label"].astype(int).tolist(),
        clip_df["fusion_fake_prob"].astype(float).tolist(),
        f"{split} fusion clip ROC",
        plot_dir / f"{split}_fusion_clip_roc.png",
    )
    plot_confusion(
        clip_df["label"].astype(int).tolist(),
        clip_df["prediction"].astype(int).tolist(),
        f"{split} fusion clip confusion",
        plot_dir / f"{split}_fusion_clip_confusion.png",
    )
    plot_roc(
        video_df["label"].astype(int).tolist(),
        video_df["fusion_fake_prob"].astype(float).tolist(),
        f"{split} fusion video ROC",
        plot_dir / f"{split}_fusion_video_roc.png",
    )
    plot_confusion(
        video_df["label"].astype(int).tolist(),
        video_df["prediction"].astype(int).tolist(),
        f"{split} fusion video confusion",
        plot_dir / f"{split}_fusion_video_confusion.png",
    )


def split_counts(df: pd.DataFrame) -> dict[str, Any]:
    videos = df.groupby("video_id", as_index=False).agg(label=("label", "first"))
    return {
        "clips": int(len(df)),
        "videos": int(len(videos)),
        "clip_counts_by_label": {str(k): int(v) for k, v in df["label"].astype(int).value_counts().sort_index().items()},
        "video_counts_by_label": {str(k): int(v) for k, v in videos["label"].astype(int).value_counts().sort_index().items()},
    }


def write_run_doc(run_dir: Path, metrics: dict[str, Any], alpha_info: dict[str, Any]) -> None:
    final = metrics.get("final", {})
    lines = [
        "# AU-TCN Late Fusion Group-Safe Run",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Git commit: `{git_commit()}`",
        f"- Selected fusion alpha: `{alpha_info['selected_alpha']}`",
        f"- Best AU validation clip AUC: `{metrics.get('best', {}).get('val_auc')}`",
        f"- Fusion validation video AUC: `{final.get('fusion_val_video_auc')}`",
        f"- Fusion test video AUC: `{final.get('fusion_test_video_auc')}`",
        f"- CNN validation video AUC: `{final.get('cnn_val_video_auc')}`",
        f"- CNN test video AUC: `{final.get('cnn_test_video_auc')}`",
        "",
        "The CNN baseline was kept frozen; only AU-TCN checkpoint selection and fusion alpha selection used validation data.",
        "Test metrics were computed once with the selected AU checkpoint and alpha.",
        "",
    ]
    (run_dir / "docs").mkdir(parents=True, exist_ok=True)
    (run_dir / "docs" / "au_tcn_late_fusion_group_safe_run.md").write_text("\n".join(lines), encoding="utf-8")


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
    au_key = str(data_cfg.get("au_feature_key", "au_model_input"))
    expected_shape = (int(data_cfg.get("clip_length", 16)), int(data_cfg.get("num_au_features", 34)))
    train_df = limit_manifest(pd.read_csv(paths["train"]), args.max_train_clips)
    normalization = compute_normalization(train_df, au_key)
    np.savez_compressed(run_dir / "features" / "au_normalization.npz", mean=normalization["mean"], std=normalization["std"])

    datasets = {
        "train": AUClipDataset(paths["train"], au_key, normalization["mean"], normalization["std"], expected_shape, args.max_train_clips),
        "val": AUClipDataset(paths["val"], au_key, normalization["mean"], normalization["std"], expected_shape, args.max_val_clips),
        "test": AUClipDataset(paths["test"], au_key, normalization["mean"], normalization["std"], expected_shape, args.max_test_clips),
    }

    training_cfg = config.get("training", {})
    device_name = args.device or training_cfg.get("device", "cuda")
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    use_amp = bool(training_cfg.get("amp", True)) and device.type == "cuda"
    batch_size = int(args.batch_size or training_cfg.get("batch_size", 512))
    num_workers = int(args.num_workers if args.num_workers is not None else training_cfg.get("num_workers", 4))
    loaders = {
        "train": make_loader(datasets["train"], batch_size, num_workers, True, bool(training_cfg.get("weighted_sampler", False)), device),
        "val": make_loader(datasets["val"], batch_size, num_workers, False, False, device),
        "test": make_loader(datasets["test"], batch_size, num_workers, False, False, device),
    }

    model_cfg = config.get("model", {})
    model = AUTCNClassifier(
        input_dim=int(model_cfg.get("input_dim", expected_shape[1])),
        hidden_channels=int(model_cfg.get("hidden_channels", 128)),
        dilations=tuple(int(value) for value in model_cfg.get("dilations", [1, 2, 4])),
        dropout=float(model_cfg.get("dropout", 0.2)),
        num_classes=int(model_cfg.get("num_classes", 2)),
    ).to(device)
    weights = class_weights(datasets["train"].labels).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training_cfg.get("learning_rate", 1e-3)), weight_decay=float(training_cfg.get("weight_decay", 1e-4)))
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
            "splits": {name: split_counts(dataset.df) for name, dataset in datasets.items()},
        },
        "epochs": [],
    }
    write_json(run_dir / "metrics.json", metrics)
    print(json.dumps(metrics["metadata"], indent=2))

    best_auc: float | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    total_epochs = int(args.epochs or training_cfg.get("epochs", 30))
    patience = int(training_cfg.get("early_stopping_patience", 5))

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_auc = checkpoint.get("best_metric")
        best_epoch = int(checkpoint.get("epoch", 0))

    for epoch in range(1, total_epochs + 1):
        train_metrics = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device, use_amp, epoch)
        val_metrics, _, _ = evaluate_au(model, loaders["val"], criterion, device, use_amp, "val")
        epoch_metrics = {"epoch": epoch, "elapsed_seconds": time.monotonic() - start_time, **train_metrics, **val_metrics}
        metrics["epochs"].append(epoch_metrics)
        metrics["latest"] = epoch_metrics
        val_auc = val_metrics.get("val_auc")
        improved = val_auc is not None and (best_auc is None or float(val_auc) > float(best_auc))
        if improved:
            best_auc = float(val_auc)
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, best_auc, config)
        else:
            epochs_without_improvement += 1
        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, best_auc, config)
        metrics["best"] = {"epoch": best_epoch, "val_auc": best_auc}
        write_json(run_dir / "metrics.json", metrics)
        if epochs_without_improvement >= patience:
            print(f"Early stopping after epoch {epoch}: no val_auc improvement for {patience} epochs")
            break

    best_path = run_dir / "best.pt"
    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    au_val_metrics, au_val_clip, au_val_video = evaluate_au(model, loaders["val"], criterion, device, use_amp, "val", run_dir, True)
    au_test_metrics, au_test_clip, au_test_video = evaluate_au(model, loaders["test"], criterion, device, use_amp, "test", run_dir, True)

    cnn_run_dir = Path(model_cfg.get("baseline_cnn_run_dir", ""))
    epsilon = float(config.get("fusion", {}).get("epsilon", 1e-6))
    cnn_val = load_cnn_predictions(cnn_run_dir, "val")
    cnn_test = load_cnn_predictions(cnn_run_dir, "test")
    alpha_info = select_alpha(cnn_val, au_val_clip, config)
    selected_alpha = float(alpha_info["selected_alpha"])
    pd.DataFrame(alpha_info["grid"]).to_csv(run_dir / "predictions" / "fusion_alpha_grid.csv", index=False)

    fusion_val_clip, fusion_val_video = fuse_predictions(cnn_val, au_val_clip, selected_alpha, epsilon)
    fusion_test_clip, fusion_test_video = fuse_predictions(cnn_test, au_test_clip, selected_alpha, epsilon)
    fusion_val_clip.to_csv(run_dir / "predictions" / "val_fusion_clip_predictions.csv", index=False)
    fusion_val_video.to_csv(run_dir / "predictions" / "val_fusion_video_predictions.csv", index=False)
    fusion_test_clip.to_csv(run_dir / "predictions" / "test_fusion_clip_predictions.csv", index=False)
    fusion_test_video.to_csv(run_dir / "predictions" / "test_fusion_video_predictions.csv", index=False)

    write_plots(run_dir, "val", fusion_val_clip, fusion_val_video)
    write_plots(run_dir, "test", fusion_test_clip, fusion_test_video)

    cnn_val_metrics_clip = cnn_val.assign(
        cnn_fake_prob=cnn_val["fake_prob"],
        prediction=(cnn_val["fake_prob"] >= 0.5).astype(int),
    )
    cnn_test_metrics_clip = cnn_test.assign(
        cnn_fake_prob=cnn_test["fake_prob"],
        prediction=(cnn_test["fake_prob"] >= 0.5).astype(int),
    )
    cnn_val_video = video_predictions(cnn_val_metrics_clip, "cnn_fake_prob")
    cnn_test_video = video_predictions(cnn_test_metrics_clip, "cnn_fake_prob")

    final = {
        **{f"au_{key}": value for key, value in au_val_metrics.items()},
        **{f"au_{key}": value for key, value in au_test_metrics.items()},
        **metric_bundle("fusion_val", fusion_val_clip, fusion_val_video, "fusion_fake_prob"),
        **metric_bundle("fusion_test", fusion_test_clip, fusion_test_video, "fusion_fake_prob"),
        **metric_bundle("cnn_val", cnn_val_metrics_clip, cnn_val_video, "cnn_fake_prob"),
        **metric_bundle("cnn_test", cnn_test_metrics_clip, cnn_test_video, "cnn_fake_prob"),
        "selected_alpha": selected_alpha,
        "best_epoch": best_epoch,
        "best_val_auc": best_auc,
        "total_elapsed_seconds": time.monotonic() - start_time,
    }
    metrics["final"] = final
    metrics["fusion_alpha"] = alpha_info
    write_json(run_dir / "metrics.json", metrics)
    write_json(
        run_dir / "checkpoint_metadata.json",
        {
            "git_commit": git_commit(),
            "best_epoch": best_epoch,
            "best_validation_clip_auc": best_auc,
            "selected_alpha": selected_alpha,
            "au_normalization": str(run_dir / "features" / "au_normalization.npz"),
            "baseline_cnn_run_dir": str(cnn_run_dir),
        },
    )
    write_run_doc(run_dir, metrics, alpha_info)
    print(json.dumps(final, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
