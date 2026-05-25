"""Train an ImageNet-initialized Xception clip classifier on FF++ manifests."""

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

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm


REQUIRED_COLUMNS = {"clip_id", "video_id", "label", "manipulation", "face_paths"}


class ClipFaceDataset(Dataset):
    """A manifest-backed dataset returning one tensorized face-crop clip."""

    def __init__(
        self,
        manifest_path: str | Path,
        transform: Any,
        clip_length: int,
        max_clips: int | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.transform = transform
        self.clip_length = int(clip_length)

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        df = pd.read_csv(self.manifest_path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"{self.manifest_path} missing required columns: {sorted(missing)}")
        if max_clips is not None:
            df = df.head(int(max_clips)).copy()
        if df.empty:
            raise ValueError(f"Manifest has no rows: {self.manifest_path}")

        self.df = df.reset_index(drop=True)
        self.labels = self.df["label"].astype(int).to_numpy()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        paths = json.loads(row["face_paths"])
        if len(paths) < self.clip_length:
            raise ValueError(f"Clip {row['clip_id']} has {len(paths)} frames, expected {self.clip_length}")
        paths = paths[: self.clip_length]

        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(self.transform(image.convert("RGB")))

        return {
            "images": torch.stack(images, dim=0),
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "clip_id": str(row["clip_id"]),
            "video_id": str(row["video_id"]),
            "manipulation": str(row["manipulation"]),
        }


class VisualXceptionClipClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: str = "xception",
        pretrained: bool = True,
        num_classes: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone, self.resolved_backbone_name = self._build_backbone(backbone_name, pretrained)
        feature_dim = int(getattr(self.backbone, "num_features", 0))
        if feature_dim <= 0:
            raise ValueError(f"Cannot infer feature dimension for backbone {self.resolved_backbone_name}")
        self.feature_dim = feature_dim
        self.head = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(feature_dim, int(num_classes)))

    @staticmethod
    def _build_backbone(backbone_name: str, pretrained: bool) -> tuple[nn.Module, str]:
        names = [backbone_name]
        if backbone_name == "xception":
            names.append("legacy_xception")
        elif backbone_name == "legacy_xception":
            names.append("xception")

        errors: list[str] = []
        for name in dict.fromkeys(names):
            try:
                return timm.create_model(name, pretrained=pretrained, num_classes=0), name
            except Exception as exc:  # timm raises different exception types across versions.
                errors.append(f"{name}: {exc}")
        raise RuntimeError("Could not create Xception backbone:\n" + "\n".join(errors))

    def forward(self, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, clip_len = clips.shape[:2]
        frames = clips.flatten(0, 1)
        features = self.backbone(frames)
        if features.ndim > 2:
            features = F.adaptive_avg_pool2d(features, 1).flatten(1)
        embeddings = features.reshape(batch_size, clip_len, -1).mean(dim=1)
        logits = self.head(embeddings)
        return logits, embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an Xception visual clip classifier.")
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
    parser.add_argument("--no-wandb", action="store_true")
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


def imagenet_pretrained(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).lower() in {"1", "true", "yes", "imagenet", "in1k"}


def build_transform(config: dict[str, Any], train: bool) -> transforms.Compose:
    data = config.get("data", {})
    training = config.get("training", {})
    image_size = int(data.get("image_size", 299))
    norm = data.get("normalization", {})
    steps: list[Any] = [transforms.Resize((image_size, image_size))]
    if train and bool(training.get("random_horizontal_flip", True)):
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(norm.get("mean", [0.5, 0.5, 0.5]), norm.get("std", [0.5, 0.5, 0.5])),
        ]
    )
    return transforms.Compose(steps)


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels.astype(int), minlength=2)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def make_sampler(dataset: ClipFaceDataset) -> WeightedRandomSampler:
    weights = class_weights(dataset.labels).numpy()
    sample_weights = weights[dataset.labels.astype(int)]
    return WeightedRandomSampler(sample_weights.tolist(), num_samples=len(sample_weights), replacement=True)


def split_counts(df: pd.DataFrame) -> dict[str, Any]:
    clip_counts = {str(k): int(v) for k, v in df["label"].astype(int).value_counts().sort_index().items()}
    videos = df.groupby("video_id", as_index=False).agg(label=("label", "first"))
    video_counts = {str(k): int(v) for k, v in videos["label"].astype(int).value_counts().sort_index().items()}
    return {
        "clips": int(len(df)),
        "videos": int(len(videos)),
        "clip_counts_by_label": clip_counts,
        "video_counts_by_label": video_counts,
    }


def classification_metrics(
    labels: list[int],
    probs: list[float],
    preds: list[int],
    prefix: str,
    force_auc: float | None = None,
) -> dict[str, Any]:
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
    if force_auc is not None:
        result[f"{prefix}_auc"] = float(force_auc)
    else:
        try:
            auc = float(roc_auc_score(labels, probs))
            result[f"{prefix}_auc"] = None if math.isnan(auc) else auc
        except ValueError:
            result[f"{prefix}_auc"] = None
    return result


def baseline_report(datasets: dict[str, ClipFaceDataset]) -> dict[str, Any]:
    train_labels = datasets["train"].df["label"].astype(int).tolist()
    fake_prior = float(sum(train_labels) / len(train_labels))
    majority_class = int(fake_prior >= 0.5)

    report: dict[str, Any] = {
        "train_fake_prior": fake_prior,
        "majority_class": majority_class,
        "expected_constant_auc": 0.5,
        "splits": {name: split_counts(dataset.df) for name, dataset in datasets.items()},
        "metrics": {},
    }
    for split, dataset in datasets.items():
        labels = dataset.df["label"].astype(int).tolist()
        majority_preds = [majority_class] * len(labels)
        majority_probs = [float(majority_class)] * len(labels)
        prior_probs = [fake_prior] * len(labels)
        prior_preds = [int(fake_prior >= 0.5)] * len(labels)
        report["metrics"][split] = {}
        report["metrics"][split].update(
            classification_metrics(labels, majority_probs, majority_preds, f"{split}_majority", force_auc=0.5)
        )
        report["metrics"][split].update(
            classification_metrics(labels, prior_probs, prior_preds, f"{split}_train_prior", force_auc=0.5)
        )
    return report


def set_backbone_requires_grad(model: VisualXceptionClipClassifier, requires_grad: bool) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = requires_grad


def configure_stage(model: VisualXceptionClipClassifier, stage: int, last_children: int) -> None:
    if stage == 1:
        set_backbone_requires_grad(model, False)
    else:
        set_backbone_requires_grad(model, False)
        children = list(model.backbone.children())
        for child in children[-int(last_children) :]:
            for parameter in child.parameters():
                parameter.requires_grad = True
    for parameter in model.head.parameters():
        parameter.requires_grad = True


def trainable_parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def build_optimizer(config: dict[str, Any], model: nn.Module, stage: int) -> torch.optim.Optimizer:
    training = config.get("training", {})
    if stage == 1:
        lr = float(training.get("stage1_learning_rate", training.get("learning_rate", 1e-3)))
    else:
        lr = float(training.get("stage2_learning_rate", training.get("learning_rate", 1e-4)))
    weight_decay = float(training.get("weight_decay", 1e-4))
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


def select_batch_size(
    requested: int | None,
    config: dict[str, Any],
    model: VisualXceptionClipClassifier,
    device: torch.device,
    use_amp: bool,
) -> int:
    training = config.get("training", {})
    if requested is not None:
        return int(requested)
    configured = training.get("batch_size", "auto")
    if isinstance(configured, int):
        return int(configured)
    candidates = [int(value) for value in training.get("batch_size_candidates", [16, 8])]
    clip_length = int(config.get("data", {}).get("clip_length", 16))
    image_size = int(config.get("data", {}).get("image_size", 299))
    last_children = int(training.get("unfreeze_last_n_children", 8))

    criterion = nn.CrossEntropyLoss()
    previous_mode = model.training
    configure_stage(model, 2, last_children)
    model.eval()
    for batch_size in candidates:
        try:
            torch.cuda.empty_cache()
            dummy = torch.zeros(batch_size, clip_length, 3, image_size, image_size, device=device)
            labels = torch.zeros(batch_size, dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits, _ = model(dummy)
                loss = criterion(logits, labels)
            loss.backward()
            model.zero_grad(set_to_none=True)
            del dummy, labels, logits, loss
            torch.cuda.empty_cache()
            if previous_mode:
                model.train()
            return batch_size
        except RuntimeError as exc:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if "out of memory" not in str(exc).lower():
                raise
            print(f"WARNING: batch size {batch_size} failed memory probe; trying smaller candidate")
    raise RuntimeError(f"All batch size candidates failed memory probe: {candidates}")


def make_loader(
    dataset: ClipFaceDataset,
    batch_size: int,
    num_workers: int,
    train: bool,
    weighted_sampler: bool,
    device: torch.device,
) -> DataLoader:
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


def evaluate(
    model: VisualXceptionClipClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    split: str,
    run_dir: Path | None = None,
    export: bool = False,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    labels: list[int] = []
    clip_ids: list[str] = []
    video_ids: list[str] = []
    manipulations: list[str] = []
    logits_chunks: list[np.ndarray] = []
    embedding_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{split} eval", leave=False):
            images = batch["images"].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits, embeddings = model(images)
                loss = criterion(logits, target)
            losses.extend([float(loss.item())] * int(images.shape[0]))
            labels.extend(target.detach().cpu().tolist())
            clip_ids.extend(batch["clip_id"])
            video_ids.extend(batch["video_id"])
            manipulations.extend(batch["manipulation"])
            logits_chunks.append(logits.detach().float().cpu().numpy())
            embedding_chunks.append(embeddings.detach().float().cpu().numpy())

    logits_np = np.concatenate(logits_chunks, axis=0)
    embeddings_np = np.concatenate(embedding_chunks, axis=0)
    probs_np = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy()
    fake_probs = probs_np[:, 1]
    preds = (fake_probs >= 0.5).astype(int).tolist()

    clip_df = pd.DataFrame(
        {
            "clip_id": clip_ids,
            "video_id": video_ids,
            "label": labels,
            "manipulation": manipulations,
            "logit_real": logits_np[:, 0],
            "logit_fake": logits_np[:, 1],
            "real_prob": probs_np[:, 0],
            "fake_prob": fake_probs,
            "prediction": preds,
        }
    )
    video_df = (
        clip_df.groupby("video_id", as_index=False)
        .agg(
            label=("label", "first"),
            manipulation=("manipulation", "first"),
            logit_real=("logit_real", "mean"),
            logit_fake=("logit_fake", "mean"),
            fake_prob=("fake_prob", "mean"),
            num_clips=("clip_id", "count"),
        )
    )
    video_df["prediction"] = (video_df["fake_prob"] >= 0.5).astype(int)

    metrics = {f"{split}_loss": float(np.mean(losses))}
    metrics.update(classification_metrics(labels, fake_probs.tolist(), preds, split))
    metrics.update(
        classification_metrics(
            video_df["label"].astype(int).tolist(),
            video_df["fake_prob"].astype(float).tolist(),
            video_df["prediction"].astype(int).tolist(),
            f"{split}_video",
        )
    )

    if export and run_dir is not None:
        prediction_dir = run_dir / "predictions"
        feature_dir = run_dir / "features"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        feature_dir.mkdir(parents=True, exist_ok=True)
        clip_df.to_csv(prediction_dir / f"{split}_clip_predictions.csv", index=False)
        video_df.to_csv(prediction_dir / f"{split}_video_predictions.csv", index=False)
        np.savez_compressed(
            feature_dir / f"{split}_visual_embeddings.npz",
            clip_id=np.asarray(clip_ids, dtype=object),
            video_id=np.asarray(video_ids, dtype=object),
            label=np.asarray(labels, dtype=np.int64),
            manipulation=np.asarray(manipulations, dtype=object),
            embedding=embeddings_np.astype(np.float32),
            logits=logits_np.astype(np.float32),
            fake_prob=fake_probs.astype(np.float32),
        )

    return metrics


def train_one_epoch(
    model: VisualXceptionClipClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    stage: int,
) -> dict[str, Any]:
    model.train()
    if stage == 1:
        model.backbone.eval()
    losses: list[float] = []
    for batch in tqdm(loader, desc=f"epoch {epoch} train"):
        images = batch["images"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits, _ = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.extend([float(loss.item())] * int(images.shape[0]))
    lr = float(optimizer.param_groups[0]["lr"])
    return {"train_loss": float(np.mean(losses)), "learning_rate": lr}


def checkpoint_metadata(
    config: dict[str, Any],
    model: VisualXceptionClipClassifier,
    paths: dict[str, Path],
    best_metric: float | None,
) -> dict[str, Any]:
    data = config.get("data", {})
    linear = next(module for module in model.head.modules() if isinstance(module, nn.Linear))
    return {
        "backbone_name": model.resolved_backbone_name,
        "requested_backbone": config.get("model", {}).get("backbone", "xception"),
        "imagenet_pretrained": imagenet_pretrained(config.get("model", {}).get("pretrained", True)),
        "classifier_head_weight_shape": list(linear.weight.shape),
        "input_size": int(data.get("image_size", 299)),
        "normalization": data.get("normalization", {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}),
        "clip_length": int(data.get("clip_length", 16)),
        "manifest_paths": {key: str(value) for key, value in paths.items()},
        "git_commit": git_commit(),
        "best_validation_auc": best_metric,
    }


def save_checkpoint(
    path: Path,
    model: VisualXceptionClipClassifier,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    best_metric: float | None,
    config: dict[str, Any],
    paths: dict[str, Path],
) -> None:
    metadata = checkpoint_metadata(config, model, paths, best_metric)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "best_metric": best_metric,
            "config": config,
            "metadata": metadata,
        },
        path,
    )


def init_wandb(config: dict[str, Any], run_dir: Path, disabled: bool, metadata: dict[str, Any]) -> Any | None:
    if disabled or os.environ.get("WANDB_DISABLED", "").lower() in {"1", "true", "yes"}:
        return None
    try:
        import wandb
    except ImportError:
        return None

    wandb_cfg = config.get("wandb", {})
    kwargs: dict[str, Any] = {
        "project": wandb_cfg.get("project") or os.environ.get("WANDB_PROJECT") or "hse-deepfake-recognition",
        "entity": wandb_cfg.get("entity") or os.environ.get("WANDB_ENTITY"),
        "name": os.environ.get("WANDB_NAME") or wandb_cfg.get("name") or config.get("experiment", {}).get("name") or run_dir.name,
        "config": {**config, "run_metadata": metadata},
        "dir": str(run_dir),
    }
    if wandb_cfg.get("mode"):
        kwargs["mode"] = wandb_cfg["mode"]
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    try:
        return wandb.init(**kwargs)
    except Exception as exc:
        print(f"WARNING: W&B initialization failed: {exc}")
        return None


def wandb_log(run: Any | None, payload: dict[str, Any]) -> None:
    if run is None:
        return
    run.log({key: value for key, value in payload.items() if isinstance(value, (int, float)) and value is not None})


def wandb_save(run: Any | None, run_dir: Path, paths: list[Path]) -> None:
    if run is None:
        return
    for path in paths:
        if path.exists():
            try:
                run.save(str(path), base_path=str(run_dir))
            except Exception as exc:
                print(f"WARNING: W&B save failed for {path}: {exc}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (run_dir / "features").mkdir(parents=True, exist_ok=True)
    if not (run_dir / "config.yaml").exists():
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    seed = int(config.get("experiment", {}).get("seed", 42))
    set_seed(seed)
    start_time = time.monotonic()

    paths = manifest_paths(config)
    data_cfg = config.get("data", {})
    train_transform = build_transform(config, train=True)
    eval_transform = build_transform(config, train=False)
    clip_length = int(data_cfg.get("clip_length", 16))
    datasets = {
        "train": ClipFaceDataset(paths["train"], train_transform, clip_length, args.max_train_clips),
        "val": ClipFaceDataset(paths["val"], eval_transform, clip_length, args.max_val_clips),
        "test": ClipFaceDataset(paths["test"], eval_transform, clip_length, args.max_test_clips),
    }
    baselines = baseline_report(datasets)

    device_name = args.device or config.get("training", {}).get("device", "cuda")
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    use_amp = bool(config.get("training", {}).get("amp", True)) and device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None

    model_cfg = config.get("model", {})
    model = VisualXceptionClipClassifier(
        backbone_name=str(model_cfg.get("backbone", "xception")),
        pretrained=imagenet_pretrained(model_cfg.get("pretrained", True)),
        num_classes=int(model_cfg.get("num_classes", 2)),
        dropout=float(model_cfg.get("dropout", 0.2)),
    ).to(device)

    training_cfg = config.get("training", {})
    batch_size = select_batch_size(args.batch_size, config, model, device, use_amp)
    num_workers = args.num_workers if args.num_workers is not None else int(training_cfg.get("num_workers", 8))
    loaders = {
        "train": make_loader(
            datasets["train"],
            batch_size,
            num_workers,
            train=True,
            weighted_sampler=bool(training_cfg.get("weighted_sampler", False)),
            device=device,
        ),
        "val": make_loader(datasets["val"], batch_size, num_workers, train=False, weighted_sampler=False, device=device),
        "test": make_loader(datasets["test"], batch_size, num_workers, train=False, weighted_sampler=False, device=device),
    }

    weights = class_weights(datasets["train"].labels).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    metadata = {
        "git_commit": git_commit(),
        "device": str(device),
        "gpu_name": gpu_name,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "class_weights": {"real": float(weights[0].item()), "fake": float(weights[1].item())},
        "baselines": baselines,
    }
    write_json(run_dir / "checkpoint_metadata.json", checkpoint_metadata(config, model, paths, None))
    write_json(run_dir / "embedding_metadata.json", checkpoint_metadata(config, model, paths, None))
    metrics: dict[str, Any] = {"metadata": metadata, "baselines": baselines, "epochs": []}
    write_json(run_dir / "metrics.json", metrics)
    print(json.dumps(metadata, indent=2))

    wandb_run = init_wandb(config, run_dir, args.no_wandb, metadata)
    wandb_log(
        wandb_run,
        {
            "selected_batch_size": batch_size,
            "class_weight_real": float(weights[0].item()),
            "class_weight_fake": float(weights[1].item()),
            "train_clips": len(datasets["train"]),
            "val_clips": len(datasets["val"]),
            "test_clips": len(datasets["test"]),
        },
    )

    total_epochs = int(args.epochs or training_cfg.get("epochs", 10))
    stage1_epochs = int(training_cfg.get("stage1_epochs", 1))
    patience = int(training_cfg.get("early_stopping_patience", 2))
    last_children = int(training_cfg.get("unfreeze_last_n_children", 8))
    max_runtime_seconds = float(training_cfg.get("max_runtime_minutes", 165)) * 60.0

    best_auc: float | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    optimizer: torch.optim.Optimizer | None = None
    current_stage: int | None = None

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        best_auc = checkpoint.get("best_metric")
        best_epoch = int(checkpoint.get("epoch", 0))

    for epoch in range(1, total_epochs + 1):
        elapsed = time.monotonic() - start_time
        if elapsed >= max_runtime_seconds:
            print(f"Runtime guard reached before epoch {epoch}: {elapsed:.1f}s >= {max_runtime_seconds:.1f}s")
            break

        stage = 1 if epoch <= stage1_epochs else 2
        if stage != current_stage:
            configure_stage(model, stage, last_children)
            optimizer = build_optimizer(config, model, stage)
            current_stage = stage
            print(f"Configured stage {stage}; trainable parameters={trainable_parameter_count(model)}")

        assert optimizer is not None
        train_metrics = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device, use_amp, epoch, stage)
        val_metrics = evaluate(model, loaders["val"], criterion, device, use_amp, "val")
        epoch_metrics = {
            "epoch": epoch,
            "stage": stage,
            "elapsed_seconds": time.monotonic() - start_time,
            **train_metrics,
            **val_metrics,
        }
        metrics["epochs"].append(epoch_metrics)
        metrics["latest"] = epoch_metrics

        val_auc = val_metrics.get("val_auc")
        improved = val_auc is not None and (best_auc is None or float(val_auc) > float(best_auc))
        if improved:
            best_auc = float(val_auc)
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, best_auc, config, paths)
        elif stage == 2:
            epochs_without_improvement += 1

        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, best_auc, config, paths)
        metrics["best"] = {"epoch": best_epoch, "val_auc": best_auc}
        write_json(run_dir / "metrics.json", metrics)
        wandb_log(wandb_run, epoch_metrics)

        first_epoch_ok = val_metrics.get("val_auc") and val_metrics["val_auc"] > 0.55
        first_epoch_ok = first_epoch_ok or val_metrics.get("val_balanced_accuracy", 0.0) > 0.53
        if epoch == 1:
            print(
                "First validation evidence: "
                f"val_auc={val_metrics.get('val_auc')} "
                f"val_balanced_accuracy={val_metrics.get('val_balanced_accuracy')} "
                f"above_constant_target={bool(first_epoch_ok)}"
            )
        if stage == 2 and epochs_without_improvement >= patience:
            print(f"Early stopping after epoch {epoch}: no val_auc improvement for {patience} stage-2 epochs")
            break

    best_path = run_dir / "best.pt"
    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    final_val = evaluate(model, loaders["val"], criterion, device, use_amp, "val", run_dir=run_dir, export=True)
    final_test = evaluate(model, loaders["test"], criterion, device, use_amp, "test", run_dir=run_dir, export=True)
    metrics["final"] = {
        **final_val,
        **final_test,
        "best_epoch": best_epoch,
        "best_val_auc": best_auc,
        "total_elapsed_seconds": time.monotonic() - start_time,
    }
    write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "checkpoint_metadata.json", checkpoint_metadata(config, model, paths, best_auc))
    write_json(run_dir / "embedding_metadata.json", checkpoint_metadata(config, model, paths, best_auc))

    wandb_log(wandb_run, metrics["final"])
    wandb_save(
        wandb_run,
        run_dir,
        [
            run_dir / "config.yaml",
            run_dir / "metrics.json",
            run_dir / "checkpoint_metadata.json",
            run_dir / "embedding_metadata.json",
            run_dir / "predictions" / "val_clip_predictions.csv",
            run_dir / "predictions" / "test_clip_predictions.csv",
            run_dir / "predictions" / "val_video_predictions.csv",
            run_dir / "predictions" / "test_video_predictions.csv",
        ],
    )
    if wandb_run is not None:
        wandb_run.summary.update(metrics["final"])
        wandb_run.finish()

    print(json.dumps(metrics["final"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
