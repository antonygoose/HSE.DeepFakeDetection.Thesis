"""Eval-only Celeb-DF v2 runner for FF++ CNN + AU cross-attention checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from models.cross_attention import EmbeddingAUCrossAttentionFusion
from train_cross_attention import CrossAttentionDataset, evaluate, write_plots
from train_visual import git_commit, load_config, manifest_paths, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate frozen FF++ cross-attention checkpoint on Celeb-DF v2.")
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


def load_au_normalization(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"FF++ AU normalization not found: {path}")
    with np.load(path) as payload:
        return {"mean": payload["mean"].astype(np.float32), "std": payload["std"].astype(np.float32)}


def build_model(config: dict[str, Any], device: torch.device) -> EmbeddingAUCrossAttentionFusion:
    model_cfg = config.get("model", {})
    checkpoint_path = Path(model_cfg["cross_attention_checkpoint"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Cross-attention checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_cfg = checkpoint.get("config") or {}
    checkpoint_model_cfg = checkpoint_cfg.get("model", {})
    merged = {**checkpoint_model_cfg, **model_cfg}

    model = EmbeddingAUCrossAttentionFusion(
        visual_dim=int(merged.get("visual_dim", 2048)),
        au_dim=int(merged.get("au_dim", 34)),
        model_dim=int(merged.get("model_dim", 128)),
        num_heads=int(merged.get("attention_heads", 4)),
        dropout=float(merged.get("dropout", 0.2)),
        num_classes=int(merged.get("num_classes", 2)),
        use_cnn_logit_residual=bool(merged.get("use_cnn_logit_residual", True)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_dir = Path(args.run_dir)
    for subdir in ["predictions", "plots", "features"]:
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)
    if not (run_dir / "config.yaml").exists():
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    set_seed(int(config.get("experiment", {}).get("seed", 42)))
    start_time = time.monotonic()

    paths = manifest_paths(config)
    manifest_df = validate_test_only_manifest(paths["test"])
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    eval_cfg = config.get("evaluation", {})
    device_name = args.device or eval_cfg.get("device", "cuda")
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    use_amp = bool(eval_cfg.get("amp", True)) and device.type == "cuda"
    batch_size = int(args.batch_size or eval_cfg.get("batch_size", 512))
    num_workers = int(args.num_workers if args.num_workers is not None else eval_cfg.get("num_workers", 4))

    normalization_path = Path(model_cfg["au_normalization"])
    normalization = load_au_normalization(normalization_path)
    embedding_path = Path(model_cfg["visual_embeddings"])
    au_key = str(data_cfg.get("au_feature_key", "au_model_input"))
    expected_shape = (int(data_cfg.get("clip_length", 16)), int(data_cfg.get("num_au_features", 34)))

    dataset = CrossAttentionDataset(
        paths["test"],
        embedding_path,
        au_key,
        normalization["mean"],
        normalization["std"],
        expected_shape,
        args.max_test_clips,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    model = build_model(config, device)
    criterion = nn.CrossEntropyLoss()
    metrics, clip_df, video_df = evaluate(model, loader, criterion, device, use_amp, "test", run_dir=run_dir, export=True)
    write_plots(run_dir, "test", clip_df, video_df)

    output = {
        "metadata": {
            "git_commit": git_commit(),
            "dataset": data_cfg.get("dataset", "celebdf_v2_eval"),
            "test_manifest": str(paths["test"]),
            "test_only": True,
            "manifest_rows": int(len(manifest_df)),
            "evaluated_clips": int(len(dataset)),
            "cross_attention_checkpoint": str(model_cfg.get("cross_attention_checkpoint")),
            "baseline_checkpoint": str(model_cfg.get("baseline_checkpoint")),
            "visual_embeddings": str(embedding_path),
            "au_normalization": str(normalization_path),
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
    write_json(
        run_dir / "checkpoint_metadata.json",
        {
            "git_commit": git_commit(),
            "cross_attention_checkpoint": str(model_cfg.get("cross_attention_checkpoint")),
            "baseline_checkpoint": str(model_cfg.get("baseline_checkpoint")),
            "visual_embeddings": str(embedding_path),
            "au_normalization": str(normalization_path),
        },
    )
    print(json.dumps(output["final"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
