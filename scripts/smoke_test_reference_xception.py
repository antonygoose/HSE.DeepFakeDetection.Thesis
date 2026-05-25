"""Smoke-test the reference FF++ Xception checkpoint on generated manifests.

This script intentionally imports the model implementation from a local clone of
HongguLiu/Deepfake-Detection. That keeps checkpoint loading compatible with the
reference architecture instead of assuming a timm Xception state dict.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from models.reference_xception import REFERENCE_TRANSFORM, load_reference_xception


def load_image(path: str, device: torch.device) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    return REFERENCE_TRANSFORM(image).unsqueeze(0).to(device)


def score_clip(
    model: torch.nn.Module,
    face_paths: list[str],
    device: torch.device,
    max_frames_per_clip: int,
) -> dict[str, float]:
    logits = []
    with torch.no_grad():
        for path in face_paths[:max_frames_per_clip]:
            output = model(load_image(path, device))
            logits.append(output.detach().cpu())

    stacked = torch.cat(logits, dim=0)
    mean_logits = stacked.mean(dim=0)
    probs = torch.softmax(mean_logits, dim=0)
    return {
        "real_prob": float(probs[0]),
        "fake_prob": float(probs[1]),
        "prediction": int(torch.argmax(probs).item()),
    }


def run_smoke_test(
    manifest: str,
    reference_repo: str,
    checkpoint: str,
    output_csv: str,
    max_clips: int,
    max_frames_per_clip: int,
    device_name: str,
) -> None:
    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
    model = load_reference_xception(checkpoint=checkpoint, device=device, reference_repo=reference_repo)
    rows = pd.read_csv(manifest).head(max_clips)

    predictions = []
    for _, row in rows.iterrows():
        face_paths = json.loads(row["face_paths"])
        scores = score_clip(model, face_paths, device, max_frames_per_clip)
        predictions.append(
            {
                "clip_id": row["clip_id"],
                "video_id": row["video_id"],
                "label": int(row["label"]),
                **scores,
            }
        )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions).to_csv(out_path, index=False)
    print(f"Wrote {len(predictions)} smoke-test predictions to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke-test reference Xception checkpoint.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--reference-repo", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-csv", default="/data/runs/reference_xception_smoke_test.csv")
    parser.add_argument("--max-clips", type=int, default=32)
    parser.add_argument("--max-frames-per-clip", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    run_smoke_test(
        manifest=args.manifest,
        reference_repo=args.reference_repo,
        checkpoint=args.checkpoint,
        output_csv=args.output_csv,
        max_clips=args.max_clips,
        max_frames_per_clip=args.max_frames_per_clip,
        device_name=args.device,
    )
