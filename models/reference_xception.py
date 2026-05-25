"""Reference Xception loader for HongguLiu/Deepfake-Detection checkpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torchvision import transforms


DEFAULT_REFERENCE_REPO = "/data/reference/Deepfake-Detection"

REFERENCE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
)


def build_reference_transform(
    image_size: int = 299,
    mean: list[float] | tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: list[float] | tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(list(mean), list(std)),
        ]
    )


def load_reference_xception(
    checkpoint: str | Path,
    device: torch.device,
    reference_repo: str | Path = DEFAULT_REFERENCE_REPO,
) -> torch.nn.Module:
    repo_path = Path(reference_repo).resolve()
    if not repo_path.exists():
        raise FileNotFoundError(f"Reference repo not found: {repo_path}")

    sys.path.insert(0, str(repo_path))
    from network.models import model_selection  # type: ignore

    model = model_selection(modelname="xception", num_out_classes=2, dropout=0.5)
    state = torch.load(str(checkpoint), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict):
        state = {key.removeprefix("module."): value for key, value in state.items()}

    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
