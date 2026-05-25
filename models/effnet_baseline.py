"""EfficientNet-B4 baseline for binary deepfake detection (real vs. fake)."""

import timm
import torch.nn as nn


def build_efficientnet(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    model = timm.create_model(
        "efficientnet_b4", pretrained=pretrained, num_classes=num_classes
    )
    return model
