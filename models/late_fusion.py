"""Late fusion: concatenate visual backbone features + AU LSTM features -> FC classifier."""

import torch
import torch.nn as nn
import timm

from .au_stream import AUStream


class LateFusion(nn.Module):
    """Late fusion of a visual backbone (Xception or EfficientNet) with an AU temporal model."""

    def __init__(
        self,
        backbone_name: str = "xception",
        num_aus: int = 17,
        au_hidden_dim: int = 128,
        num_classes: int = 2,
        pretrained: bool = True,
    ):
        super().__init__()

        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=0
        )
        visual_dim = self.backbone.num_features

        self.au_stream = AUStream(
            num_aus=num_aus, hidden_dim=au_hidden_dim, num_classes=num_classes
        )
        au_dim = self.au_stream.feature_dim

        self.classifier = nn.Sequential(
            nn.Linear(visual_dim + au_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(
        self, image: torch.Tensor, au_sequence: torch.Tensor
    ) -> torch.Tensor:
        visual_features = self.backbone(image)
        au_features = self.au_stream.extract_features(au_sequence)
        fused = torch.cat([visual_features, au_features], dim=1)
        return self.classifier(fused)
