"""Temporal convolutional network for Action Unit clip classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualTCNBlock(nn.Module):
    """Small residual Conv1d block with same-length dilated convolutions."""

    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = int(dilation)
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


class AUTCNClassifier(nn.Module):
    """AU-only residual TCN.

    Expected input shape is ``(batch, time, features)``, for this project
    ``(batch, 16, 34)`` from the manifest ``au_model_input`` arrays.
    """

    def __init__(
        self,
        input_dim: int = 34,
        hidden_channels: int = 128,
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.2,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_channels = int(hidden_channels)
        self.input_projection = nn.Sequential(
            nn.Conv1d(self.input_dim, self.hidden_channels, kernel_size=1),
            nn.BatchNorm1d(self.hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[ResidualTCNBlock(self.hidden_channels, int(dilation), float(dropout)) for dilation in dilations]
        )
        self.classifier = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_channels, int(num_classes)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.input_projection(x)
        x = self.blocks(x)
        x = x.mean(dim=2)
        return self.classifier(x)
