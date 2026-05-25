"""LSTM-based temporal model over Action Unit (AU) intensity sequences."""

import torch
import torch.nn as nn


class AUStream(nn.Module):
    """Bidirectional LSTM that processes a sequence of AU intensity vectors.

    Input:  (batch, seq_len, num_aus)  — e.g. (B, T, 17)
    Output: (batch, hidden_dim * 2) feature vector from final hidden state.
    """

    def __init__(
        self,
        num_aus: int = 17,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_aus,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.feature_dim = hidden_dim * 2
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the temporal feature vector (no classification head)."""
        _, (h_n, _) = self.lstm(x)
        # h_n: (num_layers * 2, batch, hidden_dim) — take last layer fwd + bwd
        forward_last = h_n[-2]
        backward_last = h_n[-1]
        return torch.cat([forward_last, backward_last], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.classifier(features)
