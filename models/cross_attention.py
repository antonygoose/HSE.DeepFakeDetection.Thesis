"""Cross-attention fusion: visual features attend to AU features and vice versa.

Stretch goal (Stage 4). Implement if Week 3 experiments finish early.
"""

import torch
import torch.nn as nn
import timm

from .au_stream import AUStream


class CrossAttentionBlock(nn.Module):
    """Lightweight cross-attention: Q from one modality, K/V from the other."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(query, context, context)
        return self.norm(query + attn_out)


class CrossAttentionFusion(nn.Module):
    def __init__(
        self,
        backbone_name: str = "xception",
        num_aus: int = 17,
        au_hidden_dim: int = 128,
        proj_dim: int = 256,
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

        self.visual_proj = nn.Linear(visual_dim, proj_dim)
        self.au_proj = nn.Linear(au_dim, proj_dim)

        self.cross_attn_v2a = CrossAttentionBlock(proj_dim)
        self.cross_attn_a2v = CrossAttentionBlock(proj_dim)

        self.classifier = nn.Sequential(
            nn.Linear(proj_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(
        self, image: torch.Tensor, au_sequence: torch.Tensor
    ) -> torch.Tensor:
        visual_feat = self.visual_proj(self.backbone(image)).unsqueeze(1)
        au_feat = self.au_proj(self.au_stream.extract_features(au_sequence)).unsqueeze(1)

        v_attended = self.cross_attn_v2a(visual_feat, au_feat).squeeze(1)
        a_attended = self.cross_attn_a2v(au_feat, visual_feat).squeeze(1)

        fused = torch.cat([v_attended, a_attended], dim=1)
        return self.classifier(fused)


class EmbeddingAUCrossAttentionFusion(nn.Module):
    """Cross-attention over frozen visual clip embeddings and AU sequences."""

    def __init__(
        self,
        visual_dim: int = 2048,
        au_dim: int = 34,
        model_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
        num_classes: int = 2,
        use_cnn_logit_residual: bool = True,
    ) -> None:
        super().__init__()
        self.use_cnn_logit_residual = bool(use_cnn_logit_residual)
        self.visual_proj = nn.Linear(int(visual_dim), int(model_dim))
        self.au_proj = nn.Linear(int(au_dim), int(model_dim))
        self.visual_to_au = CrossAttentionBlock(int(model_dim), int(num_heads), float(dropout))
        self.au_to_visual = CrossAttentionBlock(int(model_dim), int(num_heads), float(dropout))
        classifier_input_dim = int(model_dim) * 2 + (1 if self.use_cnn_logit_residual else 0)
        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_input_dim),
            nn.Linear(classifier_input_dim, int(model_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(model_dim), int(num_classes)),
        )

    def forward(self, visual_embedding: torch.Tensor, au_sequence: torch.Tensor, cnn_logit: torch.Tensor | None = None) -> torch.Tensor:
        visual_token = self.visual_proj(visual_embedding).unsqueeze(1)
        au_tokens = self.au_proj(au_sequence)
        attended_visual = self.visual_to_au(visual_token, au_tokens).squeeze(1)
        attended_au = self.au_to_visual(au_tokens, visual_token).mean(dim=1)
        fused = torch.cat([attended_visual, attended_au], dim=1)
        if self.use_cnn_logit_residual:
            if cnn_logit is None:
                raise ValueError("cnn_logit is required when use_cnn_logit_residual=True")
            fused = torch.cat([fused, cnn_logit.reshape(-1, 1).to(fused.dtype)], dim=1)
        return self.classifier(fused)
