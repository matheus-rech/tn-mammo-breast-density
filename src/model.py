"""Density classifiers: single-view EfficientNet and multi-view late-fusion."""

import torch
import torch.nn as nn
import timm


def build_single_view_model(num_classes: int = 4, backbone: str = "efficientnet_b0", pretrained: bool = True):
    """EfficientNet fine-tuned for density classification."""
    model = timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)
    return model


class MultiViewFusionModel(nn.Module):
    """
    Shared-weight EfficientNet backbone applied to each of 4 views.
    View embeddings are mean-pooled, then passed through a classifier head.
    Sharing weights is a strong regularizer at this dataset scale.
    """

    def __init__(self, num_classes: int = 4, backbone: str = "efficientnet_b0", pretrained: bool = True):
        super().__init__()
        base = timm.create_model(backbone, pretrained=pretrained, num_classes=0)  # drop classifier
        self.encoder = base
        embed_dim = base.num_features
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, views: list[torch.Tensor]) -> torch.Tensor:
        # views: list of 4 tensors, each (B, C, H, W)
        embeddings = torch.stack([self.encoder(v) for v in views], dim=1)  # (B, 4, D)
        pooled = embeddings.mean(dim=1)  # (B, D) — late fusion via mean pooling
        return self.classifier(pooled)
