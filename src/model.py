"""
Density classifiers for TNMammo.

Models
------
build_single_view_model   — EfficientNet fine-tuned, single view
MultiViewFusionModel      — Shared-weight backbone, mean-pool late fusion
AttentionFusionModel      — Shared-weight backbone, learned per-view attention weights
                            (attention weights are returned alongside logits for interpretability)
MCDropoutModel            — Wraps any model; runs N stochastic forward passes at inference
                            for per-case uncertainty estimation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


def build_single_view_model(num_classes: int = 4, backbone: str = "efficientnet_b0", pretrained: bool = True):
    """EfficientNet fine-tuned for 4-class density classification."""
    return timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)


class MultiViewFusionModel(nn.Module):
    """
    Shared-weight EfficientNet applied to each of 4 views; embeddings are
    mean-pooled then classified. Sharing weights is a strong regularizer at
    this dataset scale (676 cases).
    """

    def __init__(self, num_classes: int = 4, backbone: str = "efficientnet_b0", pretrained: bool = True):
        super().__init__()
        base = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.encoder = base
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(base.num_features, num_classes),
        )

    def forward(self, views):
        # views: list of 4 tensors (B, C, H, W)
        embeddings = torch.stack([self.encoder(v) for v in views], dim=1)  # (B, 4, D)
        pooled = embeddings.mean(dim=1)                                     # (B, D)
        return self.classifier(pooled)


class AttentionFusionModel(nn.Module):
    """
    Shared-weight backbone with a lightweight per-view attention module.

    A small MLP scores each view embedding → softmax weights → weighted sum.
    Attention weights are returned alongside logits, enabling:
      - Interpretability: which views does the model rely on?
      - Consistency audit: high weight variance across cases → model uncertainty
      - Publication figure: average attention per view class

    forward() returns (logits, attn_weights)
      logits:      (B, num_classes)
      attn_weights:(B, 4)  — softmax-normalised, sum to 1 per case
    """

    def __init__(self, num_classes: int = 4, backbone: str = "efficientnet_b0", pretrained: bool = True):
        super().__init__()
        base = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.encoder = base
        D = base.num_features

        # Attention scorer: D → 1 scalar per view
        self.attn_fc = nn.Sequential(
            nn.Linear(D, D // 4),
            nn.ReLU(),
            nn.Linear(D // 4, 1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(D, num_classes),
        )

    def forward(self, views):
        # views: list of 4 tensors (B, C, H, W)
        embeddings = torch.stack([self.encoder(v) for v in views], dim=1)   # (B, 4, D)
        scores     = self.attn_fc(embeddings).squeeze(-1)                   # (B, 4)
        attn       = F.softmax(scores, dim=1)                               # (B, 4) — sums to 1
        context    = (attn.unsqueeze(-1) * embeddings).sum(dim=1)           # (B, D)
        logits     = self.classifier(context)
        return logits, attn


class MCDropoutModel(nn.Module):
    """
    Wraps a trained single-view model for Monte Carlo Dropout inference.

    At inference, dropout is kept active; running N forward passes yields a
    predictive distribution over classes. Entropy of that distribution is a
    per-case uncertainty estimate independent of view consistency.

    Usage:
        mc_model = MCDropoutModel(base_model, n_passes=30)
        probs_mean, probs_std, entropy = mc_model(image_tensor)
    """

    def __init__(self, base_model: nn.Module, n_passes: int = 30):
        super().__init__()
        self.model    = base_model
        self.n_passes = n_passes
        # Force all dropout layers to train mode permanently
        self._enable_dropout()

    def _enable_dropout(self):
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        """
        Returns
        -------
        probs_mean : (B, C)  — mean softmax probability across passes
        probs_std  : (B, C)  — std across passes
        entropy    : (B,)    — Shannon entropy of the mean distribution
        """
        self._enable_dropout()
        passes = torch.stack(
            [F.softmax(self.model(x), dim=-1) for _ in range(self.n_passes)],
            dim=0,
        )  # (T, B, C)
        probs_mean = passes.mean(dim=0)                                     # (B, C)
        probs_std  = passes.std(dim=0)                                      # (B, C)
        entropy    = -(probs_mean * (probs_mean + 1e-8).log()).sum(dim=-1)  # (B,)
        return probs_mean, probs_std, entropy
