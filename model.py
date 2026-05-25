"""model.py — Neural network architectures for facial emotion recognition."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


# ===========================================================================
# ✏️  CONFIG — edit these values
# ===========================================================================

MODEL_NAME   = "efficientnet_b0"   # "cnn" | "resnet18" | "efficientnet_b0"
PRETRAINED   = True                 # use ImageNet weights (recommended)
NUM_CLASSES  = 7

# ===========================================================================


# ---------------------------------------------------------------------------
# Simple custom CNN  (lightweight baseline)
# ---------------------------------------------------------------------------

class _ConvBlock(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.25) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout),
        )


class SimpleCNN(nn.Module):
    """Lightweight 4-block CNN trained from scratch."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _ConvBlock(3,   64,  0.25),
            _ConvBlock(64,  128, 0.25),
            _ConvBlock(128, 256, 0.30),
            _ConvBlock(256, 512, 0.35),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


# ---------------------------------------------------------------------------
# EfficientNet-B0  (primary / recommended)
# ---------------------------------------------------------------------------

class EfficientNetEmotion(nn.Module):
    """EfficientNet-B0 backbone + 3-layer emotion classification head."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained:  bool = PRETRAINED,
    ) -> None:
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features   # 1280
        backbone.classifier = nn.Identity()
        self.backbone = backbone

        self.head = nn.Sequential(
            nn.Dropout(0.50),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.40),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def unfreeze(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


# ---------------------------------------------------------------------------
# ResNet-18  (alternative)
# ---------------------------------------------------------------------------

class ResNetEmotion(nn.Module):
    """ResNet-18 backbone + emotion classification head."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained:  bool = PRETRAINED,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features   # 512
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(0.40),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_model(
    name:        str  = MODEL_NAME,
    num_classes: int  = NUM_CLASSES,
    pretrained:  bool = PRETRAINED,
) -> nn.Module:
    """Return model by name: ``'cnn'`` | ``'resnet18'`` | ``'efficientnet_b0'``"""
    name = name.lower()
    if name == "cnn":
        return SimpleCNN(num_classes)
    if name == "resnet18":
        return ResNetEmotion(num_classes, pretrained)
    if name == "efficientnet_b0":
        return EfficientNetEmotion(num_classes, pretrained)
    raise ValueError(f"Unknown model: {name!r}. Choose from cnn | resnet18 | efficientnet_b0")


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = get_model()
    dummy = torch.randn(2, 3, 224, 224)
    out   = model(dummy)
    print(f"Model  : {MODEL_NAME}")
    print(f"Output : {out.shape}   (expected [2, {NUM_CLASSES}])")
    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params : {total:,} total  |  {trainable:,} trainable")
    print("✓ model OK")
