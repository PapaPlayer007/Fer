"""gradcam.py — Gradient-weighted Class Activation Mapping (Grad-CAM).

This is a utility module; no config needed.  Import GradCAM from other files.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Compute Grad-CAM heatmaps for any CNN with a named target layer.

    Usage::

        cam     = GradCAM(model, target_layer=model.backbone.features[-1])
        heatmap = cam(input_tensor, class_idx=None)   # None → argmax class
        overlay = GradCAM.overlay(bgr_image, heatmap)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model          = model
        self._activations:  Optional[torch.Tensor] = None
        self._gradients:    Optional[torch.Tensor] = None
        self._hooks: list   = []

        self._hooks.append(target_layer.register_forward_hook(self._save_activations))
        self._hooks.append(target_layer.register_full_backward_hook(self._save_gradients))

    # ------------------------------------------------------------------
    # Hook callbacks
    # ------------------------------------------------------------------

    def _save_activations(self, _module, _input, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradients(self, _module, _grad_input, grad_output: tuple) -> None:
        self._gradients = grad_output[0].detach()

    # ------------------------------------------------------------------
    # Compute heatmap
    # ------------------------------------------------------------------

    def __call__(
        self,
        x: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Return a (H, W) float32 heatmap in [0, 1]."""
        self.model.eval()
        x = x.requires_grad_(True)

        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)          # (1, C, 1, 1)
        cam     = (weights * self._activations).sum(dim=1, keepdim=True)   # (1, 1, h, w)
        cam     = F.relu(cam).squeeze().cpu().numpy()

        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam.astype(np.float32)

    # ------------------------------------------------------------------
    # Visualisation helper
    # ------------------------------------------------------------------

    @staticmethod
    def overlay(
        bgr_image: np.ndarray,
        heatmap:   np.ndarray,
        alpha:     float = 0.45,
    ) -> np.ndarray:
        """Return BGR image with Grad-CAM heatmap overlaid."""
        h, w           = bgr_image.shape[:2]
        resized        = cv2.resize(heatmap, (w, h))
        colormap       = cv2.applyColorMap((resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return cv2.addWeighted(bgr_image, 1 - alpha, colormap, alpha, 0)

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def __del__(self) -> None:
        self.remove_hooks()


# ---------------------------------------------------------------------------
# Helper: auto-select last conv layer for known architectures
# ---------------------------------------------------------------------------

def get_target_layer(model: nn.Module) -> nn.Module:
    """Return the last convolutional layer for EfficientNet, ResNet, or SimpleCNN."""
    if hasattr(model, "backbone"):
        bb = model.backbone
        if hasattr(bb, "features"):          # EfficientNet
            return bb.features[-1]
        if hasattr(bb, "layer4"):            # ResNet
            return bb.layer4[-1]

    if hasattr(model, "features"):           # SimpleCNN
        for layer in reversed(list(model.features.modules())):
            if isinstance(layer, nn.Conv2d):
                return layer

    raise ValueError(
        "Cannot auto-detect target layer.  Pass target_layer explicitly to GradCAM()."
    )
