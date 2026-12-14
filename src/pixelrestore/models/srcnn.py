"""SRCNN (Super-Resolution Convolutional Neural Network) implementation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from pixelrestore.exceptions import ConfigurationError
from pixelrestore.models.base import BaseRestorationModel


class SRCNN(BaseRestorationModel):
    """Three-stage Super-Resolution Convolutional Neural Network (Dong et al., 2014).

    Stages:
        1. Patch/feature extraction convolution on bicubic-upsampled LR input.
        2. Nonlinear feature mapping convolution.
        3. Image reconstruction convolution.

    If ``input_is_upsampled=False`` is passed to ``forward``, the network internally
    upsamples the low-resolution tensor via bicubic interpolation before Stage 1.
    """

    architecture_name = "srcnn"
    architecture_version = "1.0.0"
    task_type = "super-resolution"
    expects_upsampled_input = True

    def __init__(
        self,
        in_channels: int = 3,
        scale: int = 2,
        feature_channels: int = 64,
        mapping_channels: int = 32,
        kernel_sizes: tuple[int, int, int] = (9, 5, 5),
        residual_learning: bool = True,
    ) -> None:
        if scale not in (2, 3, 4):
            raise ConfigurationError(f"SRCNN scale must be 2, 3, or 4; got {scale}.")
        if in_channels not in (1, 3):
            raise ConfigurationError(f"in_channels must be 1 or 3; got {in_channels}.")
        if len(kernel_sizes) != 3 or any(k < 1 or k % 2 == 0 for k in kernel_sizes):
            raise ConfigurationError("kernel_sizes must be 3 odd positive integers.")

        super().__init__(in_channels=in_channels, scale=scale)
        self.feature_channels = int(feature_channels)
        self.mapping_channels = int(mapping_channels)
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.residual_learning = bool(residual_learning)

        k1, k2, k3 = self.kernel_sizes
        self.feature_extract = nn.Conv2d(
            in_channels, self.feature_channels, kernel_size=k1, padding=k1 // 2
        )
        self.nonlinear_map = nn.Conv2d(
            self.feature_channels, self.mapping_channels, kernel_size=k2, padding=k2 // 2
        )
        self.reconstruct = nn.Conv2d(
            self.mapping_channels, in_channels, kernel_size=k3, padding=k3 // 2
        )
        self.relu = nn.ReLU(inplace=True)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_normal_(self.feature_extract.weight, nonlinearity="relu")
        nn.init.zeros_(self.feature_extract.bias)
        nn.init.kaiming_normal_(self.nonlinear_map.weight, nonlinearity="relu")
        nn.init.zeros_(self.nonlinear_map.bias)
        nn.init.normal_(self.reconstruct.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.reconstruct.bias)

    def forward(self, x: torch.Tensor, input_is_upsampled: bool = True) -> torch.Tensor:
        """Forward pass. Returns image tensor at target HR resolution."""
        self.validate_input(x)
        base = x
        if not input_is_upsampled and self.scale > 1:
            base = F.interpolate(
                x, scale_factor=self.scale, mode="bicubic", align_corners=False
            ).clamp(0.0, 1.0)
        feat = self.relu(self.feature_extract(base))
        mapped = self.relu(self.nonlinear_map(feat))
        out = self.reconstruct(mapped)
        if self.residual_learning:
            out = out + base
        return out

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "feature_channels": self.feature_channels,
                "mapping_channels": self.mapping_channels,
                "kernel_sizes": list(self.kernel_sizes),
                "residual_learning": self.residual_learning,
            }
        )
        return cfg
