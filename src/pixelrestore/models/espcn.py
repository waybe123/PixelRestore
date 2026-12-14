"""ESPCN (Efficient Sub-Pixel Convolutional Neural Network) implementation."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from pixelrestore.exceptions import ConfigurationError
from pixelrestore.models.base import BaseRestorationModel


class ESPCN(BaseRestorationModel):
    """Efficient Sub-Pixel Convolutional Network (Shi et al., 2016).

    Performs feature extraction and nonlinear mapping directly in low-resolution
    space and upsamples via sub-pixel convolution (``nn.PixelShuffle``).
    """

    architecture_name = "espcn"
    architecture_version = "1.0.0"
    task_type = "super-resolution"
    expects_upsampled_input = False

    def __init__(
        self,
        in_channels: int = 3,
        scale: int = 2,
        feature_channels: int = 64,
        mapping_channels: int = 32,
        activation: Literal["relu", "tanh"] = "relu",
        residual_learning: bool = True,
    ) -> None:
        if scale not in (2, 3, 4):
            raise ConfigurationError(f"ESPCN scale must be 2, 3, or 4; got {scale}.")
        if in_channels not in (1, 3):
            raise ConfigurationError(f"in_channels must be 1 or 3; got {in_channels}.")
        if activation not in ("relu", "tanh"):
            raise ConfigurationError(f"activation must be 'relu' or 'tanh'; got {activation!r}.")

        super().__init__(in_channels=in_channels, scale=scale)
        self.feature_channels = int(feature_channels)
        self.mapping_channels = int(mapping_channels)
        self.activation_name = activation
        self.residual_learning = bool(residual_learning)

        self.conv1 = nn.Conv2d(in_channels, self.feature_channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(
            self.feature_channels, self.mapping_channels, kernel_size=3, padding=1
        )
        self.subpixel_conv = nn.Conv2d(
            self.mapping_channels, in_channels * (scale * scale), kernel_size=3, padding=1
        )
        self.pixel_shuffle = nn.PixelShuffle(scale)
        self.act: nn.Module = nn.ReLU(inplace=True) if activation == "relu" else nn.Tanh()
        self._init_weights()

    def _init_weights(self) -> None:
        nonlin = "relu" if self.activation_name == "relu" else "tanh"
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity=nonlin)
        nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity=nonlin)
        nn.init.zeros_(self.conv2.bias)
        nn.init.normal_(self.subpixel_conv.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.subpixel_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample low-resolution tensor ``(N, C, H, W)`` to ``(N, C, H*scale, W*scale)``."""
        self.validate_input(x)
        feat = self.act(self.conv1(x))
        mapped = self.act(self.conv2(feat))
        out = self.pixel_shuffle(self.subpixel_conv(mapped))
        if self.residual_learning:
            base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
            out = out + base
        return out

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "feature_channels": self.feature_channels,
                "mapping_channels": self.mapping_channels,
                "activation": self.activation_name,
                "residual_learning": self.residual_learning,
            }
        )
        return cfg
