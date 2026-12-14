"""EDSR-inspired lightweight residual super-resolution network."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from pixelrestore.exceptions import ConfigurationError
from pixelrestore.models.base import BaseRestorationModel


class ResidualBlock(nn.Module):
    """BatchNorm-free residual block with optional residual scaling."""

    def __init__(self, channels: int, kernel_size: int = 3, res_scale: float = 0.2) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=pad)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=pad)
        self.res_scale = float(res_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv2(self.relu(self.conv1(x)))
        return x + residual * self.res_scale


class ResidualSRNetwork(BaseRestorationModel):
    """EDSR-inspired lightweight residual super-resolution network.

    This is a compact, 6 GB VRAM-friendly EDSR-inspired architecture (not full EDSR
    with 32 blocks / 256 channels). It combines initial convolution, configurable
    residual blocks with local skip connections, global feature aggregation,
    PixelShuffle sub-pixel upsampling, and reconstruction.
    """

    architecture_name = "residual_sr"
    architecture_version = "1.0.0"
    task_type = "super-resolution"
    expects_upsampled_input = False

    def __init__(
        self,
        in_channels: int = 3,
        scale: int = 2,
        channels: int = 48,
        num_blocks: int = 6,
        res_scale: float = 0.2,
    ) -> None:
        if scale not in (2, 3, 4):
            raise ConfigurationError(f"ResidualSRNetwork scale must be 2, 3, or 4; got {scale}.")
        if in_channels not in (1, 3):
            raise ConfigurationError(f"in_channels must be 1 or 3; got {in_channels}.")
        if num_blocks < 1:
            raise ConfigurationError("num_blocks must be >= 1.")

        super().__init__(in_channels=in_channels, scale=scale)
        self.channels = int(channels)
        self.num_blocks = int(num_blocks)
        self.res_scale = float(res_scale)

        self.head = nn.Conv2d(in_channels, self.channels, kernel_size=3, padding=1)
        self.body = nn.Sequential(
            *[ResidualBlock(self.channels, res_scale=self.res_scale) for _ in range(self.num_blocks)]
        )
        self.body_agg = nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1)

        upsample_layers: list[nn.Module] = []
        if scale in (2, 3):
            upsample_layers.extend(
                [
                    nn.Conv2d(self.channels, self.channels * (scale * scale), kernel_size=3, padding=1),
                    nn.PixelShuffle(scale),
                    nn.ReLU(inplace=True),
                ]
            )
        elif scale == 4:
            for _ in range(2):
                upsample_layers.extend(
                    [
                        nn.Conv2d(self.channels, self.channels * 4, kernel_size=3, padding=1),
                        nn.PixelShuffle(2),
                        nn.ReLU(inplace=True),
                    ]
                )
        self.upsample = nn.Sequential(*upsample_layers)
        self.tail = nn.Conv2d(self.channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample low-resolution tensor ``(N, C, H, W)`` by ``self.scale``."""
        self.validate_input(x)
        head_feat = self.head(x)
        res = self.body_agg(self.body(head_feat))
        agg = head_feat + res
        up = self.upsample(agg)
        out = self.tail(up)
        bicubic = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return out + bicubic

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "channels": self.channels,
                "num_blocks": self.num_blocks,
                "res_scale": self.res_scale,
                "design_note": "EDSR-inspired lightweight residual network",
            }
        )
        return cfg
