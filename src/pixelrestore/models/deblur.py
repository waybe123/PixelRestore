"""Lightweight residual neural network for Gaussian and synthetic motion deblurring."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from pixelrestore.exceptions import ConfigurationError
from pixelrestore.models.base import BaseRestorationModel


class MultiScaleResidualBlock(nn.Module):
    """Dual-branch residual block with standard and dilated convolutions."""

    def __init__(self, channels: int, dilation: int = 2) -> None:
        super().__init__()
        self.branch_local = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.branch_context = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.fuse = nn.Conv2d(channels * 2, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.branch_local(x)
        context = self.branch_context(x)
        fused = self.fuse(torch.cat([local, context], dim=1))
        return x + fused * 0.25


class DeblurringNetwork(BaseRestorationModel):
    """Lightweight residual deblurring CNN with configurable receptive field.

    Targets synthetic Gaussian blur and linear motion blur. Does not guarantee
    restoration of arbitrary real-world spatially varying or severe camera-shake blur.
    """

    architecture_name = "deblur_net"
    architecture_version = "1.0.0"
    task_type = "deblurring"
    expects_upsampled_input = False

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 48,
        num_blocks: int = 5,
        multiscale: bool = True,
        dilation: int = 2,
    ) -> None:
        if in_channels not in (1, 3):
            raise ConfigurationError(f"in_channels must be 1 or 3; got {in_channels}.")
        if num_blocks < 1:
            raise ConfigurationError("num_blocks must be >= 1.")

        super().__init__(in_channels=in_channels, scale=1)
        self.channels = int(channels)
        self.num_blocks = int(num_blocks)
        self.multiscale = bool(multiscale)
        self.dilation = int(dilation)

        self.head = nn.Sequential(
            nn.Conv2d(in_channels, self.channels, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )
        blocks: list[nn.Module] = []
        for idx in range(self.num_blocks):
            if self.multiscale:
                d = self.dilation if idx % 2 == 1 else max(1, self.dilation // 2)
                blocks.append(MultiScaleResidualBlock(self.channels, dilation=max(1, d)))
            else:
                blocks.append(
                    nn.Sequential(
                        nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
                    )
                )
        self.body = nn.ModuleList(blocks)
        self.tail = nn.Conv2d(self.channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return deblurred image via residual reconstruction ``x + delta``."""
        self.validate_input(x)
        feat = self.head(x)
        for block in self.body:
            if self.multiscale:
                feat = block(feat)
            else:
                feat = feat + block(feat) * 0.25
        return x + self.tail(feat)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "channels": self.channels,
                "num_blocks": self.num_blocks,
                "multiscale": self.multiscale,
                "dilation": self.dilation,
            }
        )
        return cfg
