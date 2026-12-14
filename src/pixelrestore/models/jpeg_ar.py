"""Lightweight residual CNN for JPEG compression artifact reduction."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from pixelrestore.exceptions import ConfigurationError
from pixelrestore.models.base import BaseRestorationModel


class JPEGArtifactNetwork(BaseRestorationModel):
    """Compact residual CNN targeting JPEG blocking and ringing artifacts."""

    architecture_name = "jpeg_ar"
    architecture_version = "1.0.0"
    task_type = "jpeg"
    expects_upsampled_input = False

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 32,
        depth: int = 6,
    ) -> None:
        if in_channels not in (1, 3):
            raise ConfigurationError(f"in_channels must be 1 or 3; got {in_channels}.")
        if depth < 3:
            raise ConfigurationError("depth must be >= 3.")

        super().__init__(in_channels=in_channels, scale=1)
        self.channels = int(channels)
        self.depth = int(depth)

        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, self.channels, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        ]
        for _ in range(self.depth - 2):
            layers.extend(
                [
                    nn.Conv2d(self.channels, self.channels, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.append(nn.Conv2d(self.channels, in_channels, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict artifact correction residual and add to compressed input."""
        self.validate_input(x)
        return x + self.net(x)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"channels": self.channels, "depth": self.depth})
        return cfg
