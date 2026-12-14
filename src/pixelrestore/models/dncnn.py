"""DnCNN-style residual denoising neural network."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from pixelrestore.exceptions import ConfigurationError
from pixelrestore.models.base import BaseRestorationModel


class DnCNN(BaseRestorationModel):
    """DnCNN-style residual noise prediction network (Zhang et al., 2017).

    Predicts the additive noise residual ``n_hat`` and returns the denoised
    estimate ``x - n_hat``.
    """

    architecture_name = "dncnn"
    architecture_version = "1.0.0"
    task_type = "denoising"
    expects_upsampled_input = False

    def __init__(
        self,
        in_channels: int = 3,
        depth: int = 12,
        channels: int = 64,
        use_batchnorm: bool = True,
    ) -> None:
        if in_channels not in (1, 3):
            raise ConfigurationError(f"in_channels must be 1 or 3; got {in_channels}.")
        if depth < 3:
            raise ConfigurationError("DnCNN depth must be >= 3.")

        super().__init__(in_channels=in_channels, scale=1)
        self.depth = int(depth)
        self.channels = int(channels)
        self.use_batchnorm = bool(use_batchnorm)

        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, self.channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(self.depth - 2):
            layers.append(
                nn.Conv2d(
                    self.channels,
                    self.channels,
                    kernel_size=3,
                    padding=1,
                    bias=not self.use_batchnorm,
                )
            )
            if self.use_batchnorm:
                layers.append(nn.BatchNorm2d(self.channels, eps=1e-4, momentum=0.95))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(self.channels, in_channels, kernel_size=3, padding=1, bias=False))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def predict_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the residual noise map for input tensor ``x``."""
        self.validate_input(x)
        return self.net(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return denoised image ``x - predict_noise(x)``."""
        noise_residual = self.predict_noise(x)
        return x - noise_residual

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "depth": self.depth,
                "channels": self.channels,
                "use_batchnorm": self.use_batchnorm,
            }
        )
        return cfg
