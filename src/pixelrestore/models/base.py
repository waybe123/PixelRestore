"""Base class and shared metadata utilities for PixelRestore neural models."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class BaseRestorationModel(nn.Module):
    """Abstract base class for PixelRestore image restoration neural networks."""

    architecture_name: str = "base"
    architecture_version: str = "1.0.0"
    task_type: str = "restoration"
    expects_upsampled_input: bool = False

    def __init__(self, in_channels: int = 3, scale: int = 1) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.scale = int(scale)

    def get_config(self) -> dict[str, Any]:
        """Return architecture hyperparameters needed to reconstruct the model."""
        return {
            "architecture": self.architecture_name,
            "architecture_version": self.architecture_version,
            "task": self.task_type,
            "in_channels": self.in_channels,
            "scale": self.scale,
        }

    def parameter_count(self, trainable_only: bool = False) -> int:
        """Return exact model parameter count."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def parameter_size_mb(self) -> float:
        """Estimate FP32 parameter memory footprint in megabytes."""
        total_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        return round(total_bytes / (1024 * 1024), 4)

    def validate_input(self, x: torch.Tensor) -> None:
        """Validate 4D NCHW input tensor shape and channel count."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D NCHW tensor, got shape {tuple(x.shape)}.")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"{self.__class__.__name__} expects {self.in_channels} channels, "
                f"got {x.shape[1]}."
            )
