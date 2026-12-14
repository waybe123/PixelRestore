"""Loss function engine for image restoration neural networks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from pixelrestore.exceptions import ConfigurationError


class CharbonnierLoss(nn.Module):
    """Differentiable smooth L1-like Charbonnier loss: ``mean(sqrt((x - y)^2 + eps^2))``."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        if eps <= 0:
            raise ConfigurationError("eps must be positive.")
        self.eps_sq = float(eps) ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps_sq))


class GradientConsistencyLoss(nn.Module):
    """L1 loss on finite-difference horizontal and vertical image gradients."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        tgt_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        tgt_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
        loss_x = F.l1_loss(pred_dx, tgt_dx) if pred_dx.numel() > 0 else pred.new_tensor(0.0)
        loss_y = F.l1_loss(pred_dy, tgt_dy) if pred_dy.numel() > 0 else pred.new_tensor(0.0)
        return 0.5 * (loss_x + loss_y)


class SSIMLoss(nn.Module):
    """Structural Similarity loss ``1 - SSIM(pred, target)`` for tensors in ``[0, 1]``."""

    def __init__(self, window_size: int = 11, data_range: float = 1.0) -> None:
        super().__init__()
        if window_size < 3 or window_size % 2 == 0:
            raise ConfigurationError("window_size must be an odd integer >= 3.")
        self.window_size = int(window_size)
        self.data_range = float(data_range)
        self.register_buffer("_kernel_1d", self._make_gaussian_1d(self.window_size, 1.5))

    @staticmethod
    def _make_gaussian_1d(size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
        g = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
        return g / g.sum()

    def _window(self, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        k1d = self._kernel_1d.to(device=device, dtype=dtype)
        k2d = torch.outer(k1d, k1d)
        return k2d.view(1, 1, self.window_size, self.window_size).repeat(channels, 1, 1, 1)

    def compute_ssim(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        channels = pred.shape[1]
        h, w = pred.shape[-2:]
        if h < self.window_size or w < self.window_size:
            # Fallback to global SSIM statistics on tiny patches
            mu_x = pred.mean(dim=(-2, -1), keepdim=True)
            mu_y = target.mean(dim=(-2, -1), keepdim=True)
            sigma_x = ((pred - mu_x) ** 2).mean(dim=(-2, -1), keepdim=True)
            sigma_y = ((target - mu_y) ** 2).mean(dim=(-2, -1), keepdim=True)
            sigma_xy = ((pred - mu_x) * (target - mu_y)).mean(dim=(-2, -1), keepdim=True)
        else:
            win = self._window(channels, pred.device, pred.dtype)
            pad = self.window_size // 2
            mu_x = F.conv2d(pred, win, padding=pad, groups=channels)
            mu_y = F.conv2d(target, win, padding=pad, groups=channels)
            sigma_x = F.conv2d(pred * pred, win, padding=pad, groups=channels) - mu_x * mu_x
            sigma_y = F.conv2d(target * target, win, padding=pad, groups=channels) - mu_y * mu_y
            sigma_xy = F.conv2d(pred * target, win, padding=pad, groups=channels) - mu_x * mu_y

        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
        ssim_map = num / den.clamp(min=1e-12)
        return ssim_map.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - self.compute_ssim(pred, target)


class CombinedRestorationLoss(nn.Module):
    """Weighted combination of pixel, structural, gradient, and optional perceptual losses."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        mse_weight: float = 0.0,
        charbonnier_weight: float = 0.0,
        ssim_weight: float = 0.0,
        gradient_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.mse_weight = float(mse_weight)
        self.charbonnier_weight = float(charbonnier_weight)
        self.ssim_weight = float(ssim_weight)
        self.gradient_weight = float(gradient_weight)

        self.l1 = nn.L1Loss()
        self.mse = nn.MSELoss()
        self.charbonnier = CharbonnierLoss()
        self.ssim = SSIMLoss()
        self.gradient = GradientConsistencyLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = pred.new_tensor(0.0)
        if self.l1_weight > 0:
            total = total + self.l1_weight * self.l1(pred, target)
        if self.mse_weight > 0:
            total = total + self.mse_weight * self.mse(pred, target)
        if self.charbonnier_weight > 0:
            total = total + self.charbonnier_weight * self.charbonnier(pred, target)
        if self.ssim_weight > 0:
            total = total + self.ssim_weight * self.ssim(pred, target)
        if self.gradient_weight > 0:
            total = total + self.gradient_weight * self.gradient(pred, target)
        return total


def build_loss(name: str = "l1") -> nn.Module:
    """Create a restoration loss function from a canonical name."""
    key = name.strip().lower()
    if key == "l1":
        return nn.L1Loss()
    if key == "mse":
        return nn.MSELoss()
    if key == "charbonnier":
        return CharbonnierLoss()
    if key == "ssim":
        return SSIMLoss()
    if key == "gradient":
        return GradientConsistencyLoss()
    if key in ("l1+ssim", "hybrid"):
        return CombinedRestorationLoss(l1_weight=0.85, ssim_weight=0.15, gradient_weight=0.05)
    if key in ("charbonnier+grad", "charbonnier_grad"):
        return CombinedRestorationLoss(l1_weight=0.0, charbonnier_weight=1.0, gradient_weight=0.1)
    raise ConfigurationError(f"Unsupported loss function {name!r}.")
