"""Image quality evaluation metrics and explicit evaluation protocol management."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from pixelrestore.exceptions import ConfigurationError, ImageValidationError

EvalColorSpace = Literal["RGB", "Y"]


@dataclass(frozen=True)
class EvaluationProtocol:
    """Explicit evaluation parameters ensuring fair metric comparisons."""

    color_space: EvalColorSpace = "RGB"
    data_range: float = 1.0
    border_crop: int = 0
    scale: int = 1
    alignment: str = "center_or_topleft_crop"

    def signature(self) -> tuple[Any, ...]:
        """Return tuple identifying protocol compatibility."""
        return (self.color_space, self.data_range, self.border_crop, self.scale)

    def to_dict(self) -> dict[str, Any]:
        """Convert protocol to JSON-compatible dictionary."""
        return asdict(self)


def _rgb_to_y(image: np.ndarray) -> np.ndarray:
    """Convert ``[0, 1]`` RGB array ``(H, W, 3)`` to BT.601 luminance ``Y`` in ``[0, 1]``."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    y = (16.0 + 65.481 * r + 128.553 * g + 24.966 * b) / 255.0
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def align_pair(
    pred: np.ndarray,
    target: np.ndarray,
    border_crop: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Align ``pred`` and ``target`` to common spatial shape and crop borders."""
    p = np.asarray(pred, dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    if p.ndim == 2:
        p = p[:, :, np.newaxis]
    if t.ndim == 2:
        t = t[:, :, np.newaxis]
    if p.shape[2] != t.shape[2]:
        raise ImageValidationError(
            f"Channel mismatch between prediction ({p.shape[2]}) and target ({t.shape[2]})."
        )
    h = min(p.shape[0], t.shape[0])
    w = min(p.shape[1], t.shape[1])
    p = p[:h, :w]
    t = t[:h, :w]
    if border_crop > 0:
        if h <= 2 * border_crop or w <= 2 * border_crop:
            raise ConfigurationError(
                f"border_crop={border_crop} is too large for image shape {(h, w)}."
            )
        p = p[border_crop:-border_crop, border_crop:-border_crop]
        t = t[border_crop:-border_crop, border_crop:-border_crop]
    return np.clip(p, 0.0, 1.0), np.clip(t, 0.0, 1.0)


def compute_mse(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute Mean Squared Error between aligned arrays in ``[0, 1]``."""
    return float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))


def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute Mean Absolute Error between aligned arrays in ``[0, 1]``."""
    return float(np.mean(np.abs(pred.astype(np.float64) - target.astype(np.float64))))


def compute_psnr(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
) -> float:
    """Compute PSNR (dB) on float arrays; returns 100.0 dB for exact zero-error match."""
    mse = compute_mse(pred, target)
    if mse <= 1e-14:
        return 100.0
    return float(peak_signal_noise_ratio(target, pred, data_range=data_range))


def compute_ssim(
    pred: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
) -> float:
    """Compute SSIM across spatial dimensions (with channel axis for multi-channel)."""
    p = pred[:, :, 0] if (pred.ndim == 3 and pred.shape[2] == 1) else pred
    t = target[:, :, 0] if (target.ndim == 3 and target.shape[2] == 1) else target
    min_side = min(p.shape[0], p.shape[1])
    win_size = min(7, min_side if min_side % 2 == 1 else max(3, min_side - 1))
    channel_axis = -1 if p.ndim == 3 else None
    return float(
        structural_similarity(
            t,
            p,
            data_range=data_range,
            win_size=win_size,
            channel_axis=channel_axis,
        )
    )


def compute_diagnostic_indicators(
    restored: np.ndarray,
    reference: np.ndarray | None = None,
    input_image: np.ndarray | None = None,
) -> dict[str, float | str]:
    """Compute heuristic quality & artifact indicators.

    Note:
        No-reference indicators (sharpness, noise residual, blocking) are diagnostic
        signals only and must not be interpreted as ground-truth restoration accuracy.
    """
    r_y = _rgb_to_y(restored)
    lap_r = cv2.Laplacian(r_y, cv2.CV_32F, ksize=3)
    sharpness_r = float(np.var(lap_r))

    # JPEG 8x8 blocking indicator: ratio of boundary gradients (multiple of 8) vs interior gradients
    h, w = r_y.shape
    dx = np.abs(np.diff(r_y, axis=1))
    if w >= 16:
        boundary_cols = [c - 1 for c in range(8, w, 8)]
        interior_mask = np.ones(w - 1, dtype=bool)
        interior_mask[boundary_cols] = False
        b_mean = float(np.mean(dx[:, boundary_cols])) if boundary_cols else 0.0
        i_mean = float(np.mean(dx[:, interior_mask])) if np.any(interior_mask) else 1e-6
        blocking_ratio = b_mean / max(i_mean, 1e-6)
    else:
        blocking_ratio = 1.0

    # Ringing indicator: high-frequency overshoot energy around strong edges
    gx = cv2.Sobel(r_y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(r_y, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    edge_thresh = float(np.percentile(grad_mag, 90)) if grad_mag.size > 0 else 0.0
    near_edge = cv2.dilate((grad_mag > edge_thresh).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ringing_indicator = float(np.mean(np.abs(lap_r[near_edge]))) if np.any(near_edge) else 0.0

    out: dict[str, float | str] = {
        "sharpness_laplacian_var": round(sharpness_r, 6),
        "jpeg_blocking_ratio": round(blocking_ratio, 6),
        "ringing_edge_activity": round(ringing_indicator, 6),
        "diagnostic_disclaimer": (
            "No-reference indicators reflect signal statistics only, not ground-truth accuracy."
        ),
    }

    if input_image is not None and input_image.shape[:2] == restored.shape[:2]:
        in_y = _rgb_to_y(input_image)
        residual = restored - input_image
        out["residual_mean"] = round(float(np.mean(residual)), 6)
        out["residual_std"] = round(float(np.std(residual)), 6)
        lap_in = float(np.var(cv2.Laplacian(in_y, cv2.CV_32F, ksize=3)))
        out["sharpness_change_ratio"] = round(sharpness_r / max(lap_in, 1e-8), 6)

    if reference is not None:
        p_al, t_al = align_pair(restored, reference)
        ref_y = _rgb_to_y(t_al)
        res_y = _rgb_to_y(p_al)
        # Edge preservation via correlation of Sobel gradient magnitudes
        rgx = cv2.Sobel(res_y, cv2.CV_32F, 1, 0, ksize=3)
        rgy = cv2.Sobel(res_y, cv2.CV_32F, 0, 1, ksize=3)
        tgx = cv2.Sobel(ref_y, cv2.CV_32F, 1, 0, ksize=3)
        tgy = cv2.Sobel(ref_y, cv2.CV_32F, 0, 1, ksize=3)
        rm = np.sqrt(rgx * rgx + rgy * rgy).ravel()
        tm = np.sqrt(tgx * tgx + tgy * tgy).ravel()
        denom = float(np.linalg.norm(rm) * np.linalg.norm(tm))
        edge_corr = float(np.dot(rm, tm) / denom) if denom > 1e-12 else 1.0
        out["edge_preservation"] = round(edge_corr, 6)
        if p_al.shape[2] == 3:
            color_diff = float(np.mean(np.linalg.norm(p_al - t_al, axis=2)))
            out["mean_color_l2_diff"] = round(color_diff, 6)

    return out


class QualityEvaluator:
    """Protocol-locked image quality evaluator supporting PSNR, SSIM, MAE, MSE, and optional LPIPS."""

    def __init__(
        self,
        protocol: EvaluationProtocol | None = None,
        use_lpips: bool = False,
    ) -> None:
        self.protocol = protocol or EvaluationProtocol()
        self.use_lpips = bool(use_lpips)
        self._lpips_fn: Any = None
        if self.use_lpips:
            try:
                import lpips  # type: ignore[import-not-found]

                self._lpips_fn = lpips.LPIPS(net="alex")
            except ImportError:
                self.use_lpips = False

    def evaluate(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        input_image: np.ndarray | None = None,
        include_diagnostics: bool = True,
    ) -> dict[str, Any]:
        """Evaluate ``pred`` against ground-truth ``target`` under ``self.protocol``."""
        p_aligned, t_aligned = align_pair(pred, target, border_crop=self.protocol.border_crop)

        if self.protocol.color_space == "Y":
            p_eval = _rgb_to_y(p_aligned)[:, :, np.newaxis]
            t_eval = _rgb_to_y(t_aligned)[:, :, np.newaxis]
        else:
            p_eval = p_aligned
            t_eval = t_aligned

        metrics: dict[str, Any] = {
            "psnr_db": round(compute_psnr(p_eval, t_eval, data_range=self.protocol.data_range), 4),
            "ssim": round(compute_ssim(p_eval, t_eval, data_range=self.protocol.data_range), 6),
            "mae": round(compute_mae(p_eval, t_eval), 6),
            "mse": round(compute_mse(p_eval, t_eval), 8),
            "protocol": self.protocol.to_dict(),
        }

        if self._lpips_fn is not None and p_aligned.shape[2] == 3:
            import torch

            tp = torch.from_numpy(p_aligned.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0
            tt = torch.from_numpy(t_aligned.transpose(2, 0, 1)).unsqueeze(0) * 2.0 - 1.0
            with torch.no_grad():
                metrics["lpips"] = round(float(self._lpips_fn(tp, tt).item()), 6)

        if include_diagnostics:
            metrics["diagnostics"] = compute_diagnostic_indicators(
                restored=p_aligned,
                reference=t_aligned,
                input_image=input_image,
            )

        return metrics

    @staticmethod
    def assert_compatible_protocols(a: EvaluationProtocol, b: EvaluationProtocol) -> None:
        """Raise an error if results from incompatible protocols are compared directly."""
        if a.signature() != b.signature():
            raise ConfigurationError(
                f"Cannot compare metrics across mismatched protocols: {a.to_dict()} vs {b.to_dict()}."
            )
