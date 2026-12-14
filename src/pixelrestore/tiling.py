"""Memory-efficient tiled inference engine with overlap feathering and seam analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pixelrestore.exceptions import ConfigurationError
from pixelrestore.hardware import oom_safe_execute, recommend_tile_size, select_device
from pixelrestore.io import image_to_tensor, tensor_to_image
from pixelrestore.models.base import BaseRestorationModel


@dataclass(frozen=True)
class TiledInferenceReport:
    """Summary of tile grid geometry and execution parameters."""

    tile_size: int
    overlap: int
    num_tiles: int
    input_shape: tuple[int, int, int]
    output_shape: tuple[int, int, int]
    scale: int


def _feather_weight_2d(height: int, width: int, overlap: int, scale: int) -> torch.Tensor:
    """Create a smooth 2D raised-cosine blending mask to suppress tile seams."""
    out_h = height * scale
    out_w = width * scale
    ov = overlap * scale

    wy = torch.ones(out_h, dtype=torch.float32)
    wx = torch.ones(out_w, dtype=torch.float32)

    if ov > 1:
        ramp_len = min(ov, out_h // 2)
        if ramp_len > 0:
            ramp = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.05, 1.0, ramp_len)))
            wy[:ramp_len] = ramp
            wy[-ramp_len:] = torch.flip(ramp, dims=[0])
        ramp_len_x = min(ov, out_w // 2)
        if ramp_len_x > 0:
            ramp_x = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.05, 1.0, ramp_len_x)))
            wx[:ramp_len_x] = ramp_x
            wx[-ramp_len_x:] = torch.flip(ramp_x, dims=[0])

    return torch.outer(wy, wx).unsqueeze(0).unsqueeze(0)


def measure_tile_seam_diff(
    tiled_image: np.ndarray,
    full_image: np.ndarray,
    tile_size: int,
    overlap: int,
    scale: int = 1,
) -> dict[str, float]:
    """Measure global and tile-boundary MAE/max diff between full and tiled outputs."""
    t = np.asarray(tiled_image, dtype=np.float32)
    f = np.asarray(full_image, dtype=np.float32)
    h = min(t.shape[0], f.shape[0])
    w = min(t.shape[1], f.shape[1])
    diff = np.abs(t[:h, :w] - f[:h, :w])

    stride = max(1, (tile_size - overlap) * scale)
    boundary_diffs: list[np.ndarray] = []
    for y in range(stride, h, stride):
        y0, y1 = max(0, y - 2), min(h, y + 2)
        boundary_diffs.append(diff[y0:y1, :, :])
    for x in range(stride, w, stride):
        x0, x1 = max(0, x - 2), min(w, x + 2)
        boundary_diffs.append(diff[:, x0:x1, :])

    if boundary_diffs:
        b_vals = np.concatenate([b.ravel() for b in boundary_diffs])
        boundary_mae = float(np.mean(b_vals))
        boundary_max = float(np.max(b_vals))
    else:
        boundary_mae = float(np.mean(diff))
        boundary_max = float(np.max(diff))

    return {
        "global_mae": round(float(np.mean(diff)), 7),
        "global_max_abs_diff": round(float(np.max(diff)), 7),
        "boundary_mae": round(boundary_mae, 7),
        "boundary_max_abs_diff": round(boundary_max, 7),
    }


class TiledInference:
    """Memory-bounded tiled neural inference with boundary padding and overlap blending."""

    def __init__(
        self,
        tile_size: int | None = None,
        overlap: int = 24,
        device: str = "auto",
        use_amp: bool = False,
        pad_mode: str = "reflect",
    ) -> None:
        if tile_size is not None and tile_size < 16:
            raise ConfigurationError("tile_size must be >= 16.")
        if overlap < 0:
            raise ConfigurationError("overlap must be >= 0.")
        if tile_size is not None and overlap >= tile_size:
            raise ConfigurationError("overlap must be smaller than tile_size.")
        self.tile_size = tile_size
        self.overlap = int(overlap)
        self.device = select_device(device)
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.pad_mode = pad_mode

    def _run_model_tensor(self, model: BaseRestorationModel, x: torch.Tensor) -> torch.Tensor:
        if getattr(model, "expects_upsampled_input", False) and model.scale > 1:
            x = F.interpolate(x, scale_factor=model.scale, mode="bicubic", align_corners=False)
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                return model(x).float().clamp(0.0, 1.0)

    def run_tensor(
        self,
        model: BaseRestorationModel,
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, TiledInferenceReport]:
        """Run tiled inference on a ``(1, C, H, W)`` tensor in ``[0, 1]``."""
        if tensor.ndim != 4 or tensor.shape[0] != 1:
            raise ConfigurationError(
                f"TiledInference expects (1, C, H, W) tensor; got {tuple(tensor.shape)}."
            )
        model.eval()
        model.to(self.device)
        _, c, h, w = tensor.shape
        scale = int(getattr(model, "scale", 1))

        if self.tile_size is None:
            rec_tile, rec_ov = recommend_tile_size(w, h, scale=scale, device=self.device)
            tile_size = max(16, rec_tile)
            overlap = min(self.overlap, max(4, tile_size // 4)) if self.overlap else rec_ov
        else:
            tile_size = int(self.tile_size)
            overlap = int(self.overlap)

        if h <= tile_size and w <= tile_size:
            def _direct() -> torch.Tensor:
                return self._run_model_tensor(model, tensor.to(self.device)).cpu()

            out = oom_safe_execute(
                _direct,
                fallback_fn=lambda: self._run_tiled_grid(
                    model, tensor, max(32, tile_size // 2), min(overlap, 16), scale
                )[0],
                device=self.device,
            )
            report = TiledInferenceReport(
                tile_size=tile_size,
                overlap=overlap,
                num_tiles=1,
                input_shape=(h, w, c),
                output_shape=(out.shape[2], out.shape[3], c),
                scale=scale,
            )
            return out, report

        def _tiled() -> tuple[torch.Tensor, int]:
            return self._run_tiled_grid(model, tensor, tile_size, overlap, scale)

        def _smaller_tiled() -> tuple[torch.Tensor, int]:
            smaller = max(32, tile_size // 2)
            return self._run_tiled_grid(model, tensor, smaller, min(overlap, smaller // 4), scale)

        out, num_tiles = oom_safe_execute(_tiled, fallback_fn=_smaller_tiled, device=self.device)
        report = TiledInferenceReport(
            tile_size=tile_size,
            overlap=overlap,
            num_tiles=num_tiles,
            input_shape=(h, w, c),
            output_shape=(out.shape[2], out.shape[3], c),
            scale=scale,
        )
        return out, report

    def _run_tiled_grid(
        self,
        model: BaseRestorationModel,
        tensor: torch.Tensor,
        tile_size: int,
        overlap: int,
        scale: int,
    ) -> tuple[torch.Tensor, int]:
        _, c, h, w = tensor.shape
        # Pad tiny edges if image is smaller than tile_size on one axis
        pad_bottom = max(0, min(tile_size, max(h, 8)) - h)
        pad_right = max(0, min(tile_size, max(w, 8)) - w)
        mode = self.pad_mode if (h > 1 and w > 1) else "replicate"
        if mode == "reflect" and (pad_bottom >= h or pad_right >= w):
            mode = "replicate"
        padded = F.pad(tensor, (0, pad_right, 0, pad_bottom), mode=mode)
        _, _, ph, pw = padded.shape

        stride = max(1, tile_size - overlap)
        ys = list(range(0, max(1, ph - tile_size + 1), stride))
        if ys[-1] + tile_size < ph:
            ys.append(max(0, ph - tile_size))
        xs = list(range(0, max(1, pw - tile_size + 1), stride))
        if xs[-1] + tile_size < pw:
            xs.append(max(0, pw - tile_size))

        out_h, out_w = ph * scale, pw * scale
        acc = torch.zeros((1, c, out_h, out_w), dtype=torch.float32)
        weight_acc = torch.zeros((1, 1, out_h, out_w), dtype=torch.float32)
        num_tiles = 0

        for y0 in ys:
            y1 = min(ph, y0 + tile_size)
            for x0 in xs:
                x1 = min(pw, x0 + tile_size)
                tile = padded[:, :, y0:y1, x0:x1].to(self.device)
                pred_tile = self._run_model_tensor(model, tile).cpu()
                mask = _feather_weight_2d(y1 - y0, x1 - x0, overlap=overlap, scale=scale)
                oy0, oy1 = y0 * scale, y1 * scale
                ox0, ox1 = x0 * scale, x1 * scale
                acc[:, :, oy0:oy1, ox0:ox1] += pred_tile * mask
                weight_acc[:, :, oy0:oy1, ox0:ox1] += mask
                num_tiles += 1

        merged = acc / weight_acc.clamp(min=1e-8)
        return merged[:, :, : h * scale, : w * scale].clamp(0.0, 1.0), num_tiles

    def run_image(
        self,
        model: BaseRestorationModel,
        image: np.ndarray,
    ) -> tuple[np.ndarray, TiledInferenceReport]:
        """Run tiled inference on a ``(H, W, C)`` float32 ``[0, 1]`` NumPy image."""
        tensor = image_to_tensor(image, add_batch=True)
        out_tensor, report = self.run_tensor(model, tensor)
        return tensor_to_image(out_tensor), report


def full_image_inference(
    model: BaseRestorationModel,
    image: np.ndarray,
    device: str = "auto",
    use_amp: bool = False,
) -> np.ndarray:
    """Run single-pass full-image inference (for comparison with tiled inference)."""
    resolved = select_device(device)
    model.eval()
    model.to(resolved)
    t = image_to_tensor(image, add_batch=True).to(resolved)
    if getattr(model, "expects_upsampled_input", False) and model.scale > 1:
        t = F.interpolate(t, scale_factor=model.scale, mode="bicubic", align_corners=False)
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(use_amp and resolved.type == "cuda")):
            out = model(t).float().clamp(0.0, 1.0)
    return tensor_to_image(out)


def infer_any(
    model: BaseRestorationModel,
    image: np.ndarray,
    tiled: bool = False,
    tile_size: int | None = None,
    overlap: int = 24,
    device: str = "auto",
    use_amp: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dispatch either full-image or tiled inference with execution metadata."""
    if tiled:
        engine = TiledInference(
            tile_size=tile_size, overlap=overlap, device=device, use_amp=use_amp
        )
        out, report = engine.run_image(model, image)
        return out, {"mode": "tiled", "tile_report": report.__dict__}
    out = full_image_inference(model, image, device=device, use_amp=use_amp)
    return out, {"mode": "full_image"}
