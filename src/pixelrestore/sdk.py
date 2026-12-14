"""High-level public SDK wrappers for super-resolution, denoising, and deblurring."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pixelrestore.exceptions import ConfigurationError
from pixelrestore.hardware import detect_hardware, unload_model
from pixelrestore.io import ColorMode, load_image, save_image
from pixelrestore.models import BaseRestorationModel, build_model
from pixelrestore.serialization import load_model
from pixelrestore.tiling import infer_any


@dataclass
class RestorationResult:
    """Container returned by ``SuperResolution.restore``, ``ImageDenoiser.restore``, etc."""

    image: np.ndarray
    source_path: str | None = None
    elapsed_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(
        self,
        output_path: str | Path,
        allow_overwrite_source: bool = False,
        quality: int = 95,
    ) -> Path:
        """Save the restored image safely without silently overwriting source files."""
        sources = [self.source_path] if self.source_path else None
        return save_image(
            self.image,
            output_path,
            source_paths=sources,
            allow_overwrite_source=allow_overwrite_source,
            quality=quality,
        )


class _BaseTaskRestorer:
    """Shared restoration execution logic for high-level SDK classes."""

    def __init__(
        self,
        architecture: str,
        scale: int = 1,
        in_channels: int = 3,
        device: str = "auto",
        tiled: bool = True,
        tile_size: int | None = None,
        overlap: int = 24,
        use_amp: bool = False,
        **model_kwargs: Any,
    ) -> None:
        self.architecture = architecture
        self.scale = int(scale)
        self.in_channels = int(in_channels)
        self.device = device
        self.tiled = tiled
        self.tile_size = tile_size
        self.overlap = overlap
        self.use_amp = use_amp
        self.model: BaseRestorationModel = build_model(
            architecture,
            in_channels=self.in_channels,
            scale=self.scale,
            **model_kwargs,
        )
        self.manifest: dict[str, Any] = {}

    def load(self, weights_path: str | Path, verify_checksum: bool = True) -> _BaseTaskRestorer:
        """Load verified ``.safetensors`` model weights and manifest."""
        model, manifest = load_model(
            weights_path,
            device="cpu",
            verify_checksum=verify_checksum,
        )
        self.model = model
        self.manifest = manifest
        self.architecture = model.architecture_name
        self.scale = model.scale
        self.in_channels = model.in_channels
        return self

    def restore(
        self,
        source: str | Path | np.ndarray,
        tiled: bool | None = None,
        tile_size: int | None = None,
        overlap: int | None = None,
    ) -> RestorationResult:
        """Restore an image file path or ``(H, W, C)`` float32 ``[0, 1]`` NumPy array."""
        source_path: str | None = None
        color_mode: ColorMode = "L" if self.in_channels == 1 else "RGB"
        if isinstance(source, (str, Path)):
            source_path = str(source)
            img = load_image(source, color_mode=color_mode)
        else:
            img = np.clip(np.asarray(source, dtype=np.float32), 0.0, 1.0)
            if img.ndim == 2:
                img = img[:, :, np.newaxis]

        t0 = time.perf_counter()
        out, exec_meta = infer_any(
            self.model,
            img,
            tiled=self.tiled if tiled is None else tiled,
            tile_size=self.tile_size if tile_size is None else tile_size,
            overlap=self.overlap if overlap is None else overlap,
            device=self.device,
            use_amp=self.use_amp,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        meta: dict[str, Any] = {
            "architecture": self.architecture,
            "scale": self.scale,
            "input_shape": list(img.shape),
            "output_shape": list(out.shape),
            "hardware_profile": detect_hardware(self.device).profile_name,
            **exec_meta,
        }
        return RestorationResult(
            image=out,
            source_path=source_path,
            elapsed_ms=elapsed_ms,
            metadata=meta,
        )

    def unload(self) -> None:
        """Release model memory and clear CUDA cache."""
        unload_model(self.model)


class SuperResolution(_BaseTaskRestorer):
    """High-level interface for single-image neural super-resolution."""

    def __init__(
        self,
        architecture: str = "espcn",
        scale: int = 2,
        in_channels: int = 3,
        device: str = "auto",
        tiled: bool = True,
        tile_size: int | None = None,
        overlap: int = 24,
        use_amp: bool = False,
        **model_kwargs: Any,
    ) -> None:
        if architecture.lower() not in {"srcnn", "espcn", "residual_sr"}:
            raise ConfigurationError(
                f"SuperResolution supports 'srcnn', 'espcn', 'residual_sr'; got {architecture!r}."
            )
        super().__init__(
            architecture=architecture,
            scale=scale,
            in_channels=in_channels,
            device=device,
            tiled=tiled,
            tile_size=tile_size,
            overlap=overlap,
            use_amp=use_amp,
            **model_kwargs,
        )


class ImageDenoiser(_BaseTaskRestorer):
    """High-level interface for neural image denoising (DnCNN)."""

    def __init__(
        self,
        architecture: str = "dncnn",
        in_channels: int = 3,
        device: str = "auto",
        tiled: bool = True,
        tile_size: int | None = None,
        overlap: int = 24,
        use_amp: bool = False,
        **model_kwargs: Any,
    ) -> None:
        if architecture.lower() not in {"dncnn", "jpeg_ar"}:
            raise ConfigurationError(
                f"ImageDenoiser supports 'dncnn' or 'jpeg_ar'; got {architecture!r}."
            )
        super().__init__(
            architecture=architecture,
            scale=1,
            in_channels=in_channels,
            device=device,
            tiled=tiled,
            tile_size=tile_size,
            overlap=overlap,
            use_amp=use_amp,
            **model_kwargs,
        )


class ImageDeblurrer(_BaseTaskRestorer):
    """High-level interface for neural image deblurring."""

    def __init__(
        self,
        architecture: str = "deblur_net",
        in_channels: int = 3,
        device: str = "auto",
        tiled: bool = True,
        tile_size: int | None = None,
        overlap: int = 24,
        use_amp: bool = False,
        **model_kwargs: Any,
    ) -> None:
        if architecture.lower() != "deblur_net":
            raise ConfigurationError(
                f"ImageDeblurrer supports 'deblur_net'; got {architecture!r}."
            )
        super().__init__(
            architecture=architecture,
            scale=1,
            in_channels=in_channels,
            device=device,
            tiled=tiled,
            tile_size=tile_size,
            overlap=overlap,
            use_amp=use_amp,
            **model_kwargs,
        )
