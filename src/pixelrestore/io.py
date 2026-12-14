"""Safe image I/O, validation, path safety, and tensor conversion utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from pixelrestore.exceptions import CorruptedImageError, ImageValidationError, ResourceLimitError

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)
ColorMode = Literal["RGB", "L"]

DEFAULT_MAX_IMAGE_PIXELS: int = 80_000_000  # ~80 MP decompression-bomb safeguard
DEFAULT_MAX_OUTPUT_DIM: int = 16384


def configure_decompression_limit(max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS) -> None:
    """Configure PIL's global decompression bomb guard."""
    if max_pixels <= 0:
        raise ValueError("max_pixels must be positive.")
    Image.MAX_IMAGE_PIXELS = max_pixels


configure_decompression_limit()


def is_supported_image_file(path: str | Path) -> bool:
    """Return True if ``path`` has a supported image extension."""
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def validate_output_path(
    output_path: str | Path,
    source_paths: list[str | Path] | None = None,
    allow_overwrite_source: bool = False,
) -> Path:
    """Resolve output path and block silent overwriting of source images."""
    resolved_out = Path(output_path).resolve()
    if source_paths and not allow_overwrite_source:
        for src in source_paths:
            if resolved_out == Path(src).resolve():
                raise ImageValidationError(
                    f"Refusing to overwrite source image '{src}'. "
                    "Specify a different output path or pass allow_overwrite_source=True."
                )
    return resolved_out


def validate_image_dimensions(
    width: int,
    height: int,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    max_dim: int = DEFAULT_MAX_OUTPUT_DIM,
) -> None:
    """Validate width, height, and total pixel count against configured limits."""
    if width <= 0 or height <= 0:
        raise ImageValidationError(f"Invalid image dimensions: {width}x{height}.")
    if width > max_dim or height > max_dim:
        raise ResourceLimitError(
            f"Image dimension {width}x{height} exceeds configured max_dim={max_dim}."
        )
    if width * height > max_pixels:
        raise ResourceLimitError(
            f"Image pixel count {width * height} exceeds max_pixels={max_pixels}."
        )


def load_image(
    path: str | Path,
    color_mode: ColorMode | None = "RGB",
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    max_dim: int = DEFAULT_MAX_OUTPUT_DIM,
) -> np.ndarray:
    """Safely load an image from disk as a float32 array in ``[0.0, 1.0]``.

    Returns ``(H, W, 3)`` for ``RGB`` or ``(H, W, 1)`` for ``L`` (grayscale).
    When ``color_mode`` is ``None``, preserves grayscale as ``(H, W, 1)`` and color as ``(H, W, 3)``.
    """
    src = Path(path)
    if not src.exists() or not src.is_file():
        raise CorruptedImageError(f"Image file does not exist: {src}")
    if not is_supported_image_file(src):
        raise ImageValidationError(
            f"Unsupported image extension '{src.suffix}' for file '{src}'."
        )

    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(src) as img:
            img.verify()
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img)
            validate_image_dimensions(img.width, img.height, max_pixels=max_pixels, max_dim=max_dim)
            target_mode = color_mode
            if target_mode is None:
                target_mode = "L" if img.mode in {"1", "L", "I;16", "I", "F"} else "RGB"
            if img.mode != target_mode:
                img = img.convert(target_mode)
            arr = np.asarray(img, dtype=np.float32) / 255.0
    except Image.DecompressionBombError as exc:
        raise ResourceLimitError(f"Decompression limit exceeded for '{src}': {exc}") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise CorruptedImageError(f"Corrupted or unreadable image '{src}': {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit

    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def inspect_image_file(path: str | Path, max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS) -> dict[str, object]:
    """Inspect image metadata without returning pixel buffers."""
    src = Path(path)
    if not src.exists() or not src.is_file():
        raise CorruptedImageError(f"Image file does not exist: {src}")
    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(src) as img:
            img.verify()
        with Image.open(src) as img:
            return {
                "path": str(src),
                "format": img.format,
                "mode": img.mode,
                "width": img.width,
                "height": img.height,
                "file_size_bytes": src.stat().st_size,
            }
    except Image.DecompressionBombError as exc:
        raise ResourceLimitError(f"Decompression limit exceeded for '{src}': {exc}") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise CorruptedImageError(f"Corrupted or unreadable image '{src}': {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit


def save_image(
    image: np.ndarray,
    output_path: str | Path,
    source_paths: list[str | Path] | None = None,
    allow_overwrite_source: bool = False,
    quality: int = 95,
    max_dim: int = DEFAULT_MAX_OUTPUT_DIM,
) -> Path:
    """Save a ``[0, 1]`` float32 or uint8 image array safely to disk."""
    out = validate_output_path(
        output_path,
        source_paths=source_paths,
        allow_overwrite_source=allow_overwrite_source,
    )
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim not in (2, 3):
        raise ImageValidationError(f"Expected 2D or 3D image array, got shape {arr.shape}.")
    h, w = arr.shape[:2]
    validate_image_dimensions(w, h, max_dim=max_dim)

    if np.issubdtype(arr.dtype, np.floating):
        uint8_arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    else:
        uint8_arr = np.clip(arr, 0, 255).astype(np.uint8)

    mode = "L" if uint8_arr.ndim == 2 else "RGB"
    if uint8_arr.ndim == 3 and uint8_arr.shape[2] == 4:
        mode = "RGBA"
    elif uint8_arr.ndim == 3 and uint8_arr.shape[2] != 3:
        raise ImageValidationError(f"Unsupported channel count: {uint8_arr.shape[2]}")

    out.parent.mkdir(parents=True, exist_ok=True)
    pil_img = Image.fromarray(uint8_arr, mode=mode)
    suffix = out.suffix.lower()
    save_kwargs: dict[str, object] = {}
    if suffix in {".jpg", ".jpeg", ".webp"}:
        save_kwargs["quality"] = int(max(1, min(100, quality)))
    if suffix in {".jpg", ".jpeg"} and mode == "RGBA":
        pil_img = pil_img.convert("RGB")
    pil_img.save(out, **save_kwargs)
    return out


def image_to_tensor(image: np.ndarray, add_batch: bool = True) -> torch.Tensor:
    """Convert ``(H, W, C)`` or ``(H, W)`` float32 ``[0, 1]`` array to ``CHW`` or ``NCHW`` tensor."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise ImageValidationError(f"Expected 2D/3D array, got shape {arr.shape}.")
    tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
    if add_batch:
        tensor = tensor.unsqueeze(0)
    return tensor.clamp(0.0, 1.0)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert ``NCHW`` (batch 1) or ``CHW`` float tensor in ``[0, 1]`` to ``(H, W, C)`` float32 array."""
    t = tensor.detach().float().cpu().clamp(0.0, 1.0)
    if t.ndim == 4:
        if t.shape[0] != 1:
            raise ImageValidationError(f"Expected batch size 1, got {t.shape[0]}.")
        t = t.squeeze(0)
    if t.ndim != 3:
        raise ImageValidationError(f"Expected 3D CHW or 4D NCHW tensor, got shape {tuple(tensor.shape)}.")
    return np.ascontiguousarray(t.numpy().transpose(1, 2, 0)).astype(np.float32)
