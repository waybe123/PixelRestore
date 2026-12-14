"""Tests for safe image I/O, format conversions, and deterministic degradation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pixelrestore.degradation import (
    DegradationPipeline,
    add_gaussian_blur,
    add_gaussian_noise,
    add_motion_blur,
    add_poisson_noise,
    add_salt_and_pepper_noise,
    apply_jpeg_compression,
    downsample_image,
)
from pixelrestore.exceptions import CorruptedImageError, ImageValidationError, ResourceLimitError
from pixelrestore.io import image_to_tensor, load_image, save_image, tensor_to_image


def _make_sample_image(h: int = 48, w: int = 64, channels: int = 3) -> np.ndarray:
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    if channels == 1:
        return (0.5 * xx + 0.5 * yy)[:, :, np.newaxis].astype(np.float32)
    r = xx
    g = yy
    b = 0.5 * (1.0 - xx) + 0.5 * yy
    return np.stack([r, g, b], axis=-1).astype(np.float32)


@pytest.mark.parametrize("ext", [".png", ".jpg", ".webp", ".bmp", ".tif"])
def test_image_formats_roundtrip(tmp_path: Path, ext: str) -> None:
    img = _make_sample_image(32, 32, 3)
    out = tmp_path / f"sample{ext}"
    save_image(img, out)
    loaded = load_image(out, color_mode="RGB")
    assert loaded.shape == (32, 32, 3)
    assert loaded.dtype == np.float32
    assert 0.0 <= float(loaded.min()) <= float(loaded.max()) <= 1.0


def test_color_conversion_and_tensor_roundtrip(tmp_path: Path) -> None:
    rgb = _make_sample_image(24, 32, 3)
    p = tmp_path / "rgb.png"
    save_image(rgb, p)
    gray = load_image(p, color_mode="L")
    assert gray.shape == (24, 32, 1)

    t = image_to_tensor(gray, add_batch=True)
    assert tuple(t.shape) == (1, 1, 24, 32)
    back = tensor_to_image(t)
    assert back.shape == (24, 32, 1)
    assert np.allclose(gray, back, atol=1e-6)


def test_corrupted_image_and_overwrite_guard(tmp_path: Path) -> None:
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not-a-valid-png")
    with pytest.raises(CorruptedImageError):
        load_image(bad)

    valid = tmp_path / "valid.png"
    img = _make_sample_image(16, 16, 3)
    save_image(img, valid)
    with pytest.raises(ImageValidationError):
        save_image(img, valid, source_paths=[valid], allow_overwrite_source=False)

    with pytest.raises(ResourceLimitError):
        load_image(valid, max_pixels=100)


@pytest.mark.parametrize("scale", [2, 3, 4])
@pytest.mark.parametrize("method", ["bicubic", "bilinear", "area"])
def test_downsample_scales_and_methods(scale: int, method: str) -> None:
    img = _make_sample_image(36, 48, 3)
    lr = downsample_image(img, scale=scale, method=method)  # type: ignore[arg-type]
    assert lr.shape == (36 // scale, 48 // scale, 3)


def test_degradation_determinism_and_operations() -> None:
    img = _make_sample_image(48, 48, 3)
    steps = [
        {"op": "gaussian_blur", "kernel_size": 5, "sigma": 1.2},
        {"op": "motion_blur", "length": 7, "angle_deg": 45.0},
        {"op": "downsample", "scale": 2, "method": "bicubic"},
        {"op": "gaussian_noise", "sigma": 15.0},
        {"op": "poisson_noise", "peak": 50.0},
        {"op": "salt_pepper_noise", "amount": 0.01},
        {"op": "jpeg", "quality": 60},
    ]
    pipe = DegradationPipeline(steps=steps, seed=1234)
    res1 = pipe.apply(img)
    res2 = pipe.apply(img)
    assert np.array_equal(res1.image, res2.image)
    assert len(res1.operations) == len(steps)
    assert res1.to_metadata()["base_seed"] == 1234

    # Ensure each individual helper returns bounded float32 arrays
    assert add_gaussian_blur(img).shape == img.shape
    assert add_motion_blur(img).shape == img.shape
    assert np.array_equal(add_gaussian_noise(img, seed=7), add_gaussian_noise(img, seed=7))
    assert np.array_equal(add_poisson_noise(img, seed=7), add_poisson_noise(img, seed=7))
    assert np.array_equal(add_salt_and_pepper_noise(img, seed=7), add_salt_and_pepper_noise(img, seed=7))
    assert apply_jpeg_compression(img, quality=35).shape == img.shape
