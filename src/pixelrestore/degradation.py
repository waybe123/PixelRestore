"""Configurable and deterministic image degradation engine.

Note:
    Synthetic degradations (bicubic downsampling, additive Gaussian/Poisson/salt-and-pepper
    noise, synthetic Gaussian/linear motion blur, and standard JPEG re-encoding) are useful
    for controlled training and benchmarking, but they do **not** fully represent all
    real-world camera ISP pipelines, optical aberrations, or complex motion blurs.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image

from pixelrestore.exceptions import ConfigurationError

DownsampleMethod = Literal["bicubic", "bilinear", "area"]
SYNTHETIC_LIMITATION_NOTE = (
    "Synthetic degradation pipelines do not represent all real-world camera ISP, "
    "sensor, optical, or non-uniform motion degradations."
)

_CV2_INTERP: dict[str, int] = {
    "bicubic": cv2.INTER_CUBIC,
    "bilinear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
}


@dataclass(frozen=True)
class DegradationOperationRecord:
    """Recorded configuration and RNG seed for one applied degradation step."""

    name: str
    params: dict[str, Any]
    seed: int


@dataclass
class DegradationResult:
    """Output image plus reproducible degradation configuration and seed trace."""

    image: np.ndarray
    operations: list[DegradationOperationRecord] = field(default_factory=list)
    base_seed: int = 0
    note: str = SYNTHETIC_LIMITATION_NOTE

    def to_metadata(self) -> dict[str, Any]:
        """Serialize applied degradation trace to a JSON-compatible dictionary."""
        return {
            "base_seed": self.base_seed,
            "operations": [asdict(op) for op in self.operations],
            "note": self.note,
        }


def downsample_image(
    image: np.ndarray,
    scale: int = 2,
    method: DownsampleMethod = "bicubic",
) -> np.ndarray:
    """Downsample a ``(H, W, C)`` float32 ``[0, 1]`` image by integer ``scale`` (2, 3, or 4)."""
    if scale not in (2, 3, 4):
        raise ConfigurationError(f"Super-resolution scale must be 2, 3, or 4; got {scale}.")
    if method not in _CV2_INTERP:
        raise ConfigurationError(f"Unsupported downsampling method '{method}'.")

    h, w = image.shape[:2]
    new_h = max(1, h // scale)
    new_w = max(1, w // scale)
    # Crop to exact multiple of scale so LR*scale == HR dimensions stay aligned
    aligned = image[: new_h * scale, : new_w * scale]
    was_single = aligned.ndim == 3 and aligned.shape[2] == 1
    src = aligned[:, :, 0] if was_single else aligned
    out = cv2.resize(src, (new_w, new_h), interpolation=_CV2_INTERP[method])
    if out.ndim == 2:
        out = out[:, :, np.newaxis]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def upsample_image(
    image: np.ndarray,
    scale: int = 2,
    method: DownsampleMethod = "bicubic",
) -> np.ndarray:
    """Upsample a ``(H, W, C)`` float32 ``[0, 1]`` image by integer ``scale``."""
    if scale not in (2, 3, 4):
        raise ConfigurationError(f"Scale must be 2, 3, or 4; got {scale}.")
    if method not in _CV2_INTERP:
        raise ConfigurationError(f"Unsupported upsampling method '{method}'.")
    h, w = image.shape[:2]
    was_single = image.ndim == 3 and image.shape[2] == 1
    src = image[:, :, 0] if was_single else image
    out = cv2.resize(src, (w * scale, h * scale), interpolation=_CV2_INTERP[method])
    if out.ndim == 2:
        out = out[:, :, np.newaxis]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def make_gaussian_kernel(kernel_size: int = 7, sigma: float = 1.5) -> np.ndarray:
    """Construct a normalized 2D isotropic Gaussian PSF kernel."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ConfigurationError("kernel_size must be an odd integer >= 3.")
    if sigma <= 0:
        raise ConfigurationError("sigma must be positive.")
    k1d = cv2.getGaussianKernel(kernel_size, sigma)
    kernel = (k1d @ k1d.T).astype(np.float32)
    return kernel / float(kernel.sum())


def make_motion_kernel(length: int = 9, angle_deg: float = 0.0) -> np.ndarray:
    """Construct a normalized 2D linear motion blur PSF kernel."""
    if length < 3:
        raise ConfigurationError("Motion blur length must be >= 3.")
    size = length if length % 2 == 1 else length + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    rad = np.deg2rad(angle_deg)
    dx = np.cos(rad)
    dy = np.sin(rad)
    steps = max(size * 4, 32)
    for t in np.linspace(-length / 2.0, length / 2.0, steps):
        x = int(round(center + t * dx))
        y = int(round(center + t * dy))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    total = float(kernel.sum())
    if total <= 0:
        kernel[center, center] = 1.0
        total = 1.0
    return kernel / total


def apply_psf_blur(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve a ``(H, W, C)`` float32 image with a 2D PSF kernel."""
    was_single = image.ndim == 3 and image.shape[2] == 1
    src = image[:, :, 0] if was_single else image
    blurred = cv2.filter2D(src, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_REFLECT_101)
    if blurred.ndim == 2:
        blurred = blurred[:, :, np.newaxis]
    return np.clip(blurred, 0.0, 1.0).astype(np.float32)


def add_gaussian_blur(
    image: np.ndarray,
    kernel_size: int = 7,
    sigma: float = 1.5,
) -> np.ndarray:
    """Apply Gaussian blur to a float32 ``[0, 1]`` image."""
    kernel = make_gaussian_kernel(kernel_size=kernel_size, sigma=sigma)
    return apply_psf_blur(image, kernel)


def add_motion_blur(
    image: np.ndarray,
    length: int = 9,
    angle_deg: float = 30.0,
) -> np.ndarray:
    """Apply synthetic linear motion blur to a float32 ``[0, 1]`` image."""
    kernel = make_motion_kernel(length=length, angle_deg=angle_deg)
    return apply_psf_blur(image, kernel)


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float = 25.0,
    seed: int = 42,
) -> np.ndarray:
    """Add zero-mean additive white Gaussian noise (``sigma`` on 0..255 scale)."""
    if sigma < 0:
        raise ConfigurationError("Noise sigma must be non-negative.")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma / 255.0, size=image.shape).astype(np.float32)
    return np.clip(image + noise, 0.0, 1.0).astype(np.float32)


def add_poisson_noise(
    image: np.ndarray,
    peak: float = 40.0,
    seed: int = 42,
) -> np.ndarray:
    """Add signal-dependent Poisson shot noise controlled by ``peak`` photon scale."""
    if peak <= 0:
        raise ConfigurationError("Poisson peak must be positive.")
    rng = np.random.default_rng(seed)
    scaled = np.clip(image, 0.0, 1.0) * peak
    noisy = rng.poisson(scaled).astype(np.float32) / float(peak)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def add_salt_and_pepper_noise(
    image: np.ndarray,
    amount: float = 0.02,
    salt_vs_pepper: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """Add salt-and-pepper impulse noise to a ``(H, W, C)`` float32 ``[0, 1]`` image."""
    if not (0.0 <= amount <= 1.0):
        raise ConfigurationError("amount must be in [0.0, 1.0].")
    if not (0.0 <= salt_vs_pepper <= 1.0):
        raise ConfigurationError("salt_vs_pepper must be in [0.0, 1.0].")
    rng = np.random.default_rng(seed)
    out = image.copy()
    h, w = image.shape[:2]
    probs = rng.random((h, w))
    salt_mask = probs < (amount * salt_vs_pepper)
    pepper_mask = (probs >= (amount * salt_vs_pepper)) & (probs < amount)
    out[salt_mask] = 1.0
    out[pepper_mask] = 0.0
    return out.astype(np.float32)


def apply_jpeg_compression(
    image: np.ndarray,
    quality: int = 40,
) -> np.ndarray:
    """Simulate JPEG compression artifacts at ``quality`` (1..100)."""
    if not (1 <= quality <= 100):
        raise ConfigurationError("JPEG quality must be in [1, 100].")
    arr = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    was_single = arr.ndim == 3 and arr.shape[2] == 1
    pil_img = Image.fromarray(arr[:, :, 0] if was_single else arr, mode="L" if was_single else "RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        out = np.asarray(decoded.convert("L" if was_single else "RGB"), dtype=np.float32) / 255.0
    if out.ndim == 2:
        out = out[:, :, np.newaxis]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


class DegradationPipeline:
    """Composable, seed-tracked synthetic image degradation pipeline.

    Example step specifications::

        steps = [
            {"op": "gaussian_blur", "kernel_size": 5, "sigma": 1.2},
            {"op": "downsample", "scale": 2, "method": "bicubic"},
            {"op": "gaussian_noise", "sigma": 15.0},
            {"op": "jpeg", "quality": 50},
        ]
    """

    def __init__(self, steps: list[dict[str, Any]], seed: int = 42) -> None:
        self.steps = [dict(step) for step in steps]
        self.seed = int(seed)
        self._validate_steps()

    def _validate_steps(self) -> None:
        valid_ops = {
            "downsample",
            "upsample",
            "gaussian_blur",
            "motion_blur",
            "gaussian_noise",
            "poisson_noise",
            "salt_pepper_noise",
            "jpeg",
        }
        for idx, step in enumerate(self.steps):
            op = step.get("op")
            if op not in valid_ops:
                raise ConfigurationError(f"Invalid degradation op at index {idx}: {op!r}")

    def apply(self, image: np.ndarray, seed: int | None = None) -> DegradationResult:
        """Apply all configured degradation steps deterministically."""
        base_seed = self.seed if seed is None else int(seed)
        current = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
        if current.ndim == 2:
            current = current[:, :, np.newaxis]
        records: list[DegradationOperationRecord] = []

        for idx, step in enumerate(self.steps):
            op = str(step["op"])
            params = {k: v for k, v in step.items() if k != "op"}
            op_seed = int(params.pop("seed", base_seed + idx * 1009))

            if op == "downsample":
                scale = int(params.get("scale", 2))
                method: DownsampleMethod = params.get("method", "bicubic")
                current = downsample_image(current, scale=scale, method=method)
                params = {"scale": scale, "method": method}
            elif op == "upsample":
                scale = int(params.get("scale", 2))
                method = params.get("method", "bicubic")
                current = upsample_image(current, scale=scale, method=method)
                params = {"scale": scale, "method": method}
            elif op == "gaussian_blur":
                ks = int(params.get("kernel_size", 7))
                sigma = float(params.get("sigma", 1.5))
                current = add_gaussian_blur(current, kernel_size=ks, sigma=sigma)
                params = {"kernel_size": ks, "sigma": sigma}
            elif op == "motion_blur":
                length = int(params.get("length", 9))
                angle_deg = float(params.get("angle_deg", 30.0))
                current = add_motion_blur(current, length=length, angle_deg=angle_deg)
                params = {"length": length, "angle_deg": angle_deg}
            elif op == "gaussian_noise":
                sigma = float(params.get("sigma", 25.0))
                current = add_gaussian_noise(current, sigma=sigma, seed=op_seed)
                params = {"sigma": sigma}
            elif op == "poisson_noise":
                peak = float(params.get("peak", 40.0))
                current = add_poisson_noise(current, peak=peak, seed=op_seed)
                params = {"peak": peak}
            elif op == "salt_pepper_noise":
                amount = float(params.get("amount", 0.02))
                svp = float(params.get("salt_vs_pepper", 0.5))
                current = add_salt_and_pepper_noise(
                    current, amount=amount, salt_vs_pepper=svp, seed=op_seed
                )
                params = {"amount": amount, "salt_vs_pepper": svp}
            elif op == "jpeg":
                quality = int(params.get("quality", 40))
                current = apply_jpeg_compression(current, quality=quality)
                params = {"quality": quality}

            records.append(DegradationOperationRecord(name=op, params=params, seed=op_seed))

        return DegradationResult(image=current, operations=records, base_seed=base_seed)

    def to_dict(self) -> dict[str, Any]:
        """Serialize pipeline configuration to a dictionary."""
        return {
            "seed": self.seed,
            "steps": self.steps,
            "note": SYNTHETIC_LIMITATION_NOTE,
        }
