"""Classical image restoration baselines (interpolation, denoising, deblurring, sharpening)."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from skimage.restoration import denoise_nl_means, richardson_lucy

from pixelrestore.degradation import make_gaussian_kernel
from pixelrestore.exceptions import ConfigurationError

InterpolationMethod = Literal["nearest", "bilinear", "bicubic", "lanczos"]
DenoiseMethod = Literal["gaussian", "median", "bilateral", "nlm"]

_CV2_SR_INTERP: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


def _to_hw(image: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    was_single = arr.ndim == 3 and arr.shape[2] == 1
    return (arr[:, :, 0] if was_single else arr), was_single


def _restore_shape(arr: np.ndarray, was_single: bool) -> np.ndarray:
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    elif was_single and arr.shape[2] != 1:
        arr = arr[:, :, :1]
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def classical_super_resolution(
    image: np.ndarray,
    scale: int = 2,
    method: InterpolationMethod = "bicubic",
) -> np.ndarray:
    """Upsample a ``(H, W, C)`` float32 ``[0, 1]`` image using classical interpolation."""
    if scale not in (2, 3, 4):
        raise ConfigurationError(f"Scale must be 2, 3, or 4; got {scale}.")
    if method not in _CV2_SR_INTERP:
        raise ConfigurationError(f"Unknown interpolation method '{method}'.")
    src, was_single = _to_hw(image)
    h, w = src.shape[:2]
    out = cv2.resize(src, (w * scale, h * scale), interpolation=_CV2_SR_INTERP[method])
    return _restore_shape(out, was_single)


def classical_denoise(
    image: np.ndarray,
    method: DenoiseMethod = "nlm",
    kernel_size: int = 5,
    sigma: float = 1.2,
    strength: float = 1.0,
) -> np.ndarray:
    """Denoise a ``(H, W, C)`` float32 ``[0, 1]`` image with classical spatial filters."""
    src, was_single = _to_hw(image)
    ks = kernel_size if kernel_size % 2 == 1 else kernel_size + 1

    if method == "gaussian":
        out = cv2.GaussianBlur(src, (ks, ks), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
    elif method == "median":
        uint8_src = np.clip(np.rint(src * 255.0), 0, 255).astype(np.uint8)
        out_u8 = cv2.medianBlur(uint8_src, ks)
        out = out_u8.astype(np.float32) / 255.0
    elif method == "bilateral":
        sigma_color = max(0.05, 0.1 * strength)
        out = cv2.bilateralFilter(src, d=ks, sigmaColor=sigma_color, sigmaSpace=max(3.0, ks * 1.5))
    elif method == "nlm":
        channel_axis = None if src.ndim == 2 else -1
        gray = src if src.ndim == 2 else cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
        # Immerkær (1996) robust Laplacian noise sigma estimator (no external pywt dependency)
        immerkaer_kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
        resp = cv2.filter2D(gray.astype(np.float32), ddepth=cv2.CV_32F, kernel=immerkaer_kernel)
        sigma_est = float(np.median(np.abs(resp)) * 1.4826 / 6.0)
        h_param = max(0.02, 1.15 * sigma_est * strength)
        out = denoise_nl_means(
            src,
            h=h_param,
            fast_mode=True,
            patch_size=5,
            patch_distance=6,
            channel_axis=channel_axis,
        ).astype(np.float32)
    else:
        raise ConfigurationError(f"Unknown classical denoising method '{method}'.")

    return _restore_shape(out, was_single)


def wiener_deblur(
    image: np.ndarray,
    psf: np.ndarray | None = None,
    balance: float = 0.02,
) -> np.ndarray:
    """Frequency-domain Wiener deconvolution given a known 2D PSF kernel."""
    if psf is None:
        psf = make_gaussian_kernel(kernel_size=7, sigma=1.5)
    psf_norm = psf.astype(np.float32) / float(np.sum(psf))

    src, was_single = _to_hw(image)
    if src.ndim == 2:
        src = src[:, :, np.newaxis]

    h, w, c = src.shape
    kh, kw = psf_norm.shape
    pad_y = min(h - 1, max(kh * 2, 16))
    pad_x = min(w - 1, max(kw * 2, 16))
    padded = np.pad(src, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="reflect")
    ph, pw = padded.shape[:2]

    pad_psf = np.zeros((ph, pw), dtype=np.float32)
    pad_psf[:kh, :kw] = psf_norm
    pad_psf = np.roll(pad_psf, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))
    otf = np.fft.rfft2(pad_psf)
    denom = np.abs(otf) ** 2 + float(balance)

    out = np.empty_like(src, dtype=np.float32)
    for ch in range(c):
        freq = np.fft.rfft2(padded[:, :, ch])
        deconv = np.fft.irfft2((np.conj(otf) * freq) / denom, s=(ph, pw))
        out[:, :, ch] = deconv[pad_y : pad_y + h, pad_x : pad_x + w].astype(np.float32)

    return _restore_shape(out[:, :, 0] if was_single else out, was_single)


def richardson_lucy_deblur(
    image: np.ndarray,
    psf: np.ndarray | None = None,
    num_iter: int = 12,
) -> np.ndarray:
    """Iterative Richardson-Lucy deconvolution given a known 2D PSF kernel."""
    if psf is None:
        psf = make_gaussian_kernel(kernel_size=7, sigma=1.5)
    psf_norm = psf.astype(np.float64) / float(np.sum(psf))

    src, was_single = _to_hw(image)
    if src.ndim == 2:
        out = richardson_lucy(src.astype(np.float64), psf_norm, num_iter=num_iter, clip=True)
    else:
        out = np.empty_like(src, dtype=np.float32)
        for ch in range(src.shape[2]):
            out[:, :, ch] = richardson_lucy(
                src[:, :, ch].astype(np.float64), psf_norm, num_iter=num_iter, clip=True
            ).astype(np.float32)
    return _restore_shape(out, was_single)


def unsharp_mask(
    image: np.ndarray,
    sigma: float = 1.2,
    amount: float = 0.8,
) -> np.ndarray:
    """Apply classical unsharp masking for edge sharpening."""
    src, was_single = _to_hw(image)
    blurred = cv2.GaussianBlur(src, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
    sharpened = src + float(amount) * (src - blurred)
    return _restore_shape(sharpened, was_single)


def laplacian_sharpen(
    image: np.ndarray,
    strength: float = 0.25,
) -> np.ndarray:
    """Apply discrete Laplacian high-pass sharpening."""
    src, was_single = _to_hw(image)
    lap = cv2.Laplacian(src, ddepth=cv2.CV_32F, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    sharpened = src - float(strength) * lap
    return _restore_shape(sharpened, was_single)
