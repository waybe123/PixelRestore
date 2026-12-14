"""Tests for dataset engine, leakage prevention, patch alignment, and classical baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pixelrestore.classical import (
    classical_denoise,
    classical_super_resolution,
    laplacian_sharpen,
    richardson_lucy_deblur,
    unsharp_mask,
    wiener_deblur,
)
from pixelrestore.datasets import ImageDataset, PairedPatchDataset, assert_no_source_leakage
from pixelrestore.degradation import add_gaussian_blur, add_gaussian_noise, make_gaussian_kernel
from pixelrestore.exceptions import DatasetError
from pixelrestore.io import save_image
from pixelrestore.metrics import compute_psnr


def _pattern(seed: int, size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size, 3), dtype=np.float32)
    yy, xx = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size), indexing="ij")
    base[:, :, 0] = 0.5 + 0.4 * np.sin((seed + 1) * 4.0 * xx)
    base[:, :, 1] = 0.5 + 0.4 * np.cos((seed + 2) * 3.0 * yy)
    base[:, :, 2] = rng.uniform(0.2, 0.8, size=(size, size)).astype(np.float32)
    return np.clip(base, 0.0, 1.0)


def test_dataset_validation_dedup_splitting_and_no_leakage(tmp_path: Path) -> None:
    # Create 6 distinct source images + derived patches sharing source_id + 1 exact duplicate + 1 corrupted
    for i in range(6):
        img = _pattern(i + 1, size=48)
        save_image(img, tmp_path / f"scene_{i}.png")
        # Derived crop from scene_0 should stay in same split as scene_0
        if i == 0:
            crop = img[:32, :32]
            save_image(crop, tmp_path / "scene_0_patch01.png")
    # Exact duplicate of scene_1
    save_image(_pattern(2, size=48), tmp_path / "duplicate_scene_1.png")
    # Corrupted file
    (tmp_path / "corrupt.jpg").write_bytes(b"bad")

    ds = ImageDataset.from_directory(tmp_path, deduplicate=True)
    assert ds.report.valid_count >= 6
    assert len(ds.report.corrupted_files) == 1
    assert len(ds.report.exact_duplicates) == 1
    assert len(ds.fingerprint) == 64

    train_ds, val_ds, test_ds = ds.split(0.6, 0.2, 0.2, seed=42)
    assert_no_source_leakage(train_ds, val_ds, test_ds)

    # Ensure scene_0 and scene_0_patch01 land in the exact same split
    for split_ds in (train_ds, val_ds, test_ds):
        sids = {r.source_id for r in split_ds.records}
        if "scene_0" in sids:
            matching = [r for r in split_ds.records if r.source_id == "scene_0"]
            assert len(matching) == 2

    # Explicitly test leakage detector raises if someone mixes splits
    with pytest.raises(DatasetError):
        assert_no_source_leakage(train_ds, train_ds)


def test_paired_patch_alignment(tmp_path: Path) -> None:
    # Vertical gradient image so spatial alignment of LQ vs HR is measurable
    yy = np.linspace(0.0, 1.0, 64, dtype=np.float32)[:, None]
    grad = np.repeat(yy, 64, axis=1)[:, :, None]
    rgb = np.repeat(grad, 3, axis=2)
    save_image(rgb, tmp_path / "grad.png")

    ds = ImageDataset.from_directory(tmp_path)
    patch_ds = PairedPatchDataset(
        ds,
        task="super-resolution",
        scale=2,
        patch_size=32,
        patches_per_image=4,
        augment=True,
        seed=11,
        deterministic=True,
    )
    lq_t, hr_t = patch_ds[0]
    assert tuple(lq_t.shape) == (3, 16, 16)
    assert tuple(hr_t.shape) == (3, 32, 32)
    # Downsampled HR patch should closely match LQ patch -> spatial flip/rotation preserved alignment
    hr_down = hr_t[:, ::2, ::2]
    assert float((lq_t - hr_down).abs().mean()) < 0.05


def test_classical_baselines_behavior() -> None:
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, 64), np.linspace(0.0, 1.0, 64), indexing="ij")
    clean = np.stack([0.5 + 0.4 * np.sin(6 * xx), 0.5 + 0.4 * np.cos(6 * yy), 0.4 * xx + 0.4 * yy], axis=-1).astype(np.float32)
    clean = np.clip(clean, 0.0, 1.0)

    for method in ("nearest", "bilinear", "bicubic", "lanczos"):
        up = classical_super_resolution(clean[:32, :32], scale=2, method=method)  # type: ignore[arg-type]
        assert up.shape == (64, 64, 3)

    noisy = add_gaussian_noise(clean, sigma=25.0, seed=5)
    psnr_noisy = compute_psnr(noisy, clean)
    for d_method in ("gaussian", "median", "bilateral", "nlm"):
        den = classical_denoise(noisy, method=d_method)  # type: ignore[arg-type]
        assert den.shape == clean.shape
        assert compute_psnr(den, clean) > psnr_noisy

    sharp = np.zeros((64, 64, 3), dtype=np.float32)
    sharp[12:52, 12:52, :] = 0.85
    sharp[22:42, 22:42, 0] = 0.15
    sharp[28:36, 8:56, 2] = 0.95
    psf = make_gaussian_kernel(7, 1.8)
    blurred = add_gaussian_blur(sharp, 7, 1.8)
    psnr_blur = compute_psnr(blurred, sharp)
    assert compute_psnr(wiener_deblur(blurred, psf=psf, balance=0.002), sharp) > psnr_blur
    assert compute_psnr(richardson_lucy_deblur(blurred, psf=psf, num_iter=10), sharp) > psnr_blur
    assert unsharp_mask(sharp).shape == sharp.shape
    assert laplacian_sharpen(sharp).shape == sharp.shape
