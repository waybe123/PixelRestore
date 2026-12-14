"""Tests for real training, checkpoint resume, tiled inference, and safe serialization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pixelrestore.exceptions import ChecksumMismatchError, ModelLoadError
from pixelrestore.io import save_image
from pixelrestore.models import ESPCN, SRCNN, DnCNN
from pixelrestore.sdk import ImageDenoiser, SuperResolution
from pixelrestore.serialization import load_model, save_model
from pixelrestore.tiling import TiledInference, full_image_inference, measure_tile_seam_diff
from pixelrestore.trainer import RestorationTrainer, TrainingConfig


def _make_textured_images(directory: Path, count: int = 6, size: int = 64) -> None:
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, size), np.linspace(0.0, 1.0, size), indexing="ij")
    for idx in range(count):
        img = np.stack(
            [
                0.5 + 0.4 * np.sin((idx + 2) * 5.0 * xx + yy),
                0.5 + 0.4 * np.cos((idx + 1) * 4.0 * yy - xx),
                0.3 + 0.4 * np.sin((idx + 3) * 3.0 * (xx + yy)),
            ],
            axis=-1,
        ).astype(np.float32)
        save_image(np.clip(img, 0.0, 1.0), directory / f"tex_{idx}.png")


def test_real_training_and_checkpoint_resume(tmp_path: Path) -> None:
    data_dir = tmp_path / "imgs"
    data_dir.mkdir()
    _make_textured_images(data_dir, count=6, size=64)

    from pixelrestore.datasets import ImageDataset

    ds = ImageDataset.from_directory(data_dir)
    train_ds, val_ds, _ = ds.split(0.6, 0.2, 0.2, seed=42)

    model = ESPCN(in_channels=3, scale=2, feature_channels=16, mapping_channels=8)
    before_weights = [p.detach().clone() for p in model.parameters()]
    cfg = TrainingConfig(
        task="super-resolution",
        scale=2,
        patch_size=32,
        patches_per_image=8,
        batch_size=8,
        epochs=2,
        learning_rate=2e-3,
        mixed_precision=False,
        device="cpu",
        seed=42,
    )
    trainer = RestorationTrainer(model, cfg)
    summary1 = trainer.fit(train_ds, val_ds, output_dir=tmp_path / "run1")
    assert summary1.epochs_completed == 2
    assert summary1.checkpoint_path is not None
    # Verify real backpropagation updated weights
    assert any(
        not torch.equal(w0, w1.cpu())
        for w0, w1 in zip(before_weights, model.parameters(), strict=True)
    )

    # Resume training for 2 more epochs
    model2 = ESPCN(in_channels=3, scale=2, feature_channels=16, mapping_channels=8)
    cfg2 = TrainingConfig(
        task="super-resolution",
        scale=2,
        patch_size=32,
        patches_per_image=8,
        batch_size=8,
        epochs=4,
        learning_rate=2e-3,
        mixed_precision=False,
        device="cpu",
        seed=42,
    )
    trainer2 = RestorationTrainer(model2, cfg2)
    next_ep = trainer2.load_checkpoint(summary1.checkpoint_path)
    assert next_ep == 3
    summary2 = trainer2.fit(train_ds, val_ds, output_dir=tmp_path / "run2")
    assert summary2.epochs_completed == 4


def test_real_dncnn_and_srcnn_training_cpu_and_optional_cuda(tmp_path: Path) -> None:
    data_dir = tmp_path / "imgs"
    data_dir.mkdir()
    _make_textured_images(data_dir, count=5, size=64)

    from pixelrestore.datasets import ImageDataset

    ds = ImageDataset.from_directory(data_dir)
    train_ds, val_ds, _ = ds.split(0.6, 0.2, 0.2, seed=7)

    dncnn = DnCNN(in_channels=3, depth=4, channels=16)
    cfg = TrainingConfig(
        task="denoising",
        scale=1,
        patch_size=32,
        patches_per_image=6,
        batch_size=4,
        epochs=2,
        device="cpu",
        mixed_precision=False,
        seed=7,
    )
    res_dn = RestorationTrainer(dncnn, cfg).fit(train_ds, val_ds)
    assert res_dn.epochs_completed == 2

    if torch.cuda.is_available():
        srcnn = SRCNN(in_channels=3, scale=2, feature_channels=16, mapping_channels=8)
        cfg_gpu = TrainingConfig(
            task="super-resolution",
            scale=2,
            patch_size=32,
            patches_per_image=6,
            batch_size=4,
            epochs=2,
            device="cuda",
            mixed_precision=True,
            seed=7,
        )
        res_sr = RestorationTrainer(srcnn, cfg_gpu).fit(train_ds, val_ds)
        assert "cuda" in res_sr.device
        assert res_sr.history[-1].peak_vram_mb > 0.0


def test_tiled_inference_matches_full_image_and_measures_seams() -> None:
    model = ESPCN(in_channels=3, scale=2, feature_channels=16, mapping_channels=8)
    model.eval()
    rng = np.random.default_rng(99)
    img = rng.random((96, 112, 3), dtype=np.float32)

    full_out = full_image_inference(model, img, device="cpu")
    tiler = TiledInference(tile_size=48, overlap=16, device="cpu")
    tiled_out, report = tiler.run_image(model, img)

    assert full_out.shape == (192, 224, 3)
    assert tiled_out.shape == full_out.shape
    assert report.num_tiles > 1

    seam_stats = measure_tile_seam_diff(tiled_out, full_out, tile_size=48, overlap=16, scale=2)
    # ESPCN with receptive field ~5px and overlap=16px should match full-image tightly
    assert seam_stats["global_mae"] < 1e-3
    assert seam_stats["boundary_mae"] < 2e-3

    if torch.cuda.is_available():
        gpu_out, _ = TiledInference(tile_size=48, overlap=16, device="cuda").run_image(model, img)
        assert float(np.mean(np.abs(gpu_out - full_out))) < 1e-3


def test_safe_serialization_checksum_and_sdk_reload(tmp_path: Path) -> None:
    model = ESPCN(in_channels=3, scale=4, feature_channels=16, mapping_channels=8)
    w_path, m_path = save_model(
        model,
        tmp_path / "espcn_x4.safetensors",
        training_metadata={"epochs": 1},
        dataset_fingerprints=["abc123"],
    )
    assert w_path.exists() and m_path.exists()

    # Refuses untrusted .pt pickle file
    fake_pt = tmp_path / "unsafe.pt"
    torch.save({"a": 1}, fake_pt)
    with pytest.raises(ModelLoadError):
        load_model(fake_pt)

    # Identical inference via SDK after save-load
    inp = np.random.default_rng(1).random((24, 24, 3), dtype=np.float32)
    inp_path = tmp_path / "input.png"
    save_image(inp, inp_path)
    loaded_inp = np.asarray(
        SuperResolution(architecture="espcn", scale=4, device="cpu").load(w_path).restore(inp_path).image
    )
    direct_out = full_image_inference(model, SuperResolution(device="cpu").restore(inp_path).image if False else __import__("pixelrestore.io").io.load_image(inp_path), device="cpu")
    assert loaded_inp.shape == (96, 96, 3)
    assert np.allclose(loaded_inp, direct_out, atol=1e-4)

    # Corrupting manifest checksum must raise ChecksumMismatchError
    meta = json.loads(m_path.read_text(encoding="utf-8"))
    meta["weights_sha256"] = "0" * 64
    m_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ChecksumMismatchError):
        load_model(w_path)

    # Smoke-check ImageDenoiser SDK wrapper
    denoiser = ImageDenoiser(device="cpu", depth=4, channels=16)
    res_dn = denoiser.restore(inp)
    assert res_dn.image.shape == inp.shape
