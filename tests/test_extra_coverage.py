"""Additional coverage tests for CLI commands, hardware profiles, edge cases, and ONNX checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pixelrestore.cli import main as cli_main
from pixelrestore.degradation import (
    DegradationPipeline,
    add_motion_blur,
    add_poisson_noise,
    add_salt_and_pepper_noise,
    apply_jpeg_compression,
    upsample_image,
)
from pixelrestore.exceptions import ConfigurationError, ModelLoadError
from pixelrestore.hardware import (
    detect_hardware,
    oom_safe_execute,
    recommend_tile_size,
    select_device,
    unload_model,
)
from pixelrestore.io import inspect_image_file, save_image
from pixelrestore.models import ESPCN, DeblurringNetwork
from pixelrestore.onnx_export import export_to_onnx, is_onnx_available
from pixelrestore.pipeline import RestorationPipeline
from pixelrestore.sdk import ImageDeblurrer, SuperResolution
from pixelrestore.serialization import load_model, save_model
from pixelrestore.trainer import RestorationTrainer, TrainingConfig


def test_hardware_profiles_and_oom_fallback() -> None:
    prof_cpu = detect_hardware("cpu")
    assert prof_cpu.recommended_device == "cpu"
    assert prof_cpu.profile_name == "cpu_safe"
    assert select_device("cpu").type == "cpu"

    with pytest.raises(ValueError):
        select_device("tpu")

    t_cpu = recommend_tile_size(1920, 1080, scale=4, device="cpu")
    assert t_cpu[0] <= 256
    t_gpu = recommend_tile_size(1920, 1080, scale=2, device="cuda", available_vram_mb=5800.0)
    expected_gpu_tile = (384, 24) if torch.cuda.is_available() else (256, 16)
    assert t_gpu == expected_gpu_tile
    assert recommend_tile_size(1920, 1080, scale=2, device=torch.device("cuda"), available_vram_mb=5800.0) == (384, 24)

    def _boom() -> str:
        raise RuntimeError("CUDA out of memory.")

    assert oom_safe_execute(_boom, fallback_fn=lambda: "recovered") == "recovered"

    model = ESPCN(in_channels=3, scale=2)
    unload_model(model, torch.device("cpu"))


def test_degradation_helpers_and_validation_errors() -> None:
    img = np.full((32, 32, 3), 0.5, dtype=np.float32)
    assert upsample_image(img, scale=2, method="bilinear").shape == (64, 64, 3)
    assert add_motion_blur(img, length=5, angle_deg=0.0).shape == img.shape
    assert add_poisson_noise(img, peak=30.0, seed=1).shape == img.shape
    assert add_salt_and_pepper_noise(img, amount=0.05, seed=1).shape == img.shape
    assert apply_jpeg_compression(img, quality=25).shape == img.shape

    with pytest.raises(ConfigurationError):
        DegradationPipeline([{"op": "unknown_op"}])


def test_cli_denoise_deblur_restore_batch_and_resume(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_dir = tmp_path / "imgs"
    data_dir.mkdir()
    yy, xx = np.meshgrid(np.linspace(0, 1, 32), np.linspace(0, 1, 32), indexing="ij")
    for i in range(4):
        arr = np.stack([0.5 + 0.3 * np.sin((i + 1) * 4 * xx), yy, 0.4 * xx], axis=-1).astype(np.float32)
        save_image(np.clip(arr, 0.0, 1.0), data_dir / f"im_{i}.png")

    sample = data_dir / "im_0.png"
    meta = inspect_image_file(sample)
    assert meta["width"] == 32

    den_out = tmp_path / "den.png"
    assert cli_main(["denoise", str(sample), "-o", str(den_out), "--classical", "bilateral"]) == 0
    capsys.readouterr()
    assert den_out.exists()

    deb_out = tmp_path / "deb.png"
    assert cli_main(["deblur", str(sample), "-o", str(deb_out)]) == 0
    capsys.readouterr()
    assert deb_out.exists()

    pipe_path = tmp_path / "pipe.json"
    RestorationPipeline(
        stages=[
            {"type": "classical_denoise", "method": "gaussian", "kernel_size": 3, "sigma": 0.8},
            {"type": "laplacian_sharpen", "strength": 0.1},
        ],
        device="cpu",
    ).to_json(pipe_path)

    rest_out = tmp_path / "restored.png"
    assert cli_main(["restore", str(sample), "--pipeline", str(pipe_path), "-o", str(rest_out)]) == 0
    capsys.readouterr()
    assert rest_out.exists()

    batch_out = tmp_path / "batch_out"
    assert cli_main(["batch", str(data_dir), "--pipeline", str(pipe_path), "-o", str(batch_out)]) == 0
    capsys.readouterr()
    assert len(list(batch_out.glob("*.png"))) == 4

    # Train 1 epoch of DeblurringNetwork via SDK/Trainer + resume via CLI
    from pixelrestore.datasets import ImageDataset

    ds = ImageDataset.from_directory(data_dir)
    tr, va, _ = ds.split(0.5, 0.25, 0.25, seed=42)
    deb_model = DeblurringNetwork(in_channels=3, channels=16, num_blocks=2, multiscale=False)
    run_dir = tmp_path / "deb_run"
    RestorationTrainer(
        deb_model,
        TrainingConfig(
            task="deblurring",
            scale=1,
            patch_size=24,
            patches_per_image=4,
            batch_size=4,
            epochs=1,
            device="cpu",
            mixed_precision=False,
        ),
    ).fit(tr, va, output_dir=run_dir)
    assert cli_main(
        [
            "resume",
            "--checkpoint",
            str(run_dir / "last_checkpoint.pt"),
            "--dataset",
            str(data_dir),
            "-o",
            str(tmp_path / "deb_resumed"),
            "--epochs",
            "2",
        ]
    ) == 0
    capsys.readouterr()
    assert (tmp_path / "deb_resumed" / "deblur_net_resumed.safetensors").exists()

    # Check ImageDeblurrer SDK
    w_deb, _ = save_model(deb_model, tmp_path / "deb.safetensors")
    deblurrer = ImageDeblurrer(device="cpu").load(w_deb)
    assert deblurrer.restore(sample).image.shape == (32, 32, 3)

    # Check missing sidecar JSON error
    raw_only = tmp_path / "orphan.safetensors"
    raw_only.write_bytes(w_deb.read_bytes())
    with pytest.raises(ModelLoadError):
        load_model(raw_only, verify_checksum=True)

    # Check SuperResolution invalid arch guard
    with pytest.raises(ConfigurationError):
        SuperResolution(architecture="dncnn")

    # Check ONNX helper behavior cleanly
    if not is_onnx_available():
        with pytest.raises(ConfigurationError):
            export_to_onnx(ESPCN(scale=2), tmp_path / "espcn.onnx")
    else:
        res_onnx = export_to_onnx(ESPCN(scale=2), tmp_path / "espcn.onnx", height=16, width=16)
        assert res_onnx.equivalent
        assert json.loads(json.dumps(res_onnx.__dict__))["equivalent"] is True
