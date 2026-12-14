"""Tests for quality metrics, restoration pipeline, batch processing, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pixelrestore.cli import main as cli_main
from pixelrestore.exceptions import ConfigurationError
from pixelrestore.io import save_image
from pixelrestore.metrics import EvaluationProtocol, QualityEvaluator, compute_psnr, compute_ssim
from pixelrestore.models import ESPCN
from pixelrestore.pipeline import RestorationPipeline
from pixelrestore.serialization import save_model


def test_psnr_and_ssim_exactness_and_protocol_guard() -> None:
    target = np.zeros((32, 32, 3), dtype=np.float32)
    pred = np.full((32, 32, 3), 0.1, dtype=np.float32)
    # MSE = 0.01 -> PSNR = 10 * log10(1.0 / 0.01) = 20.0 dB
    assert abs(compute_psnr(pred, target, data_range=1.0) - 20.0) < 1e-4
    assert abs(compute_psnr(target, target) - 100.0) < 1e-6
    assert abs(compute_ssim(pred, pred) - 1.0) < 1e-6

    ev = QualityEvaluator(EvaluationProtocol(color_space="Y", border_crop=2, scale=2))
    res = ev.evaluate(pred, target)
    assert math.isfinite(res["psnr_db"])
    assert "diagnostics" in res

    with pytest.raises(ConfigurationError):
        QualityEvaluator.assert_compatible_protocols(
            EvaluationProtocol(color_space="RGB"),
            EvaluationProtocol(color_space="Y"),
        )


def test_restoration_pipeline_json_and_batch(tmp_path: Path) -> None:
    model = ESPCN(in_channels=3, scale=2, feature_channels=16, mapping_channels=8)
    w_path, _ = save_model(model, tmp_path / "espcn_x2.safetensors")

    pipe_cfg = tmp_path / "pipe.json"
    pipe = RestorationPipeline(
        stages=[
            {"type": "classical_denoise", "method": "gaussian", "kernel_size": 3, "sigma": 0.8},
            {"type": "neural", "model_path": str(w_path), "tiled": True, "tile_size": 24, "overlap": 8},
            {"type": "unsharp_mask", "sigma": 1.0, "amount": 0.2},
        ],
        device="cpu",
    )
    pipe.to_json(pipe_cfg)
    reloaded = RestorationPipeline.from_json(pipe_cfg)

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    img = np.random.default_rng(3).random((32, 32, 3), dtype=np.float32)
    save_image(img, in_dir / "a.png")
    save_image(img, in_dir / "b.png")

    rows = reloaded.run_batch(in_dir, out_dir)
    assert len(rows) == 2
    assert (out_dir / "a_restored.png").exists()
    assert rows[0]["output_shape"] == [64, 64, 3]


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_dir = tmp_path / "ds"
    data_dir.mkdir()
    yy, xx = np.meshgrid(np.linspace(0, 1, 48), np.linspace(0, 1, 48), indexing="ij")
    for i in range(4):
        arr = np.stack([0.5 + 0.4 * np.sin((i + 1) * 4 * xx), yy, 0.5 * xx], axis=-1).astype(np.float32)
        save_image(np.clip(arr, 0.0, 1.0), data_dir / f"img_{i}.png")

    sample = data_dir / "img_0.png"
    assert cli_main(["inspect", str(data_dir)]) == 0
    capsys.readouterr()

    lr_out = tmp_path / "lr.png"
    assert cli_main(["degrade", str(sample), "-o", str(lr_out), "--scale", "2"]) == 0
    assert lr_out.exists()

    classical_up = tmp_path / "classical_up.png"
    assert cli_main(["upscale", str(lr_out), "-o", str(classical_up), "--scale", "2"]) == 0
    assert classical_up.exists()

    run_dir = tmp_path / "train_out"
    assert (
        cli_main(
            [
                "train",
                "--task",
                "super-resolution",
                "--model",
                "espcn",
                "--scale",
                "2",
                "--dataset",
                str(data_dir),
                "-o",
                str(run_dir),
                "--epochs",
                "1",
                "--patch-size",
                "24",
                "--patches-per-image",
                "4",
                "--batch-size",
                "4",
                "--channels",
                "16",
                "--device",
                "cpu",
                "--no-amp",
            ]
        )
        == 0
    )
    capsys.readouterr()
    weights = run_dir / "espcn_x2.safetensors"
    assert weights.exists()

    neural_up = tmp_path / "neural_up.png"
    assert (
        cli_main(
            ["upscale", str(lr_out), "--model", str(weights), "-o", str(neural_up), "--device", "cpu"]
        )
        == 0
    )
    capsys.readouterr()
    assert neural_up.exists()

    assert cli_main(["evaluate", str(neural_up), "--reference", str(sample)]) == 0
    eval_out = json.loads(capsys.readouterr().out)
    assert "psnr_db" in eval_out

    assert cli_main(["compare", "--reference", str(sample), str(classical_up), str(neural_up)]) == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert len(cmp_out["comparisons"]) == 2

    assert (
        cli_main(
            [
                "benchmark",
                "--model",
                str(weights),
                "--resolutions",
                "64x64",
                "--runs",
                "2",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    bm_out = json.loads(capsys.readouterr().out)
    assert bm_out["benchmarks"][0]["resolution"] == "64x64"
