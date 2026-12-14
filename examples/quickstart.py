"""Minimal PixelRestore quickstart example using the Python SDK."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pixelrestore import (
    ESPCN,
    DegradationPipeline,
    QualityEvaluator,
    SuperResolution,
    classical_super_resolution,
    save_image,
    save_model,
)


def main() -> None:
    out_dir = Path("scratch/quickstart_demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Create a small synthetic test pattern
    yy, xx = np.meshgrid(np.linspace(0, 1, 128), np.linspace(0, 1, 128), indexing="ij")
    clean = np.stack([0.5 + 0.4 * np.sin(8 * xx), 0.5 + 0.4 * np.cos(8 * yy), 0.5 * xx], axis=-1).astype(np.float32)
    clean = np.clip(clean, 0.0, 1.0)
    save_image(clean, out_dir / "clean.png")

    # Degrade deterministically (2x bicubic downsampling)
    deg = DegradationPipeline([{"op": "downsample", "scale": 2, "method": "bicubic"}], seed=42)
    lr = deg.apply(clean).image
    save_image(lr, out_dir / "lr.png")

    # Save a model safely via safetensors and reload with SuperResolution SDK
    model = ESPCN(in_channels=3, scale=2)
    weights_path, _ = save_model(model, out_dir / "espcn_demo.safetensors")

    upscaler = SuperResolution(architecture="espcn", scale=2, device="auto")
    upscaler.load(weights_path)
    result = upscaler.restore(out_dir / "lr.png")
    result.save(out_dir / "restored.png")

    bicubic = classical_super_resolution(lr, scale=2, method="bicubic")
    evaluator = QualityEvaluator()
    print("Bicubic:", evaluator.evaluate(bicubic, clean, include_diagnostics=False))
    print("ESPCN (untrained demo):", evaluator.evaluate(result.image, clean, include_diagnostics=False))


if __name__ == "__main__":
    main()
