"""Optional ONNX export and PyTorch vs ONNX Runtime numerical equivalence verification."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pixelrestore.exceptions import ConfigurationError
from pixelrestore.models.base import BaseRestorationModel


@dataclass(frozen=True)
class OnnxExportResult:
    """Result of ONNX export and numerical equivalence check."""

    onnx_path: str
    dynamic_axes: bool
    input_shape: tuple[int, int, int, int]
    providers: list[str]
    max_abs_diff: float
    mean_abs_diff: float
    equivalent: bool
    onnx_latency_ms: float


def is_onnx_available() -> bool:
    """Return True if both ``onnx`` and ``onnxruntime`` are importable."""
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401

        return True
    except ImportError:
        return False


def export_to_onnx(
    model: BaseRestorationModel,
    output_path: str | Path,
    height: int = 64,
    width: int = 64,
    dynamic_hw: bool = True,
    opset_version: int = 17,
    atol: float = 1e-4,
    verify: bool = True,
) -> OnnxExportResult:
    """Export a PixelRestore model to ONNX and verify PyTorch vs ONNX Runtime equivalence."""
    if not is_onnx_available():
        raise ConfigurationError(
            "ONNX export requires optional dependencies 'onnx' and 'onnxruntime'. "
            "Install them with: pip install 'pixelrestore[onnx]'."
        )

    import onnx
    import onnxruntime as ort

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.cpu().eval()
    dummy = torch.rand((1, model_cpu.in_channels, height, width), dtype=torch.float32)

    dynamic_axes: dict[str, dict[int, str]] | None = None
    if dynamic_hw:
        dynamic_axes = {
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "out_height", 3: "out_width"},
        }

    torch.onnx.export(
        model_cpu,
        (dummy,),
        str(out),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    onnx_model = onnx.load(str(out))
    onnx.checker.check_model(onnx_model)

    if not verify:
        return OnnxExportResult(
            onnx_path=str(out),
            dynamic_axes=dynamic_hw,
            input_shape=(1, model_cpu.in_channels, height, width),
            providers=[],
            max_abs_diff=0.0,
            mean_abs_diff=0.0,
            equivalent=True,
            onnx_latency_ms=0.0,
        )

    avail = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
    if not providers:
        providers = ["CPUExecutionProvider"]

    session = ort.InferenceSession(str(out), providers=providers)
    test_np = np.random.default_rng(123).random(
        (1, model_cpu.in_channels, height, width), dtype=np.float32
    )
    with torch.no_grad():
        torch_out = model_cpu(torch.from_numpy(test_np)).numpy()

    t0 = time.perf_counter()
    ort_out = session.run(["output"], {"input": test_np})[0]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    diff = np.abs(torch_out - ort_out)
    max_diff = float(np.max(diff))
    mean_diff = float(np.mean(diff))
    equivalent = max_diff <= atol

    # If dynamic_hw is requested, also verify an alternate resolution
    if dynamic_hw and equivalent:
        alt_np = np.random.default_rng(456).random(
            (1, model_cpu.in_channels, height + 16, width + 16), dtype=np.float32
        )
        with torch.no_grad():
            alt_torch = model_cpu(torch.from_numpy(alt_np)).numpy()
        alt_ort = session.run(["output"], {"input": alt_np})[0]
        alt_max = float(np.max(np.abs(alt_torch - alt_ort)))
        max_diff = max(max_diff, alt_max)
        equivalent = max_diff <= atol

    return OnnxExportResult(
        onnx_path=str(out),
        dynamic_axes=dynamic_hw,
        input_shape=(1, model_cpu.in_channels, height, width),
        providers=session.get_providers(),
        max_abs_diff=round(max_diff, 8),
        mean_abs_diff=round(mean_diff, 8),
        equivalent=equivalent,
        onnx_latency_ms=latency_ms,
    )


def onnx_infer(onnx_path: str | Path, input_tensor: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Run ONNX Runtime inference on a float32 ``(N, C, H, W)`` array."""
    import onnxruntime as ort  # type: ignore[import-not-found]

    avail = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device.startswith("cuda") and "CUDAExecutionProvider" in avail
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    outputs: list[Any] = sess.run(["output"], {"input": input_tensor.astype(np.float32)})
    return np.asarray(outputs[0], dtype=np.float32)
