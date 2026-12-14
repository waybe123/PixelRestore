"""Configurable multi-stage image restoration pipeline (classical + neural).

Warning:
    Chaining multiple enhancement operations does not guarantee monotonic quality
    improvement on every image. Sequential sharpening, denoising, and upsampling can
    compound artifacts (e.g., ringing, oversmoothing, or hallucinated textures).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pixelrestore.classical import (
    classical_denoise,
    classical_super_resolution,
    laplacian_sharpen,
    richardson_lucy_deblur,
    unsharp_mask,
    wiener_deblur,
)
from pixelrestore.exceptions import ConfigurationError
from pixelrestore.io import (
    is_supported_image_file,
    load_image,
    save_image,
    validate_image_dimensions,
)
from pixelrestore.models.base import BaseRestorationModel
from pixelrestore.serialization import load_model
from pixelrestore.tiling import infer_any

PIPELINE_RISK_NOTE = (
    "Chaining multiple restoration stages can accumulate artifacts (oversmoothing, ringing, "
    "or hallucinated textures); each stage does not guarantee higher perceptual or reference quality."
)


@dataclass
class PipelineStageRecord:
    """Metadata recorded for an executed pipeline step."""

    stage_type: str
    params: dict[str, Any]
    input_shape: tuple[int, int, int]
    output_shape: tuple[int, int, int]


@dataclass
class PipelineResult:
    """Restored image and full provenance of executed pipeline steps."""

    image: np.ndarray
    stages: list[PipelineStageRecord] = field(default_factory=list)
    note: str = PIPELINE_RISK_NOTE

    def save(
        self,
        output_path: str | Path,
        source_paths: list[str | Path] | None = None,
        allow_overwrite_source: bool = False,
    ) -> Path:
        return save_image(
            self.image,
            output_path,
            source_paths=source_paths,
            allow_overwrite_source=allow_overwrite_source,
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "stages": [asdict(s) for s in self.stages],
            "note": self.note,
        }


class RestorationPipeline:
    """Sequential restoration pipeline configurable via Python dictionaries or JSON files."""

    def __init__(
        self,
        stages: list[dict[str, Any]],
        device: str = "auto",
        tiled: bool = True,
        tile_size: int | None = None,
        overlap: int = 24,
    ) -> None:
        self.stages = [dict(s) for s in stages]
        self.device = device
        self.tiled = tiled
        self.tile_size = tile_size
        self.overlap = overlap
        self._model_cache: dict[str, BaseRestorationModel] = {}
        self._validate()

    def _validate(self) -> None:
        allowed = {
            "classical_denoise",
            "classical_sr",
            "wiener_deblur",
            "richardson_lucy_deblur",
            "unsharp_mask",
            "laplacian_sharpen",
            "neural",
        }
        for idx, stage in enumerate(self.stages):
            kind = stage.get("type")
            if kind not in allowed:
                raise ConfigurationError(f"Unsupported pipeline stage at index {idx}: {kind!r}")

    @classmethod
    def from_json(cls, json_path: str | Path, **overrides: Any) -> RestorationPipeline:
        """Load a pipeline definition from a JSON file."""
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        stages = payload.get("stages")
        if not isinstance(stages, list):
            raise ConfigurationError("Pipeline JSON must contain a 'stages' list.")
        return cls(
            stages=stages,
            device=overrides.get("device", payload.get("device", "auto")),
            tiled=overrides.get("tiled", payload.get("tiled", True)),
            tile_size=overrides.get("tile_size", payload.get("tile_size")),
            overlap=overrides.get("overlap", payload.get("overlap", 24)),
        )

    def to_json(self, json_path: str | Path) -> Path:
        """Save pipeline configuration to JSON."""
        out = Path(json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "device": self.device,
            "tiled": self.tiled,
            "tile_size": self.tile_size,
            "overlap": self.overlap,
            "stages": self.stages,
            "note": PIPELINE_RISK_NOTE,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def _get_neural_model(self, model_path: str) -> BaseRestorationModel:
        if model_path not in self._model_cache:
            model, _ = load_model(model_path, device="cpu")
            self._model_cache[model_path] = model
        return self._model_cache[model_path]

    def run(self, image: np.ndarray) -> PipelineResult:
        """Execute all configured restoration stages sequentially on a ``[0, 1]`` float32 image."""
        current = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
        if current.ndim == 2:
            current = current[:, :, np.newaxis]
        records: list[PipelineStageRecord] = []

        for stage in self.stages:
            kind = str(stage["type"])
            params = {k: v for k, v in stage.items() if k != "type"}
            in_shape = (current.shape[0], current.shape[1], current.shape[2])

            if kind == "classical_denoise":
                current = classical_denoise(current, **params)
            elif kind == "classical_sr":
                current = classical_super_resolution(current, **params)
            elif kind == "wiener_deblur":
                current = wiener_deblur(current, **params)
            elif kind == "richardson_lucy_deblur":
                current = richardson_lucy_deblur(current, **params)
            elif kind == "unsharp_mask":
                current = unsharp_mask(current, **params)
            elif kind == "laplacian_sharpen":
                current = laplacian_sharpen(current, **params)
            elif kind == "neural":
                model_obj = params.get("model")
                if model_obj is None:
                    model_path = params.get("model_path")
                    if not model_path:
                        raise ConfigurationError("Neural stage requires 'model' or 'model_path'.")
                    model_obj = self._get_neural_model(str(model_path))
                current, _ = infer_any(
                    model_obj,
                    current,
                    tiled=bool(params.get("tiled", self.tiled)),
                    tile_size=params.get("tile_size", self.tile_size),
                    overlap=int(params.get("overlap", self.overlap)),
                    device=str(params.get("device", self.device)),
                )

            validate_image_dimensions(current.shape[1], current.shape[0])
            out_shape = (current.shape[0], current.shape[1], current.shape[2])
            safe_params = {k: v for k, v in params.items() if k != "model"}
            records.append(
                PipelineStageRecord(
                    stage_type=kind,
                    params=safe_params,
                    input_shape=in_shape,
                    output_shape=out_shape,
                )
            )

        return PipelineResult(image=current, stages=records)

    def run_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        color_mode: str = "RGB",
    ) -> PipelineResult:
        """Load an image file, execute the pipeline, validate output, and save safely."""
        img = load_image(input_path, color_mode=color_mode)  # type: ignore[arg-type]
        res = self.run(img)
        res.save(output_path, source_paths=[input_path])
        return res

    def run_batch(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        color_mode: str = "RGB",
    ) -> list[dict[str, Any]]:
        """Process all supported images in ``input_dir`` and write outputs to ``output_dir``."""
        in_root = Path(input_dir)
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in in_root.iterdir() if p.is_file() and is_supported_image_file(p))
        results: list[dict[str, Any]] = []
        for f in files:
            out_file = out_root / f"{f.stem}_restored.png"
            res = self.run_file(f, out_file, color_mode=color_mode)
            results.append(
                {
                    "input": str(f),
                    "output": str(out_file),
                    "output_shape": list(res.image.shape),
                }
            )
        return results
