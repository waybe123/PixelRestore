"""Safe Safetensors + JSON metadata serialization with SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file

from pixelrestore.exceptions import ChecksumMismatchError, ModelLoadError
from pixelrestore.models import BaseRestorationModel, build_model

DISALLOWED_PICKLE_SUFFIXES: frozenset[str] = frozenset({".pt", ".pth", ".pkl", ".pickle", ".bin"})


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _metadata_path_for(weights_path: Path) -> Path:
    return weights_path.with_suffix(".json")


def save_model(
    model: BaseRestorationModel,
    weights_path: str | Path,
    training_metadata: dict[str, Any] | None = None,
    dataset_fingerprints: list[str] | None = None,
    color_format: str | None = None,
) -> tuple[Path, Path]:
    """Save model weights in ``.safetensors`` format alongside a verified ``.json`` manifest."""
    w_path = Path(weights_path)
    if w_path.suffix.lower() != ".safetensors":
        w_path = w_path.with_suffix(".safetensors")
    w_path.parent.mkdir(parents=True, exist_ok=True)

    model_cfg = model.get_config()
    in_ch = int(model_cfg.get("in_channels", 3))
    inferred_color = color_format or ("L" if in_ch == 1 else "RGB")

    # Safetensors header metadata values must be strings
    st_meta = {
        "architecture": str(model_cfg["architecture"]),
        "architecture_version": str(model_cfg.get("architecture_version", "1.0.0")),
        "scale": str(model_cfg.get("scale", 1)),
        "color_format": inferred_color,
        "framework": "pixelrestore",
    }
    cpu_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(cpu_state, str(w_path), metadata=st_meta)
    weights_sha256 = sha256_file(w_path)

    manifest: dict[str, Any] = {
        "format": "pixelrestore-safetensors-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "weights_file": w_path.name,
        "weights_sha256": weights_sha256,
        "model_config": model_cfg,
        "scale": int(model_cfg.get("scale", 1)),
        "color_format": inferred_color,
        "architecture_version": str(model_cfg.get("architecture_version", "1.0.0")),
        "parameter_count": model.parameter_count(),
        "dataset_fingerprints": list(dataset_fingerprints or []),
        "training_metadata": training_metadata or {},
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    manifest["manifest_sha256"] = sha256_bytes(manifest_bytes)

    m_path = _metadata_path_for(w_path)
    m_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return w_path, m_path


def load_model(
    weights_path: str | Path,
    device: str = "cpu",
    verify_checksum: bool = True,
    architecture: str | None = None,
    **override_config: Any,
) -> tuple[BaseRestorationModel, dict[str, Any]]:
    """Safely load a ``.safetensors`` model and verify its JSON manifest + SHA-256 checksum.

    Refuses untrusted pickle-serialized files (``.pt``, ``.pth``, ``.pkl``, ``.bin``).
    """
    w_path = Path(weights_path)
    if w_path.suffix.lower() in DISALLOWED_PICKLE_SUFFIXES:
        raise ModelLoadError(
            f"Refusing to auto-load untrusted pickle checkpoint '{w_path}'. "
            "PixelRestore only loads verified .safetensors model packages."
        )
    if not w_path.exists():
        raise ModelLoadError(f"Model weights file does not exist: {w_path}")
    if w_path.suffix.lower() != ".safetensors":
        raise ModelLoadError(
            f"Unsupported model file extension '{w_path.suffix}'. Expected '.safetensors'."
        )

    m_path = _metadata_path_for(w_path)
    manifest: dict[str, Any] = {}
    if m_path.exists():
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        if verify_checksum and "weights_sha256" in manifest:
            actual_sha = sha256_file(w_path)
            expected_sha = str(manifest["weights_sha256"])
            if actual_sha != expected_sha:
                raise ChecksumMismatchError(
                    f"SHA-256 mismatch for '{w_path}': expected {expected_sha}, got {actual_sha}."
                )
    elif verify_checksum:
        raise ModelLoadError(
            f"Missing sidecar JSON metadata '{m_path}' required for checksum verification."
        )

    model_cfg = dict(manifest.get("model_config", {}))
    model_cfg.update({k: v for k, v in override_config.items() if v is not None})
    arch = architecture or model_cfg.pop("architecture", None)
    model_cfg.pop("architecture", None)
    if not arch:
        raise ModelLoadError(
            "Unable to determine model architecture from metadata; pass architecture=... explicitly."
        )

    model = build_model(str(arch), **model_cfg)
    state_dict = load_file(str(w_path), device=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, manifest
