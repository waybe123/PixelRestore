"""Hardware detection, RTX 3060 6GB execution profiles, and OOM-safe helpers."""

from __future__ import annotations

import gc
import logging
import os
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, TypeVar

import psutil
import torch

logger = logging.getLogger("pixelrestore.hardware")

T = TypeVar("T")


@dataclass(frozen=True)
class HardwareProfile:
    """Snapshot of detected CPU, RAM, and CUDA GPU capabilities."""

    platform_name: str
    cpu_name: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    total_ram_mb: float
    available_ram_mb: float
    cuda_available: bool
    gpu_name: str | None
    total_vram_mb: float
    available_vram_mb: float
    recommended_device: str
    profile_name: str
    recommended_tile_size: int
    recommended_tile_overlap: int
    recommended_batch_size: int
    supports_amp: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-compatible dictionary."""
        return asdict(self)


def _classify_profile(
    cuda_available: bool,
    total_vram_mb: float,
    available_ram_mb: float,
) -> tuple[str, int, int, int, bool]:
    """Select an execution profile tailored to available memory and GPU VRAM."""
    if not cuda_available:
        tile_size = 256 if available_ram_mb >= 4096 else 192
        return ("cpu_safe", tile_size, 16, 8, False)

    if total_vram_mb <= 4608:
        return ("cuda_4gb_compact", 256, 16, 8, True)
    if total_vram_mb <= 6656:
        # Tailored for 6 GB laptop GPUs such as NVIDIA RTX 3060 Laptop GPU
        return ("cuda_6gb_balanced", 384, 24, 16, True)
    if total_vram_mb <= 10240:
        return ("cuda_8gb_standard", 512, 32, 24, True)
    return ("cuda_high_vram", 768, 32, 32, True)


def detect_hardware(device_preference: str = "auto") -> HardwareProfile:
    """Detect system CPU, RAM, CUDA GPU, and recommend safe execution settings.

    Args:
        device_preference: ``"auto"``, ``"cpu"``, or ``"cuda"`` (or ``"cuda:N"``).

    Returns:
        Populated :class:`HardwareProfile`.
    """
    vm = psutil.virtual_memory()
    total_ram_mb = round(vm.total / (1024 * 1024), 2)
    available_ram_mb = round(vm.available / (1024 * 1024), 2)
    physical_cores = psutil.cpu_count(logical=False) or 1
    logical_cores = psutil.cpu_count(logical=True) or physical_cores

    cuda_available = torch.cuda.is_available()
    gpu_name: str | None = None
    total_vram_mb = 0.0
    available_vram_mb = 0.0

    if cuda_available:
        try:
            device_idx = 0
            if device_preference.startswith("cuda:"):
                device_idx = int(device_preference.split(":", maxsplit=1)[1])
            props = torch.cuda.get_device_properties(device_idx)
            gpu_name = props.name
            total_vram_mb = round(props.total_memory / (1024 * 1024), 2)
            free_bytes, _ = torch.cuda.mem_get_info(device_idx)
            available_vram_mb = round(free_bytes / (1024 * 1024), 2)
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("CUDA detected but device query failed: %s", exc)
            cuda_available = False

    if device_preference == "cpu":
        recommended_device = "cpu"
    elif device_preference.startswith("cuda"):
        recommended_device = device_preference if cuda_available else "cpu"
    else:
        recommended_device = "cuda" if cuda_available else "cpu"

    profile_name, tile_size, overlap, batch_size, supports_amp = _classify_profile(
        cuda_available=(recommended_device != "cpu" and cuda_available),
        total_vram_mb=total_vram_mb,
        available_ram_mb=available_ram_mb,
    )

    return HardwareProfile(
        platform_name=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_name=platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        cpu_cores_physical=physical_cores,
        cpu_cores_logical=logical_cores,
        total_ram_mb=total_ram_mb,
        available_ram_mb=available_ram_mb,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        total_vram_mb=total_vram_mb,
        available_vram_mb=available_vram_mb,
        recommended_device=recommended_device,
        profile_name=profile_name,
        recommended_tile_size=tile_size,
        recommended_tile_overlap=overlap,
        recommended_batch_size=batch_size,
        supports_amp=supports_amp,
    )


def select_device(device: str = "auto") -> torch.device:
    """Resolve ``"auto"``, ``"cpu"``, or ``"cuda"`` into a validated ``torch.device``."""
    normalized = device.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized.startswith("cuda"):
        if not torch.cuda.is_available():
            logger.warning("Requested CUDA device '%s' but CUDA is unavailable; falling back to CPU.", device)
            return torch.device("cpu")
        return torch.device(normalized)
    raise ValueError(f"Unsupported device specification: {device!r}")


def recommend_tile_size(
    width: int,
    height: int,
    scale: int = 1,
    device: str | torch.device = "auto",
    available_vram_mb: float | None = None,
) -> tuple[int, int]:
    """Recommend ``(tile_size, overlap)`` for a target image size and scale factor.

    Higher super-resolution scale factors expand intermediate activation tensors,
    so tile size is scaled down conservatively on 6 GB VRAM GPUs.
    """
    resolved = select_device(str(device)) if isinstance(device, str) else device
    if resolved.type == "cpu":
        base_tile = 256
        overlap = 16
    else:
        if available_vram_mb is None:
            try:
                free_bytes, _ = torch.cuda.mem_get_info(resolved)
                available_vram_mb = free_bytes / (1024 * 1024)
            except Exception:
                available_vram_mb = 4096.0
        if available_vram_mb < 2500:
            base_tile, overlap = 192, 16
        elif available_vram_mb < 5000:
            base_tile, overlap = 320, 24
        elif available_vram_mb < 7500:
            base_tile, overlap = 384, 24
        else:
            base_tile, overlap = 512, 32

    if scale >= 4:
        base_tile = min(base_tile, 256)
    elif scale == 3:
        base_tile = min(base_tile, 320)

    max_dim = max(width, height)
    if max_dim <= base_tile:
        return (max_dim, min(overlap, max(8, max_dim // 8)))
    return (base_tile, overlap)


def get_memory_snapshot(device: torch.device | None = None) -> dict[str, float]:
    """Return current process RSS RAM (MB) and CUDA allocated/peak VRAM (MB)."""
    proc = psutil.Process(os.getpid())
    rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    snapshot: dict[str, float] = {"ram_rss_mb": rss_mb, "vram_allocated_mb": 0.0, "vram_peak_mb": 0.0}
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        snapshot["vram_allocated_mb"] = round(torch.cuda.memory_allocated(device) / (1024 * 1024), 2)
        snapshot["vram_peak_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    return snapshot


def reset_peak_memory(device: torch.device | None = None) -> None:
    """Reset CUDA peak memory statistics when running on CUDA."""
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def unload_model(model: torch.nn.Module | None, device: torch.device | None = None) -> None:
    """Release model references and clear CUDA cache safely."""
    if model is not None:
        try:
            model.cpu()
        except Exception:
            pass
    gc.collect()
    if (device is None or device.type == "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_oom_error(exc: BaseException) -> bool:
    """Return True if an exception indicates CUDA or host out-of-memory."""
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def oom_safe_execute(
    fn: Callable[[], T],
    fallback_fn: Callable[[], T] | None = None,
    device: torch.device | None = None,
) -> T:
    """Execute ``fn`` and gracefully recover on CUDA OOM using ``fallback_fn`` if supplied."""
    try:
        return fn()
    except RuntimeError as exc:
        if not is_oom_error(exc):
            raise
        logger.warning("Out-of-memory detected during execution; freeing GPU cache.")
        gc.collect()
        if (device is None or device.type == "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if fallback_fn is not None:
            return fallback_fn()
        raise
