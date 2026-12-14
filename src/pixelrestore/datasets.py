"""Dataset engine: validation, deduplication, fingerprinting, splitting, and patch loading."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from pixelrestore.degradation import DegradationPipeline, downsample_image
from pixelrestore.exceptions import CorruptedImageError, DatasetError
from pixelrestore.io import (
    ColorMode,
    image_to_tensor,
    inspect_image_file,
    is_supported_image_file,
    load_image,
)


@dataclass(frozen=True)
class ImageRecord:
    """Validated dataset entry tied to a canonical source image identifier."""

    source_id: str
    hq_path: str
    lq_path: str | None
    width: int
    height: int
    color_mode: str
    sha256: str
    dhash: str
    file_size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        """Convert record to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class DatasetReport:
    """Summary of dataset validation, resolution profile, duplicates, and fingerprint."""

    total_scanned: int
    valid_count: int
    corrupted_files: list[str]
    exact_duplicates: list[tuple[str, str]]
    near_duplicates: list[tuple[str, str]]
    min_resolution: tuple[int, int]
    max_resolution: tuple[int, int]
    color_modes: dict[str, int]
    fingerprint_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a JSON-serializable dictionary."""
        return asdict(self)


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(path: str | Path, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    with Image.open(path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.uint8)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """Compute bit Hamming distance between two equal-length hex digests."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def infer_source_id(path: Path) -> str:
    """Extract canonical source identifier so derived patches/crops share the same source_id.

    Recognizes suffixes like ``_patch01``, ``_crop02``, ``_deg``, ``_x2``, ``_x3``, ``_x4``.
    """
    stem = path.stem
    for marker in ("__patch", "_patch", "__crop", "_crop", "__deg", "_deg", "__lr", "_lr"):
        if marker in stem:
            stem = stem.split(marker, maxsplit=1)[0]
    return stem


class ImageDataset:
    """Managed collection of clean or paired LQ/HQ images with strict source-level splitting."""

    def __init__(
        self,
        records: list[ImageRecord],
        report: DatasetReport,
        color_mode: ColorMode = "RGB",
    ) -> None:
        self.records = records
        self.report = report
        self.color_mode: ColorMode = color_mode

    @classmethod
    def from_directory(
        cls,
        hq_dir: str | Path,
        lq_dir: str | Path | None = None,
        color_mode: ColorMode = "RGB",
        min_size: int = 16,
        deduplicate: bool = True,
        near_dup_threshold: int = 4,
    ) -> ImageDataset:
        """Scan local image directory (or paired HQ/LQ directories) and validate all images."""
        hq_root = Path(hq_dir)
        if not hq_root.exists() or not hq_root.is_dir():
            raise DatasetError(f"Dataset directory does not exist: {hq_root}")

        lq_map: dict[str, Path] = {}
        if lq_dir is not None:
            lq_root = Path(lq_dir)
            if not lq_root.exists() or not lq_root.is_dir():
                raise DatasetError(f"Low-quality dataset directory does not exist: {lq_root}")
            for candidate in sorted(lq_root.rglob("*")):
                if candidate.is_file() and is_supported_image_file(candidate):
                    lq_map[candidate.stem] = candidate
                    lq_map[infer_source_id(candidate)] = candidate

        candidates = sorted(
            p for p in hq_root.rglob("*") if p.is_file() and is_supported_image_file(p)
        )
        if not candidates:
            raise DatasetError(f"No supported images found in '{hq_root}'.")

        records: list[ImageRecord] = []
        corrupted: list[str] = []
        exact_dups: list[tuple[str, str]] = []
        near_dups: list[tuple[str, str]] = []
        seen_sha: dict[str, str] = {}
        seen_dhash: list[tuple[str, str]] = []
        color_modes: dict[str, int] = {}

        for path in candidates:
            try:
                meta = inspect_image_file(path)
                w = int(meta["width"])  # type: ignore[arg-type]
                h = int(meta["height"])  # type: ignore[arg-type]
                if w < min_size or h < min_size:
                    corrupted.append(f"{path} (below min_size={min_size}: {w}x{h})")
                    continue
                sha = compute_file_sha256(path)
                dhash = compute_dhash(path)
            except (CorruptedImageError, OSError, ValueError) as exc:
                corrupted.append(f"{path} ({exc})")
                continue

            if sha in seen_sha:
                exact_dups.append((str(path), seen_sha[sha]))
                if deduplicate:
                    continue
            else:
                seen_sha[sha] = str(path)

            is_near_dup = False
            for prev_dhash, prev_path in seen_dhash:
                if hamming_distance_hex(dhash, prev_dhash) <= near_dup_threshold:
                    near_dups.append((str(path), prev_path))
                    is_near_dup = True
                    break
            if is_near_dup and deduplicate:
                continue
            seen_dhash.append((dhash, str(path)))

            mode_str = str(meta["mode"])
            color_modes[mode_str] = color_modes.get(mode_str, 0) + 1

            lq_match: str | None = None
            if lq_dir is not None:
                found_lq = lq_map.get(path.stem) or lq_map.get(infer_source_id(path))
                if found_lq is None:
                    corrupted.append(f"{path} (missing matching LQ pair)")
                    continue
                try:
                    inspect_image_file(found_lq)
                except CorruptedImageError as exc:
                    corrupted.append(f"{found_lq} ({exc})")
                    continue
                lq_match = str(found_lq)

            records.append(
                ImageRecord(
                    source_id=infer_source_id(path),
                    hq_path=str(path),
                    lq_path=lq_match,
                    width=w,
                    height=h,
                    color_mode=mode_str,
                    sha256=sha,
                    dhash=dhash,
                    file_size_bytes=int(meta["file_size_bytes"]),  # type: ignore[arg-type]
                )
            )

        if not records:
            raise DatasetError(
                f"No valid images remained after validation in '{hq_root}'. "
                f"Corrupted/rejected: {len(corrupted)}"
            )

        min_res = (min(r.width for r in records), min(r.height for r in records))
        max_res = (max(r.width for r in records), max(r.height for r in records))
        fingerprint_payload = json.dumps(
            [{"sha256": r.sha256, "source_id": r.source_id, "lq": bool(r.lq_path)} for r in records],
            sort_keys=True,
        ).encode("utf-8")
        fingerprint = hashlib.sha256(fingerprint_payload).hexdigest()

        report = DatasetReport(
            total_scanned=len(candidates),
            valid_count=len(records),
            corrupted_files=corrupted,
            exact_duplicates=exact_dups,
            near_duplicates=near_dups,
            min_resolution=min_res,
            max_resolution=max_res,
            color_modes=color_modes,
            fingerprint_sha256=fingerprint,
        )
        return cls(records=records, report=report, color_mode=color_mode)

    @property
    def fingerprint(self) -> str:
        """Return deterministic SHA-256 dataset fingerprint."""
        return self.report.fingerprint_sha256

    def __len__(self) -> int:
        return len(self.records)

    def split(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> tuple[ImageDataset, ImageDataset, ImageDataset]:
        """Split dataset into ``(train, val, test)`` grouped strictly by ``source_id``.

        Grouping by ``source_id`` guarantees that patches or degraded derivatives from
        the same original image never leak across splits.
        """
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
            raise DatasetError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

        groups: dict[str, list[ImageRecord]] = {}
        for rec in self.records:
            groups.setdefault(rec.source_id, []).append(rec)

        source_ids = sorted(groups.keys())
        if len(source_ids) < 3:
            raise DatasetError(
                f"At least 3 distinct source images are required for a 3-way split; found {len(source_ids)}."
            )

        rng = random.Random(seed)
        rng.shuffle(source_ids)

        n_sources = len(source_ids)
        n_train = max(1, int(round(n_sources * train_ratio)))
        n_val = max(1, int(round(n_sources * val_ratio)))
        if n_train + n_val >= n_sources:
            n_train = max(1, n_sources - 2)
            n_val = 1
        train_ids = source_ids[:n_train]
        val_ids = source_ids[n_train : n_train + n_val]
        test_ids = source_ids[n_train + n_val :]

        def _subset(ids: list[str]) -> ImageDataset:
            sub_records = [rec for sid in ids for rec in groups[sid]]
            fp = hashlib.sha256(
                json.dumps([r.sha256 for r in sub_records], sort_keys=True).encode("utf-8")
            ).hexdigest()
            sub_report = DatasetReport(
                total_scanned=len(sub_records),
                valid_count=len(sub_records),
                corrupted_files=[],
                exact_duplicates=[],
                near_duplicates=[],
                min_resolution=(
                    min(r.width for r in sub_records),
                    min(r.height for r in sub_records),
                ),
                max_resolution=(
                    max(r.width for r in sub_records),
                    max(r.height for r in sub_records),
                ),
                color_modes=self.report.color_modes,
                fingerprint_sha256=fp,
            )
            return ImageDataset(records=sub_records, report=sub_report, color_mode=self.color_mode)

        train_ds, val_ds, test_ds = _subset(train_ids), _subset(val_ids), _subset(test_ids)
        assert_no_source_leakage(train_ds, val_ds, test_ds)
        return train_ds, val_ds, test_ds


def assert_no_source_leakage(*splits: ImageDataset) -> None:
    """Verify that no ``source_id`` appears in more than one split."""
    seen: dict[str, int] = {}
    for split_idx, ds in enumerate(splits):
        for rec in ds.records:
            if rec.source_id in seen and seen[rec.source_id] != split_idx:
                raise DatasetError(
                    f"Source leakage detected for source_id={rec.source_id!r} "
                    f"between split {seen[rec.source_id]} and split {split_idx}."
                )
            seen[rec.source_id] = split_idx


class PairedPatchDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset yielding spatially aligned ``(lq_tensor, hq_tensor)`` patches.

    Supports both pre-paired ``lq_path``/``hq_path`` records and on-the-fly synthetic
    degradations (super-resolution downsampling, Gaussian/blind denoising, or custom
    :class:`DegradationPipeline`).
    """

    def __init__(
        self,
        dataset: ImageDataset,
        task: str = "super-resolution",
        scale: int = 2,
        patch_size: int = 64,
        patches_per_image: int = 16,
        augment: bool = True,
        noise_sigma_range: tuple[float, float] = (15.0, 35.0),
        degradation: DegradationPipeline | None = None,
        upsample_lr_for_srcnn: bool = False,
        seed: int = 42,
        deterministic: bool = False,
    ) -> None:
        self.dataset = dataset
        self.task = task
        self.scale = scale if task == "super-resolution" else 1
        self.patch_size = patch_size
        self.patches_per_image = max(1, patches_per_image)
        self.augment = augment
        self.noise_sigma_range = noise_sigma_range
        self.degradation = degradation
        self.upsample_lr_for_srcnn = upsample_lr_for_srcnn
        self.seed = seed
        self.deterministic = deterministic
        self._cache: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}

    def __len__(self) -> int:
        return len(self.dataset) * self.patches_per_image

    def _load_pair(self, img_idx: int) -> tuple[np.ndarray, np.ndarray | None]:
        if img_idx in self._cache:
            return self._cache[img_idx]
        rec = self.dataset.records[img_idx]
        hq = load_image(rec.hq_path, color_mode=self.dataset.color_mode)
        lq = (
            load_image(rec.lq_path, color_mode=self.dataset.color_mode)
            if rec.lq_path is not None
            else None
        )
        if len(self._cache) < 256:
            self._cache[img_idx] = (hq, lq)
        return hq, lq

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_idx = index % len(self.dataset)
        hq, lq = self._load_pair(img_idx)
        rng = (
            random.Random(self.seed + index * 7919)
            if self.deterministic
            else random.Random(self.seed + index * 7919 + torch.randint(0, 1_000_000, (1,)).item())
        )

        # Ensure patch_size is divisible by scale and fits image
        hr_h, hr_w = hq.shape[:2]
        eff_patch = min(self.patch_size, hr_h, hr_w)
        eff_patch = max(self.scale * 4, (eff_patch // self.scale) * self.scale)
        if hr_h < eff_patch or hr_w < eff_patch:
            pad_h = max(0, eff_patch - hr_h)
            pad_w = max(0, eff_patch - hr_w)
            hq = np.pad(hq, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            if lq is not None:
                lq = np.pad(
                    lq,
                    ((0, pad_h // self.scale), (0, pad_w // self.scale), (0, 0)),
                    mode="reflect",
                )
            hr_h, hr_w = hq.shape[:2]

        # Align crop coordinates to scale multiples so LQ/HR alignment is exact
        lr_patch = eff_patch // self.scale
        max_ly = max(0, (hr_h // self.scale) - lr_patch)
        max_lx = max(0, (hr_w // self.scale) - lr_patch)
        ly = rng.randint(0, max_ly)
        lx = rng.randint(0, max_lx)
        hy, hx = ly * self.scale, lx * self.scale

        hq_patch = hq[hy : hy + eff_patch, hx : hx + eff_patch]
        if lq is not None:
            if lq.shape[:2] == hq.shape[:2] and self.scale == 1:
                lq_patch = lq[hy : hy + eff_patch, hx : hx + eff_patch]
            else:
                lq_patch = lq[ly : ly + lr_patch, lx : lx + lr_patch]
        else:
            lq_patch = self._synthesize_lq(hq_patch, rng, index)

        if self.augment:
            if rng.random() < 0.5:
                hq_patch = np.ascontiguousarray(hq_patch[:, ::-1])
                lq_patch = np.ascontiguousarray(lq_patch[:, ::-1])
            if rng.random() < 0.5:
                hq_patch = np.ascontiguousarray(hq_patch[::-1, :])
                lq_patch = np.ascontiguousarray(lq_patch[::-1, :])
            k_rot = rng.randint(0, 3)
            if k_rot > 0:
                hq_patch = np.ascontiguousarray(np.rot90(hq_patch, k=k_rot, axes=(0, 1)))
                lq_patch = np.ascontiguousarray(np.rot90(lq_patch, k=k_rot, axes=(0, 1)))

        if self.upsample_lr_for_srcnn and self.scale > 1 and lq_patch.shape[:2] != hq_patch.shape[:2]:
            from pixelrestore.degradation import upsample_image

            lq_patch = upsample_image(lq_patch, scale=self.scale, method="bicubic")

        return image_to_tensor(lq_patch, add_batch=False), image_to_tensor(hq_patch, add_batch=False)

    def _synthesize_lq(self, hq_patch: np.ndarray, rng: random.Random, index: int) -> np.ndarray:
        if self.degradation is not None:
            return self.degradation.apply(hq_patch, seed=self.seed + index).image
        if self.task == "super-resolution":
            return downsample_image(hq_patch, scale=self.scale, method="bicubic")
        if self.task == "denoising":
            sigma = rng.uniform(self.noise_sigma_range[0], self.noise_sigma_range[1])
            np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
            noise = np_rng.normal(0.0, sigma / 255.0, size=hq_patch.shape).astype(np.float32)
            return np.clip(hq_patch + noise, 0.0, 1.0).astype(np.float32)
        if self.task == "deblurring":
            from pixelrestore.degradation import add_gaussian_blur, add_motion_blur

            if rng.random() < 0.5:
                return add_gaussian_blur(hq_patch, kernel_size=7, sigma=rng.uniform(1.0, 2.2))
            return add_motion_blur(hq_patch, length=rng.choice([7, 9, 11]), angle_deg=rng.uniform(0.0, 180.0))
        if self.task == "jpeg":
            from pixelrestore.degradation import apply_jpeg_compression

            return apply_jpeg_compression(hq_patch, quality=rng.randint(20, 60))
        raise DatasetError(f"Unsupported task: {self.task!r}")
