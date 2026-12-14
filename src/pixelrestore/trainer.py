"""Patch-based restoration training engine with monitoring, AMP, and checkpoint resume."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from pixelrestore.datasets import ImageDataset, PairedPatchDataset, assert_no_source_leakage
from pixelrestore.degradation import downsample_image, upsample_image
from pixelrestore.exceptions import ConfigurationError
from pixelrestore.hardware import get_memory_snapshot, reset_peak_memory, select_device
from pixelrestore.io import image_to_tensor, load_image, save_image, tensor_to_image
from pixelrestore.losses import build_loss
from pixelrestore.metrics import EvaluationProtocol, QualityEvaluator
from pixelrestore.models.base import BaseRestorationModel


@dataclass
class TrainingConfig:
    """Hyperparameters and runtime controls for :class:`RestorationTrainer`."""

    task: str = "super-resolution"
    scale: int = 2
    patch_size: int = 64
    patches_per_image: int = 24
    batch_size: int = 16
    epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    loss_name: str = "l1"
    scheduler: str = "cosine"
    grad_accum_steps: int = 1
    grad_clip_norm: float = 1.0
    mixed_precision: bool = True
    early_stopping_patience: int = 10
    device: str = "auto"
    seed: int = 42
    noise_sigma_range: tuple[float, float] = (15.0, 35.0)
    num_workers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpochMetrics:
    """Telemetry recorded after each training epoch."""

    epoch: int
    train_loss: float
    val_loss: float
    val_psnr: float
    val_ssim: float
    learning_rate: float
    duration_s: float
    images_per_sec: float
    peak_ram_mb: float
    peak_vram_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingSummary:
    """Complete training history and best checkpoint metadata."""

    model_name: str
    scale: int
    task: str
    epochs_completed: int
    best_epoch: int
    best_val_psnr: float
    best_val_ssim: float
    total_duration_s: float
    dataset_train_images: int
    dataset_val_images: int
    dataset_fingerprint: str
    seed: int
    device: str
    history: list[EpochMetrics] = field(default_factory=list)
    checkpoint_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["history"] = [m.to_dict() for m in self.history]
        return payload


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RestorationTrainer:
    """Trains neural restoration models with real backpropagation and full epoch telemetry.

    Strict leakage control:
        Validation is evaluated solely on ``val_dataset``. The final test split is never
        inspected or used for early stopping or model selection during training.
    """

    def __init__(
        self,
        model: BaseRestorationModel,
        config: TrainingConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or TrainingConfig(task=model.task_type, scale=model.scale)
        self.device = select_device(self.config.device)
        self.model.to(self.device)
        self.criterion: nn.Module = build_loss(self.config.loss_name).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.scheduler = self._build_scheduler()
        self.use_amp = bool(self.config.mixed_precision and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.history: list[EpochMetrics] = []
        self.best_val_psnr: float = -1.0
        self.best_val_ssim: float = 0.0
        self.best_epoch: int = 0
        self.start_epoch: int = 1
        self.best_state_dict: dict[str, torch.Tensor] | None = None

    def _build_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler | None:
        sched = self.config.scheduler.strip().lower()
        if sched == "none":
            return None
        if sched == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, self.config.epochs), eta_min=1e-6
            )
        if sched == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=max(1, self.config.epochs // 3), gamma=0.5
            )
        if sched == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", factor=0.5, patience=3
            )
        raise ConfigurationError(f"Unsupported scheduler: {self.config.scheduler!r}")

    def _prepare_val_samples(
        self,
        val_dataset: ImageDataset,
        max_samples: int = 16,
    ) -> list[tuple[torch.Tensor, torch.Tensor, np.ndarray]]:
        """Build fixed deterministic validation pairs for reproducible epoch evaluation."""
        samples: list[tuple[torch.Tensor, torch.Tensor, np.ndarray]] = []
        scale = self.config.scale if self.config.task == "super-resolution" else 1
        for idx, rec in enumerate(val_dataset.records[:max_samples]):
            hq = load_image(rec.hq_path, color_mode=val_dataset.color_mode)
            if scale > 1:
                h = (hq.shape[0] // scale) * scale
                w = (hq.shape[1] // scale) * scale
                hq = hq[:h, :w]
            if rec.lq_path is not None:
                lq = load_image(rec.lq_path, color_mode=val_dataset.color_mode)
            elif self.config.task == "super-resolution":
                lq = downsample_image(hq, scale=scale, method="bicubic")
            elif self.config.task == "denoising":
                mid_sigma = 0.5 * (
                    self.config.noise_sigma_range[0] + self.config.noise_sigma_range[1]
                )
                rng = np.random.default_rng(self.config.seed + 9000 + idx)
                noise = rng.normal(0.0, mid_sigma / 255.0, size=hq.shape).astype(np.float32)
                lq = np.clip(hq + noise, 0.0, 1.0).astype(np.float32)
            elif self.config.task == "deblurring":
                from pixelrestore.degradation import add_gaussian_blur

                lq = add_gaussian_blur(hq, kernel_size=7, sigma=1.5)
            else:
                from pixelrestore.degradation import apply_jpeg_compression

                lq = apply_jpeg_compression(hq, quality=40)

            if self.model.expects_upsampled_input and scale > 1 and lq.shape[:2] != hq.shape[:2]:
                lq = upsample_image(lq, scale=scale, method="bicubic")
            samples.append((image_to_tensor(lq, add_batch=True), image_to_tensor(hq, add_batch=True), hq))
        return samples

    def save_checkpoint(self, path: str | Path, epoch: int) -> Path:
        """Save resumable training checkpoint (weights + optimizer + scheduler + history)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "best_state_dict": self.best_state_dict,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state_dict": self.scaler.state_dict() if self.use_amp else None,
            "best_val_psnr": self.best_val_psnr,
            "best_val_ssim": self.best_val_ssim,
            "best_epoch": self.best_epoch,
            "history": [m.to_dict() for m in self.history],
            "config": self.config.to_dict(),
            "model_config": self.model.get_config(),
        }
        torch.save(payload, out)
        return out

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore trainer state from a training checkpoint created by ``save_checkpoint``."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.best_state_dict = ckpt.get("best_state_dict")
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if self.use_amp and ckpt.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.best_val_psnr = float(ckpt.get("best_val_psnr", -1.0))
        self.best_val_ssim = float(ckpt.get("best_val_ssim", 0.0))
        self.best_epoch = int(ckpt.get("best_epoch", 0))
        self.history = [EpochMetrics(**row) for row in ckpt.get("history", [])]
        self.start_epoch = int(ckpt["epoch"]) + 1
        return self.start_epoch

    def fit(
        self,
        train_dataset: ImageDataset,
        val_dataset: ImageDataset,
        output_dir: str | Path | None = None,
        save_visual_samples: bool = True,
    ) -> TrainingSummary:
        """Run full training loop with validation monitoring, early stopping, and artifacts."""
        assert_no_source_leakage(train_dataset, val_dataset)
        set_deterministic_seed(self.config.seed)

        train_patches = PairedPatchDataset(
            dataset=train_dataset,
            task=self.config.task,
            scale=self.config.scale,
            patch_size=self.config.patch_size,
            patches_per_image=self.config.patches_per_image,
            augment=True,
            noise_sigma_range=self.config.noise_sigma_range,
            upsample_lr_for_srcnn=self.model.expects_upsampled_input,
            seed=self.config.seed,
        )
        loader = DataLoader(
            train_patches,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
        )
        val_samples = self._prepare_val_samples(val_dataset)
        evaluator = QualityEvaluator(
            EvaluationProtocol(
                color_space="RGB" if self.model.in_channels == 3 else "Y",
                data_range=1.0,
                border_crop=0,
                scale=self.model.scale,
            )
        )

        out_root = Path(output_dir) if output_dir is not None else None
        if out_root is not None:
            out_root.mkdir(parents=True, exist_ok=True)
            if save_visual_samples and val_samples:
                save_image(tensor_to_image(val_samples[0][0]), out_root / "val_sample_input.png")
                save_image(val_samples[0][2], out_root / "val_sample_target.png")

        start_wall = time.perf_counter()
        no_improve_epochs = 0
        accum_steps = max(1, self.config.grad_accum_steps)
        ckpt_path: Path | None = None

        for epoch in range(self.start_epoch, self.config.epochs + 1):
            epoch_start = time.perf_counter()
            reset_peak_memory(self.device)
            self.model.train()
            running_loss = 0.0
            sample_count = 0
            self.optimizer.zero_grad(set_to_none=True)

            for step_idx, (lq_batch, hq_batch) in enumerate(loader):
                lq_batch = lq_batch.to(self.device, non_blocking=True)
                hq_batch = hq_batch.to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    pred = self.model(lq_batch)
                    loss = self.criterion(pred, hq_batch) / accum_steps

                self.scaler.scale(loss).backward()
                if (step_idx + 1) % accum_steps == 0 or (step_idx + 1) == len(loader):
                    if self.config.grad_clip_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.grad_clip_norm
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

                bs = lq_batch.shape[0]
                running_loss += float(loss.item()) * accum_steps * bs
                sample_count += bs

            train_loss = running_loss / max(1, sample_count)
            val_loss, val_psnr, val_ssim, first_pred_img = self._evaluate_val(
                val_samples, evaluator
            )

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_psnr)
                else:
                    self.scheduler.step()

            epoch_dur = max(1e-6, time.perf_counter() - epoch_start)
            mem = get_memory_snapshot(self.device)
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            metrics = EpochMetrics(
                epoch=epoch,
                train_loss=round(train_loss, 6),
                val_loss=round(val_loss, 6),
                val_psnr=round(val_psnr, 4),
                val_ssim=round(val_ssim, 6),
                learning_rate=round(current_lr, 8),
                duration_s=round(epoch_dur, 4),
                images_per_sec=round(sample_count / epoch_dur, 2),
                peak_ram_mb=mem["ram_rss_mb"],
                peak_vram_mb=mem["vram_peak_mb"],
            )
            self.history.append(metrics)

            if val_psnr > self.best_val_psnr:
                self.best_val_psnr = val_psnr
                self.best_val_ssim = val_ssim
                self.best_epoch = epoch
                self.best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }
                no_improve_epochs = 0
                if out_root is not None and save_visual_samples and first_pred_img is not None:
                    save_image(first_pred_img, out_root / f"val_sample_epoch_{epoch:03d}.png")
            else:
                no_improve_epochs += 1

            if out_root is not None:
                ckpt_path = self.save_checkpoint(out_root / "last_checkpoint.pt", epoch)

            if (
                self.config.early_stopping_patience > 0
                and no_improve_epochs >= self.config.early_stopping_patience
            ):
                break

        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)
            self.model.to(self.device)

        total_dur = round(time.perf_counter() - start_wall, 4)
        summary = TrainingSummary(
            model_name=self.model.architecture_name,
            scale=self.model.scale,
            task=self.config.task,
            epochs_completed=len(self.history),
            best_epoch=self.best_epoch,
            best_val_psnr=round(self.best_val_psnr, 4),
            best_val_ssim=round(self.best_val_ssim, 6),
            total_duration_s=total_dur,
            dataset_train_images=len(train_dataset),
            dataset_val_images=len(val_dataset),
            dataset_fingerprint=train_dataset.fingerprint,
            seed=self.config.seed,
            device=str(self.device),
            history=self.history,
            checkpoint_path=str(ckpt_path) if ckpt_path else None,
        )
        if out_root is not None:
            (out_root / "training_summary.json").write_text(
                json.dumps(summary.to_dict(), indent=2), encoding="utf-8"
            )
        return summary

    def _evaluate_val(
        self,
        val_samples: list[tuple[torch.Tensor, torch.Tensor, np.ndarray]],
        evaluator: QualityEvaluator,
    ) -> tuple[float, float, float, np.ndarray | None]:
        self.model.eval()
        losses: list[float] = []
        psnrs: list[float] = []
        ssims: list[float] = []
        first_pred: np.ndarray | None = None

        with torch.no_grad():
            for idx, (lq_t, hq_t, hq_np) in enumerate(val_samples):
                lq_dev = lq_t.to(self.device)
                hq_dev = hq_t.to(self.device)
                pred_t = self.model(lq_dev).clamp(0.0, 1.0)
                loss_val = float(self.criterion(pred_t, hq_dev).item())
                pred_np = tensor_to_image(pred_t)
                if idx == 0:
                    first_pred = pred_np
                res = evaluator.evaluate(pred_np, hq_np, include_diagnostics=False)
                losses.append(loss_val)
                psnrs.append(float(res["psnr_db"]))
                ssims.append(float(res["ssim"]))

        if not losses:
            return (0.0, 0.0, 0.0, None)
        return (
            float(np.mean(losses)),
            float(np.mean(psnrs)),
            float(np.mean(ssims)),
            first_pred,
        )
