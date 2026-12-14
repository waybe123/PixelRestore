# Changelog

All notable changes to PixelRestore will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-14

### Added
- Dataset validation, SHA-256 + dHash duplicate detection, deterministic dataset fingerprinting, and strict source-level train/val/test splitting (`ImageDataset`, `PairedPatchDataset`).
- Deterministic, seed-tracked synthetic image degradation pipeline (`DegradationPipeline`): bicubic/bilinear/area downsampling (2x/3x/4x), Gaussian/motion blur, Gaussian/Poisson/salt-and-pepper noise, and JPEG compression.
- Classical restoration baselines: Nearest/Bilinear/Bicubic/Lanczos interpolation, Gaussian/Median/Bilateral/Non-Local Means denoising, Wiener & Richardson-Lucy deconvolution, and Unsharp/Laplacian sharpening.
- Trainable PyTorch architectures implemented from scratch: `SRCNN`, `ESPCN` (sub-pixel `PixelShuffle`), `ResidualSRNetwork` (EDSR-inspired lightweight), `DnCNN`, `DeblurringNetwork`, and `JPEGArtifactNetwork`.
- Loss Function Engine (`L1`, `MSE`, `CharbonnierLoss`, `SSIMLoss`, `GradientConsistencyLoss`, `CombinedRestorationLoss`).
- Patch-based `RestorationTrainer` with AdamW, LR scheduling, gradient accumulation, gradient clipping, AMP mixed precision, early stopping, checkpoint resume, and per-epoch RAM/VRAM/PSNR/SSIM logging.
- Memory-bounded `TiledInference` with reflection padding and raised-cosine overlap feathering, plus RTX 3060 6 GB VRAM `HardwareProfile` and OOM recovery.
- Safe `.safetensors` + JSON manifest + SHA-256 model serialization (blocking untrusted pickle checkpoints).
- Optional ONNX export (`export_to_onnx`) with PyTorch vs ONNX Runtime numerical equivalence verification.
- Protocol-locked `QualityEvaluator` (PSNR, SSIM, MAE, MSE, diagnostic indicators, optional LPIPS).
- JSON-configurable multi-stage `RestorationPipeline`, high-level SDK (`SuperResolution`, `ImageDenoiser`, `ImageDeblurrer`), and full `pixelrestore` CLI.
- Reproducible benchmark suite on BSDS300, Set5, Set14, BSD100, and Kodak24 with real trained weights and static visual reports.
