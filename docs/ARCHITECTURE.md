# Architecture & Design Notes

## Overview

PixelRestore is organized into clean, independent layers inside `src/pixelrestore/`:

1. **Safe I/O & Validation (`io.py`, `datasets.py`)**:
   - Decompression bomb limits (`MAX_IMAGE_PIXELS`), dimension caps, and source overwrite guards.
   - SHA-256 exact deduplication + 64-bit dHash perceptual deduplication.
   - Source-level dataset splitting preventing patch/variant leakage across splits.
2. **Degradation & Classical Baselines (`degradation.py`, `classical.py`)**:
   - Deterministic seeded operations for SR downsampling (2x/3x/4x), blurs, noise models, and JPEG compression.
   - Classical baselines for side-by-side neural vs classical evaluation.
3. **Neural Restoration Models (`models/`)**:
   - `SRCNN`: Three-layer CNN operating on bicubic-upsampled LR input with optional residual skip.
   - `ESPCN`: Feature extraction in LR space followed by sub-pixel convolution (`nn.PixelShuffle`).
   - `ResidualSRNetwork`: EDSR-inspired lightweight residual architecture (BatchNorm-free residual blocks + global skip + PixelShuffle), sized for 6 GB VRAM GPUs.
   - `DnCNN`: Residual noise prediction network returning `x - n_hat` for multi-level/blind Gaussian denoising.
   - `DeblurringNetwork`: Multi-scale dilated residual CNN for Gaussian and synthetic linear motion blur.
   - `JPEGArtifactNetwork`: Compact residual CNN for JPEG blocking/ringing artifact reduction.
4. **Training, Evaluation & Serialization (`losses.py`, `trainer.py`, `metrics.py`, `serialization.py`)**:
   - Patch-based training with exact LR/HR spatial alignment across flips and 90° rotations.
   - Protocol-locked `QualityEvaluator` separating RGB and Y-luminance evaluations.
   - Safetensors + JSON manifest + SHA-256 verification (blocking untrusted pickle checkpoints).
5. **Hardware-Aware Tiled Execution (`hardware.py`, `tiling.py`, `pipeline.py`, `sdk.py`, `cli.py`)**:
   - Automatic RTX 3060 6 GB VRAM profile detection, OOM fallback, and raised-cosine overlap feathering.

## Known Limitations & Future Roadmap (Post-v1.0.0)

- Neural restoration hallucinates plausible high-frequency textures from training priors and does not guarantee recovery of lost true ground-truth details.
- `DeblurringNetwork` targets Gaussian and synthetic linear motion blur only; severe spatially varying real-world camera shake remains out of scope for v1.0.0.
- Full-scale perceptual loss (e.g., VGG feature loss) and heavy transformer backbones (SwinIR/Restormer) are deferred beyond v1.0.0 to keep runtime dependencies minimal and 6 GB VRAM friendly.
- JPEG artifact reduction (`JPEGArtifactNetwork`) is included as a lightweight module and CLI/SDK target; dedicated large-scale JPEG quality-sweep training is planned for a future release.
