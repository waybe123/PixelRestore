<p align="center">
  <img src="docs/assets/logo.svg" alt="PixelRestore Logo" width="640" />
</p>

<p align="center">
  An independent, reproducible Python image restoration framework featuring trainable PyTorch architectures, classical image processing baselines, memory-efficient tiled inference, safe <code>safetensors</code> serialization, and protocol-locked quality benchmarks.
</p>

---

## Architecture Overview

<p align="center">
  <img src="docs/assets/architecture.svg" alt="PixelRestore Architecture Diagram" width="880" />
</p>

## Core Features

- **Dataset Engine (`ImageDataset`, `PairedPatchDataset`)**: Supports PNG, JPEG, WEBP, BMP, and TIFF; corrupted-file rejection; SHA-256 exact deduplication and 64-bit dHash near-duplicate detection; deterministic dataset fingerprinting; and strict **source-level** train/val/test splitting so patches or degraded variants never leak across splits.
- **Deterministic Degradation Engine (`DegradationPipeline`)**: Bicubic/bilinear/area downsampling (2x, 3x, 4x), Gaussian blur, synthetic linear motion blur, Gaussian/Poisson/salt-and-pepper noise, JPEG re-encoding, and chained degradations with recorded per-step seeds.
- **Classical Restoration Baselines**: Nearest/Bilinear/Bicubic/Lanczos upsampling, Gaussian/Median/Bilateral/Non-Local Means denoising, Wiener and Richardson-Lucy deconvolution, and Unsharp/Laplacian sharpening.
- **Trainable Neural Architectures (Implemented from Scratch)**:
  - **`SRCNN`** (Dong et al. style): 3-stage CNN operating on bicubic-upsampled LR input with configurable channels, kernel sizes, and residual skip.
  - **`ESPCN`** (Shi et al. style): Feature extraction in low-resolution space followed by sub-pixel convolution (`nn.PixelShuffle`) for 2x, 3x, and 4x upsampling.
  - **`ResidualSRNetwork`** (EDSR-inspired lightweight): BatchNorm-free residual blocks with local residual scaling, global feature aggregation, and PixelShuffle upsampling tailored for 6 GB VRAM GPUs.
  - **`DnCNN`**: Residual noise prediction network (`x - predicted_noise`) supporting single-level and blind multi-level Gaussian denoising.
  - **`DeblurringNetwork`**: Multi-scale dilated residual CNN for Gaussian and synthetic linear motion blur restoration.
  - **`JPEGArtifactNetwork`**: Compact residual CNN for JPEG blocking and ringing artifact reduction.
- **Training & Loss Engine (`RestorationTrainer`)**: L1, MSE, Charbonnier, SSIM, Gradient Consistency, and combined losses; patch-based training with spatially aligned flips/90° rotations; AdamW, LR scheduling, gradient accumulation/clipping, AMP mixed precision, early stopping, checkpoint resume, and per-epoch RAM/VRAM/PSNR/SSIM telemetry.
- **Hardware-Aware Tiled Inference (`TiledInference`)**: Automatic hardware profile detection (including RTX 3060 6 GB VRAM profile), reflection boundary padding, raised-cosine overlap feathering, seam diagnostics, and OOM fallback.
- **Safe Model Serialization & Optional ONNX Export**: `.safetensors` weights + JSON metadata manifest + SHA-256 verification (refuses untrusted `.pt`/`.pth` pickle files in `load_model()`).
- **Zero Telemetry & Path Safety**: 100% local execution, decompression bomb limits, output dimension bounds, and silent source-overwrite protection.

---

## Installation

### From GitHub (v1.0.0 or `main`)

```bash
pip install "git+https://github.com/waybe123/PixelRestore.git@v1.0.0"
```

Or install from source in a virtual environment (Python 3.10–3.12; verified on Windows 11 x64 with Python 3.12.9 and PyTorch `2.14.1+cu126`, and Ubuntu CI across Python 3.10, 3.11, and 3.12):

```bash
git clone https://github.com/waybe123/PixelRestore.git
cd PixelRestore
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

Optional extras:

```bash
pip install -e ".[onnx]"        # ONNX export & ONNX Runtime verification
pip install -e ".[perceptual]"  # Optional LPIPS perceptual metric
```

---

## Quick Start

### Python SDK

```python
from pixelrestore import SuperResolution, ImageDenoiser

# Super-resolution with verified .safetensors weights
upscaler = SuperResolution(architecture="espcn", scale=2, device="auto")
upscaler.load("espcn_x2.safetensors")
sr_result = upscaler.restore("input.jpg")
sr_result.save("restored_x2.png")

# Blind Gaussian denoising with DnCNN
denoiser = ImageDenoiser(architecture="dncnn", device="auto")
denoiser.load("dncnn.safetensors")
dn_result = denoiser.restore("noisy.png")
dn_result.save("denoised.png")
```

### Training & Evaluation in Python

```python
from pixelrestore import ESPCN, ImageDataset, RestorationTrainer, TrainingConfig, save_model

ds = ImageDataset.from_directory("data/bsds300/train")
train_ds, val_ds, test_ds = ds.split(0.80, 0.15, 0.05, seed=42)

model = ESPCN(in_channels=3, scale=2, feature_channels=64, mapping_channels=32)
trainer = RestorationTrainer(model, TrainingConfig(task="super-resolution", scale=2, epochs=25))
summary = trainer.fit(train_ds, val_ds, output_dir="runs/espcn_x2")
save_model(model, "trained_models/espcn_x2.safetensors", training_metadata=summary.to_dict())
```

### CLI Examples

```bash
pixelrestore --version
pixelrestore inspect data/set14
pixelrestore degrade input.png --output lr.png --scale 2 --noise-sigma 15
pixelrestore train --task super-resolution --model espcn --scale 2 --dataset data/bsds300/train -o runs/espcn_x2
pixelrestore upscale lr.png --model trained_models/espcn_x2.safetensors --output restored.png
pixelrestore denoise noisy.png --model trained_models/dncnn.safetensors --output denoised.png
pixelrestore evaluate restored.png --reference ground_truth.png --color-space RGB --border-crop 2
pixelrestore benchmark --model trained_models/espcn_x2.safetensors --resolutions 256x256 512x512 1024x1024 --tiled --amp
```

---

## Real Training & Benchmark Results

All models below were trained from scratch on **BSDS300/train** (160 train / 30 validation images split strictly by `source_id`, zero leakage) using an **NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)** and **Intel Core i7-12700H (16 GB RAM)**, and evaluated on held-out **Set5**, **Set14**, **BSD100 (BSDS300/test)**, and **Kodak24** datasets.

### Trained Models Summary

| Model | Task | Scale | Params | Epochs (Best) | Best Val PSNR | Train Duration | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `srcnn_x2` | Super-Resolution | 2x | 69,251 | 13 (3) | 29.970 dB | 51.27 s | 125.7 MB |
| `espcn_x2` | Super-Resolution | 2x | 26,796 | 25 (24) | 30.586 dB | 81.56 s | 28.2 MB |
| `espcn_x4` | Super-Resolution | 4x | 37,200 | 25 (23) | 25.437 dB | 78.46 s | 19.4 MB |
| `residual_sr_x2` | Super-Resolution | 2x | 355,971 | 25 (24) | 30.982 dB | 147.89 s | 89.7 MB |
| `dncnn` | Denoising (sigma 15–35) | 1x | 169,296 | 25 (22) | 30.269 dB | 195.87 s | 183.9 MB |
| `deblur_net` | Deblurring | 1x | 248,123 | 20 (17) | 32.030 dB | 197.05 s | 155.5 MB |

<p align="center">
  <img src="benchmarks/results/training_curves.png" alt="Training Loss and Validation PSNR Curves" width="820" />
</p>

### 2x Super-Resolution: Classical vs Neural (Held-Out Datasets)

*Protocol: RGB, `data_range=1.0`, `border_crop=2` (and Y-channel luminance reported separately in `benchmarks/BENCHMARK_REPORT.md`).*

| Dataset | Nearest | Bilinear | Bicubic | Lanczos | SRCNN | ESPCN | ResidualSR (Best) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Set5** (PSNR / SSIM) | 28.797 / 0.8972 | 31.401 / 0.9155 | 32.529 / 0.9280 | 32.531 / 0.9247 | 32.529 / 0.9280 | 33.616 / 0.9377 | **34.230 / 0.9417** |
| **Set14** (PSNR / SSIM) | 26.664 / 0.8516 | 28.260 / 0.8540 | 28.965 / 0.8748 | 28.814 / 0.8694 | 28.965 / 0.8748 | 29.640 / 0.8810 | **29.974 / 0.8853** |
| **BSD100** (PSNR / SSIM) | 26.845 / 0.8468 | 28.058 / 0.8425 | 28.567 / 0.8674 | 28.331 / 0.8614 | 28.567 / 0.8674 | 29.182 / 0.8759 | **29.556 / 0.8812** |
| **Kodak24** (PSNR / SSIM) | 28.149 / 0.8642 | 29.334 / 0.8623 | 29.864 / 0.8822 | 29.606 / 0.8755 | 29.864 / 0.8822 | 30.556 / 0.8916 | **31.050 / 0.8978** |

*Note: On the Y luminance channel (`border_crop=2`), `ResidualSR` achieves **36.331 dB / 0.9577** on Set5, **31.980 dB / 0.9092** on Set14, **30.890 dB / 0.8901** on BSD100, and **32.467 dB / 0.9097** on Kodak24. Shallow image-space `SRCNN` converged near the bicubic residual identity (`32.529 dB` on Set5) before early stopping at epoch 13, whereas sub-pixel `ESPCN` and `ResidualSR` delivered +1.09 dB to +1.70 dB gains over Bicubic.*

### 4x Super-Resolution (RGB, `border_crop=4`)

| Dataset | Nearest | Bilinear | Bicubic | Lanczos | ESPCN-4x |
| --- | --- | --- | --- | --- | --- |
| **Set5** | 23.419 / 0.7214 | 25.895 / 0.7831 | 25.966 / 0.7858 | 25.744 / 0.7711 | **26.343 / 0.7988** |
| **Set14** | 21.737 / 0.6343 | 23.588 / 0.6783 | 23.373 / 0.6807 | 23.131 / 0.6656 | **23.902 / 0.6879** |
| **Kodak24** | 23.442 / 0.6586 | 24.918 / 0.6933 | 24.480 / 0.6880 | 24.229 / 0.6741 | **25.246 / 0.7088** |

### Gaussian Denoising (`sigma=25`, RGB) & Deblurring (`k=7, sigma=1.5`, RGB)

| Task / Dataset | Input | Gaussian / Wiener | Median / RL | Bilateral | NLM | Neural (`DnCNN` / `DeblurNet`) |
| --- | --- | --- | --- | --- | --- | --- |
| **Denoise Kodak24** | 20.441 / 0.3501 | 26.411 / 0.6775 | 25.447 / 0.5594 | 21.855 / 0.4050 | 28.811 / 0.7667 | **30.140 / 0.8159** |
| **Denoise Set14** | 20.601 / 0.4323 | 25.686 / 0.7018 | 25.149 / 0.6149 | 21.982 / 0.4911 | 27.777 / 0.7621 | **28.527 / 0.8018** |
| **Deblur Set14** | 25.580 / 0.7591 | 29.089 / 0.8743 | 23.961 / 0.7975 | — | — | **29.909 / 0.8926** |

---

## Real Visual Comparisons (Generated from Trained Models)

<p align="center">
  <img src="benchmarks/results/before_after_sr_butterfly.png" alt="Set5 Butterfly 2x Super-Resolution Comparison" width="800" />
</p>

<p align="center">
  <img src="benchmarks/results/before_after_denoise_kodim.png" alt="Kodak24 Denoising Comparison" width="860" />
</p>

<p align="center">
  <img src="benchmarks/results/before_after_deblur.png" alt="Set14 Deblurring Comparison" width="820" />
</p>

---

## CPU vs GPU Performance & Tiled Inference

<p align="center">
  <img src="benchmarks/results/latency_memory_comparison.png" alt="CPU vs CUDA Latency Comparison" width="760" />
</p>

Selected P50 latency and memory numbers (full matrix in [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md)):

| Model | Device / Precision | Mode | Resolution | P50 Latency | Throughput | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| `espcn_x2` | CPU FP32 | full | 512x512 | 29.12 ms | 34.32 img/s | — |
| `espcn_x2` | CUDA FP32 | full | 512x512 | 19.83 ms | 50.04 img/s | 40.2 MB |
| `espcn_x2` | CUDA AMP FP16 | full | 512x512 | 9.29 ms | 112.61 img/s | 30.2 MB |
| `espcn_x2` | CUDA AMP FP16 | tiled | 1920x1080 | 133.02 ms | 7.68 img/s | 30.2 MB |
| `espcn_x2` | CUDA AMP FP16 | tiled | 3840x2160 | 657.84 ms | 1.54 img/s | 30.2 MB |
| `residual_sr_x2` | CPU FP32 | full | 512x512 | 392.34 ms | 2.54 img/s | — |
| `residual_sr_x2` | CUDA AMP FP16 | full | 512x512 | 16.79 ms | 58.98 img/s | 79.0 MB |
| `residual_sr_x2` | CUDA AMP FP16 | tiled | 1920x1080 | 236.39 ms | 4.19 img/s | 79.0 MB |
| `dncnn` | CUDA AMP FP16 | tiled | 3840x2160 | 1489.02 ms | 0.67 img/s | 30.5 MB |

Tiled vs full-image boundary consistency on 512x512 (`tile_size=128, overlap=24`): global MAE ranges from `0.0000019` (`srcnn_x2`) to `0.0001480` (`deblur_net`), with tile-boundary MAE between `0.0000179` and `0.0001524`.

---

## Known Limitations

- **Synthetic Degradation Scope**: Models trained with `DegradationPipeline` target bicubic downsampling, additive Gaussian noise, and synthetic Gaussian/linear motion blur. Real-world camera raw noise, demosaicing, lens aberrations, and spatially varying motion blur differ from synthetic degradations.
- **Estimated Details**: Neural restoration predicts plausible high-frequency structure from learned priors and can hallucinate textures or introduce artifacts; outputs must not be treated as guaranteed recovery of lost ground-truth information.
- **Pipeline Risk**: Chaining multiple sequential restoration operations (denoise -> deblur -> super-res -> sharpen) can accumulate ringing or oversmoothing artifacts.
- **Post-v1.0.0 Scope**: Dedicated large-scale training for `JPEGArtifactNetwork`, VGG perceptual feature losses, and transformer restoration backbones are deferred to future releases.

---

## Documentation & License

- [Benchmark Report](benchmarks/BENCHMARK_REPORT.md)
- [Datasets & Licensing Notes](docs/DATASETS.md)
- [Architecture Notes](docs/ARCHITECTURE.md)
- [Security Policy](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [Contributing Guide](CONTRIBUTING.md)

Released under the [MIT License](LICENSE).
