# Datasets & Licensing

PixelRestore does **not** redistribute raw third-party datasets inside the Git repository or Python wheel.
Use `scripts/download_datasets.py` to fetch standard academic benchmark datasets locally into `./data/` (gitignored):

| Dataset | Role in Experiments | Count | Source / License Notes |
| --- | --- | --- | --- |
| **BSDS300 (train)** | Training & Validation (80/15/5 source-level split) | 200 | UC Berkeley Computer Vision Group (research / educational use) |
| **BSDS300 (test / BSD100)** | Held-out SR Evaluation | 100 | UC Berkeley Computer Vision Group |
| **Set5** | Held-out SR Evaluation | 5 | Standard academic super-resolution benchmark (Bevilacqua et al.) |
| **Set14** | Held-out SR & Deblurring Evaluation | 14 | Standard academic super-resolution benchmark (Zeyde et al.) |
| **Kodak24** | Held-out Denoising & SR Evaluation | 24 | Eastman Kodak True Color PhotoCD suite (publicly available benchmark) |

## Leakage Prevention

- Training and validation patches are extracted strictly from `BSDS300/train` split by `source_id`.
- Held-out evaluation sets (`Set5`, `Set14`, `BSD100`, `Kodak24`) are never used for training, hyperparameter tuning, or early stopping.
- `ImageDataset.split()` enforces `assert_no_source_leakage()` so crops or degraded variants sharing a canonical `source_id` always remain in the same split.

## Synthetic Degradation Caveat

Controlled degradations produced by `DegradationPipeline` (bicubic downsampling, additive white Gaussian noise, isotropic Gaussian blur, linear motion blur, JPEG re-encoding) do **not** capture all real-world camera sensor noise, demosaicing, optical aberrations, or spatially varying motion blur.
