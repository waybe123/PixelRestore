# PixelRestore Real Benchmark Report

Generated directly from real model training and evaluation runs (`scripts/run_experiments.py`).

## Hardware & Environment

- **Platform**: Windows 11 (AMD64)
- **CPU**: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel (14 physical / 20 logical cores)
- **System RAM**: 16088 MB
- **GPU**: NVIDIA GeForce RTX 3060 Laptop GPU (6144 MB VRAM)
- **Hardware Profile**: `cuda_6gb_balanced`

## Dataset Split Protocol (Zero Leakage)

- **Training Source**: BSDS300/train (80/15/5 source-level split) (160 train images, 30 validation images)
- **Held-Out Test Sets**: Set5 (5 images), Set14 (14 images), BSD100 (100 images), Kodak24 (24 images)

## Training Summary

| Model | Task | Scale | Epochs | Best Epoch | Best Val PSNR | Best Val SSIM | Duration | Peak RAM | Peak VRAM | Final LR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| srcnn_x2 | super-resolution | x2 | 13 | 3 | 29.970 dB | 0.8852 | 51.27 s | 1717.3 MB | 125.7 MB | 0.00027373 |
| espcn_x2 | super-resolution | x2 | 25 | 24 | 30.586 dB | 0.8942 | 81.56 s | 1701.6 MB | 28.2 MB | 1e-06 |
| espcn_x4 | super-resolution | x4 | 25 | 23 | 25.437 dB | 0.7290 | 78.46 s | 1732.7 MB | 19.4 MB | 1e-06 |
| residual_sr_x2 | super-resolution | x2 | 25 | 24 | 30.982 dB | 0.8993 | 147.89 s | 1812.6 MB | 89.7 MB | 1e-06 |
| dncnn | denoising | x1 | 25 | 22 | 30.269 dB | 0.8150 | 195.87 s | 1875.2 MB | 183.9 MB | 1e-06 |
| deblur_net | deblurring | x1 | 20 | 17 | 32.030 dB | 0.9217 | 197.05 s | 2091.3 MB | 155.5 MB | 1e-06 |

![Training Curves](results/training_curves.png)

## 2x Super-Resolution Results (Protocol: RGB, border_crop=2)

| Dataset | Method | PSNR (dB) | SSIM | MAE |
| --- | --- | --- | --- | --- |
| Set5 | nearest | 28.797 | 0.8972 | 0.02124 |
| Set5 | bilinear | 31.401 | 0.9155 | 0.01708 |
| Set5 | bicubic | 32.529 | 0.9280 | 0.01571 |
| Set5 | lanczos | 32.531 | 0.9247 | 0.01605 |
| Set5 | srcnn_x2 | 32.529 | 0.9280 | 0.01572 |
| Set5 | espcn_x2 | 33.616 | 0.9377 | 0.01328 |
| Set5 | residual_sr_x2 | 34.230 | 0.9417 | 0.01223 |
| Set14 | nearest | 26.664 | 0.8516 | 0.02808 |
| Set14 | bilinear | 28.260 | 0.8540 | 0.02518 |
| Set14 | bicubic | 28.965 | 0.8748 | 0.02365 |
| Set14 | lanczos | 28.814 | 0.8694 | 0.02437 |
| Set14 | srcnn_x2 | 28.965 | 0.8748 | 0.02365 |
| Set14 | espcn_x2 | 29.640 | 0.8810 | 0.02205 |
| Set14 | residual_sr_x2 | 29.974 | 0.8853 | 0.02107 |
| BSD100 | nearest | 26.845 | 0.8468 | 0.02868 |
| BSD100 | bilinear | 28.058 | 0.8425 | 0.02604 |
| BSD100 | bicubic | 28.567 | 0.8674 | 0.02487 |
| BSD100 | lanczos | 28.331 | 0.8614 | 0.02583 |
| BSD100 | srcnn_x2 | 28.567 | 0.8674 | 0.02487 |
| BSD100 | espcn_x2 | 29.182 | 0.8759 | 0.02319 |
| BSD100 | residual_sr_x2 | 29.556 | 0.8812 | 0.02225 |
| Kodak24 | nearest | 28.149 | 0.8642 | 0.02320 |
| Kodak24 | bilinear | 29.334 | 0.8623 | 0.02131 |
| Kodak24 | bicubic | 29.864 | 0.8822 | 0.02049 |
| Kodak24 | lanczos | 29.606 | 0.8755 | 0.02139 |
| Kodak24 | srcnn_x2 | 29.864 | 0.8822 | 0.02049 |
| Kodak24 | espcn_x2 | 30.556 | 0.8916 | 0.01888 |
| Kodak24 | residual_sr_x2 | 31.050 | 0.8978 | 0.01787 |

## 2x Super-Resolution Results (Protocol: Y Luminance, border_crop=2)

| Dataset | Method | PSNR (dB) | SSIM | MAE |
| --- | --- | --- | --- | --- |
| Set5 | nearest | 30.596 | 0.9140 | 0.01727 |
| Set5 | bilinear | 33.276 | 0.9346 | 0.01375 |
| Set5 | bicubic | 34.459 | 0.9450 | 0.01258 |
| Set5 | lanczos | 34.464 | 0.9423 | 0.01285 |
| Set5 | srcnn_x2 | 34.459 | 0.9450 | 0.01258 |
| Set5 | espcn_x2 | 35.636 | 0.9541 | 0.01041 |
| Set5 | residual_sr_x2 | 36.331 | 0.9577 | 0.00948 |
| Set14 | nearest | 28.343 | 0.8721 | 0.02299 |
| Set14 | bilinear | 30.047 | 0.8787 | 0.02045 |
| Set14 | bicubic | 30.836 | 0.8982 | 0.01905 |
| Set14 | lanczos | 30.695 | 0.8941 | 0.01960 |
| Set14 | srcnn_x2 | 30.836 | 0.8982 | 0.01905 |
| Set14 | espcn_x2 | 31.597 | 0.9051 | 0.01754 |
| Set14 | residual_sr_x2 | 31.980 | 0.9092 | 0.01664 |
| BSD100 | nearest | 28.174 | 0.8567 | 0.02457 |
| BSD100 | bilinear | 29.380 | 0.8546 | 0.02232 |
| BSD100 | bicubic | 29.899 | 0.8773 | 0.02131 |
| BSD100 | lanczos | 29.665 | 0.8717 | 0.02213 |
| BSD100 | srcnn_x2 | 29.899 | 0.8773 | 0.02131 |
| BSD100 | espcn_x2 | 30.516 | 0.8853 | 0.01985 |
| BSD100 | residual_sr_x2 | 30.890 | 0.8901 | 0.01904 |
| Kodak24 | nearest | 29.510 | 0.8772 | 0.01977 |
| Kodak24 | bilinear | 30.698 | 0.8773 | 0.01816 |
| Kodak24 | bicubic | 31.255 | 0.8955 | 0.01742 |
| Kodak24 | lanczos | 31.003 | 0.8896 | 0.01819 |
| Kodak24 | srcnn_x2 | 31.255 | 0.8955 | 0.01742 |
| Kodak24 | espcn_x2 | 31.957 | 0.9042 | 0.01601 |
| Kodak24 | residual_sr_x2 | 32.467 | 0.9097 | 0.01513 |

## 4x Super-Resolution Results (Protocol: RGB, border_crop=4)

| Dataset | Method | PSNR (dB) | SSIM | MAE |
| --- | --- | --- | --- | --- |
| Set5 | nearest | 23.419 | 0.7214 | 0.03809 |
| Set5 | bilinear | 25.895 | 0.7831 | 0.03225 |
| Set5 | bicubic | 25.966 | 0.7858 | 0.03260 |
| Set5 | lanczos | 25.744 | 0.7711 | 0.03414 |
| Set5 | espcn_x4 | 26.343 | 0.7988 | 0.02925 |
| Set14 | nearest | 21.737 | 0.6343 | 0.04736 |
| Set14 | bilinear | 23.588 | 0.6783 | 0.04194 |
| Set14 | bicubic | 23.373 | 0.6807 | 0.04305 |
| Set14 | lanczos | 23.131 | 0.6656 | 0.04472 |
| Set14 | espcn_x4 | 23.902 | 0.6879 | 0.04018 |
| Kodak24 | nearest | 23.442 | 0.6586 | 0.03827 |
| Kodak24 | bilinear | 24.918 | 0.6933 | 0.03429 |
| Kodak24 | bicubic | 24.480 | 0.6880 | 0.03624 |
| Kodak24 | lanczos | 24.229 | 0.6741 | 0.03766 |
| Kodak24 | espcn_x4 | 25.246 | 0.7088 | 0.03284 |

## Gaussian Denoising Results (sigma=25, RGB)

| Dataset | Method | PSNR (dB) | SSIM | MAE |
| --- | --- | --- | --- | --- |
| Kodak24 | noisy_input | 20.441 | 0.3501 | 0.07544 |
| Kodak24 | gaussian | 26.411 | 0.6775 | 0.03460 |
| Kodak24 | median | 25.447 | 0.5594 | 0.04044 |
| Kodak24 | bilateral | 21.855 | 0.4050 | 0.06270 |
| Kodak24 | nlm | 28.811 | 0.7667 | 0.02688 |
| Kodak24 | dncnn | 30.140 | 0.8159 | 0.02331 |
| Set14 | noisy_input | 20.601 | 0.4323 | 0.07343 |
| Set14 | gaussian | 25.686 | 0.7018 | 0.03868 |
| Set14 | median | 25.149 | 0.6149 | 0.04185 |
| Set14 | bilateral | 21.982 | 0.4911 | 0.06153 |
| Set14 | nlm | 27.777 | 0.7621 | 0.03156 |
| Set14 | dncnn | 28.527 | 0.8018 | 0.02836 |

## Gaussian Deblurring Results (kernel=7x7, sigma=1.5, RGB)

| Dataset | Method | PSNR (dB) | SSIM | MAE |
| --- | --- | --- | --- | --- |
| Set14 | blurred_input | 25.580 | 0.7591 | 0.03396 |
| Set14 | wiener_known_psf | 29.089 | 0.8743 | 0.02324 |
| Set14 | richardson_lucy_known_psf | 23.961 | 0.7975 | 0.03416 |
| Set14 | deblur_net | 29.909 | 0.8926 | 0.02095 |

![PSNR Comparison](results/psnr_ssim_comparison.png)

## Tiled vs Full-Image Equivalence (512x512 Kodak24, tile=128, overlap=24)

| Model | Tiles | Global MAE | Boundary MAE | Max Boundary Diff |
| --- | --- | --- | --- | --- |
| srcnn_x2 | 9 | 0.0000019 | 0.0000179 | 0.000996 |
| espcn_x2 | 9 | 0.0000128 | 0.0000278 | 0.001766 |
| espcn_x4 | 1 | 0.0000000 | 0.0000000 | 0.000000 |
| residual_sr_x2 | 9 | 0.0000157 | 0.0000294 | 0.001383 |
| dncnn | 25 | 0.0001357 | 0.0001471 | 0.007479 |
| deblur_net | 25 | 0.0001480 | 0.0001524 | 0.005653 |

## Performance Benchmarks (CPU vs CUDA, FP32 vs AMP, Full vs Tiled)

| Model | Params | Size | Device | Precision | Mode | Resolution | P50 | P95 | Img/s | MP/s | Peak RAM | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| srcnn_x2 | 69,251 | 271.14 KB | cpu | fp32 | full | 256x256 | 55.01 ms | 56.22 ms | 18.30 | 1.20 | 1812.2 MB | 0.0 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cpu | fp32 | full | 512x512 | 227.67 ms | 233.69 ms | 4.45 | 1.17 | 1936.7 MB | 0.0 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cpu | fp32 | full | 1024x1024 | 970.11 ms | 1012.51 ms | 1.03 | 1.08 | 2275.1 MB | 0.0 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cpu | fp32 | tiled | 1920x1080 | 3364.82 ms | 3802.56 ms | 0.29 | 0.60 | 2008.3 MB | 0.0 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cuda | fp32 | full | 256x256 | 55.12 ms | 60.15 ms | 26.10 | 1.71 | 1967.4 MB | 54.4 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cuda | fp32 | full | 512x512 | 32.17 ms | 32.35 ms | 32.07 | 8.41 | 1974.9 MB | 200.6 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cuda | fp32 | full | 1024x1024 | 110.43 ms | 117.35 ms | 8.94 | 9.37 | 1980.7 MB | 785.6 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cuda | fp32 | tiled | 1920x1080 | 435.23 ms | 436.36 ms | 2.30 | 4.77 | 1875.3 MB | 201.4 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cuda | amp_fp16 | full | 256x256 | 4.39 ms | 6.62 ms | 211.96 | 13.89 | 1839.4 MB | 30.4 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cuda | amp_fp16 | full | 512x512 | 11.89 ms | 12.15 ms | 83.61 | 21.92 | 1846.9 MB | 105.6 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cuda | amp_fp16 | full | 1024x1024 | 56.28 ms | 60.28 ms | 17.87 | 18.74 | 1852.7 MB | 401.6 MB |
| srcnn_x2 | 69,251 | 271.14 KB | cuda | amp_fp16 | tiled | 1920x1080 | 208.82 ms | 209.98 ms | 4.86 | 10.08 | 1875.3 MB | 106.4 MB |
| espcn_x2 | 26,796 | 105.27 KB | cpu | fp32 | full | 256x256 | 8.12 ms | 10.36 ms | 116.57 | 7.64 | 1852.5 MB | 0.0 MB |
| espcn_x2 | 26,796 | 105.27 KB | cpu | fp32 | full | 512x512 | 29.12 ms | 30.16 ms | 34.32 | 9.00 | 1839.8 MB | 0.0 MB |
| espcn_x2 | 26,796 | 105.27 KB | cpu | fp32 | full | 1024x1024 | 168.67 ms | 176.40 ms | 6.13 | 6.43 | 1964.7 MB | 0.0 MB |
| espcn_x2 | 26,796 | 105.27 KB | cpu | fp32 | tiled | 1920x1080 | 494.12 ms | 546.32 ms | 1.96 | 4.06 | 1879.2 MB | 0.0 MB |
| espcn_x2 | 26,796 | 105.27 KB | cuda | fp32 | full | 256x256 | 6.21 ms | 7.86 ms | 153.17 | 10.04 | 1835.8 MB | 13.8 MB |
| espcn_x2 | 26,796 | 105.27 KB | cuda | fp32 | full | 512x512 | 19.83 ms | 20.47 ms | 50.04 | 13.12 | 1843.3 MB | 40.2 MB |
| espcn_x2 | 26,796 | 105.27 KB | cuda | fp32 | full | 1024x1024 | 82.35 ms | 90.66 ms | 11.98 | 12.56 | 1849.3 MB | 140.4 MB |
| espcn_x2 | 26,796 | 105.27 KB | cuda | fp32 | tiled | 1920x1080 | 137.59 ms | 148.00 ms | 7.18 | 14.88 | 1871.7 MB | 40.2 MB |
| espcn_x2 | 26,796 | 105.27 KB | cuda | amp_fp16 | full | 256x256 | 4.16 ms | 5.90 ms | 218.68 | 14.33 | 1835.8 MB | 11.7 MB |
| espcn_x2 | 26,796 | 105.27 KB | cuda | amp_fp16 | full | 512x512 | 9.29 ms | 9.61 ms | 112.61 | 29.52 | 1843.3 MB | 30.2 MB |
| espcn_x2 | 26,796 | 105.27 KB | cuda | amp_fp16 | full | 1024x1024 | 35.41 ms | 39.90 ms | 27.55 | 28.89 | 1849.3 MB | 105.5 MB |
| espcn_x2 | 26,796 | 105.27 KB | cuda | amp_fp16 | tiled | 1920x1080 | 133.02 ms | 134.97 ms | 7.68 | 15.92 | 1871.7 MB | 30.2 MB |
| espcn_x2 | 26,796 | 105.27 KB | cuda | amp_fp16 | tiled | 3840x2160 | 657.84 ms | 703.23 ms | 1.54 | 12.74 | 2039.3 MB | 30.2 MB |
| espcn_x4 | 37,200 | 145.91 KB | cpu | fp32 | full | 256x256 | 7.29 ms | 8.80 ms | 130.66 | 8.56 | 2007.9 MB | 0.0 MB |
| espcn_x4 | 37,200 | 145.91 KB | cpu | fp32 | full | 512x512 | 19.07 ms | 19.82 ms | 53.03 | 13.90 | 2030.9 MB | 0.0 MB |
| espcn_x4 | 37,200 | 145.91 KB | cpu | fp32 | full | 1024x1024 | 97.04 ms | 101.12 ms | 10.32 | 10.82 | 1938.2 MB | 0.0 MB |
| espcn_x4 | 37,200 | 145.91 KB | cpu | fp32 | tiled | 1920x1080 | 380.20 ms | 380.60 ms | 2.64 | 5.48 | 1950.7 MB | 0.0 MB |
| espcn_x4 | 37,200 | 145.91 KB | cuda | fp32 | full | 256x256 | 4.67 ms | 8.23 ms | 185.08 | 12.13 | 1910.6 MB | 9.2 MB |
| espcn_x4 | 37,200 | 145.91 KB | cuda | fp32 | full | 512x512 | 15.72 ms | 17.39 ms | 62.02 | 16.26 | 1918.1 MB | 20.6 MB |
| espcn_x4 | 37,200 | 145.91 KB | cuda | fp32 | full | 1024x1024 | 59.68 ms | 67.19 ms | 16.67 | 17.48 | 1921.3 MB | 66.2 MB |
| espcn_x4 | 37,200 | 145.91 KB | cuda | fp32 | tiled | 1920x1080 | 124.68 ms | 130.10 ms | 7.96 | 16.51 | 1986.1 MB | 66.2 MB |
| espcn_x4 | 37,200 | 145.91 KB | cuda | amp_fp16 | full | 256x256 | 3.43 ms | 5.22 ms | 257.23 | 16.86 | 1962.7 MB | 8.2 MB |
| espcn_x4 | 37,200 | 145.91 KB | cuda | amp_fp16 | full | 512x512 | 9.67 ms | 10.52 ms | 103.27 | 27.07 | 1970.2 MB | 16.2 MB |
| espcn_x4 | 37,200 | 145.91 KB | cuda | amp_fp16 | full | 1024x1024 | 35.74 ms | 37.54 ms | 28.08 | 29.45 | 1973.2 MB | 48.2 MB |
| espcn_x4 | 37,200 | 145.91 KB | cuda | amp_fp16 | tiled | 1920x1080 | 129.34 ms | 133.76 ms | 7.72 | 16.00 | 1986.4 MB | 48.2 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cpu | fp32 | full | 256x256 | 90.39 ms | 95.71 ms | 11.23 | 0.74 | 1996.7 MB | 0.0 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cpu | fp32 | full | 512x512 | 392.34 ms | 396.66 ms | 2.54 | 0.67 | 2041.0 MB | 0.0 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cpu | fp32 | full | 1024x1024 | 1505.93 ms | 1551.12 ms | 0.66 | 0.69 | 2321.7 MB | 0.0 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cpu | fp32 | tiled | 1920x1080 | 5542.15 ms | 5681.94 ms | 0.18 | 0.37 | 2088.8 MB | 0.0 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cuda | fp32 | full | 256x256 | 49.21 ms | 55.61 ms | 19.57 | 1.28 | 2037.9 MB | 38.6 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cuda | fp32 | full | 512x512 | 24.56 ms | 26.05 ms | 40.19 | 10.54 | 2044.6 MB | 138.2 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cuda | fp32 | full | 1024x1024 | 86.61 ms | 87.68 ms | 11.67 | 12.24 | 2050.6 MB | 536.4 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cuda | fp32 | tiled | 1920x1080 | 338.70 ms | 338.98 ms | 2.96 | 6.13 | 2008.9 MB | 138.2 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cuda | amp_fp16 | full | 256x256 | 9.96 ms | 12.18 ms | 95.38 | 6.25 | 1973.5 MB | 24.4 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cuda | amp_fp16 | full | 512x512 | 16.79 ms | 17.55 ms | 58.98 | 15.46 | 1981.0 MB | 79.0 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cuda | amp_fp16 | full | 1024x1024 | 61.29 ms | 65.89 ms | 16.24 | 17.03 | 1987.0 MB | 297.3 MB |
| residual_sr_x2 | 355,971 | 1393.25 KB | cuda | amp_fp16 | tiled | 1920x1080 | 236.39 ms | 245.65 ms | 4.19 | 8.69 | 2009.4 MB | 79.0 MB |
| dncnn | 169,296 | 668.41 KB | cpu | fp32 | full | 256x256 | 157.49 ms | 163.75 ms | 6.49 | 0.43 | 2002.2 MB | 0.0 MB |
| dncnn | 169,296 | 668.41 KB | cpu | fp32 | full | 512x512 | 609.21 ms | 621.13 ms | 1.64 | 0.43 | 2072.8 MB | 0.0 MB |
| dncnn | 169,296 | 668.41 KB | cpu | fp32 | full | 1024x1024 | 3085.01 ms | 3111.03 ms | 0.32 | 0.34 | 2185.9 MB | 0.0 MB |
| dncnn | 169,296 | 668.41 KB | cpu | fp32 | tiled | 1920x1080 | 6836.23 ms | 6915.21 ms | 0.15 | 0.30 | 2074.9 MB | 0.0 MB |
| dncnn | 169,296 | 668.41 KB | cuda | fp32 | full | 256x256 | 11.06 ms | 90.37 ms | 24.09 | 1.58 | 1991.7 MB | 42.2 MB |
| dncnn | 169,296 | 668.41 KB | cuda | fp32 | full | 512x512 | 37.11 ms | 38.64 ms | 27.76 | 7.28 | 2002.2 MB | 152.5 MB |
| dncnn | 169,296 | 668.41 KB | cuda | fp32 | full | 1024x1024 | 138.74 ms | 139.96 ms | 7.34 | 7.69 | 2014.2 MB | 593.5 MB |
| dncnn | 169,296 | 668.41 KB | cuda | fp32 | tiled | 1920x1080 | 443.88 ms | 447.29 ms | 2.26 | 4.68 | 2078.6 MB | 42.2 MB |
| dncnn | 169,296 | 668.41 KB | cuda | amp_fp16 | full | 256x256 | 8.37 ms | 10.93 ms | 109.87 | 7.20 | 2031.4 MB | 30.5 MB |
| dncnn | 169,296 | 668.41 KB | cuda | amp_fp16 | full | 512x512 | 24.90 ms | 25.18 ms | 40.31 | 10.57 | 2037.4 MB | 104.8 MB |
| dncnn | 169,296 | 668.41 KB | cuda | amp_fp16 | full | 1024x1024 | 93.68 ms | 102.72 ms | 10.35 | 10.85 | 2050.3 MB | 401.8 MB |
| dncnn | 169,296 | 668.41 KB | cuda | amp_fp16 | tiled | 1920x1080 | 372.30 ms | 381.39 ms | 2.71 | 5.62 | 2078.9 MB | 30.5 MB |
| dncnn | 169,296 | 668.41 KB | cuda | amp_fp16 | tiled | 3840x2160 | 1489.02 ms | 1538.96 ms | 0.67 | 5.52 | 2228.0 MB | 30.5 MB |
| deblur_net | 248,123 | 973.27 KB | cpu | fp32 | full | 256x256 | 329.25 ms | 334.09 ms | 3.04 | 0.20 | 2044.2 MB | 0.0 MB |
| deblur_net | 248,123 | 973.27 KB | cpu | fp32 | full | 512x512 | 1176.59 ms | 1205.34 ms | 0.86 | 0.22 | 2338.8 MB | 0.0 MB |
| deblur_net | 248,123 | 973.27 KB | cpu | fp32 | full | 1024x1024 | 5590.58 ms | 5663.79 ms | 0.18 | 0.19 | 2274.2 MB | 0.0 MB |
| deblur_net | 248,123 | 973.27 KB | cpu | fp32 | tiled | 1920x1080 | 9048.58 ms | 9213.75 ms | 0.11 | 0.23 | 2183.5 MB | 0.0 MB |
| deblur_net | 248,123 | 973.27 KB | cuda | fp32 | full | 256x256 | 13.72 ms | 126.93 ms | 23.09 | 1.51 | 2113.1 MB | 66.2 MB |
| deblur_net | 248,123 | 973.27 KB | cuda | fp32 | full | 512x512 | 49.04 ms | 50.28 ms | 20.45 | 5.36 | 2123.6 MB | 248.4 MB |
| deblur_net | 248,123 | 973.27 KB | cuda | fp32 | full | 1024x1024 | 196.27 ms | 203.71 ms | 5.07 | 5.32 | 2135.6 MB | 977.4 MB |
| deblur_net | 248,123 | 973.27 KB | cuda | fp32 | tiled | 1920x1080 | 585.56 ms | 586.73 ms | 1.71 | 3.54 | 2176.2 MB | 66.2 MB |
| deblur_net | 248,123 | 973.27 KB | cuda | amp_fp16 | full | 256x256 | 9.60 ms | 10.88 ms | 101.06 | 6.62 | 2137.3 MB | 36.7 MB |
| deblur_net | 248,123 | 973.27 KB | cuda | amp_fp16 | full | 512x512 | 35.85 ms | 36.19 ms | 27.85 | 7.30 | 2143.3 MB | 128.9 MB |
| deblur_net | 248,123 | 973.27 KB | cuda | amp_fp16 | full | 1024x1024 | 146.14 ms | 148.70 ms | 6.93 | 7.26 | 2156.2 MB | 497.9 MB |
| deblur_net | 248,123 | 973.27 KB | cuda | amp_fp16 | tiled | 1920x1080 | 473.71 ms | 475.11 ms | 2.12 | 4.40 | 2184.8 MB | 36.7 MB |

![Latency Comparison](results/latency_memory_comparison.png)

## Visual Before-After Comparisons

![2x SR Set5 Butterfly](results/before_after_sr_butterfly.png)

![Gaussian Denoising Kodak24](results/before_after_denoise_kodim.png)

![Deblurring Set14 Zebra](results/before_after_deblur.png)
