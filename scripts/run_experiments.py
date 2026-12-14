"""Reproducible training, evaluation, benchmarking, and visual report generator for PixelRestore."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pixelrestore import (
    ESPCN,
    SRCNN,
    DeblurringNetwork,
    DnCNN,
    EvaluationProtocol,
    ImageDataset,
    QualityEvaluator,
    ResidualSRNetwork,
    RestorationTrainer,
    TiledInference,
    TrainingConfig,
    classical_denoise,
    classical_super_resolution,
    configure_logging,
    detect_hardware,
    load_image,
    richardson_lucy_deblur,
    save_model,
    wiener_deblur,
)
from pixelrestore.degradation import (
    add_gaussian_blur,
    add_gaussian_noise,
    downsample_image,
    make_gaussian_kernel,
)
from pixelrestore.hardware import get_memory_snapshot, reset_peak_memory, select_device
from pixelrestore.tiling import full_image_inference, infer_any, measure_tile_seam_diff


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _eval_sr_dataset(
    name: str,
    ds: ImageDataset,
    scale: int,
    models: dict[str, Any],
    device: str,
    protocol: EvaluationProtocol,
) -> list[dict[str, Any]]:
    evaluator = QualityEvaluator(protocol)
    classical_methods = ["nearest", "bilinear", "bicubic", "lanczos"]
    accum: dict[str, dict[str, list[float]]] = {
        m: {"psnr": [], "ssim": [], "mae": []} for m in classical_methods + list(models.keys())
    }

    for rec in ds.records:
        hq = load_image(rec.hq_path, color_mode="RGB")
        h = (hq.shape[0] // scale) * scale
        w = (hq.shape[1] // scale) * scale
        hq = hq[:h, :w]
        lr = downsample_image(hq, scale=scale, method="bicubic")

        for c_meth in classical_methods:
            pred = classical_super_resolution(lr, scale=scale, method=c_meth)  # type: ignore[arg-type]
            m = evaluator.evaluate(pred, hq, include_diagnostics=False)
            accum[c_meth]["psnr"].append(m["psnr_db"])
            accum[c_meth]["ssim"].append(m["ssim"])
            accum[c_meth]["mae"].append(m["mae"])

        for m_name, model in models.items():
            pred, _ = infer_any(model, lr, tiled=True, tile_size=256, overlap=24, device=device)
            m = evaluator.evaluate(pred, hq, include_diagnostics=False)
            accum[m_name]["psnr"].append(m["psnr_db"])
            accum[m_name]["ssim"].append(m["ssim"])
            accum[m_name]["mae"].append(m["mae"])

    rows: list[dict[str, Any]] = []
    for method_name, vals in accum.items():
        rows.append(
            {
                "dataset": name,
                "num_images": len(ds),
                "scale": scale,
                "color_space": protocol.color_space,
                "border_crop": protocol.border_crop,
                "method": method_name,
                "psnr_db": round(float(np.mean(vals["psnr"])), 4),
                "ssim": round(float(np.mean(vals["ssim"])), 6),
                "mae": round(float(np.mean(vals["mae"])), 6),
            }
        )
    return rows


def _eval_denoising_dataset(
    name: str,
    ds: ImageDataset,
    sigma: float,
    dncnn_model: DnCNN,
    device: str,
    protocol: EvaluationProtocol,
) -> list[dict[str, Any]]:
    evaluator = QualityEvaluator(protocol)
    methods = ["noisy_input", "gaussian", "median", "bilateral", "nlm", "dncnn"]
    accum: dict[str, dict[str, list[float]]] = {
        m: {"psnr": [], "ssim": [], "mae": []} for m in methods
    }

    for idx, rec in enumerate(ds.records):
        hq = load_image(rec.hq_path, color_mode="RGB")
        noisy = add_gaussian_noise(hq, sigma=sigma, seed=42 + idx)
        preds: dict[str, np.ndarray] = {
            "noisy_input": noisy,
            "gaussian": classical_denoise(noisy, method="gaussian", kernel_size=5, sigma=1.1),
            "median": classical_denoise(noisy, method="median", kernel_size=3),
            "bilateral": classical_denoise(noisy, method="bilateral", kernel_size=5, strength=1.2),
            "nlm": classical_denoise(noisy, method="nlm", strength=1.0),
            "dncnn": infer_any(dncnn_model, noisy, tiled=True, tile_size=256, overlap=24, device=device)[0],
        }
        for m_name, pred in preds.items():
            res = evaluator.evaluate(pred, hq, include_diagnostics=False)
            accum[m_name]["psnr"].append(res["psnr_db"])
            accum[m_name]["ssim"].append(res["ssim"])
            accum[m_name]["mae"].append(res["mae"])

    rows: list[dict[str, Any]] = []
    for m_name, vals in accum.items():
        rows.append(
            {
                "dataset": name,
                "num_images": len(ds),
                "noise_sigma": sigma,
                "color_space": protocol.color_space,
                "method": m_name,
                "psnr_db": round(float(np.mean(vals["psnr"])), 4),
                "ssim": round(float(np.mean(vals["ssim"])), 6),
                "mae": round(float(np.mean(vals["mae"])), 6),
            }
        )
    return rows


def _eval_deblurring_dataset(
    name: str,
    ds: ImageDataset,
    deblur_model: DeblurringNetwork,
    device: str,
    protocol: EvaluationProtocol,
) -> list[dict[str, Any]]:
    evaluator = QualityEvaluator(protocol)
    psf = make_gaussian_kernel(kernel_size=7, sigma=1.5)
    methods = ["blurred_input", "wiener_known_psf", "richardson_lucy_known_psf", "deblur_net"]
    accum: dict[str, dict[str, list[float]]] = {
        m: {"psnr": [], "ssim": [], "mae": []} for m in methods
    }

    for rec in ds.records:
        hq = load_image(rec.hq_path, color_mode="RGB")
        blurred = add_gaussian_blur(hq, kernel_size=7, sigma=1.5)
        preds: dict[str, np.ndarray] = {
            "blurred_input": blurred,
            "wiener_known_psf": wiener_deblur(blurred, psf=psf, balance=0.005),
            "richardson_lucy_known_psf": richardson_lucy_deblur(blurred, psf=psf, num_iter=10),
            "deblur_net": infer_any(deblur_model, blurred, tiled=True, tile_size=256, overlap=24, device=device)[0],
        }
        for m_name, pred in preds.items():
            res = evaluator.evaluate(pred, hq, include_diagnostics=False)
            accum[m_name]["psnr"].append(res["psnr_db"])
            accum[m_name]["ssim"].append(res["ssim"])
            accum[m_name]["mae"].append(res["mae"])

    rows: list[dict[str, Any]] = []
    for m_name, vals in accum.items():
        rows.append(
            {
                "dataset": name,
                "num_images": len(ds),
                "blur": "gaussian_k7_sigma1.5",
                "color_space": protocol.color_space,
                "method": m_name,
                "psnr_db": round(float(np.mean(vals["psnr"])), 4),
                "ssim": round(float(np.mean(vals["ssim"])), 6),
                "mae": round(float(np.mean(vals["mae"])), 6),
            }
        )
    return rows


def _benchmark_performance(
    models: dict[str, tuple[Any, Path]],
    device_available: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    resolutions = [(256, 256), (512, 512), (1024, 1024), (1920, 1080)]
    devices = ["cpu", "cuda"] if device_available else ["cpu"]

    # Measure full-image vs tiled equivalence on a real 512x512 Kodak image
    kodak_sample = load_image("data/kodak24/kodim23.png", color_mode="RGB")[:512, :512]
    tiling_comparison: dict[str, Any] = {}
    for name, (model, _) in models.items():
        lr = downsample_image(kodak_sample, scale=model.scale) if model.scale > 1 else kodak_sample
        full_out = full_image_inference(model, lr, device="cuda" if device_available else "cpu")
        tiled_out, rep = TiledInference(
            tile_size=128, overlap=24, device="cuda" if device_available else "cpu"
        ).run_image(model, lr)
        seam = measure_tile_seam_diff(
            tiled_out, full_out, tile_size=128, overlap=24, scale=model.scale
        )
        tiling_comparison[name] = {"num_tiles": rep.num_tiles, **seam}

    # Latency & memory matrix
    for name, (model, w_path) in models.items():
        file_kb = round(w_path.stat().st_size / 1024.0, 2)
        params = model.parameter_count()
        for dev in devices:
            dev_obj = select_device(dev)
            amp_modes = [False, True] if dev == "cuda" else [False]
            for amp in amp_modes:
                for w, h in resolutions:
                    # Skip slow CPU 1080p for heavier models only if needed; actually all are fast enough for 3 runs
                    # Use tiled mode for 1920x1080 to demonstrate memory-bounded execution
                    use_tiled = w >= 1920
                    rng = np.random.default_rng(7)
                    in_h = h // model.scale if model.scale > 1 else h
                    in_w = w // model.scale if model.scale > 1 else w
                    inp = rng.random((in_h, in_w, 3), dtype=np.float32)

                    reset_peak_memory(dev_obj)
                    infer_any(
                        model,
                        inp,
                        tiled=use_tiled,
                        tile_size=256,
                        overlap=24,
                        device=dev,
                        use_amp=amp,
                    )
                    times_ms: list[float] = []
                    runs = 5 if w <= 1024 else 3
                    for _ in range(runs):
                        t0 = time.perf_counter()
                        out, _ = infer_any(
                            model,
                            inp,
                            tiled=use_tiled,
                            tile_size=256,
                            overlap=24,
                            device=dev,
                            use_amp=amp,
                        )
                        if dev == "cuda":
                            torch.cuda.synchronize(dev_obj)
                        times_ms.append((time.perf_counter() - t0) * 1000.0)
                    mem = get_memory_snapshot(dev_obj)
                    mean_s = float(np.mean(times_ms)) / 1000.0
                    mpix = (out.shape[0] * out.shape[1]) / 1e6
                    rows.append(
                        {
                            "model": name,
                            "scale": model.scale,
                            "parameters": params,
                            "weights_kb": file_kb,
                            "device": dev,
                            "precision": "amp_fp16" if amp else "fp32",
                            "mode": "tiled" if use_tiled else "full",
                            "target_resolution": f"{w}x{h}",
                            "p50_ms": round(float(np.percentile(times_ms, 50)), 3),
                            "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
                            "images_per_sec": round(1.0 / max(mean_s, 1e-6), 2),
                            "megapixels_per_sec": round(mpix / max(mean_s, 1e-6), 2),
                            "peak_ram_mb": mem["ram_rss_mb"],
                            "peak_vram_mb": mem["vram_peak_mb"],
                        }
                    )

        # Also benchmark 4K (3840x2160) tiled inference on GPU for ESPCN-2x and DnCNN
        if device_available and name in ("espcn_x2", "dncnn"):
            dev_obj = select_device("cuda")
            in_h = 2160 // model.scale if model.scale > 1 else 2160
            in_w = 3840 // model.scale if model.scale > 1 else 3840
            inp_4k = np.random.default_rng(9).random((in_h, in_w, 3), dtype=np.float32)
            reset_peak_memory(dev_obj)
            infer_any(model, inp_4k, tiled=True, tile_size=256, overlap=24, device="cuda", use_amp=True)
            times_4k: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                out_4k, _ = infer_any(
                    model, inp_4k, tiled=True, tile_size=256, overlap=24, device="cuda", use_amp=True
                )
                torch.cuda.synchronize(dev_obj)
                times_4k.append((time.perf_counter() - t0) * 1000.0)
            mem = get_memory_snapshot(dev_obj)
            mean_s = float(np.mean(times_4k)) / 1000.0
            mpix = (out_4k.shape[0] * out_4k.shape[1]) / 1e6
            rows.append(
                {
                    "model": name,
                    "scale": model.scale,
                    "parameters": params,
                    "weights_kb": file_kb,
                    "device": "cuda",
                    "precision": "amp_fp16",
                    "mode": "tiled",
                    "target_resolution": "3840x2160",
                    "p50_ms": round(float(np.percentile(times_4k, 50)), 3),
                    "p95_ms": round(float(np.percentile(times_4k, 95)), 3),
                    "images_per_sec": round(1.0 / max(mean_s, 1e-6), 2),
                    "megapixels_per_sec": round(mpix / max(mean_s, 1e-6), 2),
                    "peak_ram_mb": mem["ram_rss_mb"],
                    "peak_vram_mb": mem["vram_peak_mb"],
                }
            )

    return rows, tiling_comparison


def _generate_charts_and_visuals(
    out_dir: Path,
    summaries: dict[str, Any],
    sr_rows: list[dict[str, Any]],
    denoise_rows: list[dict[str, Any]],
    perf_rows: list[dict[str, Any]],
    trained_models: dict[str, Any],
    device: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-darkgrid")

    # 1. Training curves (loss + val PSNR)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, s in summaries.items():
        epochs = [h["epoch"] for h in s["history"]]
        losses = [h["train_loss"] for h in s["history"]]
        psnrs = [h["val_psnr"] for h in s["history"]]
        axes[0].plot(epochs, losses, marker="o", markersize=3, label=name)
        axes[1].plot(epochs, psnrs, marker="o", markersize=3, label=name)
    axes[0].set_title("Training Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Validation PSNR (dB) per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    # 2. PSNR/SSIM comparison bar charts (SR x2 Set14 & Denoise Kodak24)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sr_set14 = [r for r in sr_rows if r["dataset"] == "Set14" and r["scale"] == 2 and r["color_space"] == "RGB"]
    if sr_set14:
        names = [r["method"] for r in sr_set14]
        vals = [r["psnr_db"] for r in sr_set14]
        bars = axes[0].bar(names, vals, color=["#64748b", "#64748b", "#475569", "#334155", "#38bdf8", "#818cf8", "#34d399"])
        axes[0].set_title("2x Super-Resolution PSNR on Set14 (RGB)")
        axes[0].set_ylabel("PSNR (dB)")
        axes[0].set_ylim(max(0, min(vals) - 2.0), max(vals) + 1.5)
        axes[0].tick_params(axis="x", rotation=25)
        for b, v in zip(bars, vals, strict=True):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=8)

    den_kodak = [r for r in denoise_rows if r["dataset"] == "Kodak24"]
    if den_kodak:
        names = [r["method"] for r in den_kodak]
        vals = [r["psnr_db"] for r in den_kodak]
        bars = axes[1].bar(names, vals, color=["#ef4444", "#64748b", "#64748b", "#475569", "#334155", "#34d399"])
        axes[1].set_title("Gaussian Denoising (sigma=25) PSNR on Kodak24")
        axes[1].set_ylabel("PSNR (dB)")
        axes[1].set_ylim(max(0, min(vals) - 2.0), max(vals) + 1.5)
        axes[1].tick_params(axis="x", rotation=25)
        for b, v in zip(bars, vals, strict=True):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "psnr_ssim_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Latency comparison (CPU vs CUDA FP32 vs CUDA AMP across resolutions for ESPCN-2x & ResidualSR-2x)
    fig, ax = plt.subplots(figsize=(10, 5))
    for model_key, dev, prec, label in [
        ("espcn_x2", "cpu", "fp32", "ESPCN-2x CPU FP32"),
        ("espcn_x2", "cuda", "fp32", "ESPCN-2x CUDA FP32"),
        ("espcn_x2", "cuda", "amp_fp16", "ESPCN-2x CUDA AMP"),
        ("residual_sr_x2", "cpu", "fp32", "ResidualSR-2x CPU FP32"),
        ("residual_sr_x2", "cuda", "amp_fp16", "ResidualSR-2x CUDA AMP"),
    ]:
        sub = [
            r
            for r in perf_rows
            if r["model"] == model_key
            and r["device"] == dev
            and r["precision"] == prec
            and r["target_resolution"] in {"256x256", "512x512", "1024x1024", "1920x1080"}
        ]
        if sub:
            ax.plot([r["target_resolution"] for r in sub], [r["p50_ms"] for r in sub], marker="o", label=label)
    ax.set_yscale("log")
    ax.set_title("Inference P50 Latency (ms, log scale): CPU vs RTX 3060 CUDA")
    ax.set_xlabel("Target Output Resolution")
    ax.set_ylabel("Latency (ms)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "latency_memory_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Real Before/After Visual: Set5 Butterfly 2x SR
    ev = QualityEvaluator(EvaluationProtocol(color_space="RGB", border_crop=2, scale=2))
    butterfly = load_image("data/set5/img_003_SRF_2_HR.png", color_mode="RGB")
    h = (butterfly.shape[0] // 2) * 2
    w = (butterfly.shape[1] // 2) * 2
    butterfly = butterfly[:h, :w]
    lr = downsample_image(butterfly, scale=2, method="bicubic")
    bic = classical_super_resolution(lr, scale=2, method="bicubic")
    srcnn_out, _ = infer_any(trained_models["srcnn_x2"], lr, tiled=True, device=device)
    espcn_out, _ = infer_any(trained_models["espcn_x2"], lr, tiled=True, device=device)
    res_out, _ = infer_any(trained_models["residual_sr_x2"], lr, tiled=True, device=device)

    # Zoomed crop on wing details for sharp visual inspection
    cy, cx, cs = 70, 60, 96
    panels = [
        ("LR Input (2x down)", np.repeat(np.repeat(lr, 2, axis=0), 2, axis=1)),
        (f"Bicubic ({ev.evaluate(bic, butterfly, include_diagnostics=False)['psnr_db']:.2f} dB)", bic),
        (f"SRCNN ({ev.evaluate(srcnn_out, butterfly, include_diagnostics=False)['psnr_db']:.2f} dB)", srcnn_out),
        (f"ESPCN ({ev.evaluate(espcn_out, butterfly, include_diagnostics=False)['psnr_db']:.2f} dB)", espcn_out),
        (f"ResidualSR ({ev.evaluate(res_out, butterfly, include_diagnostics=False)['psnr_db']:.2f} dB)", res_out),
        ("Ground Truth", butterfly),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (title, img) in zip(axes.flat, panels, strict=True):
        ax.imshow(np.clip(img[cy : cy + cs, cx : cx + cs], 0.0, 1.0))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Set5 Butterfly (2x Super-Resolution Crop) — Real Trained Models", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "before_after_sr_butterfly.png", dpi=150)
    plt.close(fig)

    # 5. Real Before/After Visual: Kodak24 Denoising (sigma=25)
    ev_dn = QualityEvaluator(EvaluationProtocol(color_space="RGB", scale=1))
    kodim = load_image("data/kodak24/kodim23.png", color_mode="RGB")
    noisy = add_gaussian_noise(kodim, sigma=25.0, seed=42)
    gauss_dn = classical_denoise(noisy, method="gaussian", kernel_size=5, sigma=1.1)
    nlm_dn = classical_denoise(noisy, method="nlm", strength=1.0)
    dncnn_dn, _ = infer_any(trained_models["dncnn"], noisy, tiled=True, device=device)
    cy, cx, cs = 100, 240, 180
    dn_panels = [
        (f"Noisy sigma=25 ({ev_dn.evaluate(noisy, kodim, include_diagnostics=False)['psnr_db']:.2f} dB)", noisy),
        (f"Gaussian ({ev_dn.evaluate(gauss_dn, kodim, include_diagnostics=False)['psnr_db']:.2f} dB)", gauss_dn),
        (f"NLM ({ev_dn.evaluate(nlm_dn, kodim, include_diagnostics=False)['psnr_db']:.2f} dB)", nlm_dn),
        (f"DnCNN ({ev_dn.evaluate(dncnn_dn, kodim, include_diagnostics=False)['psnr_db']:.2f} dB)", dncnn_dn),
        ("Ground Truth", kodim),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(16, 4))
    for ax, (title, img) in zip(axes.flat, dn_panels, strict=True):
        ax.imshow(np.clip(img[cy : cy + cs, cx : cx + cs], 0.0, 1.0))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("Kodak24 kodim23 (Gaussian Denoising sigma=25 Crop) — Real Trained DnCNN", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "before_after_denoise_kodim.png", dpi=150)
    plt.close(fig)

    # 6. Real Before/After Visual: Set14 Deblurring
    zebra = load_image("data/set14/img_014_SRF_2_HR.png", color_mode="RGB")
    psf = make_gaussian_kernel(7, 1.5)
    blurred = add_gaussian_blur(zebra, 7, 1.5)
    wien = wiener_deblur(blurred, psf=psf, balance=0.005)
    deb_out, _ = infer_any(trained_models["deblur_net"], blurred, tiled=True, device=device)
    cy, cx, cs = 60, 120, 160
    db_panels = [
        (f"Blurred ({ev_dn.evaluate(blurred, zebra, include_diagnostics=False)['psnr_db']:.2f} dB)", blurred),
        (f"Wiener PSF ({ev_dn.evaluate(wien, zebra, include_diagnostics=False)['psnr_db']:.2f} dB)", wien),
        (f"DeblurNet ({ev_dn.evaluate(deb_out, zebra, include_diagnostics=False)['psnr_db']:.2f} dB)", deb_out),
        ("Ground Truth", zebra),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, (title, img) in zip(axes.flat, db_panels, strict=True):
        ax.imshow(np.clip(img[cy : cy + cs, cx : cx + cs], 0.0, 1.0))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("Set14 Zebra (Gaussian Blur k=7, sigma=1.5 Crop) — Classical vs DeblurNet", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "before_after_deblur.png", dpi=150)
    plt.close(fig)


def main() -> None:
    configure_logging()
    hw = detect_hardware()
    device = "cuda" if hw.cuda_available else "cpu"
    print(f"Running PixelRestore real experiments on {hw.recommended_device} ({hw.gpu_name or hw.cpu_name})")

    # Load and split BSDS300 train (200 images) cleanly by source_id; never use held-out test sets for training!
    bsds_train_full = ImageDataset.from_directory("data/bsds300/train", color_mode="RGB")
    train_ds, val_ds, _ = bsds_train_full.split(train_ratio=0.80, val_ratio=0.15, test_ratio=0.05, seed=42)

    set5_ds = ImageDataset.from_directory("data/set5", color_mode="RGB")
    set14_ds = ImageDataset.from_directory("data/set14", color_mode="RGB")
    bsd100_ds = ImageDataset.from_directory("data/bsds300/test", color_mode="RGB")
    kodak_ds = ImageDataset.from_directory("data/kodak24", color_mode="RGB")

    weights_dir = Path("trained_models")
    runs_dir = Path("runs")
    results_dir = Path("benchmarks/results")
    weights_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    training_specs: list[tuple[str, Any, TrainingConfig]] = [
        (
            "srcnn_x2",
            SRCNN(in_channels=3, scale=2, feature_channels=64, mapping_channels=32),
            TrainingConfig(
                task="super-resolution",
                scale=2,
                patch_size=64,
                patches_per_image=24,
                batch_size=32,
                epochs=20,
                learning_rate=1e-3,
                loss_name="l1",
                device=device,
                seed=42,
            ),
        ),
        (
            "espcn_x2",
            ESPCN(in_channels=3, scale=2, feature_channels=64, mapping_channels=32),
            TrainingConfig(
                task="super-resolution",
                scale=2,
                patch_size=64,
                patches_per_image=24,
                batch_size=32,
                epochs=25,
                learning_rate=1.5e-3,
                loss_name="l1",
                device=device,
                seed=42,
            ),
        ),
        (
            "espcn_x4",
            ESPCN(in_channels=3, scale=4, feature_channels=64, mapping_channels=32),
            TrainingConfig(
                task="super-resolution",
                scale=4,
                patch_size=96,
                patches_per_image=20,
                batch_size=24,
                epochs=25,
                learning_rate=1.5e-3,
                loss_name="l1",
                device=device,
                seed=42,
            ),
        ),
        (
            "residual_sr_x2",
            ResidualSRNetwork(in_channels=3, scale=2, channels=48, num_blocks=6),
            TrainingConfig(
                task="super-resolution",
                scale=2,
                patch_size=64,
                patches_per_image=24,
                batch_size=24,
                epochs=25,
                learning_rate=1e-3,
                loss_name="charbonnier",
                device=device,
                seed=42,
            ),
        ),
        (
            "dncnn",
            DnCNN(in_channels=3, depth=10, channels=48, use_batchnorm=True),
            TrainingConfig(
                task="denoising",
                scale=1,
                patch_size=64,
                patches_per_image=24,
                batch_size=24,
                epochs=25,
                learning_rate=1e-3,
                loss_name="l1",
                noise_sigma_range=(15.0, 35.0),
                device=device,
                seed=42,
            ),
        ),
        (
            "deblur_net",
            DeblurringNetwork(in_channels=3, channels=40, num_blocks=4, multiscale=True),
            TrainingConfig(
                task="deblurring",
                scale=1,
                patch_size=64,
                patches_per_image=20,
                batch_size=16,
                epochs=20,
                learning_rate=1e-3,
                loss_name="charbonnier",
                device=device,
                seed=42,
            ),
        ),
    ]

    trained_models: dict[str, Any] = {}
    model_paths: dict[str, tuple[Any, Path]] = {}
    summaries: dict[str, Any] = {}

    for key, model, cfg in training_specs:
        print(f"\n=== Training {key} ({model.parameter_count():,} params) ===")
        trainer = RestorationTrainer(model, cfg)
        summary = trainer.fit(train_ds, val_ds, output_dir=runs_dir / key)
        w_path, _ = save_model(
            model,
            weights_dir / f"{key}.safetensors",
            training_metadata=summary.to_dict(),
            dataset_fingerprints=[train_ds.fingerprint],
            color_format="RGB",
        )
        trained_models[key] = model
        model_paths[key] = (model, w_path)
        summaries[key] = summary.to_dict()
        print(
            f"Finished {key}: best_val_psnr={summary.best_val_psnr:.3f} dB "
            f"in {summary.total_duration_s:.2f}s -> {w_path}"
        )

    # Evaluate SR x2 (both RGB and Y luminance protocols)
    sr_rows: list[dict[str, Any]] = []
    sr_x2_models = {
        "srcnn_x2": trained_models["srcnn_x2"],
        "espcn_x2": trained_models["espcn_x2"],
        "residual_sr_x2": trained_models["residual_sr_x2"],
    }
    for ds_name, ds_obj in [("Set5", set5_ds), ("Set14", set14_ds), ("BSD100", bsd100_ds), ("Kodak24", kodak_ds)]:
        sr_rows.extend(
            _eval_sr_dataset(
                ds_name,
                ds_obj,
                scale=2,
                models=sr_x2_models,
                device=device,
                protocol=EvaluationProtocol(color_space="RGB", border_crop=2, scale=2),
            )
        )
        sr_rows.extend(
            _eval_sr_dataset(
                ds_name,
                ds_obj,
                scale=2,
                models=sr_x2_models,
                device=device,
                protocol=EvaluationProtocol(color_space="Y", border_crop=2, scale=2),
            )
        )

    # Evaluate SR x4
    sr_x4_models = {"espcn_x4": trained_models["espcn_x4"]}
    for ds_name, ds_obj in [("Set5", set5_ds), ("Set14", set14_ds), ("Kodak24", kodak_ds)]:
        sr_rows.extend(
            _eval_sr_dataset(
                ds_name,
                ds_obj,
                scale=4,
                models=sr_x4_models,
                device=device,
                protocol=EvaluationProtocol(color_space="RGB", border_crop=4, scale=4),
            )
        )

    # Evaluate Denoising
    denoise_rows: list[dict[str, Any]] = []
    for ds_name, ds_obj in [("Kodak24", kodak_ds), ("Set14", set14_ds)]:
        denoise_rows.extend(
            _eval_denoising_dataset(
                ds_name,
                ds_obj,
                sigma=25.0,
                dncnn_model=trained_models["dncnn"],
                device=device,
                protocol=EvaluationProtocol(color_space="RGB", border_crop=0, scale=1),
            )
        )

    # Evaluate Deblurring
    deblur_rows = _eval_deblurring_dataset(
        "Set14",
        set14_ds,
        deblur_model=trained_models["deblur_net"],
        device=device,
        protocol=EvaluationProtocol(color_space="RGB", border_crop=0, scale=1),
    )

    # Performance & Tiling Benchmarks
    perf_rows, tiling_cmp = _benchmark_performance(model_paths, device_available=hw.cuda_available)

    # Save CSV & JSON reports
    _write_csv(results_dir / "sr_comparison.csv", sr_rows)
    _write_csv(results_dir / "denoising_comparison.csv", denoise_rows)
    _write_csv(results_dir / "deblurring_comparison.csv", deblur_rows)
    _write_csv(results_dir / "performance_comparison.csv", perf_rows)

    full_summary = {
        "hardware": hw.to_dict(),
        "datasets": {
            "train_source": "BSDS300/train (80/15/5 source-level split)",
            "train_images": len(train_ds),
            "val_images": len(val_ds),
            "test_sets": {
                "Set5": len(set5_ds),
                "Set14": len(set14_ds),
                "BSD100": len(bsd100_ds),
                "Kodak24": len(kodak_ds),
            },
        },
        "training_summaries": summaries,
        "super_resolution": sr_rows,
        "denoising": denoise_rows,
        "deblurring": deblur_rows,
        "tiling_equivalence": tiling_cmp,
        "performance": perf_rows,
    }
    (results_dir / "benchmark_summary.json").write_text(
        json.dumps(full_summary, indent=2), encoding="utf-8"
    )

    _generate_charts_and_visuals(
        results_dir,
        summaries,
        sr_rows,
        denoise_rows,
        perf_rows,
        trained_models,
        device=device,
    )
    print("\nAll training, evaluation, benchmarking, and visual reports completed!")


if __name__ == "__main__":
    main()
