"""Generate benchmarks/BENCHMARK_REPORT.md directly from benchmarks/results/benchmark_summary.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def main() -> None:
    summary_path = Path("benchmarks/results/benchmark_summary.json")
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    hw = data["hardware"]
    ds = data["datasets"]
    train = data["training_summaries"]

    parts: list[str] = [
        "# PixelRestore Real Benchmark Report",
        "",
        "Generated directly from real model training and evaluation runs (`scripts/run_experiments.py`).",
        "",
        "## Hardware & Environment",
        "",
        f"- **Platform**: {hw['platform_name']}",
        f"- **CPU**: {hw['cpu_name']} ({hw['cpu_cores_physical']} physical / {hw['cpu_cores_logical']} logical cores)",
        f"- **System RAM**: {hw['total_ram_mb']:.0f} MB",
        f"- **GPU**: {hw['gpu_name']} ({hw['total_vram_mb']:.0f} MB VRAM)",
        f"- **Hardware Profile**: `{hw['profile_name']}`",
        "",
        "## Dataset Split Protocol (Zero Leakage)",
        "",
        f"- **Training Source**: {ds['train_source']} ({ds['train_images']} train images, {ds['val_images']} validation images)",
        "- **Held-Out Test Sets**: "
        + ", ".join(f"{k} ({v} images)" for k, v in ds["test_sets"].items()),
        "",
        "## Training Summary",
        "",
    ]

    train_rows = []
    for name, s in train.items():
        last = s["history"][-1]
        max_ram = max(h["peak_ram_mb"] for h in s["history"])
        max_vram = max(h["peak_vram_mb"] for h in s["history"])
        train_rows.append(
            [
                name,
                s["task"],
                f"x{s['scale']}",
                s["epochs_completed"],
                s["best_epoch"],
                f"{s['best_val_psnr']:.3f} dB",
                f"{s['best_val_ssim']:.4f}",
                f"{s['total_duration_s']:.2f} s",
                f"{max_ram:.1f} MB",
                f"{max_vram:.1f} MB",
                last["learning_rate"],
            ]
        )
    parts.append(
        _md_table(
            [
                "Model",
                "Task",
                "Scale",
                "Epochs",
                "Best Epoch",
                "Best Val PSNR",
                "Best Val SSIM",
                "Duration",
                "Peak RAM",
                "Peak VRAM",
                "Final LR",
            ],
            train_rows,
        )
    )
    parts.extend(["", "![Training Curves](results/training_curves.png)", ""])

    parts.extend(["## 2x Super-Resolution Results (Protocol: RGB, border_crop=2)", ""])
    sr2_rgb = [
        [r["dataset"], r["method"], f"{r['psnr_db']:.3f}", f"{r['ssim']:.4f}", f"{r['mae']:.5f}"]
        for r in data["super_resolution"]
        if r["scale"] == 2 and r["color_space"] == "RGB"
    ]
    parts.append(_md_table(["Dataset", "Method", "PSNR (dB)", "SSIM", "MAE"], sr2_rgb))
    parts.extend(["", "## 2x Super-Resolution Results (Protocol: Y Luminance, border_crop=2)", ""])
    sr2_y = [
        [r["dataset"], r["method"], f"{r['psnr_db']:.3f}", f"{r['ssim']:.4f}", f"{r['mae']:.5f}"]
        for r in data["super_resolution"]
        if r["scale"] == 2 and r["color_space"] == "Y"
    ]
    parts.append(_md_table(["Dataset", "Method", "PSNR (dB)", "SSIM", "MAE"], sr2_y))

    parts.extend(["", "## 4x Super-Resolution Results (Protocol: RGB, border_crop=4)", ""])
    sr4_rgb = [
        [r["dataset"], r["method"], f"{r['psnr_db']:.3f}", f"{r['ssim']:.4f}", f"{r['mae']:.5f}"]
        for r in data["super_resolution"]
        if r["scale"] == 4 and r["color_space"] == "RGB"
    ]
    parts.append(_md_table(["Dataset", "Method", "PSNR (dB)", "SSIM", "MAE"], sr4_rgb))

    parts.extend(["", "## Gaussian Denoising Results (sigma=25, RGB)", ""])
    den_rows = [
        [r["dataset"], r["method"], f"{r['psnr_db']:.3f}", f"{r['ssim']:.4f}", f"{r['mae']:.5f}"]
        for r in data["denoising"]
    ]
    parts.append(_md_table(["Dataset", "Method", "PSNR (dB)", "SSIM", "MAE"], den_rows))

    parts.extend(["", "## Gaussian Deblurring Results (kernel=7x7, sigma=1.5, RGB)", ""])
    deb_rows = [
        [r["dataset"], r["method"], f"{r['psnr_db']:.3f}", f"{r['ssim']:.4f}", f"{r['mae']:.5f}"]
        for r in data["deblurring"]
    ]
    parts.append(_md_table(["Dataset", "Method", "PSNR (dB)", "SSIM", "MAE"], deb_rows))
    parts.extend(["", "![PSNR Comparison](results/psnr_ssim_comparison.png)", ""])

    parts.extend(["## Tiled vs Full-Image Equivalence (512x512 Kodak24, tile=128, overlap=24)", ""])
    tile_rows = [
        [
            k,
            v["num_tiles"],
            f"{v['global_mae']:.7f}",
            f"{v['boundary_mae']:.7f}",
            f"{v['boundary_max_abs_diff']:.6f}",
        ]
        for k, v in data["tiling_equivalence"].items()
    ]
    parts.append(
        _md_table(
            ["Model", "Tiles", "Global MAE", "Boundary MAE", "Max Boundary Diff"], tile_rows
        )
    )

    parts.extend(["", "## Performance Benchmarks (CPU vs CUDA, FP32 vs AMP, Full vs Tiled)", ""])
    perf_rows = [
        [
            r["model"],
            f"{r['parameters']:,}",
            f"{r['weights_kb']} KB",
            r["device"],
            r["precision"],
            r["mode"],
            r["target_resolution"],
            f"{r['p50_ms']:.2f} ms",
            f"{r['p95_ms']:.2f} ms",
            f"{r['images_per_sec']:.2f}",
            f"{r['megapixels_per_sec']:.2f}",
            f"{r['peak_ram_mb']:.1f} MB",
            f"{r['peak_vram_mb']:.1f} MB",
        ]
        for r in data["performance"]
    ]
    parts.append(
        _md_table(
            [
                "Model",
                "Params",
                "Size",
                "Device",
                "Precision",
                "Mode",
                "Resolution",
                "P50",
                "P95",
                "Img/s",
                "MP/s",
                "Peak RAM",
                "Peak VRAM",
            ],
            perf_rows,
        )
    )
    parts.extend(
        [
            "",
            "![Latency Comparison](results/latency_memory_comparison.png)",
            "",
            "## Visual Before-After Comparisons",
            "",
            "![2x SR Set5 Butterfly](results/before_after_sr_butterfly.png)",
            "",
            "![Gaussian Denoising Kodak24](results/before_after_denoise_kodim.png)",
            "",
            "![Deblurring Set14 Zebra](results/before_after_deblur.png)",
            "",
        ]
    )

    out_path = Path("benchmarks/BENCHMARK_REPORT.md")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
