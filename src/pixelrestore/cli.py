"""Command-line interface for PixelRestore."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pixelrestore import __version__, configure_logging
from pixelrestore.classical import classical_denoise, classical_super_resolution, wiener_deblur
from pixelrestore.datasets import ImageDataset
from pixelrestore.degradation import DegradationPipeline, downsample_image
from pixelrestore.hardware import (
    detect_hardware,
    get_memory_snapshot,
    reset_peak_memory,
    select_device,
)
from pixelrestore.io import inspect_image_file, is_supported_image_file, load_image, save_image
from pixelrestore.metrics import EvaluationProtocol, QualityEvaluator
from pixelrestore.models import build_model
from pixelrestore.onnx_export import export_to_onnx
from pixelrestore.pipeline import RestorationPipeline
from pixelrestore.sdk import ImageDeblurrer, ImageDenoiser, SuperResolution
from pixelrestore.serialization import load_model, save_model
from pixelrestore.tiling import infer_any
from pixelrestore.trainer import RestorationTrainer, TrainingConfig


def _cmd_inspect(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if target.is_dir():
        ds = ImageDataset.from_directory(target, deduplicate=not args.keep_duplicates)
        payload: dict[str, Any] = {
            "hardware": detect_hardware().to_dict(),
            "dataset": ds.report.to_dict(),
        }
    elif target.is_file():
        payload = {
            "hardware": detect_hardware().to_dict(),
            "image": inspect_image_file(target),
        }
    else:
        raise FileNotFoundError(f"Target does not exist: {target}")
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_degrade(args: argparse.Namespace) -> int:
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        steps = cfg["steps"]
        seed = int(cfg.get("seed", args.seed))
    else:
        steps = []
        if args.blur_sigma > 0:
            steps.append({"op": "gaussian_blur", "kernel_size": 5, "sigma": args.blur_sigma})
        if args.scale > 1:
            steps.append({"op": "downsample", "scale": args.scale, "method": args.downsample})
        if args.noise_sigma > 0:
            steps.append({"op": "gaussian_noise", "sigma": args.noise_sigma})
        if args.jpeg_quality > 0:
            steps.append({"op": "jpeg", "quality": args.jpeg_quality})
        if not steps:
            steps.append({"op": "downsample", "scale": 2, "method": "bicubic"})
        seed = args.seed

    img = load_image(args.input, color_mode=args.color_mode)
    pipe = DegradationPipeline(steps=steps, seed=seed)
    res = pipe.apply(img)
    save_image(res.image, args.output, source_paths=[args.input])
    if args.metadata_out:
        Path(args.metadata_out).write_text(json.dumps(res.to_metadata(), indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "degradation": res.to_metadata()}, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    in_ch = 1 if args.color_mode == "L" else 3
    ds = ImageDataset.from_directory(
        args.dataset,
        lq_dir=args.lq_dataset,
        color_mode=args.color_mode,
    )
    train_ds, val_ds, _ = ds.split(seed=args.seed)
    model_kwargs: dict[str, Any] = {"in_channels": in_ch}
    if args.task == "super-resolution":
        model_kwargs["scale"] = args.scale
    if args.channels:
        if args.model in ("srcnn", "espcn"):
            model_kwargs["feature_channels"] = args.channels
            model_kwargs["mapping_channels"] = max(16, args.channels // 2)
        else:
            model_kwargs["channels"] = args.channels
    if args.blocks and args.model in ("residual_sr", "deblur_net"):
        model_kwargs["num_blocks"] = args.blocks
    if args.depth and args.model in ("dncnn", "jpeg_ar"):
        model_kwargs["depth"] = args.depth

    model = build_model(args.model, **model_kwargs)
    cfg = TrainingConfig(
        task=args.task,
        scale=args.scale if args.task == "super-resolution" else 1,
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        loss_name=args.loss,
        mixed_precision=not args.no_amp,
        device=args.device,
        seed=args.seed,
    )
    trainer = RestorationTrainer(model, cfg)
    out_dir = Path(args.output_dir)
    summary = trainer.fit(train_ds, val_ds, output_dir=out_dir)
    weights_path, meta_path = save_model(
        model,
        out_dir / f"{args.model}_x{model.scale}.safetensors",
        training_metadata=summary.to_dict(),
        dataset_fingerprints=[ds.fingerprint],
        color_format=args.color_mode,
    )
    print(
        json.dumps(
            {
                "weights": str(weights_path),
                "metadata": str(meta_path),
                "best_val_psnr": summary.best_val_psnr,
                "best_val_ssim": summary.best_val_ssim,
                "epochs_completed": summary.epochs_completed,
                "duration_s": summary.total_duration_s,
            },
            indent=2,
        )
    )
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_cfg = ckpt["model_config"]
    train_cfg = TrainingConfig(**ckpt["config"])
    if args.epochs:
        train_cfg.epochs = args.epochs
    model = build_model(**model_cfg)
    trainer = RestorationTrainer(model, train_cfg)
    trainer.load_checkpoint(args.checkpoint)

    ds = ImageDataset.from_directory(
        args.dataset,
        color_mode="L" if model.in_channels == 1 else "RGB",
    )
    train_ds, val_ds, _ = ds.split(seed=train_cfg.seed)
    out_dir = Path(args.output_dir)
    summary = trainer.fit(train_ds, val_ds, output_dir=out_dir)
    weights_path, _ = save_model(
        model,
        out_dir / f"{model.architecture_name}_resumed.safetensors",
        training_metadata=summary.to_dict(),
        dataset_fingerprints=[ds.fingerprint],
    )
    print(json.dumps({"weights": str(weights_path), "best_val_psnr": summary.best_val_psnr}, indent=2))
    return 0


def _cmd_upscale(args: argparse.Namespace) -> int:
    if args.model is None:
        img = load_image(args.input, color_mode=args.color_mode)
        out = classical_super_resolution(img, scale=args.scale, method=args.classical)
        save_image(out, args.output, source_paths=[args.input])
        print(json.dumps({"output": str(args.output), "method": f"classical:{args.classical}"}))
        return 0

    sr = SuperResolution(
        architecture=args.arch,
        scale=args.scale,
        device=args.device,
        tiled=not args.no_tile,
        tile_size=args.tile_size,
        overlap=args.overlap,
    ).load(args.model)
    res = sr.restore(args.input)
    res.save(args.output)
    print(json.dumps({"output": str(args.output), "elapsed_ms": res.elapsed_ms, **res.metadata}, indent=2))
    return 0


def _cmd_denoise(args: argparse.Namespace) -> int:
    if args.model is None:
        img = load_image(args.input, color_mode=args.color_mode)
        out = classical_denoise(img, method=args.classical)
        save_image(out, args.output, source_paths=[args.input])
        print(json.dumps({"output": str(args.output), "method": f"classical:{args.classical}"}))
        return 0

    denoiser = ImageDenoiser(
        device=args.device,
        tiled=not args.no_tile,
        tile_size=args.tile_size,
        overlap=args.overlap,
    ).load(args.model)
    res = denoiser.restore(args.input)
    res.save(args.output)
    print(json.dumps({"output": str(args.output), "elapsed_ms": res.elapsed_ms, **res.metadata}, indent=2))
    return 0


def _cmd_deblur(args: argparse.Namespace) -> int:
    if args.model is None:
        img = load_image(args.input, color_mode=args.color_mode)
        out = wiener_deblur(img)
        save_image(out, args.output, source_paths=[args.input])
        print(json.dumps({"output": str(args.output), "method": "classical:wiener"}))
        return 0

    deblurrer = ImageDeblurrer(
        device=args.device,
        tiled=not args.no_tile,
        tile_size=args.tile_size,
        overlap=args.overlap,
    ).load(args.model)
    res = deblurrer.restore(args.input)
    res.save(args.output)
    print(json.dumps({"output": str(args.output), "elapsed_ms": res.elapsed_ms, **res.metadata}, indent=2))
    return 0


def _cmd_restore(args: argparse.Namespace) -> int:
    pipe = RestorationPipeline.from_json(args.pipeline, device=args.device)
    res = pipe.run_file(args.input, args.output)
    print(json.dumps({"output": str(args.output), **res.to_metadata()}, indent=2))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    if args.pipeline:
        pipe = RestorationPipeline.from_json(args.pipeline, device=args.device)
        rows = pipe.run_batch(args.input_dir, args.output_dir)
    else:
        if not args.model:
            raise ValueError("Provide either --pipeline or --model for batch processing.")
        model, _ = load_model(args.model, device="cpu")
        in_root = Path(args.input_dir)
        out_root = Path(args.output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        rows = []
        color_mode = "L" if model.in_channels == 1 else "RGB"
        for f in sorted(p for p in in_root.iterdir() if p.is_file() and is_supported_image_file(p)):
            img = load_image(f, color_mode=color_mode)
            out, _ = infer_any(model, img, tiled=True, device=args.device)
            out_file = out_root / f"{f.stem}_restored.png"
            save_image(out, out_file, source_paths=[f])
            rows.append({"input": str(f), "output": str(out_file)})
    print(json.dumps({"processed": len(rows), "items": rows}, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    pred = load_image(args.restored, color_mode="RGB")
    ref = load_image(args.reference, color_mode="RGB")
    inp = load_image(args.input, color_mode="RGB") if args.input else None
    evaluator = QualityEvaluator(
        EvaluationProtocol(
            color_space=args.color_space,
            border_crop=args.border_crop,
            scale=args.scale,
        )
    )
    metrics = evaluator.evaluate(pred, ref, input_image=inp)
    print(json.dumps(metrics, indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    ref = load_image(args.reference, color_mode="RGB")
    evaluator = QualityEvaluator(
        EvaluationProtocol(color_space=args.color_space, border_crop=args.border_crop)
    )
    rows: list[dict[str, Any]] = []
    for candidate in args.candidates:
        pred = load_image(candidate, color_mode="RGB")
        res = evaluator.evaluate(pred, ref, include_diagnostics=False)
        rows.append(
            {
                "file": str(candidate),
                "psnr_db": res["psnr_db"],
                "ssim": res["ssim"],
                "mae": res["mae"],
            }
        )
    print(json.dumps({"protocol": evaluator.protocol.to_dict(), "comparisons": rows}, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    model, _ = load_model(args.model, device="cpu")
    device = select_device(args.device)
    resolutions = [tuple(map(int, r.lower().split("x"))) for r in args.resolutions]
    evaluator = QualityEvaluator(EvaluationProtocol(color_space="RGB", scale=model.scale))
    results: list[dict[str, Any]] = []

    for w, h in resolutions:
        rng = np.random.default_rng(42)
        hr_dummy = rng.random((h, w, model.in_channels), dtype=np.float32)
        inp = downsample_image(hr_dummy, scale=model.scale) if model.scale > 1 else hr_dummy
        latencies_ms: list[float] = []
        reset_peak_memory(device)
        # Warmup
        infer_any(model, inp, tiled=args.tiled, tile_size=args.tile_size, device=str(device), use_amp=args.amp)
        for _ in range(args.runs):
            t0 = time.perf_counter()
            out, _ = infer_any(
                model,
                inp,
                tiled=args.tiled,
                tile_size=args.tile_size,
                device=str(device),
                use_amp=args.amp,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        mem = get_memory_snapshot(device)
        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        megapixels = (out.shape[0] * out.shape[1]) / 1e6
        mean_s = float(np.mean(latencies_ms)) / 1000.0
        q = evaluator.evaluate(out, hr_dummy[: out.shape[0], : out.shape[1]], include_diagnostics=False)
        results.append(
            {
                "resolution": f"{w}x{h}",
                "device": str(device),
                "tiled": args.tiled,
                "amp": args.amp,
                "p50_ms": round(p50, 3),
                "p95_ms": round(p95, 3),
                "images_per_sec": round(1.0 / max(mean_s, 1e-6), 2),
                "megapixels_per_sec": round(megapixels / max(mean_s, 1e-6), 2),
                "peak_ram_mb": mem["ram_rss_mb"],
                "peak_vram_mb": mem["vram_peak_mb"],
                "synthetic_psnr_db": q["psnr_db"],
                "synthetic_ssim": q["ssim"],
            }
        )

    print(
        json.dumps(
            {
                "model": model.architecture_name,
                "parameters": model.parameter_count(),
                "benchmarks": results,
            },
            indent=2,
        )
    )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    model, _ = load_model(args.model, device="cpu")
    res = export_to_onnx(
        model,
        args.output,
        height=args.height,
        width=args.width,
        dynamic_hw=not args.static_axes,
    )
    print(json.dumps(res.__dict__, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pixelrestore",
        description="PixelRestore: neural and classical image restoration CLI.",
    )
    parser.add_argument("--version", action="version", version=f"pixelrestore {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect hardware and image/dataset metadata.")
    p_inspect.add_argument("target", help="Image file or directory path.")
    p_inspect.add_argument("--keep-duplicates", action="store_true")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_deg = sub.add_parser("degrade", help="Apply configurable synthetic degradation.")
    p_deg.add_argument("input")
    p_deg.add_argument("--output", "-o", required=True)
    p_deg.add_argument("--config", help="JSON pipeline config file.")
    p_deg.add_argument("--scale", type=int, default=2, choices=[1, 2, 3, 4])
    p_deg.add_argument("--downsample", default="bicubic", choices=["bicubic", "bilinear", "area"])
    p_deg.add_argument("--blur-sigma", type=float, default=0.0)
    p_deg.add_argument("--noise-sigma", type=float, default=0.0)
    p_deg.add_argument("--jpeg-quality", type=int, default=0)
    p_deg.add_argument("--seed", type=int, default=42)
    p_deg.add_argument("--color-mode", default="RGB", choices=["RGB", "L"])
    p_deg.add_argument("--metadata-out")
    p_deg.set_defaults(func=_cmd_degrade)

    p_train = sub.add_parser("train", help="Train a restoration neural network.")
    p_train.add_argument(
        "--task",
        default="super-resolution",
        choices=["super-resolution", "denoising", "deblurring", "jpeg"],
    )
    p_train.add_argument(
        "--model",
        required=True,
        choices=["srcnn", "espcn", "residual_sr", "dncnn", "deblur_net", "jpeg_ar"],
    )
    p_train.add_argument("--scale", type=int, default=2, choices=[1, 2, 3, 4])
    p_train.add_argument("--dataset", required=True, help="Directory of clean/HQ images.")
    p_train.add_argument("--lq-dataset", help="Optional paired LQ image directory.")
    p_train.add_argument("--output-dir", "-o", default="runs/train")
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--patch-size", type=int, default=64)
    p_train.add_argument("--patches-per-image", type=int, default=24)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--loss", default="l1")
    p_train.add_argument("--channels", type=int)
    p_train.add_argument("--blocks", type=int)
    p_train.add_argument("--depth", type=int)
    p_train.add_argument("--color-mode", default="RGB", choices=["RGB", "L"])
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--no-amp", action="store_true")
    p_train.set_defaults(func=_cmd_train)

    p_resume = sub.add_parser("resume", help="Resume training from a .pt checkpoint.")
    p_resume.add_argument("--checkpoint", required=True)
    p_resume.add_argument("--dataset", required=True)
    p_resume.add_argument("--output-dir", "-o", default="runs/resumed")
    p_resume.add_argument("--epochs", type=int)
    p_resume.set_defaults(func=_cmd_resume)

    p_up = sub.add_parser("upscale", help="Upscale an image using neural or classical SR.")
    p_up.add_argument("input")
    p_up.add_argument("--model", help="Path to .safetensors model (omit for classical).")
    p_up.add_argument("--arch", default="espcn")
    p_up.add_argument("--scale", type=int, default=2, choices=[2, 3, 4])
    p_up.add_argument("--classical", default="bicubic", choices=["nearest", "bilinear", "bicubic", "lanczos"])
    p_up.add_argument("--output", "-o", required=True)
    p_up.add_argument("--color-mode", default="RGB", choices=["RGB", "L"])
    p_up.add_argument("--device", default="auto")
    p_up.add_argument("--no-tile", action="store_true")
    p_up.add_argument("--tile-size", type=int)
    p_up.add_argument("--overlap", type=int, default=24)
    p_up.set_defaults(func=_cmd_upscale)

    p_den = sub.add_parser("denoise", help="Denoise an image using neural DnCNN or classical filter.")
    p_den.add_argument("input")
    p_den.add_argument("--model")
    p_den.add_argument("--classical", default="nlm", choices=["gaussian", "median", "bilateral", "nlm"])
    p_den.add_argument("--output", "-o", required=True)
    p_den.add_argument("--color-mode", default="RGB", choices=["RGB", "L"])
    p_den.add_argument("--device", default="auto")
    p_den.add_argument("--no-tile", action="store_true")
    p_den.add_argument("--tile-size", type=int)
    p_den.add_argument("--overlap", type=int, default=24)
    p_den.set_defaults(func=_cmd_denoise)

    p_deb = sub.add_parser("deblur", help="Deblur an image using neural DeblurringNetwork or Wiener.")
    p_deb.add_argument("input")
    p_deb.add_argument("--model")
    p_deb.add_argument("--output", "-o", required=True)
    p_deb.add_argument("--color-mode", default="RGB", choices=["RGB", "L"])
    p_deb.add_argument("--device", default="auto")
    p_deb.add_argument("--no-tile", action="store_true")
    p_deb.add_argument("--tile-size", type=int)
    p_deb.add_argument("--overlap", type=int, default=24)
    p_deb.set_defaults(func=_cmd_deblur)

    p_rest = sub.add_parser("restore", help="Run a JSON multi-stage restoration pipeline.")
    p_rest.add_argument("input")
    p_rest.add_argument("--pipeline", required=True, help="Pipeline JSON file.")
    p_rest.add_argument("--output", "-o", required=True)
    p_rest.add_argument("--device", default="auto")
    p_rest.set_defaults(func=_cmd_restore)

    p_batch = sub.add_parser("batch", help="Batch-restore all images in a directory.")
    p_batch.add_argument("input_dir")
    p_batch.add_argument("--output-dir", "-o", required=True)
    p_batch.add_argument("--pipeline")
    p_batch.add_argument("--model")
    p_batch.add_argument("--device", default="auto")
    p_batch.set_defaults(func=_cmd_batch)

    p_eval = sub.add_parser("evaluate", help="Evaluate restored image against reference.")
    p_eval.add_argument("restored")
    p_eval.add_argument("--reference", required=True)
    p_eval.add_argument("--input")
    p_eval.add_argument("--color-space", default="RGB", choices=["RGB", "Y"])
    p_eval.add_argument("--border-crop", type=int, default=0)
    p_eval.add_argument("--scale", type=int, default=1)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_cmp = sub.add_parser("compare", help="Compare multiple candidate images against a reference.")
    p_cmp.add_argument("--reference", required=True)
    p_cmp.add_argument("candidates", nargs="+")
    p_cmp.add_argument("--color-space", default="RGB", choices=["RGB", "Y"])
    p_cmp.add_argument("--border-crop", type=int, default=0)
    p_cmp.set_defaults(func=_cmd_compare)

    p_bm = sub.add_parser("benchmark", help="Benchmark inference latency and memory across resolutions.")
    p_bm.add_argument("--model", required=True)
    p_bm.add_argument("--resolutions", nargs="+", default=["256x256", "512x512", "1024x1024"])
    p_bm.add_argument("--runs", type=int, default=3)
    p_bm.add_argument("--device", default="auto")
    p_bm.add_argument("--tiled", action="store_true")
    p_bm.add_argument("--tile-size", type=int, default=256)
    p_bm.add_argument("--amp", action="store_true")
    p_bm.set_defaults(func=_cmd_benchmark)

    p_exp = sub.add_parser("export", help="Export a .safetensors model to ONNX.")
    p_exp.add_argument("--model", required=True)
    p_exp.add_argument("--output", "-o", required=True)
    p_exp.add_argument("--height", type=int, default=64)
    p_exp.add_argument("--width", type=int, default=64)
    p_exp.add_argument("--static-axes", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
