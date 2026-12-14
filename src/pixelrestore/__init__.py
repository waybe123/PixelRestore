"""PixelRestore: trainable neural and classical image restoration framework."""

from __future__ import annotations

import logging

from pixelrestore.classical import (
    classical_denoise,
    classical_super_resolution,
    laplacian_sharpen,
    richardson_lucy_deblur,
    unsharp_mask,
    wiener_deblur,
)
from pixelrestore.datasets import DatasetReport, ImageDataset, ImageRecord, PairedPatchDataset
from pixelrestore.degradation import DegradationPipeline, DegradationResult
from pixelrestore.exceptions import (
    ChecksumMismatchError,
    ConfigurationError,
    CorruptedImageError,
    DatasetError,
    ImageValidationError,
    ModelLoadError,
    PixelRestoreError,
    ResourceLimitError,
)
from pixelrestore.hardware import HardwareProfile, detect_hardware, select_device
from pixelrestore.io import load_image, save_image
from pixelrestore.losses import (
    CharbonnierLoss,
    CombinedRestorationLoss,
    GradientConsistencyLoss,
    SSIMLoss,
    build_loss,
)
from pixelrestore.metrics import EvaluationProtocol, QualityEvaluator, compute_psnr, compute_ssim
from pixelrestore.models import (
    ESPCN,
    SRCNN,
    BaseRestorationModel,
    DeblurringNetwork,
    DnCNN,
    JPEGArtifactNetwork,
    ResidualSRNetwork,
    build_model,
)
from pixelrestore.onnx_export import export_to_onnx, is_onnx_available
from pixelrestore.pipeline import PipelineResult, RestorationPipeline
from pixelrestore.sdk import ImageDeblurrer, ImageDenoiser, RestorationResult, SuperResolution
from pixelrestore.serialization import load_model, save_model
from pixelrestore.tiling import TiledInference, TiledInferenceReport
from pixelrestore.trainer import EpochMetrics, RestorationTrainer, TrainingConfig, TrainingSummary

__version__ = "1.0.0"


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root PixelRestore console logger."""
    logger = logging.getLogger("pixelrestore")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


__all__ = [
    "__version__",
    "configure_logging",
    # Exceptions
    "PixelRestoreError",
    "ConfigurationError",
    "ImageValidationError",
    "CorruptedImageError",
    "DatasetError",
    "ModelLoadError",
    "ChecksumMismatchError",
    "ResourceLimitError",
    # Hardware & I/O
    "HardwareProfile",
    "detect_hardware",
    "select_device",
    "load_image",
    "save_image",
    # Dataset & Degradation
    "ImageDataset",
    "ImageRecord",
    "DatasetReport",
    "PairedPatchDataset",
    "DegradationPipeline",
    "DegradationResult",
    # Classical baselines
    "classical_super_resolution",
    "classical_denoise",
    "wiener_deblur",
    "richardson_lucy_deblur",
    "unsharp_mask",
    "laplacian_sharpen",
    # Neural models
    "BaseRestorationModel",
    "SRCNN",
    "ESPCN",
    "ResidualSRNetwork",
    "DnCNN",
    "DeblurringNetwork",
    "JPEGArtifactNetwork",
    "build_model",
    # Losses & Metrics
    "CharbonnierLoss",
    "SSIMLoss",
    "GradientConsistencyLoss",
    "CombinedRestorationLoss",
    "build_loss",
    "EvaluationProtocol",
    "QualityEvaluator",
    "compute_psnr",
    "compute_ssim",
    # Training & Serialization
    "TrainingConfig",
    "EpochMetrics",
    "TrainingSummary",
    "RestorationTrainer",
    "save_model",
    "load_model",
    "export_to_onnx",
    "is_onnx_available",
    # Tiling, Pipeline & High-level SDK
    "TiledInference",
    "TiledInferenceReport",
    "RestorationPipeline",
    "PipelineResult",
    "RestorationResult",
    "SuperResolution",
    "ImageDenoiser",
    "ImageDeblurrer",
]
