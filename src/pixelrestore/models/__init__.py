"""Neural restoration architectures and factory registry."""

from __future__ import annotations

from typing import Any

from pixelrestore.exceptions import ConfigurationError
from pixelrestore.models.base import BaseRestorationModel
from pixelrestore.models.deblur import DeblurringNetwork
from pixelrestore.models.dncnn import DnCNN
from pixelrestore.models.espcn import ESPCN
from pixelrestore.models.jpeg_ar import JPEGArtifactNetwork
from pixelrestore.models.residual_sr import ResidualSRNetwork
from pixelrestore.models.srcnn import SRCNN

MODEL_REGISTRY: dict[str, type[BaseRestorationModel]] = {
    "srcnn": SRCNN,
    "espcn": ESPCN,
    "residual_sr": ResidualSRNetwork,
    "dncnn": DnCNN,
    "deblur_net": DeblurringNetwork,
    "jpeg_ar": JPEGArtifactNetwork,
}


def build_model(architecture: str, **kwargs: Any) -> BaseRestorationModel:
    """Instantiate a registered restoration model from its architecture name and config."""
    key = architecture.strip().lower()
    if key not in MODEL_REGISTRY:
        raise ConfigurationError(
            f"Unknown model architecture {architecture!r}. "
            f"Available: {sorted(MODEL_REGISTRY.keys())}"
        )
    cls = MODEL_REGISTRY[key]
    allowed_args = set(cls.__init__.__code__.co_varnames) - {"self"}
    filtered = {k: v for k, v in kwargs.items() if k in allowed_args}
    return cls(**filtered)


__all__ = [
    "BaseRestorationModel",
    "SRCNN",
    "ESPCN",
    "ResidualSRNetwork",
    "DnCNN",
    "DeblurringNetwork",
    "JPEGArtifactNetwork",
    "MODEL_REGISTRY",
    "build_model",
]
