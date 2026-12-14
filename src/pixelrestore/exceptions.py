"""Custom exception hierarchy for PixelRestore."""

from __future__ import annotations


class PixelRestoreError(Exception):
    """Base exception for all PixelRestore errors."""


class ConfigurationError(PixelRestoreError):
    """Raised when configuration values or arguments are invalid."""


class ImageValidationError(PixelRestoreError):
    """Raised when an image fails format, size, or color-mode validation."""


class CorruptedImageError(ImageValidationError):
    """Raised when an image file cannot be decoded or appears corrupted."""


class DatasetError(PixelRestoreError):
    """Raised when dataset loading, splitting, or validation fails."""


class ModelLoadError(PixelRestoreError):
    """Raised when loading or validating serialized model weights fails."""


class ChecksumMismatchError(ModelLoadError):
    """Raised when a model or artifact SHA-256 checksum does not match."""


class ResourceLimitError(PixelRestoreError):
    """Raised when memory, VRAM, or output dimension limits are exceeded."""
