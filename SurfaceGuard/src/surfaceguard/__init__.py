"""SurfaceGuard AI - industrial steel surface defect inspection pipeline."""
from .exceptions import (
    CorruptImageError,
    ImageValidationError,
    ResolutionCorruptError,
    SurfaceGuardError,
)
from .ingestion import CapturedFrame, IndustrialCamera, ImageIngestor

__version__ = "0.1.0"

__all__ = [
    "CapturedFrame",
    "CorruptImageError",
    "ImageValidationError",
    "IndustrialCamera",
    "ResolutionCorruptError",
    "SurfaceGuardError",
    "__version__",
    "ImageIngestor"
]