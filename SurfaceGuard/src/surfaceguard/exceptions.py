"""Custom exceptions for SurfaceGuard AI.

Why custom exceptions?
    Python's built-in errors (ValueError, OSError ...) say *what kind* of problem
    happened, but not *which part of our pipeline* it came from. Our own exception
    classes let the rest of the code write ``except ResolutionCorruptError`` and
    handle exactly that situation, and nothing else.

Hierarchy (child -> parent):

    ResolutionCorruptError -> ImageValidationError -> SurfaceGuardError -> Exception
    CorruptImageError      -> ImageValidationError -> SurfaceGuardError -> Exception

A missing image file is reported with Python's built-in FileNotFoundError.
"""
from pathlib import Path


class SurfaceGuardError(Exception):
    """Base class of every SurfaceGuard-specific error."""


class ImageValidationError(SurfaceGuardError):
    """An image file exists but failed validation (see the two subclasses)."""


class CorruptImageError(ImageValidationError):
    """The file exists but cannot be decoded as an image (damaged, truncated, empty,
    or not an image at all)."""

    def __init__(self, path, reason):
        self.path = Path(path)
        self.reason = str(reason)
        super().__init__(f"Corrupted or unreadable image '{self.path}': {self.reason}")


class ResolutionCorruptError(ImageValidationError):
    """The image decodes fine, but its width x height is not the resolution the
    camera expects, so the frame is treated as corrupt for inspection purposes.

    Resolutions are (width, height) pairs, the same order Pillow uses.
    """

    def __init__(self, path, expected, actual):
        self.path = Path(path)
        self.expected = (int(expected[0]), int(expected[1]))
        self.actual = (int(actual[0]), int(actual[1]))
        super().__init__(
            f"Resolution mismatch for '{self.path}': expected "
            f"{self.expected[0]}x{self.expected[1]} (width x height), "
            f"got {self.actual[0]}x{self.actual[1]}"
        )