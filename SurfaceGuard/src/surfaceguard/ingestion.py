"""Image ingestion for SurfaceGuard AI.

This file will eventually hold IndustrialCamera and ImageIngestor.
Right now it contains only IndustrialCamera (and the CapturedFrame it returns).
"""
import csv
from collections import Counter
from typing import Dict, Iterator, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .exceptions import (
    CorruptImageError,
    ImageValidationError,
    ResolutionCorruptError,
    SurfaceGuardError
)

@dataclass(frozen=True)
class CapturedFrame:
    """One validated image delivered by a camera (immutable: it cannot be edited).

    ``width`` / ``height`` follow Pillow's order. The NumPy array in ``image`` has
    shape (height, width) or (height, width, channels): rows first!
    """

    camera_id: str
    production_line: str
    path: Path
    width: int
    height: int
    mode: str  # Pillow colour mode, e.g. "RGB" or "L"
    # The pixels as a uint8 array. None when the frame was captured with
    # load_pixels=False. Hidden from repr() so printing a frame stays short.
    image: np.ndarray | None = field(default=None, repr=False, compare=False)


class IndustrialCamera:
    """A (simulated) industrial inspection camera mounted on one production line.

    In this project the "camera" reads image files from disk instead of a sensor,
    but it behaves like a real inspection camera: it knows the resolution it should
    deliver, it checks every frame, and it rejects bad ones with clear errors.

    OOP ideas shown here (useful for the viva):
      * Encapsulation: the settings and counters are stored in "private" attributes
        (``_name``) and exposed through read-only properties.
      * Validation in ``__init__``: an invalid camera can never be created.
      * State: the camera remembers how many frames it accepted and rejected.
      * Custom exceptions: see exceptions.py.

    Example
    -------
    >>> cam = IndustrialCamera("CAM-01", "LINE-A", expected_resolution=(200, 200))
    >>> frame = cam.capture("some_image.jpg")          # doctest: +SKIP
    """

    def __init__(self, camera_id, production_line, expected_resolution=(200, 200)):
        self._camera_id = self._validate_text("camera_id", camera_id)
        self._production_line = self._validate_text("production_line", production_line)
        self._expected_resolution = self._validate_resolution(expected_resolution)
        self._frames_accepted = 0
        self._frames_rejected = 0

    # ------------------------------------------------------------ read-only properties
    @property
    def camera_id(self) -> str:
        return self._camera_id

    @property
    def production_line(self) -> str:
        return self._production_line

    @property
    def expected_resolution(self) -> tuple[int, int]:
        """(width, height) every frame must have."""
        return self._expected_resolution

    @property
    def frames_accepted(self) -> int:
        return self._frames_accepted

    @property
    def frames_rejected(self) -> int:
        return self._frames_rejected

    @property
    def rejection_rate(self) -> float:
        """Rejected / (accepted + rejected); 0.0 before the first capture."""
        total = self._frames_accepted + self._frames_rejected
        return self._frames_rejected / total if total else 0.0

    # ------------------------------------------------------------------ main behaviour
    def capture(self, image_path, load_pixels=True) -> CapturedFrame:
        """Read one image file and return it as a validated CapturedFrame.

        Raises
        ------
        FileNotFoundError
            the path does not exist or is not a file.
        CorruptImageError
            the file cannot be decoded (damaged, truncated, empty, not an image).
        ResolutionCorruptError
            the image is readable but not the camera's expected width x height.

        The image file itself is only read, never modified. Every failed capture is
        counted in ``frames_rejected`` before the error is re-raised.
        """
        path = Path(image_path)
        try:
            frame = self._read_and_validate(path, load_pixels)
        except (FileNotFoundError, ImageValidationError):
            self._frames_rejected += 1
            raise
        self._frames_accepted += 1
        return frame

    # ---------------------------------------------------------------------- internals
    def _read_and_validate(self, path: Path, load_pixels: bool) -> CapturedFrame:
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: '{path}'")

        try:
            with Image.open(path) as img:  # reads only the header: cheap
                width, height = img.size
                mode = img.mode
                if (width, height) != self._expected_resolution:
                    raise ResolutionCorruptError(path, self._expected_resolution, (width, height))
                img.load()  # decodes ALL pixels: this is what exposes truncated files
                pixels = np.array(img) if load_pixels else None
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
                Image.DecompressionBombError) as exc:
            # Pillow signals damaged files with several different exception types.
            raise CorruptImageError(path, f"{type(exc).__name__}: {exc}") from exc

        return CapturedFrame(
            camera_id=self._camera_id,
            production_line=self._production_line,
            path=path,
            width=width,
            height=height,
            mode=mode,
            image=pixels,
        )

    @staticmethod
    def _validate_text(name, value):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string, got {type(value).__name__}")
        value = value.strip()
        if not value:
            raise ValueError(f"{name} must not be empty")
        return value

    @staticmethod
    def _validate_resolution(value):
        try:
            width, height = value
        except (TypeError, ValueError):
            raise TypeError("expected_resolution must be a (width, height) pair") from None
        for name, number in (("width", width), ("height", height)):
            if isinstance(number, bool) or not isinstance(number, int):
                raise TypeError(f"expected {name} must be an integer, got {number!r}")
            if number <= 0:
                raise ValueError(f"expected {name} must be positive, got {number}")
        return (width, height)

    def __repr__(self) -> str:
        w, h = self._expected_resolution
        return (f"IndustrialCamera(camera_id={self._camera_id!r}, "
                f"production_line={self._production_line!r}, "
                f"expected_resolution={w}x{h}, accepted={self._frames_accepted}, "
                f"rejected={self._frames_rejected})")

# ---------------------------------------------------------------------------
# ImageIngestor: feeds manifest images, one by one, through an IndustrialCamera
# ---------------------------------------------------------------------------

VALID_SPLITS = ("train", "validation", "test")

REQUIRED_MANIFEST_COLUMNS = (
    "image_filename",
    "image_relpath",
    "xml_relpath",
    "filename_class",
    "label_status",
    "n_distinct_labels",
    "n_boxes",
    "duplicate_group_id",
    "duplicate_group_type",
    "split",
)

# Rejection reason names (used as keys in the rejection counter)
REASON_MISSING = "missing_file"
REASON_RESOLUTION = "wrong_resolution"
REASON_CORRUPT = "corrupt_image"
REASON_VALIDATION = "validation_error"
REASON_READ_ERROR = "read_error"


class ImageIngestor:
    """Reads the split manifest and sends each image through an IndustrialCamera.

    It only READS images. It never writes to or changes the dataset.
    """

    def __init__(self, camera, dataset_root, manifest_path):
        self.camera = camera
        self.dataset_root = Path(dataset_root)
        self.manifest_path = Path(manifest_path)

        if not self.dataset_root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.dataset_root}")
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        self._rows = self._read_manifest()

        # Statistics for this ingestor
        self.accepted_count = 0
        self.rejected_count = 0
        self.rejection_reasons = Counter()
        self.rejected_images: List[Dict[str, str]] = []

    # ----- manifest handling ------------------------------------------------

    def _read_manifest(self) -> List[Dict[str, str]]:
        with open(self.manifest_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []
            missing = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in columns]
            if missing:
                raise ValueError(f"Manifest is missing columns: {missing}")
            return list(reader)

    def resolve_path(self, row: Dict[str, str]) -> Path:
        """Turn image_relpath (e.g. IMAGES\\crazing_101.jpg) into a full path."""
        relpath = row["image_relpath"].replace("\\", "/")
        return self.dataset_root / relpath

    def get_rows(self, split: Optional[str] = None) -> List[Dict[str, str]]:
        """Return manifest rows, optionally only for 'train'/'validation'/'test'."""
        if split is None:
            return list(self._rows)
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
        return [row for row in self._rows if row["split"] == split]

    def __len__(self) -> int:
        return len(self._rows)

    # ----- ingestion --------------------------------------------------------

    def _record_rejection(self, row, reason, message):
        self.rejected_count += 1
        self.rejection_reasons[reason] += 1
        self.rejected_images.append(
            {
                "image_filename": row["image_filename"],
                "split": row["split"],
                "reason": reason,
                "message": message,
            }
        )

    def _ingest_one(self, row, load_pixels):
        """Try one image. Return the frame, or None if it was rejected."""
        path = self.resolve_path(row)

        if not path.is_file():
            self._record_rejection(row, REASON_MISSING, f"File not found: {path}")
            return None

        try:
            frame = self.camera.capture(path, load_pixels=load_pixels)
        except ResolutionCorruptError as error:
            self._record_rejection(row, REASON_RESOLUTION, str(error))
            return None
        except CorruptImageError as error:
            self._record_rejection(row, REASON_CORRUPT, str(error))
            return None
        except ImageValidationError as error:
            self._record_rejection(row, REASON_VALIDATION, str(error))
            return None
        except (SurfaceGuardError, OSError) as error:
            self._record_rejection(row, REASON_READ_ERROR, str(error))
            return None

        self.accepted_count += 1
        return frame

    def iter_images(
        self, split: Optional[str] = None, load_pixels: bool = True
    ) -> Iterator[Tuple[Dict[str, str], object]]:
        """Yield (manifest_row, frame) for every accepted image.

        Rejected images are skipped but recorded in the statistics.
        """
        for row in self.get_rows(split):
            frame = self._ingest_one(row, load_pixels)
            if frame is not None:
                yield row, frame

    def iter_batches(
        self,
        batch_size: int = 32,
        split: Optional[str] = None,
        load_pixels: bool = True,
    ) -> Iterator[List[Tuple[Dict[str, str], object]]]:
        """Yield lists of (manifest_row, frame), each with up to batch_size items."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        batch = []
        for item in self.iter_images(split=split, load_pixels=load_pixels):
            batch.append(item)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    # ----- statistics -------------------------------------------------------

    def reset_statistics(self) -> None:
        self.accepted_count = 0
        self.rejected_count = 0
        self.rejection_reasons = Counter()
        self.rejected_images = []

    def summary(self) -> Dict[str, object]:
        return {
            "accepted": self.accepted_count,
            "rejected": self.rejected_count,
            "rejection_reasons": dict(self.rejection_reasons),
        }