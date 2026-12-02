from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd


class SurfaceGuardError(Exception):
    """Base exception for rubric extension errors."""


class ManifestValidationError(SurfaceGuardError):
    """Raised when the dataset manifest is invalid."""


class ImageProcessor(ABC):
    """Abstract base class for image processors."""

    @abstractmethod
    def process(self, image):
        pass


class IdentityProcessor(ImageProcessor):
    def process(self, image):
        return np.asarray(image)


class NormalizeProcessor(ImageProcessor):
    def process(self, image):
        image = np.asarray(image, dtype=np.float32)
        maximum = image.max() if image.size else 0

        if maximum > 0:
            image = image / maximum

        return image


class ProcessorFactory:
    """Factory for creating image processors."""

    @staticmethod
    def create(processor_type):
        processors = {
            "identity": IdentityProcessor,
            "normalize": NormalizeProcessor,
        }

        try:
            return processors[processor_type.lower()]()
        except KeyError:
            raise ValueError(
                f"Unsupported processor: {processor_type}"
            )


def load_manifest(manifest_path):
    """Load and validate the SurfaceGuard split manifest."""

    path = Path(manifest_path)

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {
        "image_filename",
        "filename_class",
        "split",
        "n_boxes",
    }

    missing = required - set(df.columns)

    if missing:
        raise ManifestValidationError(
            f"Missing columns: {sorted(missing)}"
        )

    return df


def run_unit1(manifest_path, output_dir):
    """Execute Pandas joins, reshaping and chained GroupBy."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    df = load_manifest(manifest_path)

    # Create a separate annotation summary table.
    annotation_table = (
        df[["image_filename", "filename_class", "n_boxes"]]
        .copy()
        .groupby(
            ["image_filename", "filename_class"],
            as_index=False
        )
        .agg(total_boxes=("n_boxes", "sum"))
    )

    # Relational join.
    joined = df.merge(
        annotation_table,
        on=["image_filename", "filename_class"],
        how="left",
        validate="one_to_one"
    )

    # Method-chained GroupBy.
    summary = (
        joined
        .groupby(
            ["split", "filename_class"],
            observed=True
        )
        .agg(
            image_count=("image_filename", "count"),
            total_boxes=("total_boxes", "sum"),
            average_boxes=("total_boxes", "mean")
        )
        .reset_index()
        .sort_values(["split", "filename_class"])
    )

    # Reshape using pivot.
    pivot = summary.pivot_table(
        index="filename_class",
        columns="split",
        values="image_count",
        fill_value=0
    )

    joined.to_csv(
        output / "unit1_joined_manifest.csv",
        index=False
    )

    summary.to_csv(
        output / "unit1_groupby_summary.csv",
        index=False
    )

    pivot.to_csv(
        output / "unit1_pivot_summary.csv"
    )

    return {
        "manifest_rows": len(df),
        "joined_rows": len(joined),
        "groupby_rows": len(summary),
        "pivot_shape": pivot.shape
    }
