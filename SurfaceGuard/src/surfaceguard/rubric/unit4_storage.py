from pathlib import Path
import json

import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
import seaborn as sns

from numba import njit, prange


@njit(parallel=True)
def parallel_box_score(box_counts):
    """Calculate square-root scores in parallel."""
    result = np.empty(len(box_counts), dtype=np.float32)

    for i in prange(len(box_counts)):
        value = box_counts[i]
        if value < 0:
            value = 0
        result[i] = np.sqrt(value)

    return result


def run_unit4(manifest_path, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)

    df["n_boxes"] = pd.to_numeric(
        df["n_boxes"], errors="coerce"
    ).fillna(0)

    df["n_distinct_labels"] = pd.to_numeric(
        df["n_distinct_labels"], errors="coerce"
    ).fillna(0)

    # Structured NumPy dtype.
    dtype = np.dtype([
        ("image_id", np.int32),
        ("n_boxes", np.int32),
        ("n_labels", np.int32),
        ("class_name", "S32")
    ])

    records = np.empty(len(df), dtype=dtype)
    records["image_id"] = np.arange(len(df))
    records["n_boxes"] = df["n_boxes"].to_numpy(dtype=np.int32)
    records["n_labels"] = df["n_distinct_labels"].to_numpy(dtype=np.int32)
    records["class_name"] = (
        df["filename_class"].astype(str).str.encode("utf-8")
    )

    # Parallel Numba kernel.
    scores = parallel_box_score(records["n_boxes"])

    # Out-of-core memory-mapped persistence.
    memmap_path = output / "unit4_records.dat"
    mapped = np.memmap(
        memmap_path,
        dtype=dtype,
        mode="w+",
        shape=(len(records),)
    )
    mapped[:] = records[:]
    mapped.flush()
    del mapped

    # HDF5 persistence.
    hdf5_path = output / "unit4_dataset.h5"

    with h5py.File(hdf5_path, "w") as h5:
        h5.create_dataset(
            "records",
            data=records,
            compression="gzip"
        )
        h5.create_dataset(
            "parallel_box_scores",
            data=scores,
            compression="gzip"
        )
        h5.attrs["description"] = (
            "SurfaceGuard structured inspection records"
        )

    # Four-panel diagnostic dashboard.
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sns.histplot(
        data=df,
        x="n_boxes",
        bins=20,
        ax=axes[0, 0]
    )
    axes[0, 0].set_title("Distribution of Bounding Boxes")

    sns.countplot(
        data=df,
        x="filename_class",
        ax=axes[0, 1]
    )
    axes[0, 1].set_title("Images by Defect Class")
    axes[0, 1].tick_params(axis="x", rotation=35)

    sns.countplot(
        data=df,
        x="split",
        ax=axes[1, 0]
    )
    axes[1, 0].set_title("Dataset Split Distribution")

    sns.scatterplot(
        data=df,
        x="n_boxes",
        y="n_distinct_labels",
        hue="split",
        alpha=0.6,
        ax=axes[1, 1]
    )
    axes[1, 1].set_title("Boxes vs Distinct Labels")

    fig.tight_layout()
    fig.savefig(
        output / "unit4_diagnostic_dashboard.png",
        dpi=160
    )
    plt.close(fig)

    report = {
        "structured_dtype": str(dtype),
        "records": len(records),
        "parallel_kernel": "Numba njit parallel=True",
        "memmap_file": memmap_path.name,
        "hdf5_file": hdf5_path.name,
        "dashboard": "unit4_diagnostic_dashboard.png",
        "mean_box_score": float(scores.mean())
    }

    (output / "unit4_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    return report
