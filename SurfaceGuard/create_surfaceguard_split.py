"""
SurfaceGuard AI - leakage-safe NEU-DET split generator
Python 3.12 | Run from the Assignment project folder.

This script reads the read-only annotation audit CSV and creates one
70/15/15 image-level split manifest. It does not modify the dataset.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd


# Manually reviewed duplicate groups:
# - patches_101 and patches_105: exact pixel duplicates
# - pitted_surface_107, _194, _285: visually similar near-duplicate group
# - scratches_103 is NOT grouped with pitted_surface_107
REVIEWED_DUPLICATE_GROUPS = {
    "dup_exact_patches_101_105": [
        "patches_101.jpg",
        "patches_105.jpg",
    ],
    "dup_near_pitted_107_194_285": [
        "pitted_surface_107.jpg",
        "pitted_surface_194.jpg",
        "pitted_surface_285.jpg",
    ],
}

SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a reproducible, duplicate-safe NEU-DET split."
    )
    parser.add_argument(
        "--audit",
        default=r".\inspection\annotation_audit.csv",
        help="Path to annotation_audit.csv",
    )
    parser.add_argument(
        "--dataset",
        default=r"C:\Users\Siddhi krishnakumar\Downloads\NEU-DET",
        help="Root folder of the extracted NEU-DET dataset",
    )
    parser.add_argument(
        "--out",
        default=r".\data\manifests",
        help="Output folder for split.csv and split_summary.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def calculate_targets(total: int) -> dict[str, int]:
    """Calculate integer 70/15/15 targets using largest remainders."""
    raw = {name: total * ratio for name, ratio in SPLIT_RATIOS.items()}
    targets = {name: int(value) for name, value in raw.items()}
    remaining = total - sum(targets.values())

    order = sorted(
        raw,
        key=lambda name: raw[name] - targets[name],
        reverse=True,
    )
    for name in order[:remaining]:
        targets[name] += 1
    return targets


def assign_class_groups(class_df: pd.DataFrame, rng: random.Random) -> dict[str, str]:
    """
    Assign whole duplicate groups to splits, then fill remaining slots with
    singleton images. This keeps each class close to exact 70/15/15 counts.
    """
    label = str(class_df["filename_class"].iloc[0])
    targets = calculate_targets(len(class_df))

    group_sizes = class_df.groupby("duplicate_group_id").size().to_dict()
    multi_groups = [
        (group_id, size)
        for group_id, size in group_sizes.items()
        if size > 1
    ]
    singleton_groups = [
        group_id
        for group_id, size in group_sizes.items()
        if size == 1
    ]

    rng.shuffle(multi_groups)
    multi_groups.sort(key=lambda item: item[1], reverse=True)
    rng.shuffle(singleton_groups)

    assigned_counts = {name: 0 for name in SPLIT_RATIOS}
    group_to_split: dict[str, str] = {}

    # Place multi-image groups first, choosing the split with the largest
    # remaining capacity. A group is never divided across splits.
    for group_id, size in multi_groups:
        eligible = [
            name for name in SPLIT_RATIOS
            if assigned_counts[name] + size <= targets[name]
        ]
        if not eligible:
            raise RuntimeError(
                f"Cannot fit duplicate group {group_id} (size={size}) "
                f"for class {label} into split targets {targets}."
            )

        largest_capacity = max(
            targets[name] - assigned_counts[name] for name in eligible
        )
        best = [
            name for name in eligible
            if targets[name] - assigned_counts[name] == largest_capacity
        ]
        chosen = rng.choice(best)
        group_to_split[group_id] = chosen
        assigned_counts[chosen] += size

    # Remaining groups each contain exactly one image.
    for split_name in SPLIT_RATIOS:
        needed = targets[split_name] - assigned_counts[split_name]
        if needed < 0 or needed > len(singleton_groups):
            raise RuntimeError(
                f"Invalid remaining capacity for class {label}, "
                f"split {split_name}: need={needed}."
            )
        chosen_groups = singleton_groups[:needed]
        singleton_groups = singleton_groups[needed:]
        for group_id in chosen_groups:
            group_to_split[group_id] = split_name
        assigned_counts[split_name] += needed

    if singleton_groups:
        raise RuntimeError(
            f"Unassigned singleton groups remain for class {label}: "
            f"{len(singleton_groups)}"
        )

    if assigned_counts != targets:
        raise RuntimeError(
            f"Split counts for class {label} are {assigned_counts}; "
            f"expected {targets}."
        )

    return group_to_split


def main():
    args = parse_args()
    audit_path = Path(args.audit).resolve()
    dataset_root = Path(args.dataset).resolve()
    output_dir = Path(args.out).resolve()

    if not audit_path.is_file():
        raise FileNotFoundError(f"Audit CSV not found: {audit_path}")
    if not dataset_root.is_dir():
        raise NotADirectoryError(f"Dataset folder not found: {dataset_root}")

    df = pd.read_csv(audit_path)

    required = {
        "image_filename",
        "image_relpath",
        "xml_relpath",
        "filename_class",
        "label_status",
        "n_distinct_labels",
        "n_boxes",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Audit CSV is missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("The audit CSV contains no image rows.")
    if df["image_filename"].isna().any():
        raise ValueError("Some rows have a missing image_filename.")
    if df["image_filename"].duplicated().any():
        duplicates = df.loc[
            df["image_filename"].duplicated(), "image_filename"
        ].tolist()
        raise ValueError(f"Duplicate image_filename rows in audit CSV: {duplicates[:10]}")

    # Verify that all audited image and annotation files still exist.
    missing_images = []
    missing_xml = []
    for row in df.itertuples(index=False):
        image_path = dataset_root / str(row.image_relpath).replace("\\", "/")
        xml_path = dataset_root / str(row.xml_relpath).replace("\\", "/")
        if not image_path.is_file():
            missing_images.append(str(row.image_relpath))
        if not xml_path.is_file():
            missing_xml.append(str(row.xml_relpath))

    if missing_images or missing_xml:
        raise FileNotFoundError(
            f"Dataset file check failed. Missing images: {len(missing_images)}; "
            f"missing XML: {len(missing_xml)}. "
            f"Examples: images={missing_images[:5]}, XML={missing_xml[:5]}"
        )

    # Assign a group ID to every image. Singleton images each get their own group.
    name_to_group = {}
    name_to_group_type = {}
    for group_id, filenames in REVIEWED_DUPLICATE_GROUPS.items():
        for filename in filenames:
            if filename in name_to_group:
                raise ValueError(f"{filename} appears in more than one duplicate group.")
            name_to_group[filename] = group_id
            name_to_group_type[filename] = (
                "exact_duplicate" if group_id.startswith("dup_exact") else "near_duplicate"
            )

    audit_names = set(df["image_filename"].astype(str))
    for group_id, filenames in REVIEWED_DUPLICATE_GROUPS.items():
        absent = sorted(set(filenames) - audit_names)
        if absent:
            raise ValueError(
                f"Reviewed duplicate group {group_id} contains files absent "
                f"from the audit CSV: {absent}"
            )

    df["duplicate_group_id"] = df["image_filename"].astype(str).map(name_to_group)
    df["duplicate_group_type"] = df["image_filename"].astype(str).map(name_to_group_type)
    singleton_mask = df["duplicate_group_id"].isna()
    df.loc[singleton_mask, "duplicate_group_id"] = (
        "single_" + df.loc[singleton_mask, "image_filename"].astype(str)
    )
    df["duplicate_group_type"] = df["duplicate_group_type"].fillna("singleton")

    # A duplicate group must not contain different primary filename classes.
    group_class_counts = df.groupby("duplicate_group_id")["filename_class"].nunique()
    mixed_groups = group_class_counts[group_class_counts > 1]
    if not mixed_groups.empty:
        raise ValueError(
            "A duplicate group contains multiple filename classes: "
            f"{mixed_groups.index.tolist()}"
        )

    rng = random.Random(args.seed)
    df["split"] = ""

    for class_name, class_df in df.groupby("filename_class", sort=True):
        group_to_split = assign_class_groups(class_df, rng)
        row_mask = df["filename_class"].eq(class_name)
        df.loc[row_mask, "split"] = (
            df.loc[row_mask, "duplicate_group_id"].map(group_to_split)
        )

    if df["split"].isna().any() or (df["split"] == "").any():
        raise RuntimeError("At least one image did not receive a split assignment.")

    # Confirm every duplicate group is wholly contained in one split.
    split_counts_per_group = df.groupby("duplicate_group_id")["split"].nunique()
    if (split_counts_per_group > 1).any():
        raise RuntimeError("Leakage detected: a duplicate group crosses splits.")

    # Keep a compact, useful manifest for every project component.
    output_columns = [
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
    ]
    manifest = df[output_columns].sort_values(
        ["split", "filename_class", "image_filename"]
    ).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "split.csv"
    summary_path = output_dir / "split_summary.json"
    manifest.to_csv(manifest_path, index=False)

    counts = (
        manifest.groupby(["split", "filename_class"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=["train", "validation", "test"], fill_value=0)
    )
    summary = {
        "dataset_root": str(dataset_root),
        "audit_csv": str(audit_path),
        "seed": args.seed,
        "ratios": SPLIT_RATIOS,
        "total_images": int(len(manifest)),
        "split_counts": manifest["split"].value_counts().to_dict(),
        "class_counts_by_split": {
            split_name: {
                str(label): int(count)
                for label, count in counts.loc[split_name].items()
            }
            for split_name in counts.index
        },
        "duplicate_groups": {
            str(group_id): {
                "type": str(group["duplicate_group_type"].iloc[0]),
                "images": group["image_filename"].astype(str).tolist(),
                "split": str(group["split"].iloc[0]),
            }
            for group_id, group in manifest.groupby("duplicate_group_id")
            if len(group) > 1
        },
        "multi_defect_images": int(
            (manifest["n_distinct_labels"].astype(int) > 1).sum()
        ),
        "label_status_counts": {
            str(key): int(value)
            for key, value in manifest["label_status"].value_counts().items()
        },
        "duplicate_groups_crossing_splits": 0,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSURFACEGUARD AI - DATASET SPLIT CREATED")
    print(f"Total images: {len(manifest)}")
    print("\nSplit counts:")
    print(manifest["split"].value_counts().reindex(
        ["train", "validation", "test"], fill_value=0
    ).to_string())
    print("\nClass counts by split:")
    print(counts.to_string())
    print("\nDuplicate groups (kept together):")
    for group_id, details in summary["duplicate_groups"].items():
        print(f"  {group_id}: {details['images']} -> {details['split']}")
    print("\nMulti-defect images retained:", summary["multi_defect_images"])
    print("\nLeakage check: PASS - no duplicate group crosses splits.")
    print(f"\nSaved manifest: {manifest_path}")
    print(f"Saved summary:  {summary_path}")
    print("\nOriginal dataset and XML annotations were not modified.")


if __name__ == "__main__":
    main()
