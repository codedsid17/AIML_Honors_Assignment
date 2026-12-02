from pathlib import Path
import csv
import json
import os
import sys

import numpy as np


def run_unit5(manifest_path, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Help Spark workers use the same Python environment as the driver.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("SurfaceGuard-Rubric-Unit5")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        # Read the manifest without requiring pandas/Arrow conversion.
        with open(manifest_path, "r", newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))

        required = {
            "image_filename",
            "filename_class",
            "split",
            "n_boxes",
            "n_distinct_labels",
        }

        if not rows or not required.issubset(rows[0]):
            raise ValueError("Manifest is empty or missing required columns.")

        records = [
            (
                row["image_filename"],
                row["filename_class"],
                row["split"],
                int(float(row["n_boxes"] or 0)),
                int(float(row["n_distinct_labels"] or 0)),
            )
            for row in rows
        ]

        columns = [
            "image_filename",
            "filename_class",
            "split",
            "n_boxes",
            "n_distinct_labels",
        ]

        df = spark.createDataFrame(records, columns)

        # DataFrame ETL and aggregation.
        summary = (
            df.groupBy("split", "filename_class")
            .agg(
                F.count("*").alias("image_count"),
                F.sum("n_boxes").alias("total_boxes"),
                F.avg("n_boxes").alias("average_boxes"),
            )
            .orderBy("split", "filename_class")
        )

        summary_rows = [
            row.asDict() for row in summary.collect()
        ]

        with open(
            output / "unit5_spark_summary.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(summary_rows, file, indent=4, default=str)

        # RDD transformations and actions.
        rdd = spark.sparkContext.parallelize(
            [1, 2, 3, 4], 2
        )

        squared = rdd.map(lambda value: value * value)
        rdd_result = squared.collect()

        class_counts = (
            df.select("filename_class")
            .rdd
            .map(lambda row: (row[0], 1))
            .reduceByKey(lambda a, b: a + b)
            .collect()
        )

        # Inspect the Catalyst logical and physical execution plan.
        query = (
            df.groupBy("filename_class")
            .agg(F.avg("n_boxes").alias("mean_boxes"))
        )

        catalyst_plan = query._jdf.queryExecution().toString()

        (output / "unit5_catalyst_plan.txt").write_text(
            catalyst_plan,
            encoding="utf-8"
        )

        # Save RDD results.
        rdd_report = {
            "squared_values": rdd_result,
            "class_counts": sorted(class_counts),
        }

        (output / "unit5_rdd_results.json").write_text(
            json.dumps(rdd_report, indent=4),
            encoding="utf-8"
        )

    finally:
        spark.stop()

    # PyTorch neural-network demonstration.
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset, DataLoader

    torch.manual_seed(42)
    np.random.seed(42)

    X = np.asarray(
        [
            [
                float(row["n_boxes"] or 0),
                float(row["n_distinct_labels"] or 0),
            ]
            for row in rows
        ],
        dtype=np.float32,
    )

    class_names = sorted({
        row["filename_class"] for row in rows
    })

    class_to_id = {
        name: index for index, name in enumerate(class_names)
    }

    y = np.asarray(
        [
            class_to_id[row["filename_class"]]
            for row in rows
        ],
        dtype=np.int64,
    )

    # Standardize using training data only.
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X))
    split_index = int(len(indices) * 0.8)

    train_indices = indices[:split_index]
    test_indices = indices[split_index:]

    mean = X[train_indices].mean(axis=0)
    std = X[train_indices].std(axis=0)
    std[std == 0] = 1.0

    X_train = (X[train_indices] - mean) / std
    X_test = (X[test_indices] - mean) / std

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y[train_indices], dtype=torch.long),
    )

    loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
    )

    class SurfaceGuardNet(nn.Module):
        def __init__(self, input_size, number_of_classes):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(input_size, 16),
                nn.ReLU(),
                nn.Linear(16, 16),
                nn.ReLU(),
                nn.Linear(16, number_of_classes),
            )

        def forward(self, inputs):
            return self.layers(inputs)

    model = SurfaceGuardNet(2, len(class_names))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.01
    )
    loss_function = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(30):
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = loss_function(predictions, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()

    with torch.no_grad():
        test_tensor = torch.tensor(
            X_test, dtype=torch.float32
        )
        test_labels = torch.tensor(
            y[test_indices], dtype=torch.long
        )

        test_predictions = model(test_tensor).argmax(dim=1)
        accuracy = (
            test_predictions == test_labels
        ).float().mean().item()

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "feature_names": [
                "n_boxes",
                "n_distinct_labels",
            ],
            "training_mean": mean.tolist(),
            "training_std": std.tolist(),
        },
        output / "unit5_pytorch_model.pt",
    )

    metrics = {
        "spark_dataframe_rows": len(records),
        "spark_group_summary_rows": len(summary_rows),
        "rdd_squared_values": rdd_result,
        "rdd_class_count_groups": len(class_counts),
        "catalyst_plan_saved": True,
        "pytorch_training_samples": len(train_indices),
        "pytorch_testing_samples": len(test_indices),
        "pytorch_test_accuracy": float(accuracy),
        "classes": class_names,
        "features": [
            "n_boxes",
            "n_distinct_labels",
        ],
        "note": (
            "Metadata-based neural-network demonstration; "
            "not the primary image classifier."
        ),
    }

    (output / "unit5_metrics.json").write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    return metrics
