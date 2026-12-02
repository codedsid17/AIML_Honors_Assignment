
"""SurfaceGuard AI: training, evaluation and quantized feature inference."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import extract_features
from .ingestion import IndustrialCamera, ImageIngestor


def load_split(dataset_root, manifest_path, split):
    """Extract features and image-level labels using the existing ingestor."""
    camera = IndustrialCamera(
        "SURFACEGUARD-01",
        "PRODUCTION-LINE-01",
        expected_resolution=(200, 200),
    )
    ingestor = ImageIngestor(camera, dataset_root, manifest_path)

    features, labels = [], []

    for row, frame in ingestor.iter_images(split=split, load_pixels=True):
        if frame.image is None:
            continue
        features.append(extract_features(frame.image))
        labels.append(row["filename_class"])

    if not features:
        raise RuntimeError(f"No valid images found in {split} split.")

    print(f"{split}: {len(features)} images; "
          f"{ingestor.rejected_count} rejected")

    return np.asarray(features, dtype=np.float32), np.asarray(labels)


def calculate_metrics(model, X, y):
    predictions = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision_macro": float(
            precision_score(y, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y, predictions, average="macro", zero_division=0)
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate SurfaceGuard AI"
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    print("\n=== SURFACEGUARD AI: FEATURE GENERATION ===")

    X_train, y_train = load_split(args.dataset, args.manifest, "train")
    X_val, y_val = load_split(args.dataset, args.manifest, "validation")
    X_test, y_test = load_split(args.dataset, args.manifest, "test")

    print("\n=== MODEL TRAINING ===")

    candidates = {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "svm": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                class_weight="balanced",
            ),
        ),
    }

    validation_results = {}

    for name, model in candidates.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        metrics = calculate_metrics(model, X_val, y_val)
        validation_results[name] = metrics
        print("Validation:", metrics)

    best_name = max(
        validation_results,
        key=lambda name: validation_results[name]["f1_macro"],
    )

    print(f"\nSelected model: {best_name}")

    # Refit selected model using training + validation data.
    X_combined = np.concatenate([X_train, X_val])
    y_combined = np.concatenate([y_train, y_val])

    best_model = candidates[best_name]
    best_model.fit(X_combined, y_combined)

    print("\n=== TEST EVALUATION ===")

    test_metrics = calculate_metrics(best_model, X_test, y_test)
    predictions = best_model.predict(X_test)

    print("Test metrics:", test_metrics)

    report = classification_report(
        y_test, predictions, zero_division=0
    )
    print("\n", report)

    (output / "classification_report.txt").write_text(
        report, encoding="utf-8"
    )

    # Confusion matrix.
    classes = sorted(set(y_test) | set(predictions))
    cm = confusion_matrix(y_test, predictions, labels=classes)

    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("SurfaceGuard AI - Confusion Matrix")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Feature quantization: map each feature to an unsigned 8-bit value.
    # This quantizes model INPUT FEATURES, not the classifier's parameters.
    feature_min = X_combined.min(axis=0)
    feature_max = X_combined.max(axis=0)
    feature_range = np.maximum(feature_max - feature_min, 1e-8)

    def quantize(X):
        scaled = (X - feature_min) / feature_range
        return np.rint(np.clip(scaled, 0, 1) * 255).astype(np.uint8)

    def dequantize(Q):
        return Q.astype(np.float32) / 255.0 * feature_range + feature_min

    X_test_quantized = dequantize(quantize(X_test))
    quantized_metrics = calculate_metrics(
        best_model, X_test_quantized, y_test
    )

    print("\n=== QUANTIZED FEATURE INFERENCE ===")
    print("Quantized feature dtype: uint8")
    print("Quantized test metrics:", quantized_metrics)

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_min": feature_min,
        "feature_range": feature_range,
        "classes": classes,
        "feature_count": int(X_train.shape[1]),
    }

    joblib.dump(bundle, output / "surfaceguard_model.joblib")

    results = {
        "project": "SurfaceGuard AI",
        "selected_model": best_name,
        "training_images": int(len(y_train)),
        "validation_images": int(len(y_val)),
        "test_images": int(len(y_test)),
        "feature_count": int(X_train.shape[1]),
        "validation_results": validation_results,
        "test_metrics": test_metrics,
        "quantized_feature_metrics": quantized_metrics,
        "quantization": {
            "input_feature_dtype": "uint8",
            "bits_per_feature": 8,
            "method": "min-max linear quantization",
        },
    }

    with open(output / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n=== PIPELINE COMPLETE ===")
    print("Model:", output / "surfaceguard_model.joblib")
    print("Metrics:", output / "metrics.json")
    print("Report:", output / "classification_report.txt")
    print("Confusion matrix:", output / "confusion_matrix.png")


if __name__ == "__main__":
    main()
