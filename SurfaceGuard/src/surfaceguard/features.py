"""Lightweight handcrafted texture features; no OpenCV or deep-learning runtime."""
import numpy as np


def extract_features(image, histogram_bins=16):
    """Return a fixed-length float32 vector of intensity, gradient and texture features."""
    from .preprocessing import preprocess_array

    if histogram_bins < 2:
        raise ValueError("histogram_bins must be at least 2")
    gray = preprocess_array(image, normalize=True)
    if gray.size == 0:
        raise ValueError("Cannot extract features from an empty image")

    stats = np.array([
        gray.mean(), gray.std(), gray.min(), gray.max(),
        np.median(gray), np.percentile(gray, 25), np.percentile(gray, 75),
    ], dtype=np.float32)

    hist, _ = np.histogram(gray, bins=histogram_bins, range=(0.0, 1.0))
    hist = hist.astype(np.float32)
    hist /= max(float(hist.sum()), 1.0)

    gy, gx = np.gradient(gray)
    magnitude = np.sqrt(gx * gx + gy * gy)
    grad_stats = np.array([
        gx.mean(), gy.mean(), magnitude.mean(), magnitude.std(),
        np.percentile(magnitude, 90),
    ], dtype=np.float32)

    differences = (
        np.abs(gray[:, 1:] - gray[:, :-1]).ravel(),
        np.abs(gray[1:, :] - gray[:-1, :]).ravel(),
        np.abs(gray[1:, 1:] - gray[:-1, :-1]).ravel(),
    )
    texture_stats = []
    for values in differences:
        if values.size:
            texture_stats.extend([
                float(values.mean()), float(values.std()),
                float(np.percentile(values, 90)),
            ])
        else:
            texture_stats.extend([0.0, 0.0, 0.0])

    return np.concatenate([
        stats, hist, grad_stats, np.asarray(texture_stats, dtype=np.float32)
    ]).astype(np.float32)


def feature_names(histogram_bins=16):
    """Return feature names in the same order as extract_features()."""
    names = [
        "intensity_mean", "intensity_std", "intensity_min", "intensity_max",
        "intensity_median", "intensity_q25", "intensity_q75",
    ]
    names.extend(f"histogram_bin_{i}" for i in range(histogram_bins))
    names.extend([
        "gradient_x_mean", "gradient_y_mean", "gradient_magnitude_mean",
        "gradient_magnitude_std", "gradient_magnitude_q90",
    ])
    for direction in ("horizontal", "vertical", "diagonal"):
        names.extend([
            f"{direction}_difference_mean",
            f"{direction}_difference_std",
            f"{direction}_difference_q90",
        ])
    return names
