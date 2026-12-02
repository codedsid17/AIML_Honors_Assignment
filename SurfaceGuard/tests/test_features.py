
import numpy as np
import pytest

from surfaceguard.features import extract_features, feature_names


def test_default_feature_count_is_37():
    image = np.random.default_rng(42).integers(
        0, 256, size=(200, 200, 3), dtype=np.uint8
    )

    features = extract_features(image)

    assert len(features) == 37


def test_feature_names_match_feature_count():
    assert len(feature_names()) == 37


def test_feature_names_are_unique():
    names = feature_names()

    assert len(names) == len(set(names))


def test_features_are_float32():
    image = np.zeros((50, 50), dtype=np.uint8)

    features = extract_features(image)

    assert features.dtype == np.float32


def test_features_contain_finite_values():
    image = np.random.default_rng(42).integers(
        0, 256, size=(100, 100), dtype=np.uint8
    )

    features = extract_features(image)

    assert np.all(np.isfinite(features))


def test_histogram_values_sum_to_one():
    image = np.random.default_rng(42).integers(
        0, 256, size=(100, 100), dtype=np.uint8
    )

    features = extract_features(image)

    histogram = features[7:23]

    assert np.isclose(histogram.sum(), 1.0)


def test_constant_image_has_zero_gradient():
    image = np.full((50, 50), 128, dtype=np.uint8)

    features = extract_features(image)

    gradient_features = features[23:28]

    assert np.allclose(gradient_features, 0.0)


def test_custom_histogram_bins():
    image = np.zeros((50, 50), dtype=np.uint8)

    features = extract_features(image, histogram_bins=8)

    assert len(features) == 29
    assert len(feature_names(histogram_bins=8)) == 29


def test_histogram_bins_less_than_two_raise_error():
    image = np.zeros((50, 50), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_features(image, histogram_bins=1)


def test_empty_image_raises_error():
    image = np.array([], dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_features(image)
