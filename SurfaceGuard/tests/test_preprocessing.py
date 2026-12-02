
import numpy as np
import pytest
from PIL import Image

from surfaceguard.preprocessing import (
    load_grayscale,
    normalize_image,
    preprocess_array,
)


def test_load_grayscale_returns_two_dimensional_array(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (100, 100), color=(255, 0, 0)).save(path)

    result = load_grayscale(path)

    assert result.shape == (200, 200)
    assert result.ndim == 2


def test_load_grayscale_returns_float32(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("L", (50, 50), color=128).save(path)

    result = load_grayscale(path)

    assert result.dtype == np.float32


def test_load_grayscale_normalizes_values(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("L", (20, 20), color=128).save(path)

    result = load_grayscale(path)

    assert result.min() >= 0.0
    assert result.max() <= 1.0


def test_load_grayscale_custom_size(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (100, 100)).save(path)

    result = load_grayscale(path, size=(64, 32))

    assert result.shape == (32, 64)


def test_load_grayscale_without_normalization(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("L", (20, 20), color=128).save(path)

    result = load_grayscale(path, normalize=False)

    assert result.max() > 1.0


def test_preprocess_array_accepts_grayscale():
    image = np.full((20, 20), 128, dtype=np.uint8)

    result = preprocess_array(image)

    assert result.shape == (20, 20)
    assert result.dtype == np.float32
    assert np.allclose(result, 128 / 255.0)


def test_preprocess_array_accepts_rgb():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[..., 0] = 255

    result = preprocess_array(image)

    assert result.shape == (20, 20)
    assert np.all(result >= 0)
    assert np.all(result <= 1)


def test_preprocess_array_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        preprocess_array(np.zeros((10,), dtype=np.uint8))


def test_normalize_image_scales_values():
    image = np.array([[0, 50], [100, 200]], dtype=np.float32)

    result = normalize_image(image)

    assert result.min() == 0.0
    assert result.max() == 1.0


def test_normalize_constant_image_returns_zeros():
    image = np.full((10, 10), 5.0, dtype=np.float32)

    result = normalize_image(image)

    assert np.all(result == 0.0)


def test_normalize_empty_image():
    image = np.array([], dtype=np.float32)

    result = normalize_image(image)

    assert result.size == 0


def test_invalid_resize_dimensions_raise_error(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("L", (20, 20)).save(path)

    with pytest.raises(ValueError):
        load_grayscale(path, size=(0, 20))
