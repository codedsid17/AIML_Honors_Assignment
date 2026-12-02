"""Deterministic image preprocessing for SurfaceGuard AI."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


def load_grayscale(image_path, size=(200, 200), normalize=True):
    """Load an image as a grayscale float32 array."""
    path = Path(image_path)
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("L")
        if size is not None:
            if len(size) != 2 or min(size) <= 0:
                raise ValueError("size must be a positive (width, height) pair")
            image = image.resize(tuple(map(int, size)), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32)
    if normalize:
        array /= 255.0
    return array


def preprocess_array(image, normalize=True):
    """Convert grayscale or RGB NumPy image to a 2-D float32 grayscale array."""
    array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[2] < 3:
            array = array[..., 0]
        else:
            array = (0.299 * array[..., 0] + 0.587 * array[..., 1]
                     + 0.114 * array[..., 2])
    if array.ndim != 2:
        raise ValueError("Expected a 2-D grayscale or 3-D RGB image array")
    array = array.astype(np.float32, copy=False)
    if array.size and array.max() > 1.0:
        array = array / 255.0 if normalize else array
    elif not normalize:
        array = array * 255.0
    return np.clip(array, 0.0, 1.0) if normalize else np.clip(array, 0.0, 255.0)


def normalize_image(image):
    """Min-max normalize safely; constant images become zeros."""
    array = np.asarray(image, dtype=np.float32)
    if not array.size:
        return np.zeros_like(array, dtype=np.float32)
    minimum, maximum = float(array.min()), float(array.max())
    if maximum <= minimum:
        return np.zeros_like(array, dtype=np.float32)
    return (array - minimum) / (maximum - minimum)
