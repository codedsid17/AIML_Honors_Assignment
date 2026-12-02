"""Tests for IndustrialCamera. Run with:  python -m pytest -v

Every test builds its own small images inside pytest's temporary folder (tmp_path),
so the tests never touch your real dataset.
"""
import numpy as np
import pytest
from PIL import Image

from surfaceguard import (
    CapturedFrame,
    CorruptImageError,
    ImageValidationError,
    IndustrialCamera,
    ResolutionCorruptError,
    SurfaceGuardError,
)


# ----------------------------------------------------------------------------- helpers
def make_image(path, size=(200, 200), mode="RGB"):
    """Save a reproducible random-noise image of `size` = (width, height)."""
    rng = np.random.default_rng(0)
    channels = 3 if mode == "RGB" else None
    shape = (size[1], size[0], 3) if channels else (size[1], size[0])  # rows = height
    Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8), mode).save(path)
    return path


@pytest.fixture
def camera():
    return IndustrialCamera("CAM-01", "LINE-A", expected_resolution=(200, 200))


# ------------------------------------------------------------------- successful capture
def test_valid_image_returns_frame(camera, tmp_path):
    path = make_image(tmp_path / "ok.png")
    frame = camera.capture(path)

    assert isinstance(frame, CapturedFrame)
    assert (frame.width, frame.height, frame.mode) == (200, 200, "RGB")
    assert frame.camera_id == "CAM-01"
    assert frame.production_line == "LINE-A"
    assert frame.path == path
    assert frame.image.shape == (200, 200, 3)
    assert frame.image.dtype == np.uint8
    assert camera.frames_accepted == 1
    assert camera.frames_rejected == 0


def test_numpy_shape_is_height_then_width(tmp_path):
    cam = IndustrialCamera("CAM-02", "LINE-B", expected_resolution=(300, 150))
    frame = cam.capture(make_image(tmp_path / "wide.png", size=(300, 150)))
    assert (frame.width, frame.height) == (300, 150)
    assert frame.image.shape == (150, 300, 3)  # rows (height) first


def test_grayscale_image_is_accepted(camera, tmp_path):
    frame = camera.capture(make_image(tmp_path / "gray.png", mode="L"))
    assert frame.mode == "L"
    assert frame.image.shape == (200, 200)


def test_load_pixels_false_skips_array(camera, tmp_path):
    frame = camera.capture(make_image(tmp_path / "ok.png"), load_pixels=False)
    assert frame.image is None
    assert (frame.width, frame.height) == (200, 200)
    assert camera.frames_accepted == 1


def test_accepts_string_paths(camera, tmp_path):
    path = make_image(tmp_path / "ok.png")
    assert camera.capture(str(path)).width == 200


# ----------------------------------------------------------------------- missing files
def test_missing_file_raises_filenotfound(camera, tmp_path):
    with pytest.raises(FileNotFoundError):
        camera.capture(tmp_path / "does_not_exist.jpg")
    assert camera.frames_rejected == 1


def test_directory_is_not_an_image_file(camera, tmp_path):
    with pytest.raises(FileNotFoundError):
        camera.capture(tmp_path)


# --------------------------------------------------------------------- corrupted files
def test_text_file_pretending_to_be_image(camera, tmp_path):
    bad = tmp_path / "fake.jpg"
    bad.write_text("this is not an image")
    with pytest.raises(CorruptImageError) as info:
        camera.capture(bad)
    assert info.value.path == bad
    assert "fake.jpg" in str(info.value)
    assert camera.frames_rejected == 1


def test_empty_file(camera, tmp_path):
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(CorruptImageError):
        camera.capture(empty)


@pytest.mark.parametrize("suffix", [".jpg", ".png"])
def test_truncated_image_detected(camera, tmp_path, suffix):
    good = make_image(tmp_path / f"good{suffix}")
    data = good.read_bytes()
    broken = tmp_path / f"broken{suffix}"
    broken.write_bytes(data[: len(data) // 2])  # cut the file in half
    with pytest.raises(CorruptImageError):
        camera.capture(broken)


# ------------------------------------------------------------------- wrong resolution
def test_wrong_resolution_raises_resolution_corrupt_error(camera, tmp_path):
    small = make_image(tmp_path / "small.png", size=(100, 80))
    with pytest.raises(ResolutionCorruptError) as info:
        camera.capture(small)
    err = info.value
    assert err.expected == (200, 200)
    assert err.actual == (100, 80)
    assert err.path == small
    assert "200x200" in str(err) and "100x80" in str(err)
    assert camera.frames_rejected == 1
    assert camera.frames_accepted == 0


def test_swapped_width_and_height_is_a_mismatch(tmp_path):
    cam = IndustrialCamera("CAM-03", "LINE-C", expected_resolution=(300, 150))
    with pytest.raises(ResolutionCorruptError):
        cam.capture(make_image(tmp_path / "tall.png", size=(150, 300)))


def test_error_hierarchy(camera, tmp_path):
    with pytest.raises(ImageValidationError):
        camera.capture(make_image(tmp_path / "small.png", size=(10, 10)))
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"xx")
    with pytest.raises(SurfaceGuardError):
        camera.capture(bad)
    assert issubclass(ResolutionCorruptError, ImageValidationError)
    assert issubclass(CorruptImageError, ImageValidationError)


# ------------------------------------------------------------------------- bookkeeping
def test_counters_and_rejection_rate(camera, tmp_path):
    assert camera.rejection_rate == 0.0
    good = make_image(tmp_path / "good.png")
    small = make_image(tmp_path / "small.png", size=(50, 50))
    camera.capture(good)
    camera.capture(good)
    camera.capture(good)
    with pytest.raises(ResolutionCorruptError):
        camera.capture(small)
    assert camera.frames_accepted == 3
    assert camera.frames_rejected == 1
    assert camera.rejection_rate == pytest.approx(0.25)


def test_capture_never_modifies_the_file(camera, tmp_path):
    path = make_image(tmp_path / "keep.png")
    before_bytes = path.read_bytes()
    before_mtime = path.stat().st_mtime_ns
    camera.capture(path)
    assert path.read_bytes() == before_bytes
    assert path.stat().st_mtime_ns == before_mtime


# -------------------------------------------------------------------- constructor rules
@pytest.mark.parametrize("camera_id", ["", "   "])
def test_blank_text_rejected(camera_id):
    with pytest.raises(ValueError):
        IndustrialCamera(camera_id, "LINE-A")
    with pytest.raises(ValueError):
        IndustrialCamera("CAM-01", camera_id)


@pytest.mark.parametrize("bad", [None, 5, ["CAM"]])
def test_non_string_text_rejected(bad):
    with pytest.raises(TypeError):
        IndustrialCamera(bad, "LINE-A")


@pytest.mark.parametrize("bad", [(0, 200), (200, 0), (-1, 200), (200, -5)])
def test_non_positive_resolution_rejected(bad):
    with pytest.raises(ValueError):
        IndustrialCamera("CAM-01", "LINE-A", expected_resolution=bad)


@pytest.mark.parametrize("bad", [(200.0, 200), (200, "200"), (True, 200), 200, (200,), (1, 2, 3), None])
def test_malformed_resolution_rejected(bad):
    with pytest.raises(TypeError):
        IndustrialCamera("CAM-01", "LINE-A", expected_resolution=bad)


def test_text_is_stripped():
    cam = IndustrialCamera("  CAM-01 ", " LINE-A ")
    assert (cam.camera_id, cam.production_line) == ("CAM-01", "LINE-A")


def test_default_resolution_is_200_by_200():
    assert IndustrialCamera("CAM-01", "LINE-A").expected_resolution == (200, 200)


def test_properties_are_read_only(camera):
    for name in ("camera_id", "production_line", "expected_resolution",
                 "frames_accepted", "frames_rejected", "rejection_rate"):
        with pytest.raises(AttributeError):
            setattr(camera, name, "anything")


def test_repr_is_informative(camera):
    text = repr(camera)
    assert "CAM-01" in text and "LINE-A" in text and "200x200" in text