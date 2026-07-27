"""Unit tests for pipeline/export.py — crop geometry and file output."""
import numpy as np
import pytest
from PIL import Image

from pipeline.export import (
    PLATFORM_PRESETS,
    UnknownPlatformError,
    export_for_platform,
    smart_crop,
)


def _image(width, height):
    return np.full((height, width, 3), 0.5, dtype=np.float32)


def test_a_wide_image_is_cropped_horizontally_to_a_square():
    cropped, (off_x, off_y) = smart_crop(_image(2000, 1000), (1, 1), [])
    assert cropped.shape[:2] == (1000, 1000)
    assert (off_x, off_y) == (500, 0)


def test_a_tall_image_is_cropped_vertically_to_a_square():
    cropped, (off_x, off_y) = smart_crop(_image(1000, 2000), (1, 1), [])
    assert cropped.shape[:2] == (1000, 1000)
    assert (off_x, off_y) == (0, 500)


def test_a_matching_aspect_is_left_untouched():
    source = _image(1000, 1000)
    cropped, offset = smart_crop(source, (1, 1), [])
    assert cropped.shape == source.shape
    assert offset == (0, 0)


def test_the_crop_recentres_on_the_faces():
    faces = [{"x": 0.05, "y": 0.0, "w": 0.1, "h": 0.5, "confidence": 0.9}]
    _, (off_x, _) = smart_crop(_image(2000, 1000), (1, 1), faces)
    assert off_x == 0  # face sits at x=100..300, the window is pinned to the left


def test_the_crop_window_never_leaves_the_source():
    faces = [{"x": 0.95, "y": 0.95, "w": 0.05, "h": 0.05, "confidence": 0.9}]
    cropped, (off_x, off_y) = smart_crop(_image(2000, 1000), (1, 1), faces)
    assert off_x + cropped.shape[1] <= 2000
    assert off_y + cropped.shape[0] <= 1000


@pytest.mark.parametrize("platform", sorted(PLATFORM_PRESETS))
def test_every_preset_writes_a_file_of_the_declared_size(tmp_path, platform):
    out = export_for_platform(_image(3000, 2000), platform, [],
                              tmp_path / f"{platform}.jpg")
    expected = PLATFORM_PRESETS[platform]["size"] or (3000, 2000)
    with Image.open(out) as img:
        assert img.size == expected


def test_a_crop_smaller_than_the_preset_is_not_upscaled(tmp_path):
    """Stretching 600 px to 1080 invents detail and costs bytes for nothing."""
    out = export_for_platform(_image(600, 750), "instagram_feed", [],
                              tmp_path / "small.jpg")
    with Image.open(out) as img:
        assert img.size == (600, 750)


def test_a_downscale_is_followed_by_output_sharpening(tmp_path):
    """A hard edge keeps its bite after the reduction, not just its average."""
    source = np.full((2000, 2000, 3), 0.2, dtype=np.float32)
    source[:, 1000:] = 0.8
    out = export_for_platform(source, "instagram_square", [], tmp_path / "edge.jpg")

    with Image.open(out) as img:
        pixels = np.asarray(img).astype(np.float32) / 255.0

    # Unsharp overshoots on both sides of the edge; plain area averaging cannot
    # produce a value outside the source range.
    assert pixels.min() < 0.2 - 0.02
    assert pixels.max() > 0.8 + 0.02


def test_the_original_preset_neither_crops_nor_resamples(tmp_path):
    """The point of `original` is that no pixel is invented or discarded."""
    out = export_for_platform(_image(3000, 2000), "original", [],
                              tmp_path / "full.jpg")

    with Image.open(out) as img:
        assert img.size == (3000, 2000)


def test_the_original_preset_ignores_faces_instead_of_recentring(tmp_path):
    """With no crop there is no window to move, so faces cannot change framing."""
    faces = [{"x": 0.9, "y": 0.9, "w": 0.05, "h": 0.05, "confidence": 0.9}]

    with_faces = export_for_platform(_image(1200, 900), "original", faces,
                                     tmp_path / "a.jpg")
    without = export_for_platform(_image(1200, 900), "original", [],
                                  tmp_path / "b.jpg")

    assert with_faces.read_bytes() == without.read_bytes()


def test_the_output_directory_is_created_on_demand(tmp_path):
    target = tmp_path / "nested" / "deep" / "out.jpg"
    assert export_for_platform(_image(800, 800), "instagram_square", [], target).exists()


def test_an_unknown_platform_names_the_valid_options(tmp_path):
    with pytest.raises(UnknownPlatformError) as excinfo:
        export_for_platform(_image(800, 800), "myspace", [], tmp_path / "x.jpg")
    assert "instagram_square" in str(excinfo.value)


def test_out_of_range_pixels_are_clipped_not_wrapped(tmp_path):
    overexposed = np.full((800, 800, 3), 3.0, dtype=np.float32)
    out = export_for_platform(overexposed, "instagram_square", [], tmp_path / "x.jpg")
    with Image.open(out) as img:
        assert np.asarray(img).min() >= 250
