"""EXIF orientation, and surviving a RAW the native decoder cannot read."""
import numpy as np
import pytest
from PIL import Image

from pipeline.raw_loader import (
    JpegFallbackDecoder,
    RawDecodeError,
    RawWithJpegFallbackDecoder,
    open_upright,
)

# EXIF orientation 6 = "Rotated 90 CW": stored landscape, displayed portrait.
ORIENTATION_TAG = 0x0112
ROTATED_90_CW = 6


def _write_rotated_jpeg(path, width=120, height=60):
    """A landscape buffer carrying the tag that says 'show me portrait'."""
    img = Image.new("RGB", (width, height), (200, 120, 60))
    exif = img.getexif()
    exif[ORIENTATION_TAG] = ROTATED_90_CW
    img.save(path, "JPEG", exif=exif)
    return path


def test_a_rotated_jpeg_is_opened_upright(tmp_path):
    jpeg = _write_rotated_jpeg(tmp_path / "portrait.jpg")

    # PIL alone reports the stored buffer, sideways.
    with Image.open(jpeg) as raw:
        assert raw.size == (120, 60)

    assert open_upright(jpeg).size == (60, 120)


def test_the_jpeg_decoder_produces_upright_pixels(tmp_path):
    jpeg = _write_rotated_jpeg(tmp_path / "portrait.jpg")

    array = JpegFallbackDecoder(jpeg).decode(jpeg)

    assert array.shape[:2] == (120, 60)  # height, width — portrait
    assert array.dtype == np.float32
    assert 0.0 <= array.min() and array.max() <= 1.0


def test_a_jpeg_without_an_orientation_tag_is_left_alone(tmp_path):
    plain = tmp_path / "plain.jpg"
    Image.new("RGB", (100, 40), (10, 10, 10)).save(plain, "JPEG")

    assert open_upright(plain).size == (100, 40)


class _BrokenRawDecoder:
    """Stands in for LibRaw meeting a codec it was not built with."""

    def __init__(self):
        self.calls = 0

    def decode(self, dng_path):
        self.calls += 1
        raise RawDecodeError("Unsupported file format or not RAW file")


class _WorkingRawDecoder:
    def decode(self, dng_path):
        return np.full((4, 4, 3), 0.5, dtype=np.float32)


def test_an_unreadable_raw_falls_back_to_its_jpeg(tmp_path):
    jpeg = _write_rotated_jpeg(tmp_path / "shot.jpg")
    broken = _BrokenRawDecoder()
    decoder = RawWithJpegFallbackDecoder(jpeg, raw_decoder=broken)

    array = decoder.decode(tmp_path / "shot.dng")

    assert broken.calls == 1
    assert decoder.used_fallback is True
    assert "Unsupported file format" in decoder.reason
    assert array.shape[:2] == (120, 60)  # the upright JPEG


def test_a_readable_raw_is_preferred_and_reports_no_fallback(tmp_path):
    jpeg = _write_rotated_jpeg(tmp_path / "shot.jpg")
    decoder = RawWithJpegFallbackDecoder(jpeg, raw_decoder=_WorkingRawDecoder())

    array = decoder.decode(tmp_path / "shot.dng")

    assert decoder.used_fallback is False
    assert decoder.reason is None
    assert array.shape == (4, 4, 3)


def test_an_unexpected_error_is_not_swallowed(tmp_path):
    """Only a decode failure falls back; a bug must still surface."""
    jpeg = _write_rotated_jpeg(tmp_path / "shot.jpg")

    class Exploding:
        def decode(self, dng_path):
            raise MemoryError("out of memory")

    decoder = RawWithJpegFallbackDecoder(jpeg, raw_decoder=Exploding())
    with pytest.raises(MemoryError):
        decoder.decode(tmp_path / "shot.dng")
