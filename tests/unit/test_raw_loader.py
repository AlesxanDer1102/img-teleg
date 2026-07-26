"""Unit tests for pipeline/raw_loader.py — decoder selection, no native deps."""
import numpy as np
import pytest

from pipeline.raw_loader import is_linear_dng, load_dng, load_reference_jpeg


def test_a_linear_raw_tag_selects_the_linear_path(tmp_path):
    dng = tmp_path / "a.dng"
    dng.write_bytes(b"x")
    assert is_linear_dng(dng, tag_reader=lambda _: {
        "Image PhotometricInterpretation": "34892"
    })


def test_a_bayer_tag_selects_the_demosaic_path(tmp_path):
    dng = tmp_path / "a.dng"
    dng.write_bytes(b"x")
    assert not is_linear_dng(dng, tag_reader=lambda _: {
        "Image PhotometricInterpretation": "32803"
    })


def test_an_unreadable_tag_block_falls_back_to_bayer(tmp_path):
    """Guessing Bayer is the safe default: a full demosaic on already
    interpolated data is softer, but never produces colour artefacts."""
    dng = tmp_path / "a.dng"
    dng.write_bytes(b"x")

    def exploding_reader(_):
        raise OSError("corrupt header")

    assert not is_linear_dng(dng, tag_reader=exploding_reader)


def test_load_dng_delegates_to_the_injected_decoder(tmp_path):
    dng = tmp_path / "a.dng"
    dng.write_bytes(b"x")
    expected = np.zeros((4, 4, 3), dtype=np.float32)

    class StubDecoder:
        def decode(self, path):
            return expected

    assert load_dng(dng, decoder=StubDecoder()) is expected


def test_the_reference_jpeg_is_loaded_as_rgb(sample_jpeg):
    with load_reference_jpeg(sample_jpeg) as img:
        assert img.mode == "RGB"


def test_a_missing_raw_file_is_reported_before_decoding(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dng(tmp_path / "missing.dng")
