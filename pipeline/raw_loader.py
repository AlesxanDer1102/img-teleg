"""DNG decoding for Expert RAW (Linear) and Pro mode (Bayer) files.

`rawpy` is imported inside the adapter, not at module scope, so the rest of
the pipeline stays importable on machines without the native wheel.
"""
from pathlib import Path

import numpy as np
from PIL import Image

# DNG PhotometricInterpretation for LinearRaw: the file is already demosaiced.
LINEAR_RAW_TAG = "34892"


def _default_tag_reader(path: Path) -> dict:
    import exifread
    with open(path, "rb") as handle:
        return exifread.process_file(handle, details=False)


def is_linear_dng(path: Path | str, tag_reader=None) -> bool:
    """True for Expert RAW Linear DNG, False for Bayer or unknown.

    Bayer is the safe default: a full demosaic over already-interpolated data
    is slightly softer, but it never invents colour artefacts.
    """
    reader = tag_reader or _default_tag_reader
    try:
        tags = reader(Path(path))
    except Exception:
        return False

    value = tags.get("Image PhotometricInterpretation")
    if value is None:
        return False

    text = str(value)
    return LINEAR_RAW_TAG in text or "linear" in text.lower()


class RawpyDecoder:
    """RawDecoder adapter: decodes to float32 RGB in [0, 1], camera WB, no auto brightness."""

    def __init__(self, tag_reader=None):
        self._tag_reader = tag_reader

    def decode(self, dng_path: Path | str) -> np.ndarray:
        import rawpy

        linear = is_linear_dng(dng_path, tag_reader=self._tag_reader)
        with rawpy.imread(str(dng_path)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=16,
                demosaic_algorithm=(
                    rawpy.DemosaicAlgorithm.LINEAR if linear
                    else rawpy.DemosaicAlgorithm.AHD
                ),
            )

        return rgb.astype(np.float32) / 65535.0


class JpegFallbackDecoder:
    """Decodes the sibling JPEG instead of the DNG.

    Section 15 of the plan calls for this: some Expert RAW Linear DNGs band at
    intermediate zoom levels. Swapping the decoder keeps the edit running at
    8-bit instead of failing the whole session.
    """

    def __init__(self, jpeg_path: Path | str):
        self._jpeg_path = Path(jpeg_path)

    def decode(self, dng_path: Path | str) -> np.ndarray:
        with Image.open(self._jpeg_path) as handle:
            return np.asarray(handle.convert("RGB"), dtype=np.float32) / 255.0


def load_dng(path: Path | str, decoder=None) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"RAW file not found: {path}")
    return (decoder or RawpyDecoder()).decode(path)


def load_reference_jpeg(path: Path | str) -> Image.Image:
    """The JPEG sibling of the DNG, used as the WB/exposure reference."""
    with Image.open(path) as handle:
        return handle.convert("RGB")
