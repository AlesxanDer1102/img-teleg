"""DNG decoding for Expert RAW (Linear) and Pro mode (Bayer) files.

`rawpy` is imported inside the adapter, not at module scope, so the rest of
the pipeline stays importable on machines without the native wheel.
"""
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# DNG PhotometricInterpretation for LinearRaw: the file is already demosaiced.
LINEAR_RAW_TAG = "34892"


class RawDecodeError(RuntimeError):
    """The RAW file could not be decoded by the native decoder."""


def open_upright(path: Path | str) -> Image.Image:
    """Open a JPEG with its EXIF orientation applied.

    A phone stores a portrait shot as a landscape buffer plus an Orientation
    tag, and PIL does not apply that tag on open. Without this the whole
    pipeline works on a sideways image and exports it sideways.
    """
    with Image.open(path) as handle:
        return ImageOps.exif_transpose(handle).convert("RGB")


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
        try:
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
        except rawpy.LibRawError as exc:
            # Recent Samsung Expert RAW writes JPEG XL compressed DNG
            # (Compression tag 52546, DNG 1.7). The LibRaw that ships with
            # rawpy is built without that codec and rejects the whole file.
            raise RawDecodeError(
                f"{Path(dng_path).name}: {exc}"
            ) from exc

        return rgb.astype(np.float32) / 65535.0


class RawWithJpegFallbackDecoder:
    """Tries the RAW, falls back to its JPEG sibling if the codec is missing.

    Section 15 of the plan asked for this escape hatch. Falling back costs
    latitude — 8 bits instead of 16 — but a slightly flatter edit beats a dead
    session, and the user is told which one they got.
    """

    def __init__(self, jpeg_path: Path | str, raw_decoder=None):
        self._jpeg = JpegFallbackDecoder(jpeg_path)
        self._raw = raw_decoder or RawpyDecoder()
        self.used_fallback = False
        self.reason: str | None = None

    def decode(self, dng_path: Path | str) -> np.ndarray:
        try:
            return self._raw.decode(dng_path)
        except RawDecodeError as exc:
            self.used_fallback = True
            self.reason = str(exc)
            logger.warning("RAW decode failed, using the JPEG instead: %s", exc)
            return self._jpeg.decode(dng_path)


class JpegFallbackDecoder:
    """Decodes the sibling JPEG instead of the DNG.

    Section 15 of the plan calls for this: some Expert RAW Linear DNGs band at
    intermediate zoom levels. Swapping the decoder keeps the edit running at
    8-bit instead of failing the whole session.
    """

    def __init__(self, jpeg_path: Path | str):
        self._jpeg_path = Path(jpeg_path)

    def decode(self, dng_path: Path | str) -> np.ndarray:
        return np.asarray(open_upright(self._jpeg_path), dtype=np.float32) / 255.0


def load_dng(path: Path | str, decoder=None) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"RAW file not found: {path}")
    return (decoder or RawpyDecoder()).decode(path)


def load_reference_jpeg(path: Path | str) -> Image.Image:
    """The JPEG sibling of the DNG, used as the WB/exposure reference."""
    return open_upright(path)
