"""Report whether a DNG can actually be decoded here, and why not.

    python scripts/inspect_dng.py path\\to\\file.dng [more.dng ...]

Written because "Unsupported file format or not RAW file" says nothing about
which of several unsupported things went wrong. The Compression tag is the
answer: LibRaw ships without the JPEG XL codec, so a lossy Expert RAW file is
rejected while a lossless one of the same scene decodes fine.
"""
import sys
from pathlib import Path

# DNG Compression tag values, and whether the bundled LibRaw can handle them.
COMPRESSION = {
    "1": ("sin comprimir", True),
    "7": ("JPEG lossless", True),
    "8": ("Deflate / ZIP", True),
    "34892": ("JPEG lossy (DNG 1.4)", True),
    "52546": ("JPEG XL (DNG 1.7)", False),
}

PHOTOMETRIC = {
    "32803": "CFA / Bayer (Pro mode)",
    "34892": "LinearRaw (Expert RAW, ya demosaicado)",
}


def describe(path: Path) -> bool:
    """Print a report for one file; return True if rawpy decoded it."""
    import exifread

    print(f"\n=== {path.name} ===")
    if not path.exists():
        print("  no existe")
        return False

    print(f"  tamano       : {path.stat().st_size / 1_000_000:.1f} MB")

    with open(path, "rb") as handle:
        tags = exifread.process_file(handle, details=False)

    raw_compression = str(tags.get("Image Compression", "?"))
    label, supported = COMPRESSION.get(raw_compression, ("desconocido", None))
    print(f"  compresion   : {raw_compression} ({label})")

    photometric = str(tags.get("Image PhotometricInterpretation", "?"))
    print(f"  photometric  : {photometric} ({PHOTOMETRIC.get(photometric, '?')})")
    print(f"  dimensiones  : {tags.get('Image ImageWidth', '?')} x "
          f"{tags.get('Image ImageLength', '?')}")
    print(f"  orientacion  : {tags.get('Image Orientation', '?')}")

    # The tags are a prediction; decoding is the verdict.
    import rawpy
    try:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True,
                                  output_bps=16)
        print(f"  rawpy        : OK -> {rgb.shape}")
        return True
    except Exception as exc:
        print(f"  rawpy        : FALLA -> {exc}")
        if supported is False:
            print("                 (LibRaw viene sin el codec JPEG XL; probá "
                  "activando la compresion sin perdida en Expert RAW)")
        return False


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2

    import rawpy
    print(f"rawpy {rawpy.__version__} | LibRaw {rawpy.libraw_version}")

    results = [describe(Path(a)) for a in argv]
    print(f"\n{sum(results)}/{len(results)} decodificados por rawpy")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
