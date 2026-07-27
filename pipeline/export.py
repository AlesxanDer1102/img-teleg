"""Face-aware cropping, resizing and per-platform export."""
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

# `ratio: None` keeps the source framing, `size: None` keeps the source pixels.
# The social presets cap at 1080 px wide because that is all those platforms
# serve; anything wider is downscaled on upload anyway. `original` exists for
# keeping the edit itself, where throwing away 95% of a 24 MP frame to fit a
# feed is the wrong trade.
PLATFORM_PRESETS = {
    "instagram_feed": {"ratio": (4, 5), "size": (1080, 1350)},
    "instagram_portrait": {"ratio": (3, 4), "size": (1080, 1440)},
    "instagram_square": {"ratio": (1, 1), "size": (1080, 1080)},
    "instagram_story": {"ratio": (9, 16), "size": (1080, 1920)},
    "tiktok": {"ratio": (9, 16), "size": (1080, 1920)},
    "original": {"ratio": None, "size": None},
}

# Reducing a 24 MP frame to 1080 px averages away most of the acuity the
# full-size sharpening pass built, and the platform's own recompression eats
# more. A fine-radius unsharp pass on the final pixels puts back the edge
# contrast the reduction cost. Same idiom as `pipeline.adjustments`, tighter
# radius because these are output pixels, not source ones.
OUTPUT_SHARPEN_RADIUS = 0.8
OUTPUT_SHARPEN_AMOUNT = 0.35


class UnknownPlatformError(ValueError):
    """Asked for an export preset that does not exist."""


def smart_crop(img: np.ndarray, target_ratio: tuple[int, int],
               faces: Sequence[dict]) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop to `target_ratio`, recentring on the faces when there are any.

    Returns the crop *and* its top-left offset in source pixels, so callers
    can map face coordinates into the cropped frame instead of guessing.
    """
    h, w = img.shape[:2]
    target_aspect = target_ratio[0] / target_ratio[1]
    current_aspect = w / h

    if abs(current_aspect - target_aspect) < 1e-6:
        return img, (0, 0)

    if current_aspect > target_aspect:
        new_w, new_h = min(w, int(round(h * target_aspect))), h
        centre = _face_centre(faces, axis="x", extent=w)
        off_x = _window_start(centre, new_w, w)
        off_y = 0
    else:
        new_w, new_h = w, min(h, int(round(w / target_aspect)))
        centre = _face_centre(faces, axis="y", extent=h)
        off_y = _window_start(centre, new_h, h)
        off_x = 0

    return img[off_y:off_y + new_h, off_x:off_x + new_w], (off_x, off_y)


def export_for_platform(img: np.ndarray, platform: str, faces: Sequence[dict],
                        output_path: Path | str, quality: int = 92) -> Path:
    preset = PLATFORM_PRESETS.get(platform)
    if preset is None:
        raise UnknownPlatformError(
            f"unknown platform {platform!r}; available: "
            f"{', '.join(sorted(PLATFORM_PRESETS))}"
        )

    ratio, size = preset["ratio"], preset["size"]
    cropped = img if ratio is None else smart_crop(img, ratio, faces)[0]
    scaled = cropped if size is None else _fit(cropped, size)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Quantise last: resampling and sharpening both read neighbouring pixels,
    # and doing that in 8-bit throws away precision right before the step that
    # needs it most.
    pixels = (np.clip(scaled, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    with Image.fromarray(pixels) as final:
        final.save(output_path, "JPEG", quality=quality, subsampling=0)

    return output_path


def _fit(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Downscale to `size`, then restore the acuity the reduction cost.

    Never upscales. A crop smaller than the preset has no detail to gain from
    being stretched — only a heavier file and softer pixels, which the platform
    then recompresses. Leaving it at its own size hands over every real pixel
    there is and lets the platform do the upscale if it wants one.
    """
    target_w, target_h = size
    height, width = img.shape[:2]
    if width <= target_w and height <= target_h:
        return img

    # INTER_AREA averages every source pixel landing in a destination one,
    # which is what a 6000 -> 1080 reduction needs; Lanczos rings at that ratio.
    scaled = cv2.resize(np.ascontiguousarray(img), (target_w, target_h),
                        interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(scaled, (0, 0), sigmaX=OUTPUT_SHARPEN_RADIUS)
    return np.clip(scaled + (scaled - blurred) * OUTPUT_SHARPEN_AMOUNT, 0.0, 1.0)


def _face_centre(faces: Sequence[dict], axis: str, extent: int) -> float | None:
    if not faces:
        return None
    size_key = "w" if axis == "x" else "h"
    return float(np.mean([f[axis] + f[size_key] / 2.0 for f in faces])) * extent


def _window_start(centre: float | None, window: int, extent: int) -> int:
    """Place a window of `window` px inside `extent`, centred if possible."""
    if centre is None:
        return (extent - window) // 2
    return int(np.clip(round(centre - window / 2.0), 0, extent - window))
