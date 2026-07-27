"""Per-hue colour adjustment: the control that makes a grade selective.

Split toning separates a photo by *luminance*, so it can only ever say "dark
things this way, bright things that way". That is why a teal-and-orange preset
collapses to teal-everywhere on a photo whose subject happens to be dark: the
rock is in shadow, so it gets the shadow tint, and no amount of tuning moves it.

Working in hue space fixes that. Each band is a soft window over the colour
wheel, so "the water" and "the rock" can be pushed in opposite directions
because they are different colours, not different brightnesses.
"""
import cv2
import numpy as np

# Band centres on the hue wheel, in degrees. These are the eight bands every
# editor exposes, and the names the model is asked to use.
BANDS: dict[str, float] = {
    "red": 0.0,
    "orange": 30.0,
    "yellow": 60.0,
    "green": 120.0,
    "aqua": 180.0,
    "blue": 240.0,
    "purple": 280.0,
    "magenta": 320.0,
}

# Half-width of a band's influence. Wider than the gaps between centres on
# purpose: the windows overlap, so a colour sitting between two bands is moved
# by both instead of falling into a seam and banding.
BAND_HALF_WIDTH = 45.0

MAX_HUE_SHIFT = 30.0    # degrees at amount 1.0 — beyond this, colours turn alien
MAX_SAT_GAIN = 0.8      # +/- proportion of the band's saturation
MAX_LUM_GAIN = 0.5      # +/- proportion of the band's brightness

CONTROLS = ("hue", "sat", "lum")


def _hue_distance(hue: np.ndarray, centre: float) -> np.ndarray:
    """Shortest distance around the wheel, so red at 350 is near red at 0."""
    raw = np.abs(hue - centre)
    return np.minimum(raw, 360.0 - raw)


def band_weight(hue: np.ndarray, centre: float,
                half_width: float = BAND_HALF_WIDTH) -> np.ndarray:
    """Smooth 0-1 membership of a hue in a band.

    A raised cosine rather than a hard window: a step edge would put a visible
    seam through any gradient that crosses a band boundary, which is exactly
    where skies and water live.
    """
    distance = _hue_distance(hue, centre)
    inside = np.clip(1.0 - distance / half_width, 0.0, 1.0)
    return (np.cos((1.0 - inside) * np.pi) + 1.0) * 0.5


def normalise_hsl(hsl: dict | None) -> dict[str, dict[str, float]]:
    """Keep only known bands and controls, clamped to [-1, 1].

    The model writes this dict, so it is treated as untrusted: an invented band
    name or an out-of-range number is dropped rather than allowed to reach the
    pixel maths.
    """
    if not isinstance(hsl, dict):
        return {}

    clean: dict[str, dict[str, float]] = {}
    for band, controls in hsl.items():
        key = str(band).strip().lower()
        if key not in BANDS or not isinstance(controls, dict):
            continue

        values = {}
        for control in CONTROLS:
            raw = controls.get(control)
            if isinstance(raw, (int, float)):
                value = float(np.clip(raw, -1.0, 1.0))
                if value != 0.0:
                    values[control] = value
        if values:
            clean[key] = values

    return clean


def apply_hsl(img: np.ndarray, hsl: dict | None) -> np.ndarray:
    """Shift hue, saturation and luminance per colour band."""
    bands = normalise_hsl(hsl)
    if not bands:
        return img

    hsv = cv2.cvtColor(np.clip(img, 0.0, 1.0), cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    hue_shift = np.zeros_like(hue)
    sat_gain = np.zeros_like(sat)
    val_gain = np.zeros_like(val)

    for band, controls in bands.items():
        weight = band_weight(hue, BANDS[band])
        # Grey pixels have a meaningless hue; weighting by saturation keeps the
        # adjustment off neutrals, where it would only add colour noise.
        weight = weight * sat

        if "hue" in controls:
            hue_shift += weight * controls["hue"] * MAX_HUE_SHIFT
        if "sat" in controls:
            sat_gain += weight * controls["sat"] * MAX_SAT_GAIN
        if "lum" in controls:
            val_gain += weight * controls["lum"] * MAX_LUM_GAIN

    hsv[..., 0] = np.mod(hue + hue_shift, 360.0)
    hsv[..., 1] = np.clip(sat * (1.0 + sat_gain), 0.0, 1.0)
    hsv[..., 2] = np.clip(val * (1.0 + val_gain), 0.0, 1.0)

    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)
