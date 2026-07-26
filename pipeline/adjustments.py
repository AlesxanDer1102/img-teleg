"""Pure pixel math. No I/O, no globals, float32 in and float32 out.

Everything here is deterministic and side-effect free, which is why it carries
the densest unit coverage in the project.
"""
import cv2
import numpy as np

NEUTRAL_KELVIN = 5500
WB_STRENGTH = 0.15          # channel gain per 3000 K of deviation
TONE_STRENGTH = 0.3         # how hard highlights/shadows push
GRAIN_SIGMA = 0.05          # noise sigma at amount 1.0
DEFAULT_SHARPENING = 0.3
FADE_LIFT = 0.18            # black-point lift at amount 1.0
SPLIT_TONE_STRENGTH = 0.08  # channel shift at full tint


def apply_exposure(img: np.ndarray, ev: float) -> np.ndarray:
    """Exposure in stops: +1.0 doubles the linear signal."""
    if ev == 0.0:
        return img
    return np.clip(img * (2.0 ** ev), 0.0, 1.0)


def apply_contrast(img: np.ndarray, amount: float) -> np.ndarray:
    """S-less linear contrast pivoting on mid-gray."""
    if amount == 0.0:
        return img
    return np.clip((img - 0.5) * (1.0 + amount) + 0.5, 0.0, 1.0)


def apply_highlights_shadows(img: np.ndarray, highlights: float,
                             shadows: float) -> np.ndarray:
    if highlights == 0.0 and shadows == 0.0:
        return img

    luminance = img.mean(axis=2, keepdims=True)
    highlight_mask = np.clip((luminance - 0.5) * 2.0, 0.0, 1.0)
    shadow_mask = np.clip((0.5 - luminance) * 2.0, 0.0, 1.0)

    out = img + highlight_mask * highlights * TONE_STRENGTH
    out = out + shadow_mask * shadows * TONE_STRENGTH
    return np.clip(out, 0.0, 1.0)


def apply_white_balance(img: np.ndarray, target_kelvin: float,
                        base_kelvin: float = NEUTRAL_KELVIN) -> np.ndarray:
    """Colour temperature as a channel *gain*, not an offset.

    An additive shift shifts black too, which washes out shadows into a
    coloured haze. A multiplicative gain leaves true black at zero.
    """
    diff = (float(target_kelvin) - base_kelvin) / 3000.0
    if diff == 0.0:
        return img

    out = img.copy()
    out[..., 0] *= max(0.0, 1.0 + diff * WB_STRENGTH)   # red warms up
    out[..., 2] *= max(0.0, 1.0 - diff * WB_STRENGTH)   # blue cools down
    return np.clip(out, 0.0, 1.0)


def apply_saturation_vibrance(img: np.ndarray, saturation: float,
                              vibrance: float) -> np.ndarray:
    """Saturation scales every colour; vibrance favours the muted ones.

    Done in float HSV. Converting to uint8 first — as the draft did — would
    throw away the extra precision the 16-bit RAW was decoded for.
    """
    if saturation == 0.0 and vibrance == 0.0:
        return img

    source = np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)
    hsv = cv2.cvtColor(source, cv2.COLOR_RGB2HSV)

    s = hsv[..., 1] * (1.0 + saturation)
    s = s + vibrance * s * (1.0 - s)          # weight fades as s approaches 1
    hsv[..., 1] = np.clip(s, 0.0, 1.0)

    return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0.0, 1.0)


def apply_clarity(img: np.ndarray, amount: float) -> np.ndarray:
    """Local contrast via a wide-radius unsharp mask."""
    if amount == 0.0:
        return img
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=10)
    return np.clip(img + (img - blurred) * amount, 0.0, 1.0)


def apply_sharpening(img: np.ndarray, amount: float = DEFAULT_SHARPENING) -> np.ndarray:
    if amount == 0.0:
        return img
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.5)
    return np.clip(img + (img - blurred) * amount, 0.0, 1.0)


def apply_vignette(img: np.ndarray, amount: float) -> np.ndarray:
    """Radial darkening towards the corners, centre untouched."""
    if amount <= 0.0:
        return img

    h, w = img.shape[:2]
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    radius = np.sqrt(xx ** 2 + yy ** 2) / np.sqrt(2.0)

    falloff = 1.0 - amount * radius ** 2
    return np.clip(img * falloff[..., None], 0.0, 1.0)


def apply_fade(img: np.ndarray, amount: float) -> np.ndarray:
    """Lift the black point: the matte shadow that reads as film.

    Contrast pivots on mid-gray and leaves black at zero; fade raises the floor
    instead, so the darkest tone in the frame is a soft grey rather than pure
    black. It is the single most recognisable trait of a film emulation.
    """
    if amount <= 0.0:
        return img

    lift = amount * FADE_LIFT
    return np.clip(lift + img * (1.0 - lift), 0.0, 1.0)


def apply_split_tone(img: np.ndarray, shadows: float, highlights: float) -> np.ndarray:
    """Tint dark and bright zones independently.

    Negative is cool (teal), positive is warm (amber). Cool shadows under warm
    highlights is the teal-and-orange cinema grade; warm shadows read vintage.
    Weighting by luminance keeps each tint in its own zone.
    """
    if shadows == 0.0 and highlights == 0.0:
        return img

    luminance = img.mean(axis=2, keepdims=True)
    out = img.copy()

    for mask, amount in ((1.0 - luminance, shadows), (luminance, highlights)):
        if amount == 0.0:
            continue
        shift = mask * amount * SPLIT_TONE_STRENGTH
        out[..., 0:1] += shift
        out[..., 2:3] -= shift

    return np.clip(out, 0.0, 1.0)


def apply_grain(img: np.ndarray, amount: float, seed: int | None = None) -> np.ndarray:
    """Monochrome gaussian grain. Seeded, so a re-render is reproducible."""
    if amount <= 0.0:
        return img

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, amount * GRAIN_SIGMA, img.shape[:2]).astype(np.float32)
    return np.clip(img + noise[..., None], 0.0, 1.0)


def apply_recipe(img: np.ndarray, params: dict) -> np.ndarray:
    """Apply a validated variant in the order the tools expect.

    White balance first (it changes what "correct exposure" means), tone next,
    colour after tone, and detail work last so it is not amplified by contrast.
    """
    out = np.array(img, dtype=np.float32, copy=True)

    out = apply_white_balance(out, params.get("white_balance_kelvin", NEUTRAL_KELVIN))
    out = apply_exposure(out, float(params.get("exposure", 0.0)))
    out = apply_highlights_shadows(out, float(params.get("highlights", 0.0)),
                                   float(params.get("shadows", 0.0)))
    out = apply_contrast(out, float(params.get("contrast", 0.0)))
    out = apply_clarity(out, float(params.get("clarity", 0.0)))
    out = apply_saturation_vibrance(out, float(params.get("saturation", 0.0)),
                                    float(params.get("vibrance", 0.0)))
    out = apply_split_tone(out, float(params.get("split_tone_shadows", 0.0)),
                           float(params.get("split_tone_highlights", 0.0)))
    # Fade last among the tonal stages: lifting the floor before contrast would
    # let contrast pull it straight back down.
    out = apply_fade(out, float(params.get("fade", 0.0)))
    out = apply_sharpening(out, float(params.get("sharpening", DEFAULT_SHARPENING)))
    out = apply_vignette(out, float(params.get("vignette", 0.0)))
    out = apply_grain(out, float(params.get("grain", 0.0)),
                      seed=params.get("grain_seed"))
    return out
