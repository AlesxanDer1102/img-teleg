"""Pure pixel math. No I/O, no globals, float32 in and float32 out.

Everything here is deterministic and side-effect free, which is why it carries
the densest unit coverage in the project.
"""
import cv2
import numpy as np

from pipeline.hsl import apply_hsl

NEUTRAL_KELVIN = 5500
WB_STRENGTH = 0.15          # channel gain per 3000 K of deviation
TONE_STRENGTH = 0.3         # how hard highlights/shadows push
GRAIN_SIGMA = 0.05          # noise sigma at amount 1.0
DEFAULT_SHARPENING = 0.3
FADE_LIFT = 0.18            # black-point lift at amount 1.0
SPLIT_TONE_STRENGTH = 0.08  # channel shift at full tint
TINT_STRENGTH = 0.12        # green/magenta channel gain at amount 1.0
ENDPOINT_STRENGTH = 0.25    # how far blacks/whites can move the range ends
GLOW_THRESHOLD = 0.65       # luminance above which highlights start to bloom
GLOW_RADIUS = 25            # px sigma of the bloom
DEHAZE_RADIUS = 40          # px sigma of the veil estimate
DEHAZE_STRENGTH = 0.6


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


def apply_tint(img: np.ndarray, amount: float) -> np.ndarray:
    """The green-magenta axis: the half of white balance we never had.

    Kelvin only moves blue against amber. Every editor pairs it with this
    second axis, and it is what separates clean skin from a sickly cast, or a
    neutral forest from the muted-green look.
    """
    if amount == 0.0:
        return img

    out = img.copy()
    shift = amount * TINT_STRENGTH
    out[..., 1] *= max(0.0, 1.0 - shift)          # green down as we go magenta
    out[..., 0] *= max(0.0, 1.0 + shift * 0.5)    # red and blue up together
    out[..., 2] *= max(0.0, 1.0 + shift * 0.5)
    return np.clip(out, 0.0, 1.0)


def apply_black_white_points(img: np.ndarray, blacks: float,
                             whites: float) -> np.ndarray:
    """Move the endpoints of the tonal range.

    `contrast` pivots on mid-grey and moves both ends together. These move each
    end on its own, which is how a crushed-black street look and a soft
    high-key look are built.
    """
    if blacks == 0.0 and whites == 0.0:
        return img

    # Signs follow the convention every editor uses: positive lifts blacks and
    # brightens whites. Brightening the whites means pulling the white *point*
    # down, so a lower input already reads as white — hence the minus.
    low = -blacks * ENDPOINT_STRENGTH
    high = 1.0 - whites * ENDPOINT_STRENGTH
    if high - low < 1e-3:
        return img

    return np.clip((img - low) / (high - low), 0.0, 1.0)


def apply_glow(img: np.ndarray, amount: float) -> np.ndarray:
    """Halation: light bleeding out of the brightest areas.

    On film this is light scattering back off the base, and it is why bright
    edges look warm and soft rather than clipped. It is everywhere in current
    dreamy and vintage looks, and no combination of the other controls
    produces it, because it is spatial rather than tonal.
    """
    if amount <= 0.0:
        return img

    luminance = img.mean(axis=2, keepdims=True)
    highlights = np.clip((luminance - GLOW_THRESHOLD) / (1.0 - GLOW_THRESHOLD), 0.0, 1.0)
    bloom = cv2.GaussianBlur(img * highlights, (0, 0), sigmaX=GLOW_RADIUS)

    # Warm the bloom slightly: film halation is orange-red, not neutral white.
    bloom = bloom.copy()
    bloom[..., 0] *= 1.10
    bloom[..., 2] *= 0.90

    return np.clip(img + bloom * amount, 0.0, 1.0)


def apply_dehaze(img: np.ndarray, amount: float) -> np.ndarray:
    """Cut atmospheric veil, or add it back when negative.

    Haze is a low-frequency lift of the whole frame towards grey. Subtracting a
    heavily blurred copy removes it; adding one back is how the soft, misty
    look is made.
    """
    if amount == 0.0:
        return img

    veil = cv2.GaussianBlur(img, (0, 0), sigmaX=DEHAZE_RADIUS)
    mid = float(veil.mean())
    return np.clip(img + (img - veil) * amount * DEHAZE_STRENGTH
                   - (veil - mid) * amount * DEHAZE_STRENGTH * 0.5, 0.0, 1.0)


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

    # 1. White point first: it changes what every later stage considers neutral.
    out = apply_white_balance(out, params.get("white_balance_kelvin", NEUTRAL_KELVIN))
    out = apply_tint(out, float(params.get("tint", 0.0)))

    # 2. Tone: brightness, then range, then the endpoints.
    out = apply_exposure(out, float(params.get("exposure", 0.0)))
    out = apply_dehaze(out, float(params.get("dehaze", 0.0)))
    out = apply_highlights_shadows(out, float(params.get("highlights", 0.0)),
                                   float(params.get("shadows", 0.0)))
    out = apply_contrast(out, float(params.get("contrast", 0.0)))
    out = apply_black_white_points(out, float(params.get("blacks", 0.0)),
                                   float(params.get("whites", 0.0)))
    out = apply_clarity(out, float(params.get("clarity", 0.0)))

    # 3. Colour: global first, then per band. HSL comes after global saturation
    #    so a band adjustment is the final say on its own colour rather than
    #    something a later global move can undo.
    out = apply_saturation_vibrance(out, float(params.get("saturation", 0.0)),
                                    float(params.get("vibrance", 0.0)))
    out = apply_hsl(out, params.get("hsl"))
    out = apply_split_tone(out, float(params.get("split_tone_shadows", 0.0)),
                           float(params.get("split_tone_highlights", 0.0)))

    # 4. Fade after contrast: lifting the floor first would let contrast pull it
    #    straight back down.
    out = apply_fade(out, float(params.get("fade", 0.0)))

    # 5. Optical effects last: they simulate what the lens and film did to an
    #    already-graded image, so nothing downstream should sharpen the grain
    #    or push contrast through the bloom.
    out = apply_sharpening(out, float(params.get("sharpening", DEFAULT_SHARPENING)))
    out = apply_glow(out, float(params.get("glow", 0.0)))
    out = apply_vignette(out, float(params.get("vignette", 0.0)))
    out = apply_grain(out, float(params.get("grain", 0.0)),
                      seed=params.get("grain_seed"))
    return out
