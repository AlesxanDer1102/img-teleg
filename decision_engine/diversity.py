"""Rejecting variants that would look the same in a thumbnail.

The prompt asks for distinct editorial approaches, but a prompt is a request,
not a guarantee. Two variants whose numbers barely differ cost a full render
each and give the user nothing to choose between, so they are dropped here
rather than shipped.

Clamping happens before this runs, so two variants pushed past the same range
limit collapse onto identical values — which is exactly the case the model
cannot see coming.
"""
from typing import Iterable

# Fields that change how a photo *reads*. `skin_smoothing` and `sharpening` are
# left out: they are retouching, invisible at thumbnail size.
LOOK_FIELDS: dict[str, float] = {
    # field: the span that counts as a full unit of difference
    "exposure": 1.0,
    "contrast": 0.8,
    "highlights": 0.7,
    "shadows": 0.7,
    "saturation": 0.8,
    "vibrance": 0.7,
    "clarity": 0.7,
    "fade": 0.6,
    "split_tone_shadows": 2.0,
    "split_tone_highlights": 2.0,
    "vignette": 0.3,
    "grain": 0.3,
    "white_balance_kelvin": 5200.0,
}

# Largest single-field difference below which two variants read as the same
# look. Roughly a sixth of a field's usable span: 0.12 of contrast, 780 K of
# white balance, 0.12 of saturation — each visible at thumbnail size.
MIN_DISTANCE = 0.15


def distance(left: dict, right: dict) -> float:
    """The largest normalised difference across the fields that shape a look.

    Deliberately a maximum, not a mean. Averaging over a dozen fields buries a
    single decisive change: a variant that differs *only* in white balance is a
    visibly warmer photo, yet its mean difference is near zero because eleven
    other fields match. Two variants are the same look only when nothing about
    them differs, and that is what a maximum measures.
    """
    return max(
        (
            min(1.0, abs(float(left.get(field, 0.0) or 0.0)
                         - float(right.get(field, 0.0) or 0.0)) / span)
            for field, span in LOOK_FIELDS.items()
        ),
        default=0.0,
    )


def drop_near_duplicates(variants: Iterable[dict],
                         min_distance: float = MIN_DISTANCE) -> list[dict]:
    """Keep the first of any group of look-alikes, preserving order.

    Order matters: the model puts its best fit first, so the survivor of a
    collision is the one it was most confident about.
    """
    kept: list[dict] = []
    for variant in variants:
        if all(distance(variant, other) >= min_distance for other in kept):
            kept.append(variant)
    return kept
