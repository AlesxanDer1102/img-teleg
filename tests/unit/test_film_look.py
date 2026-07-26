"""The two controls that make a film emulation actually look like film."""
import numpy as np

from pipeline.adjustments import (
    FADE_LIFT,
    apply_contrast,
    apply_fade,
    apply_recipe,
    apply_split_tone,
)


def _ramp(width=64):
    """A black-to-white gradient: the clearest way to see a tonal change."""
    row = np.linspace(0.0, 1.0, width, dtype=np.float32)
    return np.repeat(row[None, :, None], 3, axis=2).repeat(4, axis=0)


def test_fade_raises_the_black_point_and_leaves_white_alone():
    faded = apply_fade(_ramp(), 1.0)

    assert np.isclose(faded.min(), FADE_LIFT, atol=1e-4)
    assert np.isclose(faded.max(), 1.0, atol=1e-4)


def test_fade_is_the_opposite_of_contrast_in_the_shadows():
    """Contrast pivots on mid-gray and keeps black at zero; fade does not."""
    ramp = _ramp()

    assert np.isclose(apply_contrast(ramp, 0.4).min(), 0.0, atol=1e-6)
    assert apply_fade(ramp, 0.4).min() > 0.0


def test_fade_of_zero_is_a_no_op():
    ramp = _ramp()
    assert apply_fade(ramp, 0.0) is ramp


def test_split_tone_warms_only_the_zone_it_targets():
    """A warm highlight tint must not reach into the shadows."""
    ramp = _ramp()
    toned = apply_split_tone(ramp, shadows=0.0, highlights=1.0)

    dark, bright = ramp.shape[1] // 8, -ramp.shape[1] // 8
    shadow_shift = toned[:, dark, 0] - ramp[:, dark, 0]
    highlight_shift = toned[:, bright, 0] - ramp[:, bright, 0]

    assert highlight_shift.mean() > shadow_shift.mean()


def test_opposite_tints_produce_the_cinema_grade():
    """Cool shadows, warm highlights: blue up in the dark, red up in the light."""
    ramp = _ramp()
    graded = apply_split_tone(ramp, shadows=-1.0, highlights=1.0)

    dark, bright = ramp.shape[1] // 8, -ramp.shape[1] // 8
    assert graded[:, dark, 2].mean() > ramp[:, dark, 2].mean()      # blue shadows
    assert graded[:, bright, 0].mean() > ramp[:, bright, 0].mean()  # red highlights


def test_split_tone_of_zero_is_a_no_op():
    ramp = _ramp()
    assert apply_split_tone(ramp, 0.0, 0.0) is ramp


def test_the_new_controls_stay_inside_the_valid_range():
    ramp = _ramp()
    extreme = apply_split_tone(apply_fade(ramp, 0.6), shadows=-1.0, highlights=1.0)

    assert extreme.min() >= 0.0 and extreme.max() <= 1.0
    assert extreme.dtype == np.float32


def test_a_film_recipe_visibly_differs_from_a_faithful_one():
    """Two variants that only differ in the film controls must not look alike."""
    img = np.linspace(0.0, 1.0, 32 * 32 * 3, dtype=np.float32).reshape(32, 32, 3)

    faithful = apply_recipe(img, {"name": "fiel"})
    film = apply_recipe(img, {
        "name": "film", "fade": 0.5,
        "split_tone_shadows": -0.8, "split_tone_highlights": 0.8,
    })

    assert np.abs(faithful - film).mean() > 0.01


def test_recipes_without_the_new_keys_still_work():
    """Older recipes must not break: the controls default to off."""
    img = np.full((8, 8, 3), 0.5, dtype=np.float32)
    assert apply_recipe(img, {"name": "viejo", "contrast": 0.1}).shape == img.shape
