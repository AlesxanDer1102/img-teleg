"""tint, blacks/whites, glow and dehaze — the controls added alongside HSL."""
import numpy as np

from pipeline.adjustments import (
    apply_black_white_points,
    apply_contrast,
    apply_dehaze,
    apply_glow,
    apply_recipe,
    apply_tint,
)


def _ramp(width=64):
    row = np.linspace(0.0, 1.0, width, dtype=np.float32)
    return np.repeat(row[None, :, None], 3, axis=2).repeat(8, axis=0)


def _grey(value=0.5, size=16):
    return np.full((size, size, 3), value, dtype=np.float32)


# -- tint -------------------------------------------------------------------

def test_positive_tint_goes_magenta_and_negative_goes_green():
    grey = _grey()
    magenta = apply_tint(grey, 0.5)
    green = apply_tint(grey, -0.5)

    assert magenta[..., 1].mean() < grey[..., 1].mean()   # green channel down
    assert green[..., 1].mean() > magenta[..., 1].mean()


def test_tint_is_the_axis_white_balance_does_not_cover():
    """Kelvin moves red against blue; tint has to move green against both."""
    tinted = apply_tint(_grey(), 0.5)
    assert np.isclose(tinted[..., 0].mean(), tinted[..., 2].mean(), atol=1e-4)


def test_zero_tint_is_a_no_op():
    grey = _grey()
    assert apply_tint(grey, 0.0) is grey


# -- blacks / whites --------------------------------------------------------

def test_crushing_blacks_leaves_white_alone():
    crushed = apply_black_white_points(_ramp(), blacks=-1.0, whites=0.0)
    assert crushed.min() == 0.0
    assert np.isclose(crushed.max(), 1.0, atol=1e-3)


def test_the_endpoints_move_independently_unlike_contrast():
    ramp = _ramp()
    only_whites = apply_black_white_points(ramp, blacks=0.0, whites=-1.0)
    contrasted = apply_contrast(ramp, 0.4)

    # Pulling whites down dims the top without touching the bottom; contrast
    # pivots on mid-grey and moves both ends.
    assert only_whites.max() < ramp.max()
    assert np.isclose(only_whites.min(), ramp.min(), atol=1e-3)
    assert contrasted.min() <= ramp.min()


def test_a_degenerate_range_is_refused_instead_of_dividing_by_zero():
    ramp = _ramp()
    assert apply_black_white_points(ramp, blacks=10.0, whites=-10.0).max() <= 1.0


# -- glow -------------------------------------------------------------------

def test_glow_falls_off_with_distance_from_the_highlight():
    """A halo, not a flat lift: near the source it is far stronger than far."""
    frame = np.zeros((200, 200, 3), dtype=np.float32)
    frame[96:104, 96:104] = 1.0                     # a small bright square

    bloomed = apply_glow(frame, 0.8)
    near = bloomed[86:92, 86:92].mean()
    far = bloomed[0:6, 0:6].mean()

    assert near > 0.0
    assert near > far * 20


def test_glow_is_warm_because_halation_is():
    frame = np.zeros((48, 48, 3), dtype=np.float32)
    frame[20:28, 20:28] = 1.0
    halo = apply_glow(frame, 0.8)[12:18, 12:18]

    assert halo[..., 0].mean() > halo[..., 2].mean()


def test_glow_cannot_be_reproduced_by_a_tonal_control():
    """It is spatial: a flat patch has no highlight to bleed from."""
    flat = _grey(0.5)
    assert np.allclose(apply_glow(flat, 0.8), flat, atol=1e-3)


# -- dehaze -----------------------------------------------------------------

def test_dehaze_increases_local_contrast_and_negative_softens_it():
    rng = np.random.default_rng(0)
    hazy = np.clip(rng.random((64, 64, 3), dtype=np.float32) * 0.3 + 0.5, 0, 1)

    assert apply_dehaze(hazy, 0.8).std() > hazy.std()
    assert apply_dehaze(hazy, -0.6).std() < hazy.std()


def test_zero_dehaze_is_a_no_op():
    grey = _grey()
    assert apply_dehaze(grey, 0.0) is grey


# -- integration ------------------------------------------------------------

def test_a_recipe_using_every_new_control_stays_in_range():
    img = np.linspace(0, 1, 32 * 32 * 3, dtype=np.float32).reshape(32, 32, 3)
    out = apply_recipe(img, {
        "name": "todo", "tint": 0.6, "blacks": -1.0, "whites": 1.0,
        "glow": 0.8, "dehaze": 0.8, "fade": 0.6,
        "hsl": {"aqua": {"sat": 1.0, "lum": -1.0}, "orange": {"sat": 1.0}},
    })

    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out.dtype == np.float32


def test_old_recipes_without_the_new_keys_still_render():
    img = _grey()
    assert apply_recipe(img, {"name": "viejo", "contrast": 0.1}).shape == img.shape
