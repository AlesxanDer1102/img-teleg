"""Unit tests for the pure pixel math in pipeline/adjustments.py."""
import numpy as np
import pytest

from pipeline import adjustments as adj

NEUTRAL = {
    "exposure": 0.0, "contrast": 0.0, "highlights": 0.0, "shadows": 0.0,
    "white_balance_kelvin": adj.NEUTRAL_KELVIN, "saturation": 0.0,
    "vibrance": 0.0, "clarity": 0.0, "vignette": 0.0, "grain": 0.0,
    "sharpening": 0.0,
}


def test_exposure_of_one_stop_doubles_the_signal(flat_gray):
    out = adj.apply_exposure(flat_gray, 1.0)
    assert out == pytest.approx(np.full_like(flat_gray, 1.0))


def test_exposure_never_leaves_the_unit_range(gradient_rgb):
    out = adj.apply_exposure(gradient_rgb, 3.0)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_contrast_pivots_around_mid_gray(flat_gray):
    assert adj.apply_contrast(flat_gray, 0.5) == pytest.approx(flat_gray)


def test_white_balance_is_multiplicative_so_black_stays_black():
    """The additive shift in the original draft lifted true blacks into a
    milky cast. A gain keeps zero at zero."""
    black = np.zeros((4, 4, 3), dtype=np.float32)
    assert adj.apply_white_balance(black, 8000) == pytest.approx(black)


def test_white_balance_at_the_neutral_point_is_the_identity(gradient_rgb):
    out = adj.apply_white_balance(gradient_rgb, adj.NEUTRAL_KELVIN)
    assert out == pytest.approx(gradient_rgb)


def test_warming_raises_red_and_lowers_blue(flat_gray):
    out = adj.apply_white_balance(flat_gray, 8000)
    assert out[..., 0].mean() > flat_gray[..., 0].mean()
    assert out[..., 2].mean() < flat_gray[..., 2].mean()


def test_saturation_leaves_a_neutral_gray_neutral(flat_gray):
    out = adj.apply_saturation_vibrance(flat_gray, saturation=0.4, vibrance=0.4)
    assert out[..., 0] == pytest.approx(out[..., 1], abs=1e-4)
    assert out[..., 1] == pytest.approx(out[..., 2], abs=1e-4)


def test_saturation_keeps_float_precision():
    """The original draft round-tripped through uint8, collapsing 16-bit RAW
    data to 256 levels. This ramp lives inside a single uint8 step."""
    img = np.zeros((1, 512, 3), dtype=np.float32)
    img[..., 0] = np.linspace(0.200, 0.210, 512)
    img[..., 1] = 0.10
    img[..., 2] = 0.10

    out = adj.apply_saturation_vibrance(img, 0.2, 0.0)
    assert out.dtype == np.float32
    assert len(np.unique(out[..., 0])) > 256


def test_vibrance_moves_muted_colours_more_than_saturated_ones():
    muted = np.full((4, 4, 3), 0.5, dtype=np.float32)
    muted[..., 0] = 0.55                       # low saturation
    vivid = np.zeros((4, 4, 3), dtype=np.float32)
    vivid[..., 0] = 1.0                        # fully saturated red

    muted_delta = np.abs(adj.apply_saturation_vibrance(muted, 0.0, 0.4) - muted).mean()
    vivid_delta = np.abs(adj.apply_saturation_vibrance(vivid, 0.0, 0.4) - vivid).mean()
    assert muted_delta > vivid_delta


def test_clarity_of_zero_is_the_identity(gradient_rgb):
    assert adj.apply_clarity(gradient_rgb, 0.0) == pytest.approx(gradient_rgb)


def test_vignette_darkens_corners_and_spares_the_centre(flat_gray):
    out = adj.apply_vignette(flat_gray, 0.3)
    centre = out[16, 16].mean()
    corner = out[0, 0].mean()
    assert centre == pytest.approx(flat_gray[16, 16].mean(), abs=1e-3)
    assert corner < centre


def test_grain_is_deterministic_for_a_given_seed(flat_gray):
    first = adj.apply_grain(flat_gray, 0.2, seed=11)
    second = adj.apply_grain(flat_gray, 0.2, seed=11)
    assert first == pytest.approx(second)
    assert not np.allclose(first, flat_gray)


def test_grain_of_zero_is_the_identity(flat_gray):
    assert adj.apply_grain(flat_gray, 0.0, seed=11) == pytest.approx(flat_gray)


def test_a_fully_neutral_recipe_is_a_no_op(gradient_rgb):
    out = adj.apply_recipe(gradient_rgb, NEUTRAL)
    assert out == pytest.approx(gradient_rgb, abs=2e-3)


def test_apply_recipe_tolerates_a_partial_variant(gradient_rgb):
    out = adj.apply_recipe(gradient_rgb, {"exposure": 0.2})
    assert out.shape == gradient_rgb.shape
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_apply_recipe_does_not_mutate_its_input(gradient_rgb):
    original = gradient_rgb.copy()
    adj.apply_recipe(gradient_rgb, {"exposure": 0.3, "contrast": 0.2})
    assert gradient_rgb == pytest.approx(original)
