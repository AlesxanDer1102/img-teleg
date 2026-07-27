"""Per-hue adjustment: the control split toning could never provide."""
import cv2
import numpy as np

from pipeline.hsl import BANDS, apply_hsl, band_weight, normalise_hsl


def _patch(rgb, size=8):
    return np.tile(np.array(rgb, dtype=np.float32), (size, size, 1))


AQUA = _patch((0.1, 0.7, 0.7))
ORANGE = _patch((0.8, 0.45, 0.1))


def _saturation(img):
    return float(cv2.cvtColor(np.clip(img, 0, 1), cv2.COLOR_RGB2HSV)[..., 1].mean())


def test_a_band_only_moves_its_own_colour():
    """The whole point: aqua can change while orange stays put."""
    recipe = {"aqua": {"sat": 0.8}}

    assert _saturation(apply_hsl(AQUA, recipe)) > _saturation(AQUA)
    assert np.allclose(apply_hsl(ORANGE, recipe), ORANGE, atol=1e-3)


def test_two_bands_can_move_in_opposite_directions():
    """The case that defeated split toning: deep water, brighter subject."""
    scene = np.concatenate([AQUA, ORANGE], axis=1)
    graded = apply_hsl(scene, {"aqua": {"lum": -0.6}, "orange": {"lum": 0.4}})

    half = scene.shape[1] // 2
    assert graded[:, :half].mean() < scene[:, :half].mean()   # water darker
    assert graded[:, half:].mean() > scene[:, half:].mean()   # subject brighter


def test_a_hue_shift_moves_the_colour_around_the_wheel():
    shifted = apply_hsl(AQUA, {"aqua": {"hue": 1.0}})
    before = cv2.cvtColor(AQUA, cv2.COLOR_RGB2HSV)[..., 0].mean()
    after = cv2.cvtColor(shifted, cv2.COLOR_RGB2HSV)[..., 0].mean()

    assert after > before


def test_neutral_greys_are_left_alone():
    """Grey has no meaningful hue; touching it would only add colour noise."""
    grey = _patch((0.5, 0.5, 0.5))
    assert np.allclose(apply_hsl(grey, {"aqua": {"sat": 1.0}}), grey, atol=1e-3)


def test_band_weights_overlap_so_there_is_no_seam():
    """A hard window would band any gradient crossing a boundary."""
    between = np.full((1, 1), (BANDS["aqua"] + BANDS["blue"]) / 2, dtype=np.float32)

    assert band_weight(between, BANDS["aqua"])[0, 0] > 0.0
    assert band_weight(between, BANDS["blue"])[0, 0] > 0.0


def test_the_weight_peaks_at_the_band_centre():
    centre = np.full((1, 1), BANDS["green"], dtype=np.float32)
    far = np.full((1, 1), BANDS["green"] + 90.0, dtype=np.float32)

    assert band_weight(centre, BANDS["green"])[0, 0] == 1.0
    assert band_weight(far, BANDS["green"])[0, 0] == 0.0


def test_hue_distance_wraps_around_red():
    """Red sits at 0, so 350 degrees must count as near it, not far."""
    almost_red = np.full((1, 1), 355.0, dtype=np.float32)
    assert band_weight(almost_red, BANDS["red"])[0, 0] > 0.5


def test_an_invented_band_is_ignored():
    assert normalise_hsl({"turquesa": {"sat": 0.5}}) == {}


def test_out_of_range_values_are_clamped_not_rejected():
    assert normalise_hsl({"aqua": {"sat": 5.0}}) == {"aqua": {"sat": 1.0}}
    assert normalise_hsl({"aqua": {"sat": -9.0}}) == {"aqua": {"sat": -1.0}}


def test_zero_and_non_numeric_controls_are_dropped():
    assert normalise_hsl({"aqua": {"sat": 0.0, "lum": "mucho"}}) == {}


def test_a_missing_or_malformed_hsl_is_a_no_op():
    for value in (None, {}, [], "aqua", {"aqua": "mucho"}):
        assert normalise_hsl(value) == {}
        assert apply_hsl(AQUA, value) is AQUA


def test_output_stays_in_range_and_dtype():
    graded = apply_hsl(AQUA, {"aqua": {"sat": 1.0, "lum": 1.0, "hue": 1.0}})
    assert graded.min() >= 0.0 and graded.max() <= 1.0
    assert graded.dtype == np.float32
