"""Unit tests for the pure mask math in pipeline/subject_masks.py."""
import numpy as np
import pytest

from pipeline.subject_masks import apply_skin_smoothing, build_skin_mask

FACE = {"x": 0.3, "y": 0.3, "w": 0.4, "h": 0.4, "confidence": 0.9}


def test_a_mask_without_faces_is_empty(gradient_rgb):
    mask = build_skin_mask(gradient_rgb.shape, [])
    assert mask.shape == gradient_rgb.shape[:2]
    assert mask.max() == 0.0


def test_the_mask_covers_the_face_and_not_the_corners(gradient_rgb):
    mask = build_skin_mask(gradient_rgb.shape, [FACE])
    assert mask[32, 32] > 0.5
    assert mask[0, 0] == pytest.approx(0.0, abs=1e-3)
    assert 0.0 <= mask.min() and mask.max() <= 1.0


def test_a_degenerate_face_box_does_not_crash(gradient_rgb):
    tiny = {"x": 0.5, "y": 0.5, "w": 0.0, "h": 0.0, "confidence": 0.5}
    assert build_skin_mask(gradient_rgb.shape, [tiny]).shape == gradient_rgb.shape[:2]


def test_a_face_box_outside_the_frame_is_ignored(gradient_rgb):
    outside = {"x": 2.0, "y": 2.0, "w": 0.1, "h": 0.1, "confidence": 0.5}
    mask = build_skin_mask(gradient_rgb.shape, [outside])
    assert mask.max() == pytest.approx(0.0, abs=1e-3)


def test_zero_smoothing_is_the_identity(gradient_rgb):
    mask = build_skin_mask(gradient_rgb.shape, [FACE])
    assert apply_skin_smoothing(gradient_rgb, mask, 0.0) == pytest.approx(gradient_rgb)


def test_smoothing_only_touches_the_masked_area():
    rng = np.random.default_rng(5)
    noisy = rng.random((64, 64, 3), dtype=np.float32)
    mask = build_skin_mask(noisy.shape, [FACE])
    out = apply_skin_smoothing(noisy, mask, 0.4)

    assert out[0, 0] == pytest.approx(noisy[0, 0], abs=1e-3)
    assert not np.allclose(out[32, 32], noisy[32, 32], atol=1e-3)
