"""Step definitions for tests/features/platform_export.feature."""
import numpy as np
import pytest
from PIL import Image
from pytest_bdd import given, when, then, scenarios, parsers

from pipeline.export import UnknownPlatformError, export_for_platform, smart_crop

scenarios("platform_export.feature")


@pytest.fixture
def state():
    return {"faces": [], "error": None}


@given(parsers.parse("a rendered image of {width:d} by {height:d} pixels"))
def given_image(state, width, height):
    rng = np.random.default_rng(7)
    state["image"] = rng.random((height, width, 3), dtype=np.float32)


@given(parsers.parse("a detected face at relative position {x:g} {y:g} "
                     "sized {w:g} by {h:g}"))
def given_face(state, x, y, w, h):
    state["faces"] = [{"x": x, "y": y, "w": w, "h": h, "confidence": 0.99}]


@when(parsers.parse('it is exported for "{platform}"'))
def when_export(state, tmp_path, platform):
    out = tmp_path / f"{platform}.jpg"
    try:
        state["path"] = export_for_platform(state["image"], platform,
                                            state["faces"], out)
    except UnknownPlatformError as exc:
        state["error"] = exc


@when(parsers.parse("it is cropped to a {w:d} by {h:d} frame"))
def when_crop(state, w, h):
    state["cropped"], state["offset"] = smart_crop(state["image"], (w, h),
                                                   state["faces"])


@then(parsers.parse("the exported file is {width:d} by {height:d} pixels"))
def then_exported_size(state, width, height):
    assert state["error"] is None, state["error"]
    with Image.open(state["path"]) as img:
        assert img.size == (width, height)


@then("the face is fully inside the cropped frame")
def then_face_inside(state):
    src_h, src_w = state["image"].shape[:2]
    crop_h, crop_w = state["cropped"].shape[:2]
    off_x, off_y = state["offset"]
    face = state["faces"][0]

    left = face["x"] * src_w - off_x
    top = face["y"] * src_h - off_y
    right = left + face["w"] * src_w
    bottom = top + face["h"] * src_h

    assert 0 <= left and right <= crop_w, f"horizontal: {left}..{right} of {crop_w}"
    assert 0 <= top and bottom <= crop_h, f"vertical: {top}..{bottom} of {crop_h}"


@then("an unknown platform error is raised")
def then_unknown_platform(state):
    assert isinstance(state["error"], UnknownPlatformError)
