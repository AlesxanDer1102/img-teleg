"""Outside-in smoke tests: real pixel pipeline, real export, fake LLM only.

The unit and BDD layers prove the logic. This layer proves the *adapters*
actually satisfy the ports they claim to — the failure mode no amount of
mocking can catch.
"""
import importlib.util

import numpy as np
import pytest
from PIL import Image

from conftest import FakeAnthropicClient
from decision_engine.llm_orchestrator import ClaudeRecipeGenerator
from orchestrator import AgentDeps, EditingSession, slugify
from pipeline.export import PLATFORM_PRESETS
from pipeline.raw_loader import JpegFallbackDecoder
from pipeline.subject_masks import (
    MediapipeFaceDetector,
    NullFaceDetector,
    default_face_detector,
)

HAS_MEDIAPIPE = importlib.util.find_spec("mediapipe") is not None
HAS_FACE_MODEL = MediapipeFaceDetector().available


class StubClassifier:
    def classify(self, jpeg_path):
        return {"scene": "retrato", "lighting": "golden_hour", "faces_present": False}


@pytest.fixture
def photo(tmp_path):
    """A JPEG with real structure, so blur and sharpening have something to do."""
    rng = np.random.default_rng(21)
    base = np.linspace(0.15, 0.85, 900, dtype=np.float32)[None, :, None]
    frame = np.repeat(np.repeat(base, 600, axis=0), 3, axis=2)
    frame = np.clip(frame + rng.normal(0, 0.05, frame.shape), 0, 1).astype(np.float32)

    path = tmp_path / "IMG_0001.jpg"
    Image.fromarray((frame * 255).astype(np.uint8)).save(path, "JPEG", quality=95)
    return path


@pytest.fixture
def session(tmp_path, photo, recipe_json):
    deps = AgentDeps(
        classifier=StubClassifier(),
        generator=ClaudeRecipeGenerator(client=FakeAnthropicClient([recipe_json])),
        decoder=JpegFallbackDecoder(photo),
        face_detector=NullFaceDetector(),
        output_dir=tmp_path / "outputs",
    )
    return EditingSession(tmp_path / "IMG_0001.dng", photo, deps=deps)


def test_the_full_flow_produces_one_preview_per_variant(session):
    recipe = session.run_analysis_and_recipe()
    previews = session.render_variants()

    assert len(previews) == len(recipe["variants"])
    for name, path in previews.items():
        assert path.exists() and path.stat().st_size > 0
        assert slugify(name) in path.name


def test_the_variants_are_visibly_different_images(session):
    session.run_analysis_and_recipe()
    previews = session.render_variants()

    rendered = []
    for path in previews.values():
        with Image.open(path) as img:
            rendered.append(np.asarray(img, dtype=np.float32))

    natural, editorial = rendered[0], rendered[1]
    assert np.abs(natural - editorial).mean() > 1.0, "variants are near-identical"


@pytest.mark.parametrize("platform", sorted(PLATFORM_PRESETS))
def test_every_platform_can_be_finalised_from_a_live_session(session, platform):
    session.run_analysis_and_recipe()
    session.render_variants()

    out = session.finalize_for_platform("natural", platform)
    preset = PLATFORM_PRESETS[platform]
    with Image.open(out) as img:
        width, height = img.size

    if preset["size"] is None:
        # `original` keeps the decoded frame, so it must not be 1080-capped.
        assert (width, height) == (900, 600)
        return

    # The fixture is a 900x600 frame, smaller than every preset, so the export
    # comes out at the crop's own size: upscaling to the preset would invent
    # detail that is not in the source. The shape is what must still be exact.
    ratio = preset["ratio"]
    max_w, max_h = preset["size"]
    assert width <= max_w and height <= max_h, "a preset must never be exceeded"
    assert width <= 900 and height <= 600, "no pixel may be invented"
    assert abs(width / height - ratio[0] / ratio[1]) < 0.01


def test_a_jpeg_fallback_decoder_satisfies_the_raw_decoder_port(photo):
    decoded = JpegFallbackDecoder(photo).decode("ignored.dng")
    assert decoded.dtype == np.float32
    assert decoded.ndim == 3 and decoded.shape[2] == 3
    assert 0.0 <= decoded.min() and decoded.max() <= 1.0


@pytest.mark.requires_mediapipe
@pytest.mark.skipif(not (HAS_MEDIAPIPE and HAS_FACE_MODEL),
                    reason="mediapipe or its model asset is missing")
def test_the_mediapipe_adapter_returns_the_shape_the_port_promises(photo):
    """A face-free frame must yield an empty list, not None and not a crash."""
    with Image.open(photo) as img:
        frame = np.asarray(img.convert("RGB"), dtype=np.uint8)

    faces = MediapipeFaceDetector().detect(frame)
    assert isinstance(faces, list)
    for face in faces:
        assert {"x", "y", "w", "h", "confidence"} <= set(face)
        assert 0.0 <= face["x"] <= 1.0 and 0.0 <= face["y"] <= 1.0


def test_a_missing_face_model_degrades_instead_of_crashing(tmp_path):
    """Losing face-aware cropping is acceptable. Losing the photo is not."""
    detector = default_face_detector(tmp_path / "not-there.tflite")
    assert isinstance(detector, NullFaceDetector)
    assert detector.detect(np.zeros((8, 8, 3), np.uint8)) == []


@pytest.mark.skipif(not HAS_FACE_MODEL, reason="model asset not downloaded")
def test_the_real_detector_is_selected_when_the_model_is_present():
    assert isinstance(default_face_detector(), MediapipeFaceDetector)
