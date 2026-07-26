"""Step definitions for tests/features/conversational_adjustment.feature.

The session is wired with fake adapters for vision, RAW decoding and face
detection, but with the *real* decision engine behind a fake LLM transport —
so clamping is genuinely exercised, not stubbed away.
"""
import json

import numpy as np
import pytest
from pytest_bdd import given, when, then, scenarios, parsers

from conftest import FakeAnthropicClient
from decision_engine.llm_orchestrator import ClaudeRecipeGenerator
from orchestrator import AgentDeps, EditingSession, NotRenderedError

scenarios("conversational_adjustment.feature")


class CountingClassifier:
    def __init__(self, context):
        self.context = context
        self.calls = 0

    def classify(self, jpeg_path):
        self.calls += 1
        return dict(self.context)


class CountingDecoder:
    def __init__(self, image):
        self.image = image
        self.calls = 0

    def decode(self, dng_path):
        self.calls += 1
        return self.image.copy()


class NoFaceDetector:
    def detect(self, img_uint8):
        return []


def _adjusted_variant(**overrides):
    variant = {
        "name": "natural",
        "exposure": 0.1,
        "contrast": 0.1,
        "highlights": -0.1,
        "shadows": 0.1,
        "white_balance_kelvin": 7000,
        "saturation": 0.0,
        "vibrance": 0.1,
        "clarity": 0.1,
        "skin_smoothing": 0.2,
        "vignette": 0.0,
        "grain": 0.0,
        "rationale": "mas calida",
    }
    variant.update(overrides)
    return json.dumps(variant)


@pytest.fixture
def state(tmp_path, recipe_json):
    rng = np.random.default_rng(3)
    classifier = CountingClassifier({"scene": "retrato", "lighting": "golden_hour"})
    decoder = CountingDecoder(rng.random((240, 240, 3), dtype=np.float32))
    client = FakeAnthropicClient([recipe_json, _adjusted_variant()])

    deps = AgentDeps(
        classifier=classifier,
        generator=ClaudeRecipeGenerator(client=client),
        decoder=decoder,
        face_detector=NoFaceDetector(),
        output_dir=tmp_path / "outputs",
    )
    session = EditingSession(tmp_path / "IMG.dng", tmp_path / "IMG.jpg", deps=deps)
    return {"session": session, "classifier": classifier, "decoder": decoder,
            "client": client, "error": None}


@given("an editing session with rendered variants")
def given_rendered_session(state):
    state["session"].run_analysis_and_recipe()
    state["session"].render_variants()


@given("an editing session that has not rendered yet")
def given_unrendered_session(state):
    state["session"].run_analysis_and_recipe()


@given("the model answers the adjustment with an out-of-range exposure")
def given_out_of_range_adjustment(state):
    state["client"].responses[1] = _adjusted_variant(exposure=9.9)


@when(parsers.parse('the user asks to make "{variant}" warmer'))
def when_adjust(state, variant):
    try:
        state["path"] = state["session"].adjust_and_rerender(variant, "mas calida")
    except NotRenderedError as exc:
        state["error"] = exc


@then(parsers.parse('a new render of "{variant}" is produced'))
def then_new_render(state, variant):
    assert state["error"] is None, state["error"]
    assert state["path"].exists()
    assert variant in state["path"].name


@then("the scene was analysed exactly once")
def then_analysed_once(state):
    assert state["classifier"].calls == 1


@then("the RAW file was decoded exactly once")
def then_decoded_once(state):
    assert state["decoder"].calls == 1


@then(parsers.parse('the stored exposure of "{variant}" is {expected:g}'))
def then_stored_exposure(state, variant, expected):
    stored = state["session"].variant(variant)
    assert stored["exposure"] == pytest.approx(expected)


@then("the session reports that nothing has been rendered")
def then_not_rendered(state):
    assert isinstance(state["error"], NotRenderedError)
