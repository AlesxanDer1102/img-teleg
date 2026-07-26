"""Step definitions for tests/features/variant_generation.feature."""
import pytest
from pytest_bdd import given, when, then, scenarios, parsers

from conftest import FakeAnthropicClient
from decision_engine.llm_orchestrator import ClaudeRecipeGenerator, RecipeError
from decision_engine.schema import NEUTRAL_DEFAULTS, RecipeValidator

scenarios("variant_generation.feature")


@pytest.fixture
def state(recipe_json):
    return {"response": recipe_json, "error": None}


@given(parsers.parse('a photo context of a "{scene}" at "{lighting}"'))
def given_context(state, scene, lighting):
    state["context"] = {"scene": scene, "lighting": lighting, "faces_present": True}


@given("the model wraps its answer in a markdown code fence")
def given_fenced_answer(state, recipe_json):
    state["response"] = f"```json\n{recipe_json}\n```"


@given("the model answers with prose instead of JSON")
def given_prose_answer(state):
    state["response"] = "Claro, aqui van tres variantes que te pueden servir."


@when(parsers.parse("the agent generates a recipe with {n:d} variants"))
def when_generate(state, n):
    generator = ClaudeRecipeGenerator(client=FakeAnthropicClient([state["response"]]))
    try:
        state["recipe"] = generator.generate(state["context"], n_variants=n)
    except RecipeError as exc:
        state["error"] = exc


@then(parsers.parse("the recipe contains {n:d} variants"))
def then_variant_count(state, n):
    assert state["error"] is None, state["error"]
    assert len(state["recipe"]["variants"]) == n


@then("every variant has a unique name")
def then_unique_names(state):
    names = [v["name"] for v in state["recipe"]["variants"]]
    assert len(set(names)) == len(names)


@then("every variant parameter is inside its validated range")
def then_params_in_range(state):
    validator = RecipeValidator.from_yaml()
    scene = state["context"]["scene"]
    for variant in state["recipe"]["variants"]:
        for param in NEUTRAL_DEFAULTS:
            low, high = validator.range_for(param, scene)
            assert low <= variant[param] <= high, f"{param}={variant[param]}"


@then("a recipe error is raised")
def then_recipe_error(state):
    assert isinstance(state["error"], RecipeError)
