"""Step definitions for tests/features/recipe_validation.feature."""
import pytest
from pytest_bdd import given, when, then, scenarios, parsers

from decision_engine.schema import NEUTRAL_DEFAULTS, RecipeValidator

scenarios("recipe_validation.feature")


@pytest.fixture
def state():
    return {}


@pytest.fixture
def validator():
    return RecipeValidator.from_yaml()


@given(parsers.parse('a scene classified as "{scene}"'))
def given_scene(state, scene):
    state["scene"] = scene


@when(parsers.parse("the model returns a variant with {param} {value:g}"))
def when_numeric_variant(state, validator, param, value):
    variant = {"name": "editorial", "rationale": "prueba", param: value}
    state["result"] = validator.validate_variant(variant, state["scene"])


@when('the model returns a variant with exposure "mucho"')
def when_non_numeric_variant(state, validator):
    variant = {"name": "editorial", "rationale": "prueba", "exposure": "mucho"}
    state["result"] = validator.validate_variant(variant, state["scene"])


@then(parsers.parse("the validated {param} is {expected:g}"))
def then_validated_value(state, param, expected):
    assert state["result"][param] == pytest.approx(expected)


@then("every parameter of the range table is present")
def then_all_params_present(state, validator):
    missing = set(NEUTRAL_DEFAULTS) - set(state["result"])
    assert not missing, f"missing parameters: {sorted(missing)}"


@then("the variant keeps its name and rationale")
def then_metadata_preserved(state):
    assert state["result"]["name"] == "editorial"
    assert state["result"]["rationale"] == "prueba"
