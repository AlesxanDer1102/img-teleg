"""Unit tests for llm_parsing.py — the shared, defensive JSON extractor."""
import pytest

from decision_engine.llm_orchestrator import ClaudeRecipeGenerator, RecipeError
from llm_parsing import JSONExtractionError, extract_json, response_text
from tests.conftest import FakeAnthropicClient


class _Block:
    """Mimics an SDK content block: a thinking block exposes no `.text`."""

    def __init__(self, type_, **fields):
        self.type = type_
        for key, value in fields.items():
            setattr(self, key, value)


class _Response:
    def __init__(self, *blocks):
        self.content = list(blocks)


@pytest.mark.parametrize("payload", [
    '{"a": 1}',
    '  {"a": 1}  ',
    '```json\n{"a": 1}\n```',
    '```\n{"a": 1}\n```',
    'Claro, aqui tienes:\n```json\n{"a": 1}\n```\nEspero que sirva.',
    'Respuesta: {"a": 1}',
])
def test_json_is_recovered_from_every_shape_the_model_uses(payload):
    assert extract_json(payload) == {"a": 1}


def test_nested_braces_are_not_truncated():
    assert extract_json('```json\n{"a": {"b": [1, 2]}}\n```') == {"a": {"b": [1, 2]}}


@pytest.mark.parametrize("payload", ["", "no hay json aqui", "{roto", "[1, 2]"])
def test_anything_that_is_not_a_json_object_is_an_explicit_error(payload):
    with pytest.raises(JSONExtractionError):
        extract_json(payload)


def test_thinking_block_before_the_answer_is_skipped():
    """Extended-thinking models answer in content[1], and content[0].text raises."""
    response = _Response(
        _Block("thinking", thinking="dejame ver la escena..."),
        _Block("text", text='{"scene": "retrato"}'),
    )
    assert extract_json(response_text(response)) == {"scene": "retrato"}


def test_several_text_blocks_are_joined():
    response = _Response(_Block("text", text='{"a":'), _Block("text", text='1}'))
    assert extract_json(response_text(response)) == {"a": 1}


def test_a_response_with_no_text_block_yields_an_extraction_error():
    response = _Response(_Block("thinking", thinking="..."))
    assert response_text(response) == ""
    with pytest.raises(JSONExtractionError):
        extract_json(response_text(response))


def test_a_truncated_answer_is_reported_as_budget_exhaustion():
    """`max_tokens` caps thinking + answer, so a tight budget yields no JSON.

    Reported as such rather than as "empty model answer", which sent debugging
    toward the parser instead of the token budget.
    """
    client = FakeAnthropicClient(['{"exposure": 0.1'], stop_reason="max_tokens")
    generator = ClaudeRecipeGenerator(client=client)

    with pytest.raises(RecipeError, match="ran out of budget"):
        generator.adjust({"name": "x"}, "para instagram", "urbano")


def test_an_exhausted_budget_is_retried_once_with_more_room():
    """Running out is about how hard this request was, not that it was invalid."""
    from decision_engine.llm_orchestrator import BudgetExhaustedError

    good = '{"variants": [{"name": "a", "group": "recomendada", "contrast": 0.2}]}'
    client = FakeAnthropicClient(["", good],
                                 stop_reason=["max_tokens", "end_turn"])

    recipe = ClaudeRecipeGenerator(client=client).generate({"scene": "urbano"}, 1)

    assert client.call_count == 2, "should have retried"
    assert recipe["variants"][0]["name"] == "a"
    assert issubclass(BudgetExhaustedError, RecipeError)


def test_a_budget_exhausted_twice_gives_up_instead_of_looping():
    client = FakeAnthropicClient(['{"variants": []}'], stop_reason="max_tokens")

    with pytest.raises(RecipeError, match="ran out of budget"):
        ClaudeRecipeGenerator(client=client).generate({"scene": "urbano"}, 1)

    assert client.call_count == 2
