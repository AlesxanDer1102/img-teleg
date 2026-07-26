"""Unit tests for llm_parsing.py — the shared, defensive JSON extractor."""
import pytest

from llm_parsing import JSONExtractionError, extract_json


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
