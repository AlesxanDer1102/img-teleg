"""The OpenRouter adapters reach the same domain behaviour as the Claude ones.

These tests exist to protect one claim: swapping the provider changes the wire
format and nothing else. If a model comparison is to mean anything, both sides
must run the same prompt, the same budget and the same post-processing.
"""
import json

import pytest
from conftest import FakeAnthropicClient, FakeOpenRouterClient

from decision_engine.llm_orchestrator import (
    ClaudeRecipeGenerator,
    BudgetExhaustedError,
    RecipeError,
)
from openrouter import OpenRouterRecipeGenerator, OpenRouterSceneClassifier
from usage import UsageLog
from vision.context_analyzer import ClaudeSceneClassifier, VisionError


def test_the_scene_classifier_reads_the_openai_response_shape(sample_jpeg, context_json):
    classifier = OpenRouterSceneClassifier(client=FakeOpenRouterClient([context_json]))
    assert classifier.classify(sample_jpeg)["scene"] == "retrato"


def test_both_providers_return_the_same_context(sample_jpeg, context_json):
    """Same canned answer, two wire formats, one domain result."""
    claude = ClaudeSceneClassifier(client=FakeAnthropicClient([context_json]))
    router = OpenRouterSceneClassifier(client=FakeOpenRouterClient([context_json]))
    assert claude.classify(sample_jpeg) == router.classify(sample_jpeg)


def test_the_image_travels_as_a_data_uri(sample_jpeg, context_json):
    """The OpenAI shape has no separate base64 block; a wrong URI sends nothing."""
    client = FakeOpenRouterClient([context_json])
    OpenRouterSceneClassifier(client=client).classify(sample_jpeg)

    content = client.calls[0]["messages"][0]["content"]
    image = next(part for part in content if part["type"] == "image_url")
    assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_an_unparseable_vision_answer_is_a_domain_error(sample_jpeg):
    classifier = OpenRouterSceneClassifier(client=FakeOpenRouterClient(["lo siento"]))
    with pytest.raises(VisionError):
        classifier.classify(sample_jpeg)


def test_a_missing_answer_does_not_crash_the_adapter(sample_jpeg):
    """A refusal can leave `content` as None on an otherwise valid response."""
    classifier = OpenRouterSceneClassifier(client=FakeOpenRouterClient([None]))
    with pytest.raises(VisionError):
        classifier.classify(sample_jpeg)


def test_both_providers_return_the_same_recipe(recipe_json):
    claude = ClaudeRecipeGenerator(client=FakeAnthropicClient([recipe_json]))
    router = OpenRouterRecipeGenerator(client=FakeOpenRouterClient([recipe_json]))
    context = {"scene": "retrato", "lighting": "golden_hour"}
    assert claude.generate(context, 3) == router.generate(context, 3)


def test_a_length_finish_reason_is_an_exhausted_budget(recipe_json):
    """`finish_reason: length` is the OpenAI spelling of `stop_reason: max_tokens`."""
    client = FakeOpenRouterClient([recipe_json], finish_reason="length")
    generator = OpenRouterRecipeGenerator(client=client)
    with pytest.raises(BudgetExhaustedError):
        generator._ask("prompt", max_tokens=100)


def test_a_truncated_answer_is_retried_once_with_a_bigger_budget(recipe_json):
    """The retry lives in the shared base, so it must work for both providers."""
    client = FakeOpenRouterClient([recipe_json, recipe_json],
                                  finish_reason=["length", "stop"])
    generator = OpenRouterRecipeGenerator(client=client)
    generator.generate({"scene": "urbano"}, 3)

    assert client.call_count == 2
    assert client.calls[1]["max_tokens"] > client.calls[0]["max_tokens"]


def test_a_recipe_without_variants_is_refused():
    client = FakeOpenRouterClient([json.dumps({"variants": []})])
    with pytest.raises(RecipeError):
        OpenRouterRecipeGenerator(client=client).generate({"scene": "urbano"}, 3)


def test_openai_token_field_names_are_recorded(sample_jpeg, context_json):
    """`prompt_tokens`/`completion_tokens`, not Anthropic's names."""
    class _Usage:
        prompt_tokens = 1200
        completion_tokens = 150

    client = FakeOpenRouterClient([context_json])
    original = client.chat.completions.create

    def _with_usage(**kwargs):
        response = original(**kwargs)
        response.usage = _Usage()
        return response

    client.chat.completions.create = _with_usage

    log = UsageLog()
    OpenRouterSceneClassifier(client=client, model="google/gemini-3.1-flash-lite",
                              usage=log).classify(sample_jpeg)

    assert log.input_tokens == 1200
    assert log.output_tokens == 150
    assert log.cost_usd > 0


def test_reasoning_is_omitted_entirely_when_not_configured(recipe_json):
    """Sending `reasoning: None` is not the same as sending nothing."""
    client = FakeOpenRouterClient([recipe_json])
    OpenRouterRecipeGenerator(client=client).generate({"scene": "urbano"}, 3)
    assert client.calls[0]["extra_body"] is None


def test_a_configured_reasoning_budget_reaches_the_request(recipe_json):
    client = FakeOpenRouterClient([recipe_json])
    OpenRouterRecipeGenerator(
        client=client, reasoning={"max_tokens": 0}
    ).generate({"scene": "urbano"}, 3)
    assert client.calls[0]["extra_body"] == {"reasoning": {"max_tokens": 0}}
