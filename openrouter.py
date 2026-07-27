"""OpenRouter adapters: one wire format, every vendor behind it.

Grouped by technology rather than by capability. Both adapters speak the same
OpenAI-compatible protocol, share one client and one set of quirks, so keeping
them together means a change to that protocol is a change to one file. The
Claude adapters stay exactly where they were, untouched.

This exists to *decide*, not to ship: it is what `scripts/bench_vision.py` and
`scripts/bench_recipe.py` drive to compare candidate models on identical
prompts. Once a model is chosen, going direct to that provider removes a
network hop, a fee and a data processor — see the notes in each bench script.
"""
import logging
import os

from decision_engine.llm_orchestrator import BaseRecipeGenerator
from decision_engine.schema import RecipeValidator
from vision.context_analyzer import BaseSceneClassifier, CONTEXT_PROMPT

logger = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api/v1"

# Vendor-prefixed ids, unlike the bare names the native SDKs take. `usage.py`
# prices these separately for the same reason.
DEFAULT_VISION_MODEL = "google/gemini-3.1-flash-lite"
DEFAULT_RECIPE_MODEL = "anthropic/claude-sonnet-5"


def build_client(api_key: str | None = None):
    """An OpenAI SDK client pointed at OpenRouter.

    Built lazily by the adapters so importing this module never needs a key,
    matching how the Claude adapters behave.
    """
    from openai import OpenAI

    headers = {}
    # OpenRouter attributes traffic with these; both are optional and only
    # affect how the app appears on their public leaderboards.
    if referer := os.environ.get("OPENROUTER_SITE_URL"):
        headers["HTTP-Referer"] = referer
    if title := os.environ.get("OPENROUTER_APP_NAME"):
        headers["X-Title"] = title

    return OpenAI(
        base_url=BASE_URL,
        api_key=api_key or os.environ["OPENROUTER_API_KEY"],
        default_headers=headers or None,
    )


def _extra_body(reasoning: dict | None) -> dict | None:
    """Wrap the reasoning control OpenRouter expects, or send nothing.

    Left as a pass-through dict on purpose. Reasoning is where most of the
    recipe bill goes, but the exact schema is OpenRouter's and it has moved
    before — hardcoding a guess here would silently do nothing on a rename,
    which is the worst outcome for a knob worth this much. Pass the shape their
    docs currently specify and confirm the effect in the bench's token counts,
    rather than trusting that it was applied.
    """
    return {"reasoning": reasoning} if reasoning else None


def _truncated(response) -> bool:
    """Whether the answer was cut off by the token budget."""
    choices = getattr(response, "choices", None) or []
    return bool(choices) and getattr(choices[0], "finish_reason", None) == "length"


class OpenRouterSceneClassifier(BaseSceneClassifier):
    """SceneClassifier backed by any multimodal model OpenRouter serves."""

    def __init__(self, client=None, model: str = DEFAULT_VISION_MODEL,
                 usage=None, reasoning: dict | None = None):
        super().__init__(model, usage)
        self._client = client
        self._reasoning = reasoning

    @property
    def client(self):
        if self._client is None:
            self._client = build_client()
        return self._client

    def _ask_vision(self, encoded: str, media_type: str):
        return self.client.chat.completions.create(
            model=self._model,
            max_tokens=self.VISION_MAX_TOKENS,
            messages=[{
                "role": "user",
                "content": [
                    # The OpenAI shape carries an inline image as a data URI
                    # rather than Anthropic's separate base64 source block.
                    {"type": "image_url", "image_url": {
                        "url": f"data:{media_type};base64,{encoded}",
                    }},
                    {"type": "text", "text": CONTEXT_PROMPT},
                ],
            }],
            extra_body=_extra_body(self._reasoning),
        )


class OpenRouterRecipeGenerator(BaseRecipeGenerator):
    """RecipeGenerator backed by any text model OpenRouter serves."""

    def __init__(self, client=None, model: str = DEFAULT_RECIPE_MODEL,
                 validator: RecipeValidator | None = None, usage=None,
                 reasoning: dict | None = None):
        super().__init__(model, validator, usage)
        self._client = client
        self._reasoning = reasoning

    @property
    def client(self):
        if self._client is None:
            self._client = build_client()
        return self._client

    def _ask(self, prompt: str, max_tokens: int, label: str = "recipe") -> dict:
        response = self.client.chat.completions.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            extra_body=_extra_body(self._reasoning),
        )
        return self._parse(response, max_tokens, label=label,
                           truncated=_truncated(response))
