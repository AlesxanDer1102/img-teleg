"""Decision engine: turns image context into validated, divergent edit recipes."""
import json
import os

from llm_parsing import JSONExtractionError, extract_json, response_text

from .schema import RecipeValidator, default_validator

DEFAULT_MODEL = "claude-sonnet-5"

# Budgets are sized for thinking + answer, not for the JSON alone. Measured on
# claude-sonnet-5: a clear instruction ("mas calida") lands around 155 output
# tokens, but a vague one burns far more deliberating — 600 was enough most of
# the time and truncated the rest, which is the worst kind of limit to pick.
ADJUST_MAX_TOKENS = 2000
RECIPE_MAX_TOKENS = 4000

RECIPE_PROMPT = """Eres un director de arte fotografico. Dado este contexto de una
imagen, genera {n_variants} variantes de edicion CLARAMENTE distintas en enfoque
editorial (por ejemplo: una fiel/natural, una editorial de alto contraste, una
calida/nostalgica).

No repitas el mismo enfoque con numeros ligeramente distintos.

Contexto de la imagen:
{context_json}

Responde SOLO con un JSON (sin texto adicional, sin markdown):
{{
  "variants": [
    {{
      "name": "string corto y unico, sin barras ni acentos",
      "exposure": float,
      "contrast": float,
      "highlights": float,
      "shadows": float,
      "white_balance_kelvin": int,
      "saturation": float,
      "vibrance": float,
      "clarity": float,
      "skin_smoothing": float,
      "vignette": float,
      "grain": float,
      "rationale": "explicacion breve en espanol"
    }}
  ]
}}"""

ADJUST_PROMPT = """Esta es la receta de edicion actual:
{variant_json}

El usuario pidio este ajuste: "{instruction}"

Modifica SOLO los campos relevantes a ese pedido y manten el resto igual.
Responde SOLO con el JSON actualizado de la variante, sin texto adicional."""


class RecipeError(RuntimeError):
    """The model did not return a usable recipe."""


class ClaudeRecipeGenerator:
    """RecipeGenerator adapter backed by the Claude Messages API.

    The client is built lazily so importing this module — and unit-testing
    everything downstream of it — never requires an API key.
    """

    def __init__(self, client=None, model: str = DEFAULT_MODEL,
                 validator: RecipeValidator | None = None):
        self._client = client
        self._model = model
        self._validator = validator or default_validator()

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        return self._client

    def generate(self, context: dict, n_variants: int = 3) -> dict:
        prompt = RECIPE_PROMPT.format(
            n_variants=n_variants,
            context_json=json.dumps(context, ensure_ascii=False),
        )
        recipe = self._ask(prompt, max_tokens=RECIPE_MAX_TOKENS)

        variants = recipe.get("variants")
        if not isinstance(variants, list) or not variants:
            raise RecipeError("the model returned no variants")

        recipe["variants"] = _ensure_unique_names(variants[:n_variants])
        return self._validator.validate_recipe(recipe, scene=context.get("scene", "urbano"))

    def adjust(self, variant: dict, instruction: str, scene: str) -> dict:
        prompt = ADJUST_PROMPT.format(
            variant_json=json.dumps(variant, ensure_ascii=False),
            instruction=instruction,
        )
        updated = self._ask(prompt, max_tokens=ADJUST_MAX_TOKENS)
        # The name is our handle on the variant; never let the model rename it.
        updated["name"] = variant.get("name", updated.get("name", "variante"))
        return self._validator.validate_variant(updated, scene)

    def _ask(self, prompt: str, max_tokens: int) -> dict:
        response = self.client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )

        # `max_tokens` caps thinking *and* answer together, and this model
        # thinks by default. A budget sized around the JSON alone leaves the
        # answer truncated, or absent entirely when thinking consumed all of
        # it — which surfaced downstream as a baffling "empty model answer".
        if response.stop_reason == "max_tokens":
            raise RecipeError(
                f"the model ran out of budget: it spent all {max_tokens} tokens "
                "thinking and left no complete answer"
            )

        try:
            return extract_json(response_text(response))
        except JSONExtractionError as exc:
            raise RecipeError(str(exc)) from exc


def _ensure_unique_names(variants: list[dict]) -> list[dict]:
    """Names are used as dictionary keys and as filenames — collisions hurt."""
    seen: set[str] = set()
    result = []
    for index, variant in enumerate(variants):
        variant = dict(variant)
        name = str(variant.get("name") or f"variante_{index + 1}").strip()
        candidate, suffix = name, 2
        while candidate in seen:
            candidate = f"{name}_{suffix}"
            suffix += 1
        seen.add(candidate)
        variant["name"] = candidate
        result.append(variant)
    return result


def generate_recipe(context: dict, n_variants: int = 3, generator=None) -> dict:
    return (generator or ClaudeRecipeGenerator()).generate(context, n_variants)


def adjust_variant(variant: dict, instruction: str, scene: str, generator=None) -> dict:
    return (generator or ClaudeRecipeGenerator()).adjust(variant, instruction, scene)
