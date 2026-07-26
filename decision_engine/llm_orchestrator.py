"""Decision engine: turns image context into validated, divergent edit recipes."""
import json
import logging
import os

from llm_parsing import JSONExtractionError, extract_json, response_text

from .diversity import drop_near_duplicates
from .schema import RecipeValidator, default_validator
from .style_catalog import DEFAULT_SHORTLIST, as_prompt_lines, shortlist

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-5"

# Budgets are sized for thinking + answer, not for the JSON alone. Measured on
# claude-sonnet-5: a clear instruction ("mas calida") lands around 155 output
# tokens, but a vague one burns far more deliberating — 600 was enough most of
# the time and truncated the rest, which is the worst kind of limit to pick.
ADJUST_MAX_TOKENS = 2000
# Each variant is ~14 numbers plus a rationale, and the budget also has to
# cover thinking, so this scales with the requested count rather than sitting
# at a fixed ceiling that quietly truncates the last variants.
RECIPE_BASE_TOKENS = 2000
RECIPE_TOKENS_PER_VARIANT = 700

RECIPE_PROMPT = """Eres un director de arte fotografico especializado en redes
sociales. Dado este contexto de una imagen, genera {n_variants} variantes de
edicion CLARAMENTE distintas entre si.

{brief_block}Tenes que devolver DOS GRUPOS de {per_group} variantes cada uno, en
este orden:

GRUPO 1 - "recomendada" ({per_group} variantes)
Tu mejor lectura de esta foto. Los looks que mas la favorecen, los que
recomendarias si tuvieras que elegir vos. Ordenalas de mejor a peor.

GRUPO 2 - "alternativa" ({per_group} variantes)
Un CAMINO EDITORIAL DISTINTO, no una version diluida del grupo 1. Si el grupo 1
va por color calido y contraste, el 2 puede ir por monocromo, o por frio y
matte, o por alta clave. Tienen que ser igual de buenas: es otra lectura
valida de la misma foto, no el relleno.

REGLA DE VARIEDAD, es lo mas importante: las {n_variants} tienen que diferir en
ENFOQUE, no en numeros. En el conjunto completo:
- que no todas tengan el mismo signo de contraste (alguna suave, alguna dura)
- que no todas viren al mismo lado (alguna calida, alguna fria, alguna neutra)
- que al menos una sea de saturacion muy baja o monocroma
- que al menos una sea limpia y fiel, sin estilo marcado
Si dos variantes se verian casi iguales en una miniatura, reemplaza una.

Preseleccione estos looks como los mas afines a la escena. Elegi los
{n_variants} que MEJOR le queden a ESTA imagen concreta, no los primeros de la
lista: descartá los que no le sienten aunque figuren aca.

{catalog}

Podes proponer un look propio si ninguno le sienta bien. Priorizá los que
funcionan en feed de redes: legibles en miniatura y con color con caracter.

En el campo "rationale" explicá en UNA frase corta por que ese look le queda
bien a esta foto en particular. Lo lee el usuario para elegir, asi que hablá de
la imagen, no de los numeros.

Contexto de la imagen:
{context_json}

Responde SOLO con un JSON (sin texto adicional, sin markdown):
{{
  "variants": [
    {{
      "name": "string corto y unico, sin barras ni acentos",
      "group": "recomendada | alternativa",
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
      "fade": float,
      "split_tone_shadows": float,
      "split_tone_highlights": float,
      "rationale": "explicacion breve en espanol"
    }}
  ]
}}

Sobre los tres controles de look:
- fade (0 a 0.6): levanta el negro. Alto = matte, film, vintage. 0 = negro puro.
- split_tone_shadows y split_tone_highlights (-1 a 1): negativo enfria a cyan,
  positivo calienta a ambar. Sombras frias con altas luces calidas = cine."""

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
                 validator: RecipeValidator | None = None, usage=None):
        self._client = client
        self._model = model
        self._validator = validator or default_validator()
        self._usage = usage

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        return self._client

    def generate(self, context: dict, n_variants: int = 3,
                 brief: str | None = None) -> dict:
        # Twice the requested count gives the model room to reject a few
        # without falling back on looks that do not suit the scene.
        looks = shortlist(context, limit=max(DEFAULT_SHORTLIST, n_variants * 2))
        prompt = RECIPE_PROMPT.format(
            n_variants=n_variants,
            per_group=max(1, n_variants // 2),
            brief_block=_brief_block(brief),
            catalog=as_prompt_lines(looks),
            context_json=json.dumps(context, ensure_ascii=False),
        )
        recipe = self._ask(
            prompt,
            max_tokens=RECIPE_BASE_TOKENS + RECIPE_TOKENS_PER_VARIANT * n_variants,
        )

        variants = recipe.get("variants")
        if not isinstance(variants, list) or not variants:
            raise RecipeError("the model returned no variants")

        recipe["variants"] = _ensure_unique_names(variants[:n_variants])
        validated = self._validator.validate_recipe(
            recipe, scene=context.get("scene", "urbano")
        )
        kept = drop_near_duplicates(validated["variants"])
        if len(kept) != len(validated["variants"]):
            dropped = {v["name"] for v in validated["variants"]} - {v["name"] for v in kept}
            logger.info("dropped look-alike variants: %s", ", ".join(sorted(dropped)))
        validated["variants"] = kept
        return validated

    def adjust(self, variant: dict, instruction: str, scene: str) -> dict:
        prompt = ADJUST_PROMPT.format(
            variant_json=json.dumps(variant, ensure_ascii=False),
            instruction=instruction,
        )
        updated = self._ask(prompt, max_tokens=ADJUST_MAX_TOKENS, label="adjust")
        # The name is our handle on the variant; never let the model rename it.
        updated["name"] = variant.get("name", updated.get("name", "variante"))
        return self._validator.validate_variant(updated, scene)

    def _ask(self, prompt: str, max_tokens: int, label: str = "recipe") -> dict:
        response = self.client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )

        # Recorded before any error check: a truncated answer still cost tokens.
        if self._usage is not None:
            self._usage.record(label, self._model, getattr(response, "usage", None))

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


def _brief_block(brief: str | None) -> str:
    """The user's own words, placed above everything else in the prompt.

    Kept as a separate block rather than folded into the context JSON so the
    model reads it as an instruction, not as another analysed attribute.
    """
    text = (brief or "").strip()
    if not text:
        return ""
    return (
        f'EL USUARIO PIDIO ESTO: "{text}"\n\n'
        "Apuntá TODAS las variantes a ese pedido: es el eje de la propuesta.\n"
        "Segui variandolas entre si dentro de ese pedido, en intensidad y en\n"
        "matiz, para que pueda elegir. Si el pedido no le sienta a la escena,\n"
        "igual respetalo y decilo en el rationale.\n\n"
    )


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
