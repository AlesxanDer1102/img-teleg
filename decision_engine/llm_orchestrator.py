"""Decision engine: turns image context into validated, divergent edit recipes."""
import json
import logging
import os

from llm_parsing import JSONExtractionError, extract_json, response_text

from .diversity import drop_near_duplicates
from .schema import RecipeValidator, default_validator
from .style_catalog import as_prompt_lines, shortlist, trending_shortlist

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-sonnet-5"

# Budgets are sized for thinking + answer, not for the JSON alone. Measured on
# claude-sonnet-5: a clear instruction ("mas calida") lands around 155 output
# tokens, but a vague one burns far more deliberating — 600 was enough most of
# the time and truncated the rest, which is the worst kind of limit to pick.
ADJUST_MAX_TOKENS = 2000
# Each variant is ~19 numbers, a sparse HSL dict and a rationale, and the budget
# also has to cover thinking. Measured at 6 variants: ~4,500 output tokens on a
# straightforward photo, more when the brief is vague and the model deliberates.
# The old 2000 + 700/variant left only ~1,700 of headroom and blew up in use.
RECIPE_BASE_TOKENS = 4000
RECIPE_TOKENS_PER_VARIANT = 1200
# One retry at double the budget beats failing the whole photo: running out is
# a property of how hard the model found *this* request, not of the request
# being invalid.
RECIPE_RETRY_MULTIPLIER = 2
# Spare variants requested per group, discarded after deduplication.
GROUP_OVERDRAW = 1

RECIPE_PROMPT = """Eres un director de arte fotografico especializado en redes
sociales. Dado este contexto de una imagen, genera {n_variants} variantes de
edicion CLARAMENTE distintas entre si.

{brief_block}Tenes que devolver DOS GRUPOS de {per_group} variantes cada uno, en
este orden:

GRUPO 1 - "recomendada" ({per_group} variantes)
Tu mejor lectura de esta foto. Los looks que mas la favorecen, los que
recomendarias si tuvieras que elegir vos. Ordenalas de mejor a peor.

GRUPO 2 - "alternativa" ({per_group} variantes)
Los looks QUE HOY ESTAN DE MODA en redes, aplicados a esta foto. No es "algo
distinto" por ser distinto: es lo que la gente esta publicando ahora. Eleg� {per_group}
de la lista de tendencias de abajo, los que mejor se banquen esta imagen, y
llevalos a fondo — un look de moda a medias no se lee como el look.

REGLA DE VARIEDAD: las {n_variants} tienen que diferir en ENFOQUE, no en
numeros. Que no todas tengan el mismo signo de contraste, ni viren todas al
mismo lado. Si dos se verian casi iguales en una miniatura, reemplaza una.
NO llenes lugares con monocromo, neutro o "fiel" salvo que la foto realmente
lo pida: son la salida facil y no aportan variedad.

LOOKS AFINES A LA ESCENA (para el grupo 1):
{catalog}

TENDENCIAS ACTUALES EN REDES (para el grupo 2):
{trending}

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
      "tint": float,
      "blacks": float,
      "whites": float,
      "glow": float,
      "dehaze": float,
      "hsl": {{"banda": {{"hue": float, "sat": float, "lum": float}}}},  // OPCIONAL
      "rationale": "explicacion breve en espanol"
    }}
  ]
}}

CONTROLES DE LOOK

- fade (0 a 0.6): levanta el negro. Alto = matte, film, vintage. 0 = negro puro.
- split_tone_shadows / split_tone_highlights (-1 a 1): tiñen por LUMINANCIA.
  Negativo enfria a cyan, positivo calienta a ambar.
- tint (-0.6 a 0.6): el otro eje del balance de blancos. Negativo verde,
  positivo magenta. Sirve para limpiar piel o para el look verde apagado.
- blacks / whites (-1 a 1): mueven los extremos del rango sin tocar el medio.
  blacks negativo aplasta el negro, whites positivo abre el blanco.
- glow (0 a 0.8): halacion, la luz que se derrama de las altas luces. Es
  espacial: ningun otro control lo produce. Clave en looks de ensueno y film.
- dehaze (-0.6 a 0.8): positivo corta la bruma, negativo la agrega.
- hsl: AJUSTE POR COLOR, y es el mas potente. Bandas validas: red, orange,
  yellow, green, aqua, blue, purple, magenta. Por banda podes dar hue (corre
  el tono), sat (satura) y lum (aclara u oscurece), cada uno de -1 a 1.
  Incluí SOLO las bandas que querés mover.

CUANDO USAR hsl, Y CUANDO NO

hsl es OPCIONAL y NO es una mejora automatica. Es la herramienta para una cosa
puntual: separar colores entre si. Un look sin hsl no es peor, es un look que
no lo necesitaba.

USALO cuando el look SE TRATA de color:
- el pedido nombra colores o cosas concretas ("agua turquesa", "verdes
  apagados", "piel calida", "cielo profundo")
- el look vive de la relacion entre dos colores: teal & orange, neon, tropical,
  hora azul, verde melancolico, tierra apagada
- un color puntual esta arruinando la foto y hay que bajarlo o correrlo

NO LO USES en:
- looks fieles, limpios, neutros o documentales: su gracia es NO manipular el
  color, y meterle hsl los vuelve otra cosa
- monocromos: la saturacion global ya hizo el trabajo
- looks que se definen por TONO o TEXTURA y no por color: baja clave, alta
  clave, contraste, grano, claridad, nitidez

Si lo usas, mové pocas bandas y con intencion. Cuatro bandas tocadas al azar es
peor que ninguna. Los looks mas nuevos y mas usados hoy en redes son justamente
los que lo necesitan; los clasicos de tono, no.

El split tone sigue sirviendo y es mas barato: separa por claro/oscuro. Su
limite es que no distingue objetos — si el sujeto calido esta en sombra, recibe
el tinte frio igual. Ahi es donde hsl es la unica salida.

Ejemplo de teal & orange de verdad:
"hsl": {{"aqua": {{"sat": 0.4, "lum": -0.2}}, "blue": {{"sat": 0.3, "hue": -0.2}},
        "orange": {{"sat": 0.35, "lum": 0.1}}, "red": {{"sat": 0.2}}}}"""

ADJUST_PROMPT = """Esta es la receta de edicion actual:
{variant_json}

El usuario pidio este ajuste: "{instruction}"

Modifica SOLO los campos relevantes a ese pedido y manten el resto igual.
Responde SOLO con el JSON actualizado de la variante, sin texto adicional."""


class RecipeError(RuntimeError):
    """The model did not return a usable recipe."""


class BudgetExhaustedError(RecipeError):
    """The answer was cut off by `max_tokens`, so a retry may well succeed.

    A subclass, so existing callers that catch RecipeError keep working while
    `generate` can single it out as the one failure worth retrying.
    """


class BaseRecipeGenerator:
    """Provider-agnostic recipe orchestration.

    Group sizing, the retry on an exhausted budget, clamping and the diversity
    filter all live here; a provider adapter supplies `_ask` and nothing else.
    That split is not only tidiness — comparing two models is only fair if the
    prompt, the budget and the post-processing are identical, and the single
    override point is what guarantees it.
    """

    def __init__(self, model: str, validator: RecipeValidator | None = None,
                 usage=None):
        self._model = model
        self._validator = validator or default_validator()
        self._usage = usage

    def generate(self, context: dict, n_variants: int = 3,
                 brief: str | None = None) -> dict:
        # Twice the requested count gives the model room to reject a few
        # without falling back on looks that do not suit the scene.
        # Ceiling, not floor: an odd count must still fill both groups. Three
        # variants is two plus one, never one plus one.
        per_group = max(1, -(-n_variants // 2))
        # Ask for one spare per group. The diversity filter runs after clamping
        # and occasionally finds a genuine look-alike; without headroom that
        # collapse costs the user a slot and breaks the promised 3 + 3.
        asked_per_group = per_group + GROUP_OVERDRAW

        # Twice the group size gives the model room to reject a few without
        # falling back on looks that do not suit the photo.
        prompt = RECIPE_PROMPT.format(
            n_variants=asked_per_group * 2,
            per_group=asked_per_group,
            brief_block=_brief_block(brief),
            catalog=as_prompt_lines(shortlist(context, limit=per_group * 3)),
            trending=as_prompt_lines(trending_shortlist(context, limit=per_group * 3)),
            context_json=json.dumps(context, ensure_ascii=False),
        )
        budget = RECIPE_BASE_TOKENS + RECIPE_TOKENS_PER_VARIANT * asked_per_group * 2
        try:
            recipe = self._ask(prompt, max_tokens=budget)
        except BudgetExhaustedError:
            retry = budget * RECIPE_RETRY_MULTIPLIER
            logger.warning("recipe exhausted %s tokens; retrying with %s", budget, retry)
            recipe = self._ask(prompt, max_tokens=retry)

        variants = recipe.get("variants")
        if not isinstance(variants, list) or not variants:
            raise RecipeError("the model returned no variants")

        recipe["variants"] = _ensure_unique_names(variants)
        validated = self._validator.validate_recipe(
            recipe, scene=context.get("scene", "urbano")
        )

        kept = drop_near_duplicates(validated["variants"])
        if len(kept) != len(validated["variants"]):
            dropped = {v["name"] for v in validated["variants"]} - {v["name"] for v in kept}
            logger.info("dropped look-alike variants: %s", ", ".join(sorted(dropped)))

        validated["variants"] = _take_per_group(kept, per_group, n_variants)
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
        """Send the prompt and return the parsed JSON object."""
        raise NotImplementedError

    def _parse(self, response, max_tokens: int, truncated: bool,
               label: str) -> dict:
        """Shared accounting, truncation check and JSON extraction.

        `truncated` is passed in rather than read here because each wire format
        signals it differently — `stop_reason` on Anthropic, `finish_reason` on
        the OpenAI-compatible endpoints. `label` travels as an argument rather
        than instance state: the bot renders concurrently, and one generator is
        shared across sessions.
        """
        # Recorded before any error check: a truncated answer still cost tokens.
        if self._usage is not None:
            self._usage.record(label, self._model,
                               getattr(response, "usage", None))

        # `max_tokens` caps thinking *and* answer together, and these models
        # think by default. A budget sized around the JSON alone leaves the
        # answer truncated, or absent entirely when thinking consumed all of
        # it — which surfaced downstream as a baffling "empty model answer".
        if truncated:
            raise BudgetExhaustedError(
                f"the model ran out of budget: it spent all {max_tokens} tokens "
                "thinking and left no complete answer"
            )

        try:
            return extract_json(response_text(response))
        except JSONExtractionError as exc:
            raise RecipeError(str(exc)) from exc


class ClaudeRecipeGenerator(BaseRecipeGenerator):
    """RecipeGenerator adapter backed by the Claude Messages API.

    The client is built lazily so importing this module — and unit-testing
    everything downstream of it — never requires an API key.
    """

    def __init__(self, client=None, model: str = DEFAULT_MODEL,
                 validator: RecipeValidator | None = None, usage=None):
        super().__init__(model, validator, usage)
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        return self._client

    def _ask(self, prompt: str, max_tokens: int, label: str = "recipe") -> dict:
        response = self.client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return self._parse(response, max_tokens, label=label,
                           truncated=response.stop_reason == "max_tokens")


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


def _take_per_group(variants: list[dict], per_group: int,
                    total: int | None = None) -> list[dict]:
    """Trim the overdraw back to `per_group` of each group, in order.

    Order carries meaning — the model ranks best first — so this keeps the head
    of each group rather than sampling. Variants with no group (an older or
    malformed answer) are appended afterwards so nothing is silently lost when
    the model ignores the grouping.
    """
    wanted = total if total is not None else per_group * 2
    taken: dict[str, list[dict]] = {}
    ungrouped: list[dict] = []

    for variant in variants:
        group = str(variant.get("group", "")).strip().lower()
        if not group:
            ungrouped.append(variant)
            continue
        bucket = taken.setdefault(group, [])
        if len(bucket) < per_group:
            bucket.append(variant)

    ordered = [v for group in ("recomendada", "alternativa") for v in taken.get(group, [])]
    ordered += [v for group, bucket in taken.items()
                if group not in ("recomendada", "alternativa") for v in bucket]

    return (ordered + ungrouped)[:wanted] if ordered else ungrouped[:wanted]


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
