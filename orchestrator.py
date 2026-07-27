"""Application layer: drives one editing session from RAW to exported file.

This module owns the workflow and nothing else. It knows the *ports*, never
the adapters, which is why the whole flow is testable without a network call,
an API key, or a native RAW decoder.
"""
import json
import logging
import os
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pipeline.adjustments import apply_recipe
from pipeline.export import export_for_platform
from pipeline.subject_masks import apply_skin_smoothing, build_skin_mask
from ports import FaceDetector, RawDecoder, RecipeGenerator, SceneClassifier
from usage import UsageLog

logger = logging.getLogger(__name__)

DEFAULT_PREVIEW_PLATFORM = "instagram_square"

# Telegram sends at most 10 media per album, so more variants than that could
# be rendered but never shown together. The cap lives here rather than in the
# bot so the limit is enforced before the expensive work happens.
MAX_VARIANTS = 10

# Proposals come in two groups: the looks that fit the photo best, and the same
# number again taking a deliberately different editorial approach. Both groups
# must be good — the second is an alternative, not a filler. That structure is
# why the floor is 6 rather than 1: fewer than three per group leaves nothing
# to compare within a group.
VARIANTS_PER_GROUP = 3
MIN_VARIANTS = VARIANTS_PER_GROUP * 2
DEFAULT_VARIANTS = MIN_VARIANTS

_SLUG_STRIP = re.compile(r"[^a-z0-9]+")


class NotRenderedError(RuntimeError):
    """Asked to adjust a session whose RAW has not been decoded yet."""


class UnknownVariantError(ValueError):
    """Asked for a variant name that is not in the current recipe."""


def slugify(name: str) -> str:
    """Filesystem-safe variant name.

    The model happily answers `"Cálida / Nostálgica"`, which is not a filename
    on any platform. Slugging here keeps that failure out of the pipeline.
    """
    normalised = unicodedata.normalize("NFKD", str(name))
    ascii_only = normalised.encode("ascii", "ignore").decode("ascii").lower()
    return _SLUG_STRIP.sub("_", ascii_only).strip("_") or "variante"


@dataclass
class AgentDeps:
    """Everything the session needs from the outside world, in one place."""

    classifier: SceneClassifier
    generator: RecipeGenerator
    decoder: RawDecoder
    face_detector: FaceDetector
    # One log per photo, shared by both Claude adapters so vision and recipe
    # calls land in the same total.
    usage: UsageLog = field(default_factory=UsageLog)
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    quality: int = 92
    n_variants: int = 3
    preview_platform: str = DEFAULT_PREVIEW_PLATFORM
    face_smoothing_enabled: bool = True

    def __post_init__(self):
        self.output_dir = Path(self.output_dir)

    @classmethod
    def default(cls, jpeg_fallback: Path | None = None,
                force_jpeg: bool = False) -> "AgentDeps":
        """Production wiring, read from the environment at call time.

        Adapters are constructed here and only here; each one defers its own
        heavy import until it is actually used.

        With a JPEG sibling available the RAW decoder is wrapped rather than
        replaced: the DNG is still preferred, and the JPEG only steps in if the
        native decoder cannot read the file.
        """
        from pipeline.raw_loader import (
            JpegFallbackDecoder,
            RawpyDecoder,
            RawWithJpegFallbackDecoder,
        )
        from pipeline.subject_masks import default_face_detector

        if jpeg_fallback and force_jpeg:
            decoder = JpegFallbackDecoder(jpeg_fallback)
        elif jpeg_fallback:
            decoder = RawWithJpegFallbackDecoder(jpeg_fallback)
        else:
            decoder = RawpyDecoder()

        usage = UsageLog()
        classifier, generator = _build_llm_adapters(usage)
        return cls(
            classifier=classifier,
            generator=generator,
            decoder=decoder,
            usage=usage,
            face_detector=default_face_detector(),
            output_dir=Path(os.environ.get("OUTPUT_DIR", "outputs")),
            quality=int(os.environ.get("DEFAULT_OUTPUT_QUALITY", 92)),
            n_variants=_clamp_variants(
                os.environ.get("MAX_VARIANTS_PER_IMAGE", DEFAULT_VARIANTS)
            ),
            face_smoothing_enabled=_env_flag("ENABLE_FACE_SMOOTHING", True),
        )


class EditingSession:
    """One photo, one conversation.

    The RAW is decoded once and kept in memory. Every later adjustment reuses
    that array and the original analysis, so a refinement costs one text call
    instead of a full re-analysis.
    """

    def __init__(self, dng_path: Path | str, jpeg_path: Path | str,
                 deps: AgentDeps | None = None):
        self.session_id = uuid.uuid4().hex[:8]
        self.dng_path = Path(dng_path)
        self.jpeg_path = Path(jpeg_path)
        self.deps = deps or AgentDeps.default(jpeg_fallback=None)

        self.context: dict | None = None
        self.recipe: dict | None = None
        self.brief: str | None = None
        self._raw: np.ndarray | None = None
        self._faces: list[dict] = []
        self._skin_mask: np.ndarray | None = None

    # -- analysis -----------------------------------------------------------

    def run_analysis_and_recipe(self, n_variants: int | None = None,
                                brief: str | None = None) -> dict:
        """Analyse the photo and propose variants.

        `brief` is what the user said they were after. It steers the proposals
        without replacing the analysis: the scene still decides which looks are
        plausible, the brief decides which of those to aim for.
        """
        self.brief = (brief or "").strip() or None
        self.context = self.deps.classifier.classify(self.jpeg_path)
        self.recipe = self.deps.generator.generate(
            self.context, n_variants or self.deps.n_variants, brief=self.brief
        )
        return self.recipe

    # -- rendering ----------------------------------------------------------

    def render_variants(self) -> dict[str, Path]:
        """Decode the RAW once, then render every variant from that array."""
        if self.recipe is None:
            raise NotRenderedError("run_analysis_and_recipe() first")

        self._raw = self.deps.decoder.decode(self.dng_path)
        self._faces = self.deps.face_detector.detect(_as_uint8(self._raw))
        self._skin_mask = build_skin_mask(self._raw.shape, self._faces) if self._faces else None

        return {
            variant["name"]: self._render(variant, suffix="preview")
            for variant in self.recipe["variants"]
        }

    def adjust_and_rerender(self, variant_name: str, instruction: str) -> Path:
        """Refine one variant in place. No re-analysis, no second RAW decode."""
        if self._raw is None:
            raise NotRenderedError("render_variants() before adjusting")

        current = self.variant(variant_name)
        scene = (self.context or {}).get("scene", "urbano")
        updated = self.deps.generator.adjust(current, instruction, scene)

        self.recipe["variants"][self._index_of(variant_name)] = updated
        return self._render(updated, suffix="adjusted")

    def finalize_for_platform(self, variant_name: str, platform: str) -> Path:
        if self._raw is None:
            raise NotRenderedError("render_variants() before finalising")
        return self._render(self.variant(variant_name), suffix=platform,
                            platform=platform)

    # -- lookups ------------------------------------------------------------

    def variant(self, name: str) -> dict:
        return self.recipe["variants"][self._index_of(name)]

    def variant_names(self) -> list[str]:
        return [v["name"] for v in (self.recipe or {}).get("variants", [])]

    def usage_summary(self) -> str:
        return self.deps.usage.summary()

    def record_usage(self) -> None:
        """Append this photo's accounting to the usage log.

        Called once the variants exist, so the line carries what the tokens
        actually bought — the count alone does not say whether it was a photo
        with a brief, or how many variants came back.
        """
        self.deps.usage.persist(
            session_id=self.session_id,
            photo=self.jpeg_path.name,
            scene=(self.context or {}).get("scene"),
            brief=self.brief,
            variants=len(self.variant_names()),
        )

    def group_counts(self) -> dict[str, int]:
        """How many variants landed in each proposal group.

        Empty when the model answered without groups, which keeps older
        recipes and test fixtures working rather than reporting zeros.
        """
        counts: dict[str, int] = {}
        for variant in (self.recipe or {}).get("variants", []):
            group = str(variant.get("group", "")).strip().lower()
            if group:
                counts[group] = counts.get(group, 0) + 1
        return counts

    # -- internals ----------------------------------------------------------

    def _index_of(self, name: str) -> int:
        for index, variant in enumerate((self.recipe or {}).get("variants", [])):
            if variant["name"] == name:
                return index
        raise UnknownVariantError(f"unknown variant {name!r}; have {self.variant_names()}")

    def _render(self, variant: dict, suffix: str, platform: str | None = None) -> Path:
        edited = apply_recipe(self._raw, variant)

        smoothing = float(variant.get("skin_smoothing", 0.0))
        if self.deps.face_smoothing_enabled and self._skin_mask is not None and smoothing > 0:
            edited = apply_skin_smoothing(edited, self._skin_mask, smoothing)

        filename = f"{self.session_id}_{slugify(variant['name'])}_{suffix}.jpg"
        return export_for_platform(
            edited,
            platform or self.deps.preview_platform,
            self._faces,
            self.deps.output_dir / filename,
            quality=self.deps.quality,
        )


def _as_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def _build_llm_adapters(usage):
    """Pick the provider pair from the environment.

    `LLM_PROVIDER=openrouter` routes both calls through OpenRouter, which is
    what the bench scripts use to compare candidate models. It is a routing
    layer, not a data controller: prompts still reach a downstream provider,
    so serving real users through it means the photos of real people pass a
    third party. Weigh that before setting it outside a bench run.

    Each stage takes its own model id, because they are different jobs with
    different budgets — see `scripts/bench_vision.py` and `bench_recipe.py`.
    """
    provider = os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()

    if provider == "openrouter":
        from openrouter import (
            DEFAULT_RECIPE_MODEL,
            DEFAULT_VISION_MODEL,
            OpenRouterRecipeGenerator,
            OpenRouterSceneClassifier,
        )
        logger.info("LLM provider: openrouter")
        return (
            OpenRouterSceneClassifier(
                model=os.environ.get("VISION_MODEL", DEFAULT_VISION_MODEL),
                usage=usage,
                reasoning=_json_env("VISION_REASONING"),
            ),
            OpenRouterRecipeGenerator(
                model=os.environ.get("RECIPE_MODEL", DEFAULT_RECIPE_MODEL),
                usage=usage,
                reasoning=_json_env("RECIPE_REASONING"),
            ),
        )

    from decision_engine.llm_orchestrator import ClaudeRecipeGenerator
    from vision.context_analyzer import ClaudeSceneClassifier
    return ClaudeSceneClassifier(usage=usage), ClaudeRecipeGenerator(usage=usage)


def _json_env(name: str) -> dict | None:
    """Read a JSON object from the environment, ignoring a malformed one.

    A broken reasoning setting must not take the bot down at startup; it falls
    back to the provider default and says so.
    """
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("%s is not valid JSON; ignoring it", name)
        return None
    return value if isinstance(value, dict) else None


def _clamp_variants(value) -> int:
    """Keep the count between what the two groups need and what Telegram shows.

    A configured value below `MIN_VARIANTS` is raised rather than honoured: the
    proposal is two groups of looks, and there is no coherent way to serve that
    with fewer. The bump is logged so it never surprises anyone reading the
    config and seeing a different number in the chat.
    """
    try:
        requested = int(value)
    except (TypeError, ValueError):
        return DEFAULT_VARIANTS

    clamped = max(MIN_VARIANTS, min(MAX_VARIANTS, requested))
    if clamped != requested:
        logger.info(
            "variant count %s adjusted to %s (min %s for two groups, max %s "
            "for a Telegram album)",
            requested, clamped, MIN_VARIANTS, MAX_VARIANTS,
        )
    return clamped


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
