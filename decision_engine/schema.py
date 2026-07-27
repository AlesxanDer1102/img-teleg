"""Validation and clamping of edit parameters against recipe_ranges.yaml.

This is the safety layer between a language model and your photographs. No
number reaches the pixel pipeline without passing through here.
"""
import math
from functools import lru_cache
from pathlib import Path

import yaml

from pipeline.hsl import normalise_hsl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RANGES_PATH = PROJECT_ROOT / "config" / "recipe_ranges.yaml"

# Value of each parameter that leaves the image untouched. Used when the model
# omits a field or returns something that is not a number.
NEUTRAL_DEFAULTS: dict[str, float] = {
    "exposure": 0.0,
    "contrast": 0.0,
    "highlights": 0.0,
    "shadows": 0.0,
    "white_balance_kelvin": 5500,
    "saturation": 0.0,
    "vibrance": 0.0,
    "clarity": 0.0,
    "skin_smoothing": 0.0,
    "vignette": 0.0,
    "grain": 0.0,
    "fade": 0.0,
    "split_tone_shadows": 0.0,
    "split_tone_highlights": 0.0,
    "tint": 0.0,
    "blacks": 0.0,
    "whites": 0.0,
    "glow": 0.0,
    "dehaze": 0.0,
}

INTEGER_PARAMS = frozenset({"white_balance_kelvin"})


class RecipeValidator:
    """Clamps variants against a global range table plus per-scene overrides."""

    def __init__(self, ranges: dict):
        self._global = ranges.get("global", {})
        self._by_scene = ranges.get("by_scene", {})
        self.variant_count_default = int(ranges.get("variant_count_default", 3))

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "RecipeValidator":
        path = Path(path) if path else DEFAULT_RANGES_PATH
        with open(path, "r", encoding="utf-8") as handle:
            return cls(yaml.safe_load(handle))

    def range_for(self, param: str, scene: str) -> tuple[float, float]:
        """Scene-specific range if the scene declares one, else the global one."""
        scene_ranges = self._by_scene.get(scene, {})
        low, high = scene_ranges.get(param) or self._global.get(param, (-math.inf, math.inf))
        return float(low), float(high)

    def validate_variant(self, variant: dict, scene: str) -> dict:
        """Return a copy with every known parameter present and in range.

        Unknown keys (`name`, `rationale`, anything the model invents) are
        preserved untouched — they never reach the pixel math.
        """
        validated = dict(variant)

        for param, neutral in NEUTRAL_DEFAULTS.items():
            low, high = self.range_for(param, scene)
            value = _as_number(validated.get(param, neutral), fallback=neutral)
            value = _clamp(value, low, high)
            validated[param] = int(round(value)) if param in INTEGER_PARAMS else value

        # `hsl` is nested and sparse, so it cannot go through the flat loop.
        # Normalising here means the pixel stage always receives a dict it can
        # trust, whatever the model wrote — including nothing at all.
        hsl = normalise_hsl(variant.get("hsl"))
        if hsl:
            validated["hsl"] = hsl
        else:
            validated.pop("hsl", None)

        return validated

    def validate_recipe(self, recipe: dict, scene: str) -> dict:
        validated = dict(recipe)
        validated["variants"] = [
            self.validate_variant(variant, scene)
            for variant in recipe.get("variants", [])
        ]
        return validated


@lru_cache(maxsize=1)
def default_validator() -> RecipeValidator:
    """Cached validator built from the packaged range table.

    Loaded lazily and via an absolute path, so importing this module never
    depends on the current working directory.
    """
    return RecipeValidator.from_yaml()


def validate_variant(variant: dict, scene: str) -> dict:
    return default_validator().validate_variant(variant, scene)


def validate_recipe(recipe: dict, scene: str) -> dict:
    return default_validator().validate_recipe(recipe, scene)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _as_number(value, fallback: float) -> float:
    """Coerce to float, falling back on strings, None, NaN and infinities."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    if not math.isfinite(number):
        return float(fallback)
    return number
