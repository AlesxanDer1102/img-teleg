"""Choosing which looks to offer the recipe model for a given photo.

Sending all 24 looks on every call costs tokens and dilutes the choice: the
model reads a long menu where most entries do not belong to the scene. Scoring
them against the analysed context first means the shortlist is already relevant,
so the model spends its judgement on *which of these fits best* rather than on
filtering out the obviously wrong ones.

The scoring is deterministic and testable; the aesthetic judgement stays with
the model, where it belongs.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

CATALOG_PATH = Path(__file__).resolve().parent.parent / "config" / "style_catalog.yaml"

SCENE_WEIGHT = 2      # matching the subject matters more than matching the light
LIGHTING_WEIGHT = 1
DEFAULT_SHORTLIST = 12


@dataclass(frozen=True)
class Look:
    name: str
    description: str
    scenes: frozenset[str]
    lightings: frozenset[str]
    trending: bool = False

    @property
    def universal(self) -> bool:
        """A look with no affinities suits anything and is always eligible."""
        return not self.scenes and not self.lightings

    def score(self, scene: str | None, lighting: str | None) -> int:
        total = 0
        if scene and scene in self.scenes:
            total += SCENE_WEIGHT
        if lighting and lighting in self.lightings:
            total += LIGHTING_WEIGHT
        return total


@lru_cache(maxsize=1)
def load_catalog(path: str | None = None) -> tuple[Look, ...]:
    """Read the catalog once and keep it; the file does not change at runtime."""
    source = Path(path) if path else CATALOG_PATH
    data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}

    looks = []
    for entry in data.get("looks", []):
        suits = entry.get("suits") or {}
        looks.append(Look(
            name=str(entry["name"]),
            description=" ".join(str(entry.get("description", "")).split()),
            scenes=frozenset(suits.get("scene") or ()),
            lightings=frozenset(suits.get("lighting") or ()),
            trending=bool(entry.get("trending", False)),
        ))
    return tuple(looks)


def trending_shortlist(context: dict, limit: int = DEFAULT_SHORTLIST,
                       catalog: tuple[Look, ...] | None = None) -> list[Look]:
    """Currently popular looks, best scene fit first.

    Separate from `shortlist` because the two groups answer different
    questions. Group 1 asks "what suits this photo"; group 2 asks "what are
    people posting". Ranking trends by scene fit keeps the answer usable
    without letting the scene veto a trend outright — a look that fits nothing
    in particular still belongs on the trend list.
    """
    looks = catalog if catalog is not None else load_catalog()
    trending = tuple(look for look in looks if look.trending)
    if not trending:
        return []

    scene, lighting = context.get("scene"), context.get("lighting")
    ranked = sorted(
        enumerate(trending),
        key=lambda pair: (-pair[1].score(scene, lighting), pair[0]),
    )
    return [look for _, look in ranked][:limit]


def shortlist(context: dict, limit: int = DEFAULT_SHORTLIST,
              catalog: tuple[Look, ...] | None = None) -> list[Look]:
    """The looks worth offering for this photo, best fit first.

    Universal looks stay in the running whatever the scene, so a shortlist is
    never empty and always contains a neutral option to depart from.
    """
    looks = catalog if catalog is not None else load_catalog()
    scene = context.get("scene")
    lighting = context.get("lighting")

    # `-index` keeps catalog order stable among equal scores, so the same photo
    # always gets the same shortlist.
    ranked = sorted(
        enumerate(looks),
        key=lambda pair: (-pair[1].score(scene, lighting), pair[0]),
    )

    chosen = [look for _, look in ranked if look.score(scene, lighting) > 0]
    universals = [look for _, look in ranked if look.universal]

    for look in universals:
        if look not in chosen:
            chosen.append(look)

    if len(chosen) < limit:
        for _, look in ranked:
            if look not in chosen:
                chosen.append(look)
            if len(chosen) >= limit:
                break

    return chosen[:limit]


def as_prompt_lines(looks: list[Look]) -> str:
    return "\n".join(f"- {look.name}: {look.description}" for look in looks)
