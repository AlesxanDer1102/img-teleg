"""Deciding what a typed message means: adjust the colour, or export a size.

The plan promised both — "escribi un ajuste (ej: 'mas calida') o pedi una
plataforma (ej: 'para instagram story')" — but only the adjust path was wired,
so a platform request was sent to the colour-recipe model. That is not merely
the wrong operation: asking a colour adjuster to "make it instagram format" is
an incoherent request, and the model burns its whole token budget deliberating
over it.

Pure string logic, no Telegram types, so the routing rules are testable.
"""
import unicodedata
from dataclasses import dataclass

from pipeline.export import PLATFORM_PRESETS

# Words that mark a message as being about *where the photo goes* rather than
# about how it should look.
_PLATFORM_WORDS = {
    "instagram": "instagram",
    "insta": "instagram",
    "ig": "instagram",
    "tiktok": "tiktok",
    "tik": "tiktok",
    "original": "original",
    "completa": "original",
    "full": "original",
    "maxima": "original",
    "hd": "original",
}

# Words that pick one preset within a family.
_SHAPE_WORDS = {
    "story": "story",
    "stories": "story",
    "historia": "story",
    "historias": "story",
    "vertical": "story",
    "feed": "feed",
    "post": "feed",
    "publicacion": "feed",
    # "retrato" reads as the 3:4 crop rather than the 4:5 one: Instagram calls
    # that shape portrait, and it is the crop the app itself now defaults to.
    "retrato": "portrait",
    "portrait": "portrait",
    "square": "square",
    "cuadrado": "square",
    "cuadrada": "square",
}


@dataclass(frozen=True)
class PlatformRequest:
    """A typed message understood as an export request.

    `platform` is None when the family is clear but the size is not — "dame
    para instagram" could mean three different crops, so the caller should ask
    rather than guess.
    """

    family: str
    platform: str | None
    options: tuple[str, ...]


def normalise(text: str) -> list[str]:
    """Lowercase, strip accents, split on anything that is not a letter/digit."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return [w for w in "".join(
        c if c.isalnum() else " " for c in folded.lower()
    ).split() if w]


def detect_platform(text: str) -> PlatformRequest | None:
    """Read a typed message as an export request, or None if it is an edit."""
    words = normalise(text)
    if not words:
        return None

    family = next((_PLATFORM_WORDS[w] for w in words if w in _PLATFORM_WORDS), None)
    if family is None:
        return None

    options = tuple(sorted(
        name for name in PLATFORM_PRESETS if name.split("_")[0] == family
    ))
    if not options:
        return None

    if len(options) == 1:
        return PlatformRequest(family, options[0], options)

    shape = next((_SHAPE_WORDS[w] for w in words if w in _SHAPE_WORDS), None)
    exact = f"{family}_{shape}" if shape else None
    if exact in options:
        return PlatformRequest(family, exact, options)

    return PlatformRequest(family, None, options)
