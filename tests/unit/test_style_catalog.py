"""Shortlisting looks: deterministic filtering, aesthetic choice left to the model."""
import pytest

from decision_engine.style_catalog import (
    Look,
    as_prompt_lines,
    load_catalog,
    shortlist,
)


def _look(name, scenes=(), lightings=()):
    return Look(name=name, description=f"{name} desc",
                scenes=frozenset(scenes), lightings=frozenset(lightings))


CATALOG = (
    _look("fiel"),                                          # universal
    _look("retrato_calido", scenes=["retrato"]),
    _look("paisaje_nitido", scenes=["paisaje"]),
    _look("nocturno", scenes=["nocturna"], lightings=["nocturna"]),
    _look("contraluz", lightings=["contraluz"]),
    _look("sepia"),                                         # universal
)


def test_the_shipped_catalog_loads_and_is_substantial():
    looks = load_catalog()
    assert len(looks) >= 20
    assert all(look.name and look.description for look in looks)
    assert len({look.name for look in looks}) == len(looks), "duplicate look names"


def test_a_scene_match_outranks_a_lighting_match():
    """The subject constrains the look more than the light does."""
    picked = shortlist({"scene": "nocturna", "lighting": "contraluz"},
                       limit=2, catalog=CATALOG)

    assert [look.name for look in picked] == ["nocturno", "contraluz"]


def test_universal_looks_are_always_eligible():
    picked = shortlist({"scene": "producto", "lighting": "interior"},
                       limit=6, catalog=CATALOG)
    names = [look.name for look in picked]

    # Nothing in CATALOG suits 'producto', so the neutral options carry it.
    assert "fiel" in names and "sepia" in names


def test_a_shortlist_is_never_empty_even_for_an_unknown_scene():
    picked = shortlist({"scene": "submarino", "lighting": "aurora"},
                       limit=3, catalog=CATALOG)
    assert len(picked) == 3


def test_a_missing_context_does_not_crash():
    assert shortlist({}, limit=3, catalog=CATALOG)


def test_the_limit_is_respected():
    assert len(shortlist({"scene": "retrato"}, limit=2, catalog=CATALOG)) == 2


def test_the_same_photo_always_gets_the_same_shortlist():
    """Ties break on catalog order, so results are reproducible."""
    context = {"scene": "retrato", "lighting": "interior"}
    first = shortlist(context, limit=5, catalog=CATALOG)
    second = shortlist(context, limit=5, catalog=CATALOG)

    assert [look.name for look in first] == [look.name for look in second]


def test_no_look_is_offered_twice():
    picked = shortlist({"scene": "retrato", "lighting": "contraluz"},
                       limit=6, catalog=CATALOG)
    names = [look.name for look in picked]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("scene", [
    "retrato", "paisaje", "urbano", "producto", "comida", "evento", "macro", "nocturna",
])
def test_every_known_scene_gets_a_usable_shortlist(scene):
    """The catalog must cover every label the vision model can return."""
    picked = shortlist({"scene": scene}, limit=8)
    assert len(picked) == 8


def test_prompt_lines_are_one_per_look():
    lines = as_prompt_lines(list(CATALOG)).splitlines()
    assert len(lines) == len(CATALOG)
    assert lines[0].startswith("- fiel:")
