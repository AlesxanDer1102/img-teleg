"""Catching variants that would look identical in a thumbnail."""
from decision_engine.diversity import (
    MIN_DISTANCE,
    distance,
    drop_near_duplicates,
)

FAITHFUL = {
    "name": "fiel", "exposure": 0.05, "contrast": 0.10, "saturation": 0.05,
    "fade": 0.05, "split_tone_shadows": 0.0, "split_tone_highlights": 0.0,
    "white_balance_kelvin": 5600,
}
CINEMA = {
    "name": "cine", "exposure": 0.0, "contrast": 0.35, "saturation": 0.10,
    "fade": 0.05, "split_tone_shadows": -0.35, "split_tone_highlights": 0.40,
    "white_balance_kelvin": 5200,
}
MONO = {
    "name": "mono", "exposure": 0.0, "contrast": 0.40, "saturation": -0.40,
    "fade": 0.0, "split_tone_shadows": 0.0, "split_tone_highlights": 0.0,
    "grain": 0.25, "white_balance_kelvin": 5500,
}


def test_a_variant_is_identical_to_itself():
    assert distance(FAITHFUL, FAITHFUL) == 0.0


def test_genuinely_different_looks_clear_the_threshold():
    """These three are the kind of spread the prompt asks for."""
    assert distance(FAITHFUL, CINEMA) > MIN_DISTANCE
    assert distance(FAITHFUL, MONO) > MIN_DISTANCE
    assert distance(CINEMA, MONO) > MIN_DISTANCE


def test_a_renamed_copy_does_not_count_as_variety():
    twin = dict(FAITHFUL, name="fiel_2")
    assert distance(FAITHFUL, twin) < MIN_DISTANCE
    assert len(drop_near_duplicates([FAITHFUL, twin])) == 1


def test_a_cosmetic_nudge_does_not_count_either():
    """The failure mode the prompt warns about: same look, different numbers."""
    nudged = dict(FAITHFUL, name="fiel_b", exposure=0.06, contrast=0.11)
    assert len(drop_near_duplicates([FAITHFUL, nudged])) == 1


def test_the_first_of_a_colliding_pair_survives():
    """The model orders by confidence, so the earlier one is the keeper."""
    twin = dict(FAITHFUL, name="copia")
    kept = drop_near_duplicates([FAITHFUL, twin, CINEMA])

    assert [v["name"] for v in kept] == ["fiel", "cine"]


def test_a_diverse_set_passes_through_untouched():
    kept = drop_near_duplicates([FAITHFUL, CINEMA, MONO])
    assert [v["name"] for v in kept] == ["fiel", "cine", "mono"]


def test_missing_fields_are_treated_as_neutral():
    """Older recipes without the film keys must still be comparable."""
    bare = {"name": "viejo", "contrast": 0.35, "split_tone_shadows": -0.35,
            "split_tone_highlights": 0.40, "white_balance_kelvin": 5200,
            "saturation": 0.10}
    assert distance(bare, CINEMA) < MIN_DISTANCE


def test_an_empty_list_is_handled():
    assert drop_near_duplicates([]) == []


def test_white_balance_alone_can_separate_two_looks():
    """A 2000 K swing is a visible colour shift, not a rounding difference."""
    warm = dict(FAITHFUL, name="calida", white_balance_kelvin=7600)
    assert distance(FAITHFUL, warm) > 0.0
    assert len(drop_near_duplicates([FAITHFUL, warm], min_distance=0.01)) == 2
