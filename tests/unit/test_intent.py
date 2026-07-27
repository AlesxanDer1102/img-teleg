"""Telling an export request apart from a colour adjustment."""
import pytest

from bot.intent import detect_platform


@pytest.mark.parametrize("text, expected", [
    ("para instagram story", "instagram_story"),
    ("pasalo a instagram feed", "instagram_feed"),
    ("dame el cuadrado de instagram", "instagram_square"),
    ("lo quiero para historias de instagram", "instagram_story"),
    ("para tiktok", "tiktok"),
    ("subilo a TikTok", "tiktok"),
    ("un retrato para instagram", "instagram_portrait"),
])
def test_a_named_format_resolves_to_one_preset(text, expected):
    request = detect_platform(text)
    assert request is not None and request.platform == expected


@pytest.mark.parametrize("text", [
    "dame para instagram",   # the message that crashed the bot
    "esto va a insta",
    "para IG",
])
def test_an_ambiguous_family_asks_instead_of_guessing(text):
    """Four instagram crops exist; picking one silently would be wrong."""
    request = detect_platform(text)
    assert request is not None
    assert request.platform is None
    assert request.family == "instagram"
    assert set(request.options) == {
        "instagram_feed", "instagram_portrait", "instagram_square",
        "instagram_story",
    }


@pytest.mark.parametrize("text", [
    "mas calida",
    "subile un poco el contraste",
    "menos saturacion en los verdes",
    "",
    "   ",
])
def test_an_edit_instruction_is_left_for_the_recipe_model(text):
    assert detect_platform(text) is None


def test_accents_and_case_do_not_change_the_result():
    assert detect_platform("PARA INSTAGRAM HISTÓRIAS").platform == "instagram_story"
    assert detect_platform("publicación de instagram").platform == "instagram_feed"


def test_a_colour_word_next_to_a_platform_still_exports():
    """Mixed intent resolves to the export; the adjustment can follow after."""
    assert detect_platform("mas calida para instagram story").platform == "instagram_story"
