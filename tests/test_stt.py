"""What Whisper writes for noise, dropped before Holly hears it (app/stt.py)."""

import pytest

from app.stt import hallucinated

HOTWORDS = "Holly, Kryten, Lister, Rimmer, Kochanski, Cat, Red Dwarf, Starbug"  # holly.toml's


@pytest.mark.parametrize("text", [
    "",
    "Thanks for watching!",
    "you",
    # the names he's told to expect, reeled off over a scrap of echo-cancelled audio (30 November)
    "Holly, Kryten, Lister",
    "Rimmer, Kochanski, Cat, Red Dwarf, Starbug, Starbug, Starbug.",
    "Rimmer, Starbug, Starbug, Starbug",
])
def test_noise_is_dropped(text):
    assert hallucinated(text, HOTWORDS)


@pytest.mark.parametrize("text", [
    "Holly.",
    "Holly? Holly!",  # one name, called twice
    "Holly, what's the weather like tomorrow?",
    "Holly, is Kryten about?",
    "Thank you.",  # a real thing to say to him
    "Red Dwarf.",
    "Kryten, Lister.",  # two names: can be an answer ("who's in tonight?")
    "Holly, Rimmer?",
    "Holly, Holly, Holly!",  # one name, however often
])
def test_speech_is_kept(text):
    assert not hallucinated(text, HOTWORDS)


def test_with_no_hotwords_only_the_stock_lines_go():
    assert not hallucinated("Holly, Kryten, Lister", "")
    assert hallucinated("Thanks for watching", "")
