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
    # near silence, a name misspelt or a scrap in front: all got through (28 November - 1 December)
    "Rimmer, Kochanski, Cat, Red Dwarf, Starbuck",
    "Lister, Rimmer, Holley",
    "T-Rimmer, Kochanski, Cat, Red Dwarf, Starbug, Starbug, Starbug",
    "K-series, Rimmer, Kochanski, Cat, Red Dwarf, Starbuck.",
    "Rimmer, Kochanski, Cat, Red Dwarfs",
    "and Lister, Rimmer, Kochanski, Cat, Red Dwarf",
    "Jester, Rimmer, and Lister, Rimmer, and Lister",
    "Trimor, Facebook, Internet, Rimmer, Kochanski, Netanyah, Vienskip",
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
    "Can you tell me about Lister, Rimmer and Kryten?",  # names in a sentence
    "Didn't you say that there was only Lister and the Cat, where, how did Rimmer get there?",
    "Rimmer's a smeghead, isn't he, Holly?",
    "Rimmer, Kochanski, Cat, Red Dwarf, Starbug: I'm testing the names, Holly.",
])
def test_speech_is_kept(text):
    assert not hallucinated(text, HOTWORDS)


def test_with_no_hotwords_only_the_stock_lines_go():
    assert not hallucinated("Holly, Kryten, Lister", "")
    assert hallucinated("Thanks for watching", "")
