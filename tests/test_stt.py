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
    # over a phone's mic in the bath, with music or splashing (3 December)
    "Sous-titrage Société Radio-Canada",
    "Al夢, Jeter, Rimmer, Dwarf, Starbug, Starbug, Tikes",
    "Dwarf, Starbug, Jnome城",
    "Lister, Lister, Lister, Lister",
])
def test_noise_is_dropped(text):
    assert hallucinated(text, HOTWORDS)


@pytest.mark.parametrize("text", [
    "Holly.",
    "Holly? Holly!",  # one name, called twice
    "Holly, what's the weather like tomorrow?",
    "Holly, is Kryten about?",
    "Thank you.",  # a real thing to say to him
    "Red Dwarf.",  # correcting him when he misheard it (3 December)
    "Lister.",  # one name, once: can be an answer
    "Kryten, Lister.",  # two names: can be an answer ("who's in tonight?")
    "Holly, Rimmer?",
    "Holly, Holly, Holly!",  # one name, however often
    "Can you tell me about Lister, Rimmer and Kryten?",  # names in a sentence
    "Didn't you say that there was only Lister and the Cat, where, how did Rimmer get there?",
    "Rimmer's a smeghead, isn't he, Holly?",
    "Rimmer, Kochanski, Cat, Red Dwarf, Starbug: I'm testing the names, Holly.",
    # said to him, with crew names in it: all dropped, his own name counting as one (the code review, 2 December)
    "Holly, where's Lister and the Cat?",
    "Holly, where's Lister and Rimmer?",
    "Holly, find Kryten and Lister.",
    "Holly, Lister or Rimmer?",
    "Holly, compare Lister, Rimmer and the Cat.",
    "Holly, listen to Lister.",
    "Holly, add milk, eggs, bread, cat food.",
    "Holly, shopping list, milk, eggs, cat food.",
    "Holly, Lister, Rimmer, Kryten, who's best?",
    # and the same while he's awake, no name needed
    "Where's Lister and the Cat?",
    "Compare Lister, Rimmer and the Cat.",
    "Lister, Rimmer, Kryten, who's best?",
    "Add milk, eggs, bread, cat food and biscuits.",
    "Listen to Lister and Rimmer.",
])
def test_speech_is_kept(text):
    assert not hallucinated(text, HOTWORDS)


def test_with_no_hotwords_only_the_stock_lines_go():
    assert not hallucinated("Holly, Kryten, Lister", "")
    assert hallucinated("Thanks for watching", "")
