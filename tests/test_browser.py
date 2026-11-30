"""Browser control's deterministic parts (app/browser.py): URLs, scrolling, the pick question
and reading its answer. The real pages it's measured on are in tests/data/browser."""

import json
from pathlib import Path

import pytest

from app import browser

PAGES = Path(__file__).parent / "data" / "browser"


def page(name: str) -> list[dict]:
    return json.loads((PAGES / f"{name}.json").read_text(encoding="utf-8"))["items"]


def test_a_search_is_a_url():
    assert browser.search_url("tom scott rollercoaster") == \
        "https://www.youtube.com/results?search_query=tom+scott+rollercoaster"
    assert browser.channel_search_url("Scott Manley").endswith("&sp=EgIQAg%253D%253D")


@pytest.mark.parametrize("said, pixels", [
    ("scroll down a bit", 600), ("a bit more", 600), ("scroll down a lot", 1600),
    ("scroll up", -600), ("go back up a lot", -1600),
])
def test_scrolling(said, pixels):
    assert browser.scroll_pixels(said) == pixels


@pytest.mark.parametrize("text, index", [
    ("3", 2), ("3.", 2), (" 12 ", 11), ("NONE", None), ("None of them", None), ("31", None), ("", None),
])
def test_reading_the_pick(text, index):
    assert browser.parse_pick(text, 30) == index


def test_the_pick_sees_every_video_numbered_in_order():
    items = page("scott_manley_videos")
    asked = browser.pick_input("the telescope one", items)
    assert 'They said: "the telescope one"' in asked
    assert "2. 16:05 Bizarre Physics Explains Why This Telescope Collapsed" in asked
    assert f"{len(items)}. " in asked and "Now playing" not in asked


def test_no_videos_no_question():
    class NoLm:
        def ask(self, *a, **k):
            raise AssertionError("asked with nothing on screen")

    assert browser.pick(NoLm(), None, "the telescope one", []) is None
