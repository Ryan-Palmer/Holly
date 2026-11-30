"""The Spotify tool's volume, against a stand-in for Spotify's API."""

from types import SimpleNamespace

import pytest

from app.spotify import TOOL, Spotify


class FakeApi:
    def __init__(self, level):
        self.level = level

    def current_playback(self):
        return {"device": {"name": "Speaker", "volume_percent": self.level}}

    def volume(self, level):
        self.level = level


def spotify(level=50):
    s = Spotify(SimpleNamespace(volume_step=10))
    s._sp = FakeApi(level)
    return s


@pytest.mark.parametrize("args, level", [
    ({"query": "up"}, 60),  # as he called it on 30 November: refused, every time
    ({"query": "down"}, 40),
    ({"query": "70"}, 70),
    ({"query": "60%"}, 60),
    ({"volume": "80"}, 80),  # the old field, still read
])
def test_the_volume_is_read_from_the_query(args, level):
    s = spotify()
    assert "->" in s.handle({"action": "volume", **args})
    assert s.sp.level == level


def test_the_schema_puts_the_level_in_the_query():
    props = TOOL["function"]["parameters"]["properties"]
    assert "volume" not in props  # one place for it, where he puts it anyway
    assert "For volume" in props["query"]["description"]


def test_a_refused_volume_says_it_didnt_change():
    """Worded as a hint ("needs a number..."), he told the crew it was done."""
    s = spotify()
    said = s.handle({"action": "volume", "query": "a bit"})
    assert said.startswith("Not done") and "didn't change" in said
    assert s.sp.level == 50
