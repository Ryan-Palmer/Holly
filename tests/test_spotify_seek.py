"""Back or on within the song playing (spotify seek): "skip forward a minute" and "fast forward the
music by 30 seconds" were heard right over the stream, and he said "I can't skip time" (4 December)."""

from types import SimpleNamespace

import pytest

from app import spotify as sp
from app.canned_spotify import CannedSpotify


@pytest.mark.parametrize("query, said, seconds", [
    ("60", None, 60), ("-30", None, -30), ("+45", None, 45), ("30s", None, 30),
    ("back 20 seconds", None, -20), ("forward a minute", None, 60),
    ("", "Fast forward the music by 30 seconds, please.", 30),
    ("", "Can you skip forward a minute please?", 60),
    ("soon", None, None), ("", "skip to the next song", None), ("0", None, None),
])
def test_how_far(query, said, seconds):
    assert sp.seek_seconds(query, said) == seconds


def test_never_before_the_start_nor_into_the_last_second():
    assert sp.seek_to(10_000, 200_000, -30) == 0
    assert sp.seek_to(190_000, 200_000, 60) == 199_000
    assert sp.seek_to(60_000, 200_000, 30) == 90_000


class FakeSp:
    def __init__(self, now):
        self.now, self.sought = now, []

    def current_playback(self, additional_types=None):
        return self.now

    def seek_track(self, position_ms):
        self.sought.append(position_ms)


def spotify(now):
    s = sp.Spotify.__new__(sp.Spotify)
    s._sp, s._starting = FakeSp(now), None
    return s


SONG = {"name": "Sweet Lullaby", "artists": [{"name": "Deep Forest"}], "duration_ms": 240_000, "type": "track"}


def test_it_moves_the_song_playing():
    s = spotify({"device": {"name": "PC"}, "item": SONG, "progress_ms": 30_000, "is_playing": True})
    out = s.handle({"action": "seek", "query": "60"})
    assert s.sp.sought == [90_000] and out.startswith("Moved on 60 s") and f"{sp._mmss(30_000)} -> {sp._mmss(90_000)} of {sp._mmss(240_000)}" in out


def test_with_nothing_playing_its_not_done():
    s = spotify(None)
    assert s.handle({"action": "seek", "query": "60"}).startswith("Not done: nothing is playing")
    assert s.sp.sought == []


def test_without_how_far_it_asks_for_seconds():
    s = spotify({"device": {"name": "PC"}, "item": SONG, "progress_ms": 0, "is_playing": True})
    assert s.handle({"action": "seek", "query": "a bit later"}).startswith("Not done: it needs how far")


def test_premium_refused_is_said_so():
    import spotipy

    s = spotify({"device": {"name": "PC"}, "item": SONG, "progress_ms": 0, "is_playing": True})

    def refuse(position_ms):
        raise spotipy.SpotifyException(403, -1, "Player command failed: Premium required")
    s.sp.seek_track = refuse
    assert s.handle({"action": "seek", "query": "30"}) == "Not done: Spotify says that needs Premium."


def test_the_tool_passes_the_crews_words_on():
    import asyncio

    canned = CannedSpotify()
    canned.handle({"action": "play", "query": "Deep Forest"})
    tool = sp.SpotifyTool(canned)
    turn = SimpleNamespace(user="Holly, can you skip forward a minute please?", filler=lambda *_: None)
    out = asyncio.run(tool.run({"action": "seek", "query": "forward"}, turn))
    assert canned.moved == [60] and out.startswith("Moved on 60 s")
