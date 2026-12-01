"""The evals' Spotify (app/canned_spotify.py): given to a Holly built without it, he's as one
built with it, and it answers in the real tool's words, keeping what's playing."""

import dataclasses

from app import canned_spotify, spotify
from conftest import FakeLm


def test_installed_he_is_as_if_built_with_it(make_holly, cfg, monkeypatch):
    holly = make_holly(FakeLm())
    canned = canned_spotify.install(holly)
    monkeypatch.setattr(spotify, "available", lambda: True)
    monkeypatch.setattr(spotify, "Spotify", lambda c: canned_spotify.CannedSpotify())
    built = make_holly(FakeLm(), cfg=dataclasses.replace(cfg, spotify=dataclasses.replace(cfg.spotify, enabled=True)))
    assert [t.name for t in holly.toolbox.tools] == [t.name for t in built.toolbox.tools]
    assert holly.tools == built.tools and holly.background.tools == holly.tools
    assert holly.convo.system_prompt == built.convo.system_prompt and "Music (Spotify)" in holly.convo.system_prompt
    assert holly.toolbox.by_name["spotify"].spotify is canned


def test_it_keeps_what_is_playing():
    s = canned_spotify.CannedSpotify()
    assert s.handle({"action": "pause"}) == "Not done: nothing is playing on Spotify."
    assert s.handle({"action": "play", "query": "Talking Heads"}) == "Playing Talking Heads on this PC."
    assert s.handle({"action": "volume", "query": "down"}) == "Volume 50% -> 40%."
    assert s.handle({"action": "pause"}) == "Paused." and not s.playing
    assert s.handle({"action": "volume", "query": "a bit"}).startswith("Not done")
