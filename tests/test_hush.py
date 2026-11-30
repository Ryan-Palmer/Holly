"""Pausing what's playing while you talk to Holly, and carrying on as he nods off (app/hush.py)."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from app.hush import MEDIA_TIMEOUT_S, BrowserSource, Hush


class Player:
    def __init__(self, playing=True, broken=False):
        self.is_playing, self.broken, self.log = playing, broken, []

    def playing(self):
        if self.broken:
            raise ConnectionError("gone")
        return self.is_playing

    def pause(self):
        self.log.append("pause")
        self.is_playing = False

    def resume(self):
        self.log.append("resume")
        self.is_playing = True


def test_what_was_playing_is_paused_and_carries_on_after():
    video, music = Player(), Player(playing=False)
    hush = Hush({"browser": video, "spotify": music})
    assert hush.pause() == ["browser"]  # Spotify wasn't playing: left alone
    assert hush.holding() and not video.is_playing
    assert hush.resume() == ["browser"]
    assert video.is_playing and music.log == [] and not hush.holding()


def test_paused_twice_its_still_his_to_resume():
    """His name again while it's paused: it was playing before he paused it, so it's still his."""
    video = Player()
    hush = Hush({"browser": video})
    hush.pause()
    assert hush.pause() == []
    assert hush.resume() == ["browser"] and video.log == ["pause", "resume"]


def test_what_you_paused_yourself_isnt_resumed():
    video = Player(playing=False)
    hush = Hush({"browser": video})
    assert hush.pause() == [] and not hush.holding()
    assert hush.resume() == [] and video.log == []


@pytest.mark.parametrize("args, resumed", [
    ({"request": "make it full screen"}, True),
    ({"action": "volume", "query": "up"}, True),
    ({"action": "now_playing"}, True),
    ({"request": "pause it"}, False),
    ({"request": "stop the video"}, False),
    ({"action": "pause"}, False),
    ({"request": "play the next episode"}, False),
    ({"action": "play", "query": "Talking Heads"}, False),
])
def test_asked_to_work_it_he_hands_it_back_first(args, resumed):
    """Before its tool runs: resumed for a request that wants it playing; left as it is for one that
    pauses it or starts something else. Either way it's no longer his to resume."""
    video = Player()
    hush = Hush({"browser": video})
    hush.pause()
    assert hush.give_back("browser", args) is resumed
    assert video.is_playing is resumed and not hush.holding()
    assert hush.resume() == []


def test_handing_back_what_he_didnt_pause_does_nothing():
    video = Player(playing=False)
    hush = Hush({"browser": video})
    assert hush.give_back("browser", {"request": "make it full screen"}) is False
    assert video.log == []


def test_a_source_that_fails_is_skipped(capsys):
    video, music = Player(broken=True), Player()
    hush = Hush({"browser": video, "spotify": music})
    assert hush.pause() == ["spotify"]
    assert "couldn't pause browser" in capsys.readouterr().out


def test_the_browser_isnt_asked_while_the_extension_is_away():
    """Not connected, asking would wait out the link's 20 s timeout."""
    away = SimpleNamespace(connected=threading.Event(),
                           ask=lambda *a, **k: pytest.fail("asked a link with nothing on it"))
    assert BrowserSource(None, away).playing() is False
    asked = []
    here = SimpleNamespace(connected=threading.Event(),
                           ask=lambda op, **k: asked.append((op, k)) or {"found": True, "playing": True})
    here.connected.set()
    assert BrowserSource(None, here).playing()
    # briefly: not the link's 20 s for page loads, which a busy tab would make the tool call wait out
    assert asked == [("media", {"timeout": MEDIA_TIMEOUT_S})] and MEDIA_TIMEOUT_S <= 2


def test_a_slow_pause_doesnt_hold_up_the_tool(monkeypatch):
    """Spotify's web request can take seconds: the tool goes ahead after HAND_BACK_WAIT_S."""
    import time
    from app import listen

    monkeypatch.setattr(listen, "HAND_BACK_WAIT_S", 0.1)

    class Slow(Player):
        def playing(self):
            time.sleep(1.0)
            return True

    async def go():
        holly = _holly(Hush({"spotify": Slow()}), awake_until=float("inf"))
        holly._hush_now()
        t = time.perf_counter()
        await holly._hand_back("spotify", {"action": "volume", "query": "up"})
        assert time.perf_counter() - t < 0.6
        await holly._hushing
    asyncio.run(go())


def _holly(hush, awake_until):
    from app import listen

    holly = listen.ListeningHolly.__new__(listen.ListeningHolly)
    holly.hush, holly._hushing, holly.awake_until = hush, None, awake_until
    return holly


def test_he_resumes_only_once_hes_nodded_off():
    async def go():
        video = Player()
        hush = Hush({"browser": video})
        holly = _holly(hush, awake_until=float("inf"))  # awake
        holly._hush_now()
        await holly._hushing
        assert not video.is_playing
        holly._maybe_resume()
        assert holly._hushing.done() and not video.is_playing  # still awake: still paused
        holly.awake_until = 0.0  # asleep
        holly._maybe_resume()
        await holly._hushing
        assert video.is_playing
    asyncio.run(go())


def test_a_tool_waits_for_the_pause_then_gets_it_back():
    async def go():
        video = Player()
        holly = _holly(Hush({"browser": video}), awake_until=float("inf"))
        holly._hush_now()  # still under way when the tool comes
        await holly._hand_back("browser", {"request": "make it full screen"})
        assert video.log == ["pause", "resume"] and not holly.hush.holding()
        await holly._hand_back("search", {"query": "weather"})  # not one of his: nothing
        assert video.log == ["pause", "resume"]
    asyncio.run(go())


def test_he_pauses_what_he_has_tools_for():
    from app import listen
    from app.tools import Toolbox

    def holly(browser_link, spotify, names):
        h = listen.ListeningHolly.__new__(listen.ListeningHolly)
        h.browser_link, h.spotify = browser_link, spotify
        h.toolbox = Toolbox([SimpleNamespace(name=n, backend="backend") for n in names], 3)
        return h
    both = holly(SimpleNamespace(connected=threading.Event()), object(), ["browser", "spotify"])
    hush = both._make_hush()
    assert set(hush.sources) == {"browser", "spotify"} and both.toolbox.before == both._hand_back
    assert holly(None, None, ["search"])._make_hush() is None  # nothing to pause: no hush
    assert set(holly(None, object(), ["spotify"])._make_hush().sources) == {"spotify"}


def test_the_toolbox_hands_back_before_the_tool_runs():
    from app.tools import Toolbox

    order = []

    class Fake:
        name, schema, rules, local = "browser", {}, "", True

        async def run(self, args, turn):
            order.append(("run", args))
            return "done"

    async def before(name, args):
        order.append(("before", name, args))

    box = Toolbox([Fake()], max_lookups=3)
    box.before = before
    asyncio.run(box.run({"name": "browser", "arguments": '{"request": "pause it"}'}, None, 0))
    assert order == [("before", "browser", {"request": "pause it"}), ("run", {"request": "pause it"})]
