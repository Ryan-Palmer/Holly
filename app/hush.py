"""Pausing what's playing while you talk to Holly: the video in Chrome, Spotify. When someone says his
name, whatever is playing is paused; when he nods off again (listen.awake_s after his last word),
what he paused carries on. Asked to do something with it meanwhile, he hands it back first (see
give_back): "Holly, pause the video" leaves it paused, and "make it full screen" playing.

Each source is anything with playing(), pause() and resume(), kept under the name of the tool that
works it. They're called on a worker thread (Spotify is a web request); one failing (the extension
not connected, Spotify gone) is noted and skipped.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

from .console import DIM, RESET, YELLOW

# A request to a source's tool that leaves it paused, or starts something else, by itself: what he
# paused isn't resumed first (Spotify's action, or the words asked of the browser).
MEDIA_TIMEOUT_S = 2.0  # for the browser to say whether its video is playing
GIVE_BACK_WAIT_S = 0.2  # for a pause still under way, before a tool goes ahead without handing back
LEAVE = re.compile(r"\b(pause|stop|play|next|previous|watch|open|put on|close)\b", re.I)
# A question about what's on ("what does the top comment say?", "what can you see?"): it stays as
# he paused it while he looks and answers, and carries on when he nods off. Not "how about...".
QUESTION = re.compile(r"^\W*(?:(?:hey\s+)?holly\W+)?(?:what|which|who|whose|where|when|why|how(?! about)|is|are|does|"
                      r"did|tell me|read|describe|can you (?:see|tell|read|describe))\b", re.I)


@dataclass
class Hush:
    sources: dict  # tool name: source
    paused: dict = field(default_factory=dict)  # tool name: True, for each he paused
    lock: threading.Lock = field(default_factory=threading.Lock)

    def pause(self) -> list[str]:
        """Pause each source that's playing; returns their names. One already paused by him stays
        on his list from the first time."""
        done = []
        with self.lock:
            for name, source in self.sources.items():
                if name in self.paused:
                    continue
                try:
                    if source.playing():
                        source.pause()
                        self.paused[name] = True
                        done.append(name)
                except Exception as e:
                    print(f"{YELLOW}  (couldn't pause {name}: {e!r}){RESET}", flush=True)
        if done:
            print(f"{DIM}  (paused {', '.join(done)} while you talk){RESET}", flush=True)
        return done

    def give_back(self, name: str, args: dict) -> bool:
        """Its tool is about to be used: what he paused for you is yours again. Resumed first, so
        "make it full screen" or "turn it up" leave it playing; not for a request that pauses or
        starts something anyway ("pause it", "play the next one"). Returns whether it resumed.
        A pause still asking a slow source holds the lock: then the tool goes ahead without it, and
        what was paused carries on when he nods off, as it would have."""
        if not self.lock.acquire(timeout=GIVE_BACK_WAIT_S):
            return False
        try:
            if self.paused.pop(name, None) is None:
                return False
            asked = " ".join(str(v) for v in args.values())
            if LEAVE.search(asked) or QUESTION.match(asked):
                return False
            try:
                self.sources[name].resume()
            except Exception as e:
                print(f"{YELLOW}  (couldn't resume {name}: {e!r}){RESET}", flush=True)
                return False
            return True
        finally:
            self.lock.release()

    def holding(self) -> bool:
        return bool(self.paused)

    def resume(self) -> list[str]:
        """Carry on with what he paused; returns the names resumed."""
        done = []
        with self.lock:
            for name in list(self.paused):
                del self.paused[name]
                try:
                    self.sources[name].resume()
                    done.append(name)
                except Exception as e:
                    print(f"{YELLOW}  (couldn't resume {name}: {e!r}){RESET}", flush=True)
        if done:
            print(f"{DIM}  (resumed {', '.join(done)}){RESET}", flush=True)
        return done


class BrowserSource:
    """The video on the page in your Chrome, through his extension."""

    def __init__(self, backend, link):
        self.backend, self.link = backend, link

    def playing(self) -> bool:
        if not self.link.connected.is_set():  # not connected: asking would wait the link's timeout
            return False
        # Asked briefly, not with the link's 20 s for page loads: a busy tab would hold up the
        # tool call his answer waits on (Holly._hand_back). Too slow, and it's taken as not playing.
        media = self.link.ask("media", timeout=MEDIA_TIMEOUT_S)
        return bool(media and media.get("playing"))

    def pause(self) -> None:
        self.backend.command("pause")

    def resume(self) -> None:
        self.backend.command("resume")


class SpotifySource:
    """Spotify, on whichever device it's playing."""

    def __init__(self, spotify):
        self.spotify = spotify

    def playing(self) -> bool:
        now = self.spotify.sp.current_playback(additional_types="episode")
        return bool(now and now.get("is_playing"))

    def pause(self) -> None:
        self.spotify.sp.pause_playback()

    def resume(self) -> None:
        self.spotify.sp.start_playback()  # on the device it was paused on
