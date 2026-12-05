"""The browser for the evals: the saved pages (tests/data/browser), and a few made up here,
served as Holly's extension would serve the real ones, so a scenario can run his whole way
through a page: what he asks for, the steps the model picks, his question about full screen.

- A page is found by its address; a link clicked goes where it points; a search typed into a
  site's search box (YouTube, iPlayer, Wikipedia) goes to that site's results address.
- Anywhere not saved is a page of its host's name with nothing on it; a video's address is a
  player, which starts by itself (as YouTube's does).
- The extension's own last-moment checks are kept: a risky button is refused, as is a site on
  the blocked list; `fail` makes every call fail as a closed Chrome does.
- Screenshots are the saved ones, where a page has one (tests/data/browser/looks); else none,
  and the step model goes by the page's text.

Everything done is in `log`, for the scenarios' checks."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote_plus, urljoin, urlparse

from . import browser_steps as bs
from .browser_link import NotConnected, Refused

DATA = Path(__file__).resolve().parent.parent / "tests" / "data" / "browser"


def _key(url: str) -> str:
    u = urlparse(url)
    return f"{(u.hostname or '').lower()}{u.path.rstrip('/')}{'?' + u.query if u.query else ''}"


# The made-up pages, cluttered as real ones are (app/canned_pages.py).
from .canned_pages import LITHIUM, MADE_UP, YOUTUBE_HOME  # noqa: E402,F401


def saved_pages() -> dict[str, dict]:
    pages = {}
    for f in sorted(DATA.glob("pages/*.json")) + sorted(DATA.glob("looks/*.json")):
        p = json.loads(f.read_text(encoding="utf-8"))
        if p.get("url", "").startswith("http") and p.get("elements"):
            shot = f.with_suffix(".jpg")
            pages.setdefault(_key(p["url"]), dict(p, shot=shot if shot.exists() else None))
    for p in MADE_UP:
        pages[_key(p["url"])] = dict(p, shot=None, drawn=p.get("drawn", True))  # its screenshot drawn (app/canned_screens.py), but for one with none
    return pages


def search_address(url: str, words: str) -> str | None:
    """Where a site's search box goes, searched."""
    host = (urlparse(url).hostname or "").lower()
    q = quote_plus(words)
    if host.endswith("youtube.com"):
        return f"https://www.youtube.com/results?search_query={q}"
    if host.endswith("bbc.co.uk") and "/iplayer" in url:
        return f"https://www.bbc.co.uk/iplayer/search?q={q}"
    if host.endswith("wikipedia.org"):
        return f"https://en.wikipedia.org/w/index.php?search={q}"
    return None


class CannedBrowser:
    def __init__(self, pages: dict[str, dict] | None = None):
        self.pages = pages if pages is not None else saved_pages()
        self.at, self.log, self.playing, self.volume = "about:blank", [], False, 60
        self.muted = self.fullscreen = False
        self.y = 0  # how far down the page it's scrolled, in pixels
        self.typed = False  # words typed into a text box on this page, lost if it's closed
        self.blocked: set[str] = set()  # sites on the extension's list: refused, as it refuses them
        self.fail: str = ""  # set: every call fails, as with Chrome closed
        # His other tabs, in Chrome's order with his own at `pos` among them: their addresses.
        self.others: list[str] = []
        self.pos = 0

    VIEWPORT = 900
    SCROLL_BY = 700  # a screenful, as the page script scrolls

    def height(self) -> int:
        """The page's height: a screen, and a line for each thing on it beyond the first dozen."""
        return self.VIEWPORT + 60 * max(0, len(self.read()) - 12)

    def _check(self) -> None:
        if self.fail:
            raise NotConnected(self.fail)

    def page(self) -> dict | None:
        return self.pages.get(_key(self.at))

    def video(self) -> bool:
        return bool(bs.VIDEO_HREF.search(self.at))

    def read(self):
        self._check()
        p = self.page()
        if p:
            # The player's button says what pressing it does, as YouTube's does: a page saved
            # playing showed "Pause (k)" with the video paused, and the model pressed it to play.
            want = "Pause (k)" if self.playing or not self.video() else "Play (k)"
            elements = [dict(e, name=want) if e.get("name") in ("Pause (k)", "Play (k)") else e
                        for e in p["elements"]]
        elif self.video():  # a player, its buttons
            elements = [{"kind": "button", "name": "Pause (k)" if self.playing else "Play (k)"},
                        {"kind": "button", "name": "Full screen (f)"}]
        else:
            elements = []
        if self.scrolled():  # what was further down is on screen now, as the extension marks it
            elements = [{k: v for k, v in e.items() if k != "below"} for e in elements]
        return [dict(e, n=i) for i, e in enumerate(elements)]

    def text(self, limit=6000):
        """A page's words: its "text" where it has one, else what its links and buttons say."""
        self._check()
        self.log.append(("text",))
        p = self.page()
        if p and p.get("text"):
            return p["text"][:limit]
        return "\n".join(e["name"] for e in self.read() if e.get("name"))[:limit]

    def scrolled(self) -> bool:
        """Scrolled a screenful or more: the made-up pages' "further down" part is in view (the
        extension marks a thing below by where it is now, so a scroll brings it up)."""
        return self.y >= self.SCROLL_BY

    def title(self):
        self._check()
        return self._title(self.at)

    def _title(self, url):
        p = self.pages.get(_key(url))
        return p["title"] if p else (urlparse(url).hostname or "")

    def tabs(self):
        """His tabs, as the extension lists them: {"title", "url", "active"}, in order."""
        self._check()
        every = self.others[:self.pos] + [self.at] + self.others[self.pos:]
        return [{"title": self._title(u), "url": u, "active": i == self.pos} for i, u in enumerate(every)]

    def switch_tab(self, index):
        self._check()
        every = self.others[:self.pos] + [self.at] + self.others[self.pos:]
        if not 0 <= index < len(every):
            raise Refused("switchTab", f"he has no tab {index + 1}")
        self.log.append(("switch_tab", index, every[index]))
        if index != self.pos:
            self.at, self.pos = every[index], index
            self.others = every[:index] + every[index + 1:]
            self.playing = self.fullscreen = False  # a tab in the background: its video as it was, paused
            self.y, self.typed = 0, False

    def url(self):
        self._check()
        return self.at

    def go(self, url):
        self._check()
        host = (urlparse(url).hostname or "").lower()
        if any(host == b or host.endswith("." + b) for b in self.blocked):
            raise Refused("go", "that's a site you've asked me to leave alone")
        self.log.append(("go", url))
        self.at = url
        self.playing = self.video()  # a video's page starts by itself
        self.fullscreen, self.y, self.typed = False, 0, False

    def click(self, el):
        self._check()
        if bs.risky(el):  # the extension's last-moment check
            raise Refused("click", f"that's not one I'll press: \"{el.get('name', '')[:60]}\"")
        if bs.needs_confirming(el) and not el.get("confirmed"):  # and its check on what's hard to undo
            raise Refused("click", f"\"{el.get('name', '')[:60]}\" is hard to undo: the crew must say yes to it first")
        self.log.append(("click", el.get("name"), el.get("href") or ""))
        if el.get("href"):
            self.go(urljoin(self.at, el["href"]))
        elif str(el.get("name", "")).lower().startswith("play"):
            self.playing = True
        elif str(el.get("name", "")).lower().startswith("pause"):
            self.playing = False

    def type(self, el, words, enter):
        self._check()
        self.log.append(("type", el.get("name"), words, enter))
        if el.get("kind") == "text box":
            self.typed = bool(words)
        if enter and (to := search_address(self.at, words)):
            self.go(to)

    def scroll(self, down, end=False):
        self._check()
        self.log.append(("scroll", down) + (("end",) if end else ()))
        bottom = self.height() - self.VIEWPORT
        if end:
            self.y = bottom if down else 0
        else:
            self.y = max(0, min(bottom, self.y + (self.SCROLL_BY if down else -self.SCROLL_BY)))

    def state(self):
        self._check()
        return {"y": self.y, "height": self.height(), "viewport": self.VIEWPORT, "unsaved": self.typed}

    def screenshot(self, pairs):
        self._check()
        p = self.page()
        if p and p.get("drawn"):
            from .canned_screens import draw

            return draw(p, pairs, scrolled=self.scrolled())
        return p["shot"].read_bytes() if p and p.get("shot") else b""

    def media(self):
        self._check()
        if not (self.video() or self.playing):
            return {"found": False}  # as the page script says it, with no video
        return {"found": True, "playing": self.playing, "fullscreen": self.fullscreen, "muted": self.muted,
                "volume": self.volume, "seconds": getattr(self, "seconds", 300)}

    def show_media(self):
        self._check()
        self.log.append(("show media",))

    # What the extension says with no video on the page (extension/page.js).
    NO_VIDEO = {"pause": "nothing playing on the page", "resume": "nothing to play on the page",
                "volume_up": "no video on the page", "volume_down": "no video on the page",
                "mute": "no video on the page", "unmute": "no video on the page",
                "fullscreen": "there's no video on the page to make full screen"}

    def command(self, name, url=""):
        self._check()
        if name in self.NO_VIDEO and not self.media()["found"]:
            raise Refused(name, self.NO_VIDEO[name])
        self.log.append(("command", name, url))
        if name == "pause":
            self.playing = False
        elif name == "resume":
            self.playing = True
        elif name == "volume_down":  # as the page script turns it: a fifth, never silent; muted stays muted
            self.volume = max(5, self.volume - 20)
        elif name == "volume_up":
            self.volume, self.muted = min(100, self.volume + 20), False
        elif name in ("mute", "unmute"):
            self.muted = name == "mute"
        elif name == "volume_set":  # as the page script sets it: 0 is muted
            self.volume, self.muted = int(url), int(url) == 0
        elif name == "seek":
            self.seconds = max(0, getattr(self, "seconds", 300) + int(url))
        elif name == "fullscreen":
            self.fullscreen = True
        elif name == "exit_fullscreen":
            self.fullscreen = False
        elif name == "new_tab":  # a tab at the end, which becomes his; the one he was on stays
            self.others = self.others[:self.pos] + [self.at] + self.others[self.pos:]
            self.pos = len(self.others)
            self.at, self.playing, self.fullscreen, self.y, self.typed = "about:blank", False, False, 0, False
            if url:
                self.go(url)
        elif name == "back" and url:
            self.go(url)
        elif name == "close_tab" and self.others:  # the last of the rest becomes his, as the extension does
            self.at, self.others = self.others[-1], self.others[:-1]
            self.pos, self.playing, self.fullscreen, self.y, self.typed = len(self.others), False, False, 0, False
        elif name in ("close_tab", "close_all_tabs"):
            self.at, self.playing, self.fullscreen, self.y, self.typed = "about:blank", False, False, 0, False
            self.others, self.pos = [], 0
