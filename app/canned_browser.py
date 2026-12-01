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
        pages[_key(p["url"])] = dict(p, shot=None, drawn=True)  # its screenshot drawn (app/canned_screens.py)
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
        self.blocked: set[str] = set()  # sites on the extension's list: refused, as it refuses them
        self.fail: str = ""  # set: every call fails, as with Chrome closed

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
            elements = p["elements"]
        elif self.video():  # a player, its buttons
            elements = [{"kind": "button", "name": "Pause (k)" if self.playing else "Play (k)"},
                        {"kind": "button", "name": "Full screen (f)"}]
        else:
            elements = []
        return [dict(e, n=i) for i, e in enumerate(elements)]

    def title(self):
        self._check()
        p = self.page()
        return p["title"] if p else (urlparse(self.at).hostname or "")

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

    def click(self, el):
        self._check()
        if bs.risky(el):  # the extension's last-moment check
            raise Refused("click", f"that's not one I'll press: \"{el.get('name', '')[:60]}\"")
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
        if enter and (to := search_address(self.at, words)):
            self.go(to)

    def scroll(self, down, end=False):
        self._check()
        self.log.append(("scroll", down) + (("end",) if end else ()))

    def screenshot(self, pairs):
        self._check()
        p = self.page()
        if p and p.get("drawn"):
            from .canned_screens import draw

            return draw(p, pairs)
        return p["shot"].read_bytes() if p and p.get("shot") else b""

    def media(self):
        self._check()
        found = self.video() or self.playing
        return {"found": found, "playing": self.playing, "fullscreen": False}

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
        elif name == "volume_down":
            self.volume = max(5, self.volume - 20)
        elif name == "volume_up":
            self.volume = min(100, self.volume + 20)
        elif name in ("new_tab", "back") and url:
            self.go(url)
        elif name == "close_tab":
            self.at, self.playing = "about:blank", False
