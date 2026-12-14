"""Browser control, a spike: Holly's own Chrome window (your installed Chrome, his own profile
in data/browser), driven by Playwright. YouTube only for now. What can be done in code is: a
search is a URL, "the latest from <channel>" is the channel's videos page. What can't is "play
that Tom Scott one about rollercoasters", which is one small Gemma question: the visible videos,
numbered, and which one they mean, or none.

    python -m app.browser        # type what you'd say: search X | latest X | scroll [up] [a lot] | play X | look

Not wired into Holly: it's here to measure whether Gemma picks the right video (tests/
test_browser.py; tests/test_browser_live.py with LM Studio).
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import quote_plus

ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / "data" / "browser"
YOUTUBE = "https://www.youtube.com"

# The videos in view (or with `all`, every one loaded), in reading order (rows, then left to right): each its id and the text of
# its card (length, title, channel, views, age), as a person looking at the screen would see it.
VISIBLE_JS = r"""(all) => {
  const out = new Map();
  for (const a of document.querySelectorAll('a[href*="/watch"]')) {
    const r = a.getBoundingClientRect();
    if (r.width < 40 || r.height < 10 || (!all && (r.bottom < 40 || r.top > innerHeight - 40))) continue;
    const id = new URL(a.href).searchParams.get('v');
    const box = a.closest('ytd-video-renderer, ytd-rich-item-renderer, ytd-compact-video-renderer, '
                          + 'ytd-grid-video-renderer, yt-lockup-view-model') || a;
    const label = box.innerText.replace(/\s+/g, ' ').trim().slice(0, 240);
    if (!id || !label) continue;
    const top = Math.round(box.getBoundingClientRect().top), left = Math.round(box.getBoundingClientRect().left);
    if (!out.has(id) || out.get(id).label.length < label.length) out.set(id, {id, label, top, left});
  }
  return [...out.values()].sort((a, b) => (Math.abs(a.top - b.top) > 30 ? a.top - b.top : a.left - b.left));
}"""

PICK_PROMPT = """\
The crew are looking at a page of videos and asked for one of them. Below are the videos on
screen, numbered in the order they appear (left to right, then down). Each line is what's
on the video's card: its length, title, channel, views, age; some lines are cut short.

Which video do they mean? They may give its title or what it's about, in their own words,
its channel, or where it is ("the second one", "the last one"). Reply with its number
alone. If none of them fits what they asked for, reply NONE: never a near miss."""


def search_url(query: str) -> str:
    return f"{YOUTUBE}/results?search_query={quote_plus(query)}"


def channel_search_url(name: str) -> str:
    """YouTube's search, channels only (its own "sp" filter for Type: Channel)."""
    return search_url(name) + "&sp=EgIQAg%253D%253D"


def numbered(items: list[dict]) -> str:
    # "Now playing" is YouTube's hover preview, not the card's.
    return "\n".join(f"{i}. {it['label'].replace(' Now playing', '')}" for i, it in enumerate(items, 1))


def pick_input(said: str, items: list[dict]) -> str:
    return f"They said: \"{said}\"\n\nOn screen:\n{numbered(items)}"


def parse_pick(text: str, n: int) -> int | None:
    """The 0-based index the model chose, or None (NONE, or a number not on screen)."""
    if re.search(r"\bnone\b", text, re.I):
        return None
    m = re.search(r"\d+", text)
    return int(m.group()) - 1 if m and 1 <= int(m.group()) <= n else None


def pick(lm, model: str | None, said: str, items: list[dict]) -> int | None:
    """Which of the videos on screen they mean (blocking: call from a worker thread)."""
    if not items:
        return None
    return parse_pick(lm.ask(PICK_PROMPT, pick_input(said, items), model, max_tokens=8, temperature=0), len(items))


def scroll_pixels(said: str) -> int:
    """How far "scroll down a bit", "a lot more", "back up" goes: + down, - up."""
    far = 1600 if re.search(r"\b(a lot|lots|loads|way|right|much)\b", said, re.I) else 600
    return -far if re.search(r"\bup\b|\bback\b", said, re.I) else far


class Browser:
    """His Chrome window. Sync Playwright: call from a worker thread."""

    def __init__(self, profile: Path = PROFILE):
        from playwright.sync_api import sync_playwright

        profile.mkdir(parents=True, exist_ok=True)
        self._pw = sync_playwright().start()
        self.ctx = self._pw.chromium.launch_persistent_context(
            # no_viewport: the page fills the window, not a 1280x720 box inside it.
            # Chrome's sandbox kept on: Playwright turns it off by default, and this is a browser a
            # model drives on the open web. A window of an ordinary size, not maximised: on a 5120-wide
            # monitor, a screenshot was a strip with the page in its middle third, too small to read.
            str(profile), channel="chrome", headless=False, no_viewport=True,
            args=["--window-size=1600,1000", "--window-position=0,0"],
            ignore_default_args=["--no-sandbox"])
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()

    def close(self) -> None:
        self.ctx.close()
        self._pw.stop()

    def go(self, url: str) -> None:
        self.page.goto(url)
        self.page.wait_for_timeout(2500)
        # Cookie consent: the private choice ("Reject all", "Reject additional cookies").
        reject = self.page.get_by_role("button", name=re.compile(r"^\s*reject", re.I))
        if reject.count():
            reject.first.click()
            self.page.wait_for_timeout(2000)

    def visible(self) -> list[dict]:
        return self.page.evaluate(VISIBLE_JS, False)

    def search(self, query: str) -> str:
        self.go(search_url(query))
        return f"Searched YouTube for {query}: {len(self.visible())} videos in view."

    def latest(self, channel: str) -> str:
        """The channel's newest video, playing: found by YouTube's channel search, then its videos page."""
        self.go(channel_search_url(channel))
        link = self.page.locator('ytd-channel-renderer a[href^="/@"], a#main-link[href^="/@"]').first
        if not link.count():
            return f"No channel called {channel} found."
        handle = link.get_attribute("href").split("?")[0]
        self.go(YOUTUBE + handle + "/videos")
        items = self.visible()
        if not items:
            return f"Nothing on {handle}'s videos page."
        self.play_id(items[0]["id"])
        return f"Playing {handle}'s latest: {items[0]['label']}"

    def scroll(self, said: str) -> str:
        self.page.mouse.wheel(0, scroll_pixels(said))
        self.page.wait_for_timeout(1200)
        return f"Scrolled. {len(self.visible())} videos in view."

    def play_id(self, video: str) -> None:
        self.go(f"{YOUTUBE}/watch?v={video}")

    def play(self, lm, model: str | None, said: str) -> str:
        """What's on screen first ("the second one" is the second you can see); not there,
        the whole page as loaded, as the measured pick saw it ("the Ariane one", 15th, below)."""
        items = self.visible()
        i = pick(lm, model, said, items)
        if i is None:
            items = self.page.evaluate(VISIBLE_JS, True)
            i = pick(lm, model, said, items)
        if i is None:
            return "None of the videos on the page is that one."
        self.play_id(items[i]["id"])
        return f"Playing: {items[i]['label']}"

    def look(self) -> str:
        return numbered(self.visible()) or "No videos in view."


def main() -> None:
    from .config import load_config
    from .lmstudio import LmStudio

    cfg = load_config()
    lm = LmStudio(cfg.llm)
    b = Browser()
    print("search X | latest X | scroll [up] [a lot] | play X | look | quit")
    try:
        while (line := input("> ").strip()).lower() not in ("quit", "exit", "q"):
            verb, _, rest = line.partition(" ")
            verb = verb.lower()
            if verb == "search":
                print(b.search(rest))
            elif verb == "latest":
                print(b.latest(rest))
            elif verb == "scroll":
                print(b.scroll(line))
            elif verb == "play":
                print(b.play(lm, cfg.llm.model, rest))
            elif verb == "look":
                print(b.look())
            else:
                print("?")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        b.close()


if __name__ == "__main__":
    main()


class PlaywrightBackend:
    """browser_steps.Backend on this window: the test bench, where the extension will be the
    real thing. Elements are found again by the number ELEMENTS_JS put on them."""

    def __init__(self, browser: Browser):
        self.b = browser

    def read(self) -> list[dict]:
        from .browser_steps import ELEMENTS_JS, MAX_ITEMS

        return self.b.page.evaluate(ELEMENTS_JS, MAX_ITEMS)

    def text(self, limit: int = 6000) -> str:
        from .browser_steps import TEXT_JS

        return self.b.page.evaluate(TEXT_JS, limit)

    def title(self) -> str:
        return self.b.page.title()

    def url(self) -> str:
        return self.b.page.url

    def go(self, url: str) -> None:
        self.b.go(url)

    def _el(self, el: dict):
        return self.b.page.locator(f'[data-holly-n="{el["n"]}"]').first

    def click(self, el: dict) -> None:
        self._el(el).click(timeout=5000)
        self.b.page.wait_for_timeout(2500)

    def type(self, el: dict, words: str, enter: bool) -> None:
        box = self._el(el)
        box.fill(words, timeout=5000)
        if enter:
            box.press("Enter")
            self.b.page.wait_for_timeout(2500)

    def scroll(self, down: bool, end: bool = False) -> None:
        if end:
            self.b.page.keyboard.press("End" if down else "Home")
        else:
            self.b.page.mouse.wheel(0, 700 if down else -700)
        self.b.page.wait_for_timeout(1000)

    def _page_call(self, body: str):
        from .browser_steps import PAGE_JS

        return self.b.page.evaluate("async () => {\n" + PAGE_JS + "\n" + body + "\n}")

    def media(self) -> dict:
        return self._page_call("return holly.media();")

    def state(self) -> dict:
        return self._page_call("return holly.state();")

    def show_media(self) -> None:
        self._page_call("holly.media(); holly.showMedia();")

    def command(self, name: str, url: str = "") -> str | None:
        page = self.b.page
        if name == "fullscreen":  # as the extension does: a gesture lent through Chrome's debugger
            self._page_call("holly.media();")
            cdp = page.context.new_cdp_session(page)
            r = cdp.send("Runtime.evaluate", {"expression": "document.querySelector('[data-holly-video]')"
                                              ".requestFullscreen()", "userGesture": True, "awaitPromise": True})
            cdp.detach()
            if r.get("exceptionDetails"):
                raise RuntimeError("full screen refused")
        elif name in ("volume_up", "volume_down", "mute", "unmute"):
            which = {"volume_up": "up", "volume_down": "down", "mute": "mute", "unmute": "unmute"}[name]
            self._page_call(f"holly.media(); return holly.volume('{which}');")
        elif name == "seek":  # `url` carries the seconds, back negative
            self._page_call(f"holly.media(); return holly.seek({int(url)});")
        elif name == "volume_set":  # `url` carries the level, 0 to 100
            self._page_call(f"holly.media(); return holly.volume('set', {int(url)});")
        elif name == "expand_small":  # a mini player opened to its full size, by its own button
            return self._page_call("return holly.expandSmall();")
        elif name in ("exit_fullscreen", "pause", "resume"):
            js = {"exit_fullscreen": "exitFullscreen", "pause": "pause", "resume": "resume"}[name]
            self._page_call(f"holly.media(); return await holly.{js}();")
        elif name == "back":
            page.go_back()
        elif name == "new_tab":
            self.b.page = page.context.new_page()
            if url:
                self.b.go(url)
        elif name == "close_tab":
            page.close()
            pages = self.b.ctx.pages
            self.b.page = pages[-1] if pages else self.b.ctx.new_page()
        elif name == "close_all_tabs":  # his own window: all of them, and a blank one to carry on in
            for p in list(self.b.ctx.pages):
                p.close()
            self.b.page = self.b.ctx.new_page()

    def screenshot(self, pairs: list[list]) -> bytes:
        """What's on screen as a JPEG, with the numbers drawn on, then taken off again."""
        from .browser_steps import MARKS_JS, MARKS_OFF_JS

        self.b.page.evaluate(MARKS_JS, pairs)
        try:
            return self.b.page.screenshot(type="jpeg", quality=70)
        finally:
            self.b.page.evaluate(MARKS_OFF_JS)
