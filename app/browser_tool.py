"""The browser tool: Holly working a tab in your Chrome, through his extension (app/browser_link.py,
extension/), a few steps at a time (app/browser_steps.py). "Open iPlayer and play the latest Have
I Got News for You", "make it full screen", "pause it", "open a new tab".

A request can stop half way to ask you something: whether to make a video full screen before he
presses play, or whether to carry on after a few steps. He asks in his own words; your answer
comes back to this tool as its next request, and it carries on from where it stopped.

In the evals there's no Chrome: CannedBrowser stands in (a page per site, nothing playing), so
the tool list he's sent is the same as live, and what's measured is his use of the tool.
"""

from __future__ import annotations

import asyncio
import re
import time
from urllib.parse import urlparse

from . import browser_steps as bs
from .console import DIM, RESET
from .tools import Tool, Turn

TOOL = {
    "type": "function",
    "function": {
        "name": "browser",
        "description": "Work a tab in the crew's web browser: open a website, find or play something on it, "
                       "click and type, full screen, pause, back, new tab, close tab. Also for the crew's answer "
                       "to a question you asked about it.",
        "parameters": {
            "type": "object",
            "properties": {
                "request": {"type": "string", "description":
                            "What the crew asked for, in their words: 'open iPlayer and play the latest Have I Got "
                            "News for You', 'make it full screen'. Or their answer to your question about it: "
                            "'yes', 'no', 'carry on'."},
            },
            "required": ["request"],
        },
    },
}

YES = re.compile(r"^\W*(yes|yeah|yep|yup|please|sure|ok|okay|go on|go ahead|do it|full ?screen)\b", re.I)
NO = re.compile(r"^\W*(no|nope|nah|not|don't|dont|leave it|just play|as it is)\b", re.I)
CARRY_ON = re.compile(r"\b(carry on|keep going|go on|continue|yes|yeah|yep|go ahead|please do)\b", re.I)
STEPS_IN = re.compile(r"^That's (\d+) steps in|^That's taking a lot of steps")


class CannedBrowser:
    """The browser for the evals: each site opens as a page of its own name with nothing on it,
    and nothing plays. Records what was done."""

    def __init__(self):
        self.at, self.log = "about:blank", []

    def read(self):
        return []

    def title(self):
        return urlparse(self.at).hostname or ""

    def url(self):
        return self.at

    def go(self, url):
        self.log.append(("go", url))
        self.at = url

    def click(self, el):
        self.log.append(("click", el.get("name")))

    def type(self, el, words, enter):
        self.log.append(("type", words))

    def scroll(self, down):
        self.log.append(("scroll", down))

    def screenshot(self, pairs):
        return b""

    def media(self):
        return {"found": False}

    def show_media(self):
        pass

    def command(self, name, url=""):
        self.log.append(("command", name, url))


class BrowserTool(Tool):
    name, schema, rules, filler = "browser", TOOL, "browser", "search"

    def __init__(self, backend, lm, model: str | None, max_steps: int = bs.MAX_ACTIONS):
        self.backend, self.lm, self.model, self.max_steps = backend, lm, model, max_steps
        self.steps = bs.Steps(backend, lm, model, say=lambda line: print(f"{DIM}{line}{RESET}", flush=True))
        self.request, self.done = "", []
        self.waiting = ""  # "fullscreen" or "carry on": what he last asked the crew

    async def run(self, args: dict, turn: Turn) -> str:
        said = str(args.get("request") or turn.user).strip()
        t0 = time.perf_counter()
        result = await asyncio.to_thread(self.handle, said)
        print(f"{DIM}  (browser: {said!r} - {(time.perf_counter() - t0):.1f} s) {result}{RESET}", flush=True)
        return result

    def handle(self, said: str) -> str:
        """What goes back to the model for this request, or this answer."""
        if self.waiting == "fullscreen" and self.steps.pending and (YES.search(said) or NO.search(said)):
            out = self.steps.answer(bool(YES.search(said)))
        elif self.waiting == "carry on" and CARRY_ON.search(said) and not NO.search(said):
            out = self.steps.do(self.request, self.done, self.max_steps)
        else:
            self.request, self.done = said, []
            out = self.steps.do(said, self.done, self.max_steps)
        return self.result(out)

    def result(self, out: str) -> str:
        """Steps' outcome, put to him as what to do next."""
        self.waiting = ""
        if out == bs.FULLSCREEN_ASK:
            self.waiting = "fullscreen"
            return ("Before pressing play: ask the crew whether they want it full screen, in a few words of your "
                    "own, and stop there. Their answer goes back to this tool.")
        if STEPS_IN.search(out):
            self.waiting = "carry on"
            return (f"Stopped after a few steps, on {self.where()}, not finished yet. Ask the crew whether to "
                    "carry on, in a few words; their answer goes back to this tool.")
        if out.startswith("I couldn't:"):
            return f"It didn't work: {out[len('I couldn' + chr(39) + 't:'):].strip()} Tell the crew, in a few words."
        if out == "Done.":
            return f"Done: on {self.where()}. Tell the crew in a few words; don't describe the page."
        if out.startswith("It's playing"):
            return f"{out} ({self.where()}). Tell the crew in a few words; they're watching."
        return (f"The page needs an answer before going on: {out} Ask the crew that, in your own words; their "
                "answer goes back to this tool.")

    def where(self) -> str:
        try:
            title, url = self.backend.title(), self.backend.url()
        except Exception:
            return "the page"
        host = urlparse(url).hostname or ""
        return f"'{title}' ({host})" if title else (host or "a blank page")
