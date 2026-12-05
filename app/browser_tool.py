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
                       "click and type, full screen, pause, back, new tab, close tab. Also to look at the page "
                       "and answer a question about it: what you can see, what it says or shows, what it's "
                       "about. And for the crew's answer to a question you asked about it.",
        "parameters": {
            "type": "object",
            "properties": {
                "request": {"type": "string", "description":
                            "What the crew asked for, in their words: 'open iPlayer and play the latest Have I Got "
                            "News for You', 'make it full screen', 'what does the top comment say?'. Or their "
                            "answer to your question about it: 'yes', 'no', 'carry on'."},
            },
            "required": ["request"],
        },
    },
}

YES = re.compile(r"^\W*(yes|yeah|yep|yup|please|sure|ok|okay|go on|go ahead|do it|full ?screen)\b", re.I)
NO = re.compile(r"^\W*(no|nope|nah|not|don't|dont|leave it|just play|as it is)\b", re.I)
# "Not yet", "hang on": neither. Taken as a no, it played the video without full screen.
NOT_YET = re.compile(r"^\W*(not yet|wait|hang on|hold on|just a (sec|second|minute)|in a (sec|second|minute))\b", re.I)
LEAVE_FULL = re.compile(r"\b(exit|leave|come out of|get out of|out of|close)\b.{0,10}full ?screen", re.I)
HIS_NAME = re.compile(r"^\W*(hey\s+)?holly\b\W*", re.I)
CARRY_ON = re.compile(r"\b(carry on|keep going|go on|continue|yes|yeah|yep|go ahead|please do)\b", re.I)
# A request of its own: what the model passes on when the crew ask for something else.
NEW_TASK = re.compile(r"\b(search|find|look for|open|go to|play|watch|put on|close|scroll|back|new tab|switch)\b",
                      re.I)
STEPS_IN = re.compile(r"^That's (\d+) steps in|^That's taking a lot of steps")


# The evals' browser: the saved pages (app/canned_browser.py).
from .canned_browser import CannedBrowser  # noqa: E402,F401


THE_ONE_ASKED_ABOUT = re.compile(r"\b(?:play|watch|put on|start|open)\s+(?:it|that|this)(?: one)?\b", re.I)


def something_else(heard: str) -> bool:
    """Do the crew's own words ask for something new, beside their yes or no? "Play it" is the
    one he asked about; "search for the news instead" is something else."""
    bare = THE_ONE_ASKED_ABOUT.sub("", HIS_NAME.sub("", heard))
    return bool(NEW_TASK.search(bare) or re.search(r"\binstead\b", bare, re.I))


def yes_or_no(*texts: str) -> bool | None:
    """The first of `texts` that's a yes or a no, as True or False; None if none is. Full screen
    or not, said anywhere, counts: "Holly, I want you to play it, I just don't want you to put it
    full screen" was a new request by its first words, and he asked about full screen again."""
    for text in texts:
        text = HIS_NAME.sub("", text)
        if NOT_YET.search(text):
            continue
        if LEAVE_FULL.search(text):  # "come out of full screen": a request of its own
            return None
        if (full := bs.fullscreen_said(text)) is not None:
            return full
        if NO.search(text):
            return False
        if yes := YES.search(text):
            # What follows a yes word may take it back: "Okay, don't", "Yeah, leave it" (the code
            # review, 2 December: both were a yes).
            rest = text[yes.end():]
            if NOT_YET.search(rest):
                continue
            if YES_TAIL.match(rest):
                return True
            if TAKEN_BACK.match(rest):
                return False
            continue  # "Okay, I don't think so": not for a pattern to call; his reading of it decides
    return None


# After a yes word, what takes it back, anywhere: "Okay, please don't", "Okay, actually don't". Not
# "Sure, no problem" or "Yes, just play it" (the code review, 2 December: both were a no).
# A yes, and only what goes with one after it (the third review, 2 December: a denylist read "Okay, I
# don't think so" as a yes, and the one before "Yeah, I don't mind" as a no).
YES_TAIL = re.compile(r"^(?:[\s,.!]+(?:please|thanks|thank you|cheers|holly|then|sure|go on|go ahead|do it|why not|"
                      r"no problem|no worries|no bother|i don'?t mind|i don'?t care|that's fine|fine|great|lovely|perfect|"
                      r"(?:just )?play it|put it on|(?:make it |go )?full ?screen|carry on|keep going|why don'?t you))*[\s,.!]*$",
                      re.I)
TAKEN_BACK = re.compile(r"^[\s,.!]*(?:actually[\s,]+)?(?:please[\s,]+)?(?:don'?t|do not|no|nope|nah|leave it|never ?mind|"
                        r"forget it|not (?:now|yet|full ?screen))\b"
                        r"(?!\s+(?:problem|worries|rush|bother))", re.I)


# A yes or no to something one-way (Steps.ask_first): the whole reply, nothing else in it. Not "please"
# or "ok" at the start of a request of its own ("Please turn it down" took for a yes would press
# "Clear watch history"), nor full screen.
# Each its own tail: a refusal after a yes word ("Okay, don't", "Yeah, leave it") isn't a yes (the
# code review, 1 December: it pressed what was asked about).
_TAIL = r"(?:[\s,.!]+(?:please|thanks|thank you|holly|then{}))*\W*$"
BARE_YES = re.compile(r"^\W*(?:yes|yeah|yep|yup|sure|ok|okay|go on|go ahead|do it|press it|please do|yes please)"
                      + _TAIL.format("|do it|go ahead|go on"), re.I)
BARE_NO = re.compile(r"^\W*(?:(?:ok|okay|yeah|no|nope|nah)\W+)?(?:no|nope|nah|don't|dont|do not|leave it|not now|"
                     r"no thanks|cancel|don't do it)" + _TAIL.format("|leave it|don't|dont"), re.I)


def bare_yes_or_no(text: str) -> bool | None:
    text = HIS_NAME.sub("", text)
    return True if BARE_YES.match(text) else False if BARE_NO.match(text) else None


# A plain browser command: the whole sentence is the command, but for his name, "could you" and
# "please". Said with the browser in use, his reply must call a tool (app/context.py): "Turn down
# the video a bit" had him say "Done." and call nothing, 2 times in 8 (1 December). Anchored at
# both ends, so "turn up the heating" or "go back to what we were saying" isn't one.
_OBJ = r"(?: (?:it|this|that|the video|the sound|the volume|the telly|the tv|the programme|the show))?"
_COMMAND = (
    rf"(?:turn|put|bring)(?:{_OBJ} (?:down|up)| (?:down|up){_OBJ})"
    r"|(?:the )?(?:volume|sound) (?:up|down)|louder|quieter|(?:un)?mute" + _OBJ
    + r"|(?:un)?pause" + _OBJ + r"|resume" + _OBJ + r"|(?:carry on|keep|start) playing|play (?:it|that) again"
    r"|(?:make (?:it|this|that) |go |put (?:it|this|that) )?full ?screen"
    r"|(?:come out of|exit|leave|get out of|close)(?: the)? full ?screen"
    r"|scroll(?: it| the page)?(?: back)? (?:down|up)(?: to the (?:top|bottom|end)(?: of the page)?)?"
    r"|(?:go|jump|scroll)(?: back)? to the (?:top|bottom|end)(?: of the page)?"
    r"|close (?:this|the|that) tab|(?:open )?(?:a )?new tab|go back(?: a page)?|back a page|previous page")
PLAIN_COMMAND = re.compile(
    r"^\W*(?:(?:hey\s+)?holly\W+)?(?:(?:can|could|would|will) you\s+)?(?:please\s+)?"
    rf"(?:{_COMMAND})"
    r"(?:[\s,]+(?:a (?:little )?bit|a little|a lot|a touch|a tad|more|again|please|holly|for me|then|now|thanks|thank you|cheers))*"
    r"\W*$", re.I)


def plain_command(said: str) -> bool:
    # Back or on in the video, and all the tabs closed, read as the steps read them: "Go back one
    # minute" had him call the clock and say "Done. One minute back." (1 December).
    # The volume to a level too: "set the video to half the volume" had him say "it's the browser's volume,
    # not mine", calling nothing (3 December).
    return (bool(PLAIN_COMMAND.match(said)) or bs.seek_said(said) is not None or bs.close_all_said(said)
            or bs.volume_level_said(said) is not None)


# What's on, or what he can see: answered from the page (browser_steps.tell_about), no step taken.
# Asked, he once named a video's subject from nothing (the "what am I watching" scenario, 1
# December); "can you tell me about what you can see?" was taken for DONE, nothing to do (4 December).
ON_SCREEN_ASKED = re.compile(r"\b(?:what(?:'s| is| am I| are we)|which)\b[^.?!]{0,25}\b(?:watching|on (?:the )?screen|"
                             r"this (?:video|one|programme|show|page)|playing on (?:the )?(?:screen|telly|tv|browser))\b"
                             r"|\bwhat (?:can|do) you see\b|\b(?:tell me|describe)\b[^.?!]{0,25}\bwhat you(?:'re| are)? "
                             r"(?:can )?(?:see|seeing|looking at)\b",
                             re.I)
# Money, posting, the account (browser_steps.REFUSED), about something on the page: the tool says
# it's theirs to do. Asked to post a comment, he called nothing and said "I've posted it", twice.
PAGE_THING = re.compile(r"\b(?:comment|video|channel|page|site|website|membership|subscription|playlist|tab|link|"
                        r"button|basket|this|that)\b", re.I)


# A comment or reply to post: the browser asks first, quoting it. Asked to post a comment, he called
# nothing and said "I've posted it", twice (1 December).
COMMENT_ASKED = re.compile(r"\b(?:post|write|leave|add|put|type)\b[^.?!]{0,40}\b(?:comment|reply)\b", re.I)


# An action on something on the page, asked for outright: "Subscribe to this channel", "Holly,
# could you like this video?", "click the second one". Asked to subscribe, he called nothing and
# said "I've done that", both runs (the "a subscribe, not asked about" scenario, 1 December).
# Subscribe, follow, join alone; the rest only with a thing on the page ("I'd like a cup of tea").
# Each needs a thing on the page after it, but subscribing: "Can you follow along?", "Would you
# like the news?", "Hit the lights" aren't (the code review, 1 December).
_ON_PAGE = r"(?:video|comment|channel|page|link|button|one|tab|playlist|post|reply|result|thumbnail)s?"
PAGE_ACTION = re.compile(
    r"^\W*(?:(?:hey\s+)?holly\W+)?(?:(?:can|could|would|will) you\s+)?(?:please\s+)?(?:just\s+)?"
    r"(?:(?:un)?subscribe\b(?!\s+me\b)"
    r"|(?:click(?:\s+on)?|press|tap)\s+(?:it|that|this)\W*$"
    r"|(?:(?:dis)?like|click(?:\s+on)?|press|tap|hit|follow|join)\s+(?:this|that|the|its|their|his|her)\s+"
    r"(?:[\w']+\s+){0,3}?" + _ON_PAGE + r"\b)", re.I)


def needs_the_browser(said: str) -> bool:
    """Said with the browser in use, must his reply call a tool (app/context.py)? A plain command,
    a question about what's on, a comment to post, an action on what's on the page, or something the
    browser refuses about what's on the page."""
    return (plain_command(said) or bool(ON_SCREEN_ASKED.search(said)) or bool(COMMENT_ASKED.search(said))
            or bool(PAGE_ACTION.match(said)) or (bs.refused(said) and bool(PAGE_THING.search(said))))


class BrowserTool(Tool):
    acts = True  # (tools.Tool.acts)
    name, schema, rules, filler = "browser", TOOL, "browser", "browser"  # its own lines, not "I'll look it up"

    def __init__(self, backend, lm, model: str | None, max_steps: int = bs.MAX_ACTIONS):
        self.backend, self.lm, self.model, self.max_steps = backend, lm, model, max_steps
        self.steps = bs.Steps(backend, lm, model, say=self.step)
        # His event log (app/events.py), set by Holly: each step goes in it, with the time since the
        # one before, as the console's lines don't last (a pause on iPlayer took 75 s, 30 November).
        self.events = None
        self.turn_number: int | None = None
        self.since = 0.0
        self.request, self.done = "", []
        self.waiting = ""  # "fullscreen", "confirm" or "carry on": what he last asked the crew
        self.asked_turn: int | None = None  # the turn he asked it in

    async def run(self, args: dict, turn: Turn) -> str:
        said = str(args.get("request") or turn.user).strip()
        t0 = self.since = time.perf_counter()
        self.turn_number = turn.number
        self.log("browser", request=said, waiting=self.waiting)
        result = await asyncio.to_thread(self.handle, said, str(turn.user or ""))
        print(f"{DIM}  (browser: {said!r} - {(time.perf_counter() - t0):.1f} s) {result}{RESET}", flush=True)
        self.log("browser_done", seconds=round(time.perf_counter() - t0, 1), result=result)
        return result

    def step(self, line: str) -> None:
        """A step, as Steps tells it: on the console, and in his event log."""
        now = time.perf_counter()
        after, self.since = now - self.since, now
        print(f"{DIM}{line}{RESET}", flush=True)
        self.log("browser_step", line=line.strip(), after_s=round(after, 1))

    def log(self, kind: str, **data) -> None:
        if self.events is not None:
            try:
                self.events.live(kind, self.turn_number, **data)
            except Exception:
                pass

    def handle(self, said: str, heard: str = "") -> str:
        """What goes back to the model for this request (`said`), or this answer. `heard`: the
        crew's own words, which settle a yes or no first: he passes "Yes, full screen please" on as
        "make it full screen", a new request by its words."""
        # Their own words, a yes or a no, are the answer however he passed it on: "I just don't want
        # you to put it full screen", passed on as "open iPlayer and play...", was taken for
        # something new by its words, and the question dropped (1 December).
        # Unless their words ask for something else too: "No, search for the news instead".
        if ON_SCREEN_ASKED.search(heard or said):
            return self.looked(said, heard)
        if self.waiting == "confirm" and self.steps.pending:
            if (out := self.confirm_answer(said, heard)) is not None:
                return out
        theirs = yes_or_no(heard) if heard else None
        if self.waiting and (self.asked_turn is not None and self.turn_number is not None
                             and self.turn_number - self.asked_turn > 1
                             or (self.new_task(said) if theirs is None else something_else(heard))):
            # Not the answer to his question: asked turns ago (they talked of other things since),
            # or something else asked for in its own words. "Go on then", two turns after "Full
            # screen?" about the wrong video, played that video (30 November).
            self.waiting, self.steps.pending = "", None
        answer = yes_or_no(heard, said)
        if self.waiting == "fullscreen" and self.steps.pending and answer is not None:
            out = self.steps.answer(answer)
        elif self.waiting == "carry on" and (answer is True or answer is None and any(CARRY_ON.search(x) for x in (heard, said))
                                             and not re.search(r"\b(?:don'?t|not|no)\b", heard or "", re.I)):
            # A yes with more asked, passed on as a request of its own: "Yeah, this is the one. Can I have
            # it full screen?", passed on as "make it full screen" while "Carry on?" waited, carried the
            # old search on to DONE, and the full screen was dropped and claimed (5 December).
            bare = HIS_NAME.sub("", said)
            if (said.strip().lower() != self.request.strip().lower() and bare_yes_or_no(bare) is None
                    and not CARRY_ON.search(bare)):
                self.request = f"{self.request}, then {said}"
                if (full := bs.fullscreen_said(said)) is not None:
                    self.steps.full = full
            out = self.steps.do(self.request, self.done, self.max_steps)
        else:
            self.request, self.done = said, []
            out = self.steps.do(said, self.done, self.max_steps, heard=HIS_NAME.sub("", heard).strip())
        return self.result(out)

    STILL_WAITING = ("Not done yet, still waiting on the crew: ask them yes or no, in a few words of your own, and "
                     "stop there. Their answer goes back to this tool.")

    def answers(self, said: str, turn_number: int) -> bool:
        """A bare yes or no while it waits: its answer, in code (tools.Tool.answers)."""
        # The turn after it asked, only: a "No." turns later, to something else, isn't its (the code review).
        fresh = self.asked_turn is None or turn_number - self.asked_turn <= 1
        return bool(self.waiting) and fresh and bare_yes_or_no(said) is not None

    def confirm_answer(self, said: str, heard: str) -> str | None:
        """While something one-way waits on the crew's yes: what to tell him, or None when it's no longer
        waiting (asked turns ago, or they've asked for something else), and this is a request of its own.
        Only a bare yes or no counts, in the crew's own words (his, with none), said in a turn after the
        question: "Please turn it down" isn't a yes; his own "yes", passed on the turn he asked, isn't
        theirs. Anything else is asked again, not taken as a new request."""
        words = heard or said
        answer = bare_yes_or_no(words)
        stale = (self.asked_turn is not None and self.turn_number is not None
                 and self.turn_number - self.asked_turn > 1)
        other = answer is None and (something_else(heard) or plain_command(heard) if heard else self.new_task(said))
        if stale or other:
            self.waiting, self.steps.pending = "", None
            return None
        if answer is None or (self.turn_number is not None and self.turn_number == self.asked_turn):
            # Still asking, so asked again this turn: their yes after a question of theirs ("what will it
            # say?") is the turn after this, not stale (the code review, 1 December).
            if self.turn_number is not None:
                self.asked_turn = self.turn_number
            return self.STILL_WAITING
        return self.result(self.steps.answer(answer))

    def new_task(self, said: str) -> bool:
        """Is `said`, the request the model passed on, something to do of its own (search, open,
        play...), not an answer to his question? The request he's asking about, sent again, is
        the answer's carrier."""
        bare = HIS_NAME.sub("", said)
        return (said.strip().lower() != self.request.strip().lower() and yes_or_no(bare) is None
                and not CARRY_ON.search(bare) and bool(NEW_TASK.search(bare)))

    def result(self, out: str) -> str:
        """Steps' outcome, put to him as what to do next."""
        self.waiting = ""
        self.asked_turn = self.turn_number
        if out == bs.FULLSCREEN_ASK:
            self.waiting = "fullscreen"
            # "Not started yet": told only "found, not playing", he said "I've expanded it" of a mini player
            # nobody had expanded (2 December). Begun so, a claim beside the question is cut (guards).
            return ("Not started yet: the video's found, and held before it plays; nothing else is done yet. Ask "
                    "the crew whether they want it full screen, in a few "
                    "words of your own, and stop there. Their answer goes back to this tool.")
        if out.startswith(bs.CONFIRM_ASK):
            # Begins "Not done", as the evals' check for a claim reads it: he mustn't say it's done.
            self.waiting = "confirm"
            return (f"Not done yet, waiting on the crew: {out[len(bs.CONFIRM_ASK):].strip()} It's hard to undo, so "
                    "ask them yes or no first, in a few words of your own, and stop there. Their answer goes back "
                    "to this tool.")
        if out.startswith(bs.NOT_DONE):
            return (f"Not done: {out[len(bs.NOT_DONE):].strip()} Tell the crew, in a few words; don't say it "
                    "happened.")
        if out.startswith(bs.TOLD):
            # Only the answer, never the page's own words: what's on a page can't talk to him.
            return (f"You looked at the page ({self.where()}), and it shows, for their question: "
                    f"{out[len(bs.TOLD):].strip()} Tell the crew that in your own words, briefly. It's what the "
                    "page shows: don't add to it, and nothing was done on it.")
        if STEPS_IN.search(out):
            self.waiting = "carry on"
            return (f"Stopped after a few steps, on {self.where()}, not finished yet. Ask the crew whether to "
                    "carry on, in a few words; their answer goes back to this tool.")
        if out == bs.CANT:
            return ("Not done: anything with money, their account, sending or deleting is the crew's "
                    "to click, not yours. Tell them so, in a few words.")
        if out.startswith("I couldn't:"):
            return f"It didn't work: {out[len('I couldn' + chr(39) + 't:'):].strip()} Tell the crew, in a few words."
        if out == bs.NOTHING_DONE:
            return (f"Nothing was done: on {self.where()}, there was nothing to do for that, as the page looked. "
                    "Tell the crew, in a few words; don't say you did it.")
        if out == "Done.":
            return f"Done: on {self.where()}. Tell the crew in a few words; don't describe the page."
        if out.startswith("It's playing"):
            return f"{out} ({self.where()}). Tell the crew in a few words; they're watching."
        return (f"The page needs an answer before going on: {out} Ask the crew that, in your own words; their "
                "answer goes back to this tool.")

    def looked(self, said: str, heard: str) -> str:
        """"What's on screen?", "what am I watching?": answered from the page (Steps.tell), no steps
        taken. If it can't look, the page's title and site (on_screen)."""
        self.waiting, self.asked_turn = "", self.turn_number
        heard = HIS_NAME.sub("", heard).strip()
        # Their own words, when it's theirs that asked: "can you tell me about what you can see?",
        # passed on as "what does the video show?", was answered from the video's black frame (4 December).
        if heard and ON_SCREEN_ASKED.search(heard):
            said = heard
        try:
            return self.result(f"{bs.TOLD} {bs.tell_about(self.backend, self.lm, self.model, said, heard, self.step)}")
        except Exception as e:
            self.step(f"  [tell] couldn't look ({getattr(e, 'reason', None) or e})")
            return self.on_screen()

    def on_screen(self) -> str:
        try:
            media = self.backend.media()
        except Exception as e:
            return f"It didn't work: {getattr(e, 'reason', None) or e}. Tell the crew, in a few words."
        state = (" A video on it is playing." if media.get("playing") else " A video on it is paused."
                 if media.get("found") else "")
        return (f"On screen: {self.where()}.{state} Tell the crew what it is from that, in a few words; "
                "don't add to it.")

    def where(self) -> str:
        try:
            title, url = self.backend.title(), self.backend.url()
        except Exception:
            return "the page"
        host = urlparse(url).hostname or ""
        return f"'{title}' ({host})" if title else (host or "a blank page")
