"""Holly's tools: what each is (its schema, as the model sees it), his rules for it (the
.md beside its module, in his system prompt), and running it.

Each tool's class lives in its own module (ClockTool in app/clock.py, RecallTool in
app/archive.py...). A Toolbox holds the ones he has, in a fixed order: every request
sends the same tools, at the start of the prompt, so changing them would break LM
Studio's cache.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

from .console import DIM, RESET, YELLOW, note


def rules(module: str) -> str:
    """A tool's rules for Holly, from the .md beside its module: rules("search") reads
    app/search.md."""
    return Path(__file__).with_name(f"{module}.md").read_text(encoding="utf-8")


@dataclasses.dataclass
class Turn:
    """What a tool may need of the reply it's part of."""

    user: str  # the crew's words
    number: int  # replies so far this session, this one included
    times: object  # the reply's TurnTimes (app/speak.py): lookups add their time to search_ms
    filler: Callable[[str], None] = lambda kind: None  # play a stock line of this kind now (on the event loop)
    answering_choice: bool = False  # the crew are answering his search-or-report question
    crew_lines: Callable[[], str] = lambda: ""  # what they've said in his history (Conversation.crew_lines)
    notes: Callable[[], str] = lambda: ""  # his notes on older talk (Conversation.memory)
    talk: Callable[[], str] = lambda: ""  # the last few messages, who said each (recent_talk)


def recent_talk(history: list[dict], turns: int = 6) -> str:
    """The last few turns' messages (from the crew's line `turns` back), a line each, with who said
    it: "crew: ...", "holly: ...", "search: ..." for a tool's answer (named by the call it answers).
    A tool can then tell a time a lookup gave from one the crew said. Turns, not messages: the fight
    was looked up four turns before "Friday", sixteen messages back (1 December)."""
    crew = [i for i, m in enumerate(history) if m.get("role") == "user"]
    recent = history[crew[-turns]:] if len(crew) >= turns else history
    names = {c.get("id"): c.get("function", {}).get("name", "tool")
             for m in recent for c in m.get("tool_calls") or []}
    who = {"user": "crew", "assistant": "holly"}
    return "\n".join(f"{who.get(m['role']) or names.get(m.get('tool_call_id'), 'tool')}: "
                     + " ".join(str(m["content"]).split()) for m in recent if m.get("content"))


class Tool:
    name = ""
    schema: dict = {}
    rules: str | None = None  # the module whose .md has his rules for it, if it has its own
    local = False  # instant (no stock line), and not counted among the lookups a reply may make
    filler = "search"  # the stock line, by kind, that covers a slow one's wait
    # It does things (plays, sets, opens, queues), not only finds out: a "done" after it can be
    # true; with none of these called, it can't (guards.CLAIM_UNDONE).
    acts = False
    # What it last asked the crew, while it waits on their answer ("" when it isn't): the browser's
    # "Full screen?", the timer's "Morning or evening?". Their answer is its (app/context.py).
    waiting = ""
    asked_turn: int | None = None  # the turn it asked in

    def still_waiting(self, turn_number: int) -> bool:
        """Waiting, and asked last turn: a question left while the crew talked of other things is
        dropped, not answered by the next "yes please" to something else (the code review, 1 December)."""
        return bool(self.waiting) and (self.asked_turn is None or turn_number - self.asked_turn <= 1)

    def answers(self, said: str, turn_number: int) -> bool:
        """Does the crew's line answer what it's waiting on, this turn? (It asked last turn.)"""
        return False

    def filler_for(self, args: dict) -> str:
        """The stock line, by kind, for this call: `filler`, unless what's asked changes it."""
        return self.filler

    async def run(self, args: dict, turn: Turn) -> str:
        """Do it; returns what goes back to the model."""
        raise NotImplementedError


class Lookup(Tool):
    """A slow tool that finds something out (search, weather, recall), in a worker thread."""

    async def look_up(self, label: str, job: Callable, turn: Turn):
        """Run `job` (returning app.search.Lookup); or if it breaks, what he's told instead."""
        print(f"{DIM}  ({label}){RESET}", flush=True)
        try:
            found = await asyncio.to_thread(job)
        except Exception as e:  # LM Studio, a provider or the weather service broke: he says he couldn't
            note(f"{self.name} failed: {e!r}", YELLOW)
            return (f"The {self.name} tool broke ({type(e).__name__}). Tell the crew you couldn't find "
                    "out, in your own words, and give no time, number, date or name for it.")
        turn.times.search_ms += found.search_ms + found.summary_ms
        again = f"; searched again: {'; '.join(found.queries[1:])}" if len(found.queries) > 1 else ""
        note(f"{found.results} results{again}, {found.search_ms:.0f} + {found.summary_ms:.0f} ms: {found.answer}")
        return found


class Toolbox:
    def __init__(self, tools: list[Tool], max_lookups: int):
        self.tools = tools
        self.by_name = {t.name: t for t in tools}
        self.max_lookups = max_lookups
        # Awaited with each call's tool name and arguments before it runs (app/hush.py: what he
        # paused while you talked is handed back before he works it for you).
        self.before = None

    def __contains__(self, name: str) -> bool:
        return name in self.by_name

    def acting(self) -> set[str]:
        """The tools that do things (Tool.acts)."""
        return {t.name for t in self.tools if t.acts}

    def schemas(self) -> list[dict] | None:
        return [t.schema for t in self.tools] or None

    def rules(self) -> str:
        """His rules for all of them, each .md once, in order."""
        return "\n\n".join(rules(m) for m in dict.fromkeys(t.rules for t in self.tools if t.rules))

    def local(self, name: str) -> bool:
        return name in self.by_name and self.by_name[name].local

    def filler(self, calls: list) -> str | None:
        """The stock line for a step making these calls (each {"name", "arguments"}, or just a
        name): none if they're all instant; the recall line if they're all recalls; one kind
        if they're all of it (the status tool's depends on what's asked); else the search line."""
        kinds = []
        for call in calls:
            name = call if isinstance(call, str) else call.get("name", "")
            if name not in self.by_name or self.by_name[name].local:
                continue
            try:
                args = {} if isinstance(call, str) else json.loads(call.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            kinds.append(self.by_name[name].filler_for(args if isinstance(args, dict) else {}))
        if not kinds:
            return None
        return kinds[0] if all(k == kinds[0] for k in kinds) else "search"

    async def run(self, call: dict, turn: Turn, lookups: int) -> str:
        """Run one tool call ({"name", "arguments"}); `lookups`: slow ones so far this reply,
        this one included. Returns what goes back to the model."""
        print()
        try:
            args = json.loads(call["arguments"] or "{}")
        except json.JSONDecodeError:
            args = {}
        if not isinstance(args, dict):
            args = {}
        # An optional argument left null is left out, so the tool's own default holds: its
        # args.get("day") or "" can't tell a null from an absent one, but str(None) can slip in.
        args = {k: v for k, v in args.items() if v is not None}
        tool = self.by_name.get(call["name"])
        if tool is None:
            return f"There is no tool called {call['name']}."
        if self.before is not None:
            await self.before(call["name"], args)
        if not tool.local and lookups > self.max_lookups:
            return "That's enough searching. Answer with what you have."
        result = await tool.run(args, turn)
        # Never nothing: with no answer he'd say how it went himself, and say it went (Adopt 4,
        # 1 December: a claim after a tool said no was the commonest false claim in real use).
        if not str(result or "").strip():
            return f"Not done: the {call['name']} tool gave no answer. Tell the crew it may not have worked."
        return result
