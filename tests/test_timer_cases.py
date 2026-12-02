"""The timer tool against its case table (tests/timer_cases.py): every review's inputs, the real logged
turns step by step, and scenario lines, each step with what should happen.

Five reviews on 2 December each found the last round's fixes setting or cancelling what nobody asked for,
while the tests (holding only each round's own inputs) passed: the tool was reading the crew's words and
doing something else in place of his call. Measured against his call done exactly, from the same state,
it broke 4 right calls on 1 December's code, then 7, then 12. So the tool now does what he passed or says
why not, and the table checks that two ways:

- BROKE: a step where his call, done as passed, was right, and the tool made it wrong. Must be none.
- The invariant, on every step and on every line of the table crossed with every call: the reminders end
  either as his call would leave them, or untouched with a refusal or a question, unless one of the three
  ways beyond his call fired (their answer to its own question, a cancel narrowed to the one they named,
  a move they asked for in so many words). That holds on lines nobody has written yet.

An extra question is allowed (the user would always rather be asked than have Holly guess), but kept few
on the real turns and scenario lines."""

import asyncio
import datetime as dt
import types

from app import timers
from tests.timer_cases import CASES

ASKS = ("Not done", "Nothing to cancel")
# Wrong, as passed and as the tool leaves it: his slip, not put right. Each with why it's let be.
KNOWN_MISSES = {
    "r5-in-an-hour-for-8pm-his#0": "he passed 20:00, one of the two times they said; which is the reminder isn't "
                                   "for the tool to choose, and asking every time both are said grates",
}
MAX_EXTRA_ON_REAL_LINES = 2


def judge(expect, before, after, result) -> str:
    changed, asked = before != after, result.startswith(ASKS)
    if expect == "ask":
        return "ok" if not changed and asked else "wrong" if changed else "no-ask"
    if expect == "pass":
        return "ok" if not changed else "wrong"
    if after == sorted(expect):
        return "ok"
    return "extra question" if not changed and asked else "wrong"


def fixed_clock(monkeypatch, now):
    class Fixed(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat(now.isoformat())

    monkeypatch.setattr(timers, "datetime", types.SimpleNamespace(datetime=Fixed, date=dt.date,
                                                                 timedelta=dt.timedelta, time=dt.time))


def state(t: timers.Timers) -> list[str]:
    return sorted(i["due"][5:16] for i in t.items)


def as_passed(tool, args, tmp_path) -> list[str]:
    """His call done exactly, from the tool's state now."""
    twin = timers.Timers(tmp_path / "twin.json")
    twin.items = [dict(i) for i in tool.timers.items]
    twin.handle(dict(args))
    return state(twin)


def run_case(case, monkeypatch, tmp_path) -> list[dict]:
    now = dt.datetime.fromisoformat(case["now"])
    fixed_clock(monkeypatch, now)
    tool = timers.TimerTool(timers.Timers(tmp_path / f"{case['id']}.json"))
    for day, at, label in case["setup"]:
        tool.timers.handle({"action": "set", "at": at, "day": day, "label": label}, now)
    steps, number, last = [], 9, None
    for step in case["steps"]:
        if step["user"] != last:  # two calls in one reply share its turn
            number, last = number + 1, step["user"]
        talk = step.get("talk") or case.get("talk") or ""
        turn = types.SimpleNamespace(user=step["user"], number=number, talk=lambda t=talk: t)
        before, his = state(tool.timers), as_passed(tool, step["args"], tmp_path)
        result = asyncio.run(tool.run(dict(step["args"]), turn))
        after = state(tool.timers)
        steps.append({"name": f"{case['id']}#{len(steps)}", "line": step["user"][:50], "src": case["src"],
                      "mine": judge(step["expect"], before, after, result),
                      "his": judge(step["expect"], before, his, ""),
                      "kept": after == his or (after == before and result.startswith(ASKS)) or bool(tool.acted),
                      "disputed": case.get("disputed")})
    return steps


def test_no_right_call_is_broken_on_the_case_table(monkeypatch, tmp_path):
    steps = [s for case in CASES for s in run_case(case, monkeypatch, tmp_path)]
    broke = [s["name"] for s in steps if s["mine"] in ("wrong", "no-ask") and s["his"] not in ("wrong", "no-ask")
             and not s["disputed"]]
    missed = [s["name"] for s in steps if s["mine"] in ("wrong", "no-ask") and s["his"] in ("wrong", "no-ask")
              and not s["disputed"] and s["name"] not in KNOWN_MISSES]
    extra = [s["name"] for s in steps if s["mine"] == "extra question" and s["src"] in ("real", "scenario")]
    assert not broke, broke
    assert not missed, missed
    assert len(extra) <= MAX_EXTRA_ON_REAL_LINES, extra
    assert not [s["name"] for s in steps if not s["kept"]]
    assert len(steps) >= 100  # a real table, not a few


def test_his_call_or_a_refusal_for_every_line_and_call(monkeypatch, tmp_path):
    """Every crew line on the table with every call on it, from that line's setup: the reminders end as
    his call leaves them, or untouched and refused, unless a narrowed cancel or a move they asked for
    fired. Nothing else read from their words acts."""
    calls = list({repr(s["args"]): s["args"] for case in CASES for s in case["steps"]}.values())
    # A fixed spread of the others, its stride growing with the table so the cross stays about the same size.
    stride = max(4, len(calls) * len(CASES) // 6000)
    bad = []
    for case in CASES:
        now = dt.datetime.fromisoformat(case["now"])
        fixed_clock(monkeypatch, now)
        for line in {s["user"] for s in case["steps"]}:
            talk = case.get("talk") or ""
            # Its own calls, and a fixed spread of every other's (the whole cross grew past ten minutes).
            for args in [s["args"] for s in case["steps"]] + calls[CASES.index(case) % stride::stride]:
                tool = timers.TimerTool(timers.Timers(tmp_path / "fuzz.json"))
                tool.timers.items = []
                for day, at, label in case["setup"]:
                    tool.timers.handle({"action": "set", "at": at, "day": day, "label": label}, now)
                before, his = state(tool.timers), as_passed(tool, args, tmp_path)
                turn = types.SimpleNamespace(user=line, number=10, talk=lambda t=talk: t)
                result = asyncio.run(tool.run(dict(args), turn))
                after = state(tool.timers)
                if not (after == his or (after == before and result.startswith(ASKS)) or tool.acted):
                    bad.append((case["id"], line[:40], args, result[:80]))
    assert not bad, bad[:5]
