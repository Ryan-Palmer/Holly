"""The timer tool against its case table (tests/timer_cases.py): every review's inputs, the real logged
turns step by step, and scenario lines, each step with what should happen.

Four reviews on 2 December each found the last round's fixes setting or cancelling what nobody asked for,
while the tests (holding only each round's own inputs) passed. Scored on this table, wrong actions went
35 (1 December's code), 20, 17, 15, 10 (master that night), then 0. A wrong action is the failure; an
extra question is allowed, as the user would always rather be asked than have Holly guess."""

import asyncio
import datetime as dt
import types

from app import timers
from tests.timer_cases import CASES

ASKS = ("Not done", "Nothing to cancel")
# The two left, both deliberate: "Half an hour before the fight" (the fight may not be what was looked up)
# and "Cancel all of them on Friday" (all, or Friday's).
MAX_EXTRA_QUESTIONS = 2


def judge(expect, before, after, result) -> str:
    changed, asked = before != after, result.startswith(ASKS)
    if expect == "ask":
        return "ok" if not changed and asked else "wrong" if changed else "no-ask"
    if expect == "pass":
        return "ok" if not changed else "wrong"
    if after == sorted(expect):
        return "ok"
    return "extra question" if not changed and asked else "wrong"


def run_case(case, monkeypatch, tmp_path) -> list[tuple[str, str]]:
    now = dt.datetime.fromisoformat(case["now"])

    class Fixed(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat(now.isoformat())

    monkeypatch.setattr(timers, "datetime", types.SimpleNamespace(datetime=Fixed, date=dt.date,
                                                                 timedelta=dt.timedelta, time=dt.time))
    tool = timers.TimerTool(timers.Timers(tmp_path / f"{case['id']}.json"))
    for day, at, label in case["setup"]:
        tool.timers.handle({"action": "set", "at": at, "day": day, "label": label}, now)
    verdicts, number, last = [], 9, None
    before = sorted(i["due"][5:16] for i in tool.timers.items)
    for step in case["steps"]:
        if step["user"] != last:  # two calls in one reply share its turn
            number, last = number + 1, step["user"]
        talk = step.get("talk") or case.get("talk") or ""
        turn = types.SimpleNamespace(user=step["user"], number=number, talk=lambda t=talk: t)
        result = asyncio.run(tool.run(dict(step["args"]), turn))
        after = sorted(i["due"][5:16] for i in tool.timers.items)
        verdicts.append((f"{case['id']}#{len(verdicts)} {step['user'][:50]!r}", judge(step["expect"], before, after, result)))
        before = after
    return verdicts


def test_no_wrong_actions_on_the_case_table(monkeypatch, tmp_path):
    verdicts = [v for case in CASES for v in run_case(case, monkeypatch, tmp_path)]
    wrong = [step for step, v in verdicts if v in ("wrong", "no-ask")]
    extra = [step for step, v in verdicts if v == "extra question"]
    assert not wrong, wrong
    assert len(extra) <= MAX_EXTRA_QUESTIONS, extra
    assert len(verdicts) >= 60  # a real table, not a few
