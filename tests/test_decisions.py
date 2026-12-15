"""The side checks' registry (app/decisions.py): what needs no model."""

import pytest

from app import context, labelled
from app.decisions import Decision, all_decisions, numbered, starts, tool_named


class Lm:
    def __init__(self, answer):
        self.answer, self.asked = answer, []

    def ask(self, system, user, model=None, max_tokens=200, temperature=0.2, reasoning="none"):
        self.asked.append((system, user, max_tokens, temperature))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_every_check_is_registered_with_its_labelled_cases():
    decisions = all_decisions()
    assert set(decisions) == set(labelled.CASES) and all(labelled.CASES.values())
    assert {name for _, name, *_ in labelled.SIDE_CHECKS} <= set(decisions)
    # The names Holly asks them by, and the event log keeps their answers under.
    asked = {"taken_up", "offered_tool", "wants_report", "to_do", "job_tool", "about_the_past"}
    assert asked <= set(decisions)
    assert all(f'"{name}"' in open(context.__file__, encoding="utf-8").read() for name in asked)


def test_a_check_asks_once_and_reads_its_answer():
    d = Decision("test", "Is it a test? YES or NO.", lambda line: f"They say: {line}", "YES / NO", starts("YES"))
    lm = Lm(" yes, it is")
    assert d.ask(lm, "m", "Testing.") is True
    assert lm.asked == [("Is it a test? YES or NO.", "They say: Testing.", 4, 0)]
    assert d.ask(Lm("NO"), "m", "x") is False


def test_lm_studio_failing_is_the_fallback_quietly_and_raised_otherwise():
    d = Decision("test", "?", lambda x: x, "a tool's name", lambda text, x: text, fallback=None)
    assert d.ask(Lm(ConnectionError("gone")), "m", "x") is None
    with pytest.raises(ConnectionError):
        d.ask(Lm(ConnectionError("gone")), "m", "x", quiet=False)


def test_readers():
    assert tool_named(" Weather.", ("weather", "search")) == "weather"
    assert tool_named("NONE", ("weather",)) is None and tool_named("", ("weather",)) is None
    assert numbered("2.") == 2 and numbered("NONE") == 0 and numbered(" (3)") == 3
    assert starts("PAST")(" past, plainly") and not starts("PAST")("OTHER")


# Sure-asking: two orders, the odds of each answer word, acting only when sure in both.

from app import decisions as D  # noqa: E402

SURE = Decision("test_sure", "Is it a test?\n{options}\nReply with one word.", lambda line: f"They say: {line}",
                "YES / NO", starts("YES"), options=(("YES", "it is a test"), ("NO", "it isn't")), sure=0.7)


class OddsLm(Lm):
    """Answers from the order the options came in: `odds(prompt)` gives the first word's odds."""

    def __init__(self, odds):
        super().__init__("")
        self.odds_of, self.prompts = odds, []

    def ask_odds(self, system, user, model=None, max_tokens=4, temperature=0.0):
        self.prompts.append(system)
        odds = self.odds_of(system)
        return (max(odds, key=odds.get) if odds else ""), odds


def yes_first(system):
    return system.index("YES:") < system.index("NO:")


def test_sure_in_both_orders_is_the_answer_and_each_order_is_asked():
    lm = OddsLm(lambda s: {"YES": 0.9, "NO": 0.1})
    assert SURE.ask(lm, "m", "Testing.") is True
    assert [yes_first(p) for p in lm.prompts] == [True, False]  # both orders, the options put in the prompt
    odds = D.take_odds()
    assert odds["word"] == "YES" and len(odds["orders"]) == 2 and D.take_odds() is None  # taken once


def test_an_answer_that_follows_the_first_option_is_unsure_and_the_fallback():
    lm = OddsLm(lambda s: {"YES": 0.8, "NO": 0.2} if yes_first(s) else {"NO": 0.8, "YES": 0.2})
    assert SURE.ask(lm, "m", "x") is False  # its fallback
    assert D.take_odds()["word"] is None
    unsure = dataclasses_replace(SURE, unsure="ASK")
    assert unsure.ask(lm, "m", "x") == "ASK"


def test_one_order_under_the_threshold_is_unsure():
    lm = OddsLm(lambda s: {"YES": 0.95} if yes_first(s) else {"YES": 0.6, "NO": 0.4})
    assert SURE.ask(lm, "m", "x") is False and D.take_odds()["word"] is None


def test_no_logprobs_reads_the_text_as_before():
    class NoOdds(Lm):
        def ask_odds(self, *a, **k):
            return "YES", None
    assert SURE.ask(NoOdds(""), "m", "x") is True and D.take_odds() is None
    assert SURE.ask(Lm("yes"), "m", "x") is True  # a stand-in with no ask_odds at all


def test_a_word_split_into_tokens_counts_to_it_and_a_shared_start_to_neither():
    assert D.word_odds({"PA": 0.6, "OTHER": 0.3, "PAS": 0.05}, ["PAST", "OTHER"]) == {"PAST": 0.65, "OTHER": 0.3}
    assert D.word_odds({"N": 0.5, "NO": 0.3}, ["NO", "NONE"]) == {"NO": 0.3, "NONE": 0.0}
    assert D.verdict([{"A": 0.8, "B": 0.2}, {"A": 0.75}], 0.7) == "A"
    assert D.verdict([{"A": 0.8}, {"A": 0.65}], 0.7) is None and D.verdict([], 0.7) is None


def test_off_by_default_every_registered_check_asks_once_as_before():
    assert all(d.sure is None for d in all_decisions().values())


def test_lm_studio_failing_while_sure_asking_is_the_fallback_quietly():
    class Gone(Lm):
        def ask_odds(self, *a, **k):
            raise ConnectionError("gone")
    assert SURE.ask(Gone(""), "m", "x") is False
    with pytest.raises(ConnectionError):
        SURE.ask(Gone(""), "m", "x", quiet=False)


def dataclasses_replace(d, **kw):
    import dataclasses
    return dataclasses.replace(d, **kw)


def test_holly_keeps_a_sure_asked_checks_odds_with_the_turn_and_replays_its_answer(make_holly):
    import asyncio

    from tests.conftest import FakeLm

    holly = make_holly(FakeLm())
    lm = OddsLm(lambda s: {"YES": 0.9, "NO": 0.1})
    got = asyncio.run(holly._decide("test_sure", SURE.ask, lm, "m", "Testing."))
    assert got is True and holly._turn["odds"]["test_sure"]["word"] == "YES"
    holly._turn, holly.replaying = {}, {"test_sure": False}
    assert asyncio.run(holly._decide("test_sure", SURE.ask, lm, "m", "Testing.")) is False  # as it gave then
    assert "odds" not in holly._turn


def test_a_check_with_its_options_apart_asked_plainly_gets_them_in_its_prompt_in_order():
    d = Decision("test_opts", "Is it?\n{options}\nOne word.", lambda x: x, "YES / NO", starts("YES"),
                 options=(("YES", "it is"), ("NO", "it isn't")))
    lm = Lm("YES")
    assert d.ask(lm, "m", "x") is True
    assert lm.asked[0][0] == "Is it?\nYES: it is\nNO: it isn't\nOne word."
