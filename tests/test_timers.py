"""Timers and reminders: set, listed, cancelled, due, and kept when an announcement fails."""

import datetime as dt

from app import timers
from app.timers import Timers

NOW = dt.datetime(2026, 11, 22, 12, 0)


def test_set_list_cancel(tmp_path):
    t = Timers(tmp_path / "timers.json")
    assert t.handle({"action": "list"}, NOW) == "Nothing is set."
    assert t.handle({"action": "set", "label": "pasta", "duration": "20 minutes"}, NOW).startswith(
        "Set: pasta, due 12:20 today, in 20 minutes.")
    assert t.handle({"action": "set", "label": "ring Mum", "at": "19:30", "day": "tomorrow"}, NOW).startswith(
        "Set: ring Mum, due 19:30 tomorrow")
    assert [i["kind"] for i in t.items] == ["timer", "reminder"]
    listed = t.handle({"action": "list"}, NOW)
    assert listed.index("pasta") < listed.index("ring Mum")
    # Kept on disk: a fresh Timers sees them.
    assert len(Timers(tmp_path / "timers.json").items) == 2
    assert t.handle({"action": "cancel", "label": "the pasta timer"}, NOW) == "Cancelled: pasta."
    assert t.handle({"action": "cancel", "label": "fish pie"}, NOW).startswith(
        "Not done: there's nothing set called 'fish pie'")
    assert t.handle({"action": "cancel", "label": "all"}, NOW) == "Cancelled: ring Mum."


def test_the_list_says_the_time_now_and_to_give_whats_left_as_it_is(tmp_path):
    """Told "in 5 minutes" by the timer, he said "about a minute", counting on from his
    own guesses a turn before: the list gives the time now, and how long is left, worked
    out here, to be said exactly as given."""
    t = Timers(tmp_path / "timers.json")
    t.handle({"action": "set", "label": "pasta", "duration": "10 minutes"}, NOW)
    listed = t.handle({"action": "list"}, NOW + dt.timedelta(minutes=5))
    assert listed.startswith("Set: pasta (timer), due 12:10 today, in 5 minutes.")
    assert listed.endswith("(It's 12:05 now. Say how long is left exactly as given here; never work it "
                           "out yourself.)")
    # Part of a minute gone: rounded to the nearest.
    assert "in 4 minutes" in t.handle({"action": "list"}, NOW + dt.timedelta(minutes=5, seconds=40))


def test_cancel_matches_whole_words(tmp_path):
    t = Timers(tmp_path / "timers.json")
    t.handle({"action": "set", "label": "tea", "duration": "5 minutes"}, NOW)
    assert t.handle({"action": "cancel", "label": "teapot"}, NOW).startswith("Not done: there's nothing")
    # No words to go on: the only one set.
    assert t.handle({"action": "cancel", "label": "the timer"}, NOW) == "Cancelled: tea."


def test_bad_requests_say_how_to_fix_them(tmp_path):
    t = Timers(tmp_path / "timers.json")
    assert "needs a 'duration'" in t.handle({"action": "set", "label": "x"}, NOW)
    assert t.handle({"action": "set", "label": "x", "at": "09:00", "day": "today"}, NOW).startswith("Not done: nothing set")
    assert not t.items


def test_due_and_put_back(tmp_path):
    t = Timers(tmp_path / "t.json")
    t.handle({"action": "set", "label": "ring Mum", "at": "12:05"}, NOW)
    assert not t.due(NOW)
    due = t.due(NOW + dt.timedelta(minutes=5))
    assert [i["label"] for i in due] == ["ring Mum"] and not t.items
    # The announcement failed: kept, on disk too, and not due again at once.
    t.put_back(due, NOW + dt.timedelta(minutes=5))
    assert len(t.items) == 1 and Timers(tmp_path / "t.json").items
    assert not t.due(NOW + dt.timedelta(minutes=5, seconds=30))
    again = t.due(NOW + dt.timedelta(minutes=6, seconds=1))
    assert [i["label"] for i in again] == ["ring Mum"]
    said = timers.announcement(again, NOW + dt.timedelta(minutes=12))
    assert "came due at 12:05" in said and "couldn't say so then" in said
    # Twice the wait the second time.
    t.put_back(again, NOW + dt.timedelta(minutes=6))
    assert t.items[0]["retry"] == "2026-11-22T12:08:00"
    assert "hasn't been announced" in t.handle({"action": "list"}, NOW + dt.timedelta(minutes=7))


def test_announcement():
    item = {"label": "pasta", "due": NOW.isoformat(), "kind": "timer"}
    assert "it's due now" in timers.announcement([item], NOW + dt.timedelta(minutes=1))
    late = timers.announcement([item], NOW + dt.timedelta(days=1))
    assert "while you were switched off" in late and "on Sunday 22 November 2026" in late
    assert "call the tool now" in late  # a timer to play music plays it


def test_announcement_says_it_came_due_only_when_its_late():
    item = {"label": "pasta", "due": NOW.isoformat(), "kind": "timer"}
    assert "it's due now" in timers.announcement([item], NOW + dt.timedelta(minutes=2))
    late = timers.announcement([item], NOW + dt.timedelta(minutes=3))
    # The same day: just the time it was due.
    assert "The timer 'pasta': it came due at 12:00, while you were switched off." in late


def test_unreadable_file_starts_empty(tmp_path):
    (tmp_path / "t.json").write_text("{not json", encoding="utf-8")
    assert Timers(tmp_path / "t.json").items == []



def test_what_they_said_how_long_is_read():
    from app.timers import said_duration

    assert said_duration("In five minutes, could you remind me to ring Jo?") == "5 minutes"
    assert said_duration("remind me in 20 mins to stir it") == "20 mins"
    assert said_duration("Wake me in half an hour.") == "half an hour"
    assert said_duration("in an hour, check the oven") == "an hour"
    assert said_duration("Remind me at six to ring Jo.") is None
    assert said_duration("in five minutes, and again in ten minutes") is None  # two: not plain


def test_their_duration_beats_a_time_he_worked_out(tmp_path):
    """"In five minutes, remind me..." got 'at': '12:05' at 10:52 (29 November)."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool, Timers

    tool = TimerTool(Timers(tmp_path / "timers.json"))
    said = SimpleNamespace(user="In five minutes, could you remind me to watch the snooker?")
    result = asyncio.run(tool.run({"action": "set", "at": "23:59", "label": "snooker"}, said))
    assert "in 5 minutes" in result
    # A time of day they said themselves stands.
    import datetime
    at = f"{datetime.datetime.now() + datetime.timedelta(hours=2):%H:%M}"
    result = asyncio.run(tool.run({"action": "set", "at": at, "label": "bins"},
                                  SimpleNamespace(user=f"Remind me at {at} to put the bins out.")))
    assert f"due {at}" in result


import pytest  # noqa: E402

from app.timers import said_time  # noqa: E402


@pytest.mark.parametrize("said, times", [
    ("Holly, set a reminder for half past seven tomorrow to ring the garage.", ["07:30", "19:30"]),
    ("remind me at half past seven tomorrow morning", ["07:30"]),
    ("Remind me at 15:36 to put the bins out.", ["15:36"]),
    ("remind me at 7 tonight", ["19:00"]), ("at 7pm", ["19:00"]), ("remind me at seven", ["07:00", "19:00"]),
    ("quarter to eight", ["07:45", "19:45"]), ("ten past six in the evening", ["18:10"]),
    ("at 7.30", ["07:30", "19:30"]), ("remind me at midday", ["12:00"]), ("07:30 please", ["07:30"]),
    ("half six", ["06:30", "18:30"]),
    ("In five minutes, remind me", None), ("Same time tomorrow", None),
    ("remind me at 7 to call Jo, she's home by half six", None),  # two times: not ours to pick
])
def test_said_time(said, times):
    assert said_time(said) == times


def test_a_time_that_could_be_either_is_asked_not_guessed(tmp_path):
    """"Half past seven tomorrow" was set for 19:30; they meant the morning (1 December)."""
    import asyncio
    from types import SimpleNamespace

    from app.scenarios import NOT_DONE_TOLD
    from app.timers import TimerTool, Timers

    tool = TimerTool(Timers(tmp_path / "timers.json"))
    asked = SimpleNamespace(user="Holly, set a reminder for half past seven tomorrow to ring the garage.")
    out = asyncio.run(tool.run({"action": "set", "at": "19:30", "day": "tomorrow", "label": "ring the garage"}, asked))
    assert NOT_DONE_TOLD.search(out) and "07:30 or 19:30" in out and not tool.timers.items
    # Their answer, "Morning.", names no time: his 07:30 stands.
    out = asyncio.run(tool.run({"action": "set", "at": "07:30", "day": "tomorrow", "label": "ring the garage"},
                               SimpleNamespace(user="Morning.")))
    assert "07:30 tomorrow" in out
    # Said with "morning", his reading of it is put right.
    out = asyncio.run(tool.run({"action": "set", "at": "19:30", "day": "tomorrow", "label": "garage"},
                               SimpleNamespace(user="Remind me at half past seven tomorrow morning")))
    assert "07:30 tomorrow" in out


def test_morning_answers_the_timers_question_and_sets_it(tmp_path):
    """"Morning or evening?" / "Morning.": he said "Done." and set nothing (1 December). The timer
    waits on their answer (tools.Tool.waiting), and their answer sets what it asked about."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool, Timers

    tool = TimerTool(Timers(tmp_path / "timers.json"))
    asyncio.run(tool.run({"action": "set", "at": "19:30", "day": "tomorrow", "label": "ring the garage"},
                         SimpleNamespace(user="Remind me at half past seven tomorrow to ring the garage.", number=4)))
    assert tool.waiting and tool.answers("Morning.", 5) and not tool.answers("Morning.", 7)
    assert not tool.answers("I am off now.", 5)  # "am" alone isn't the morning
    # Whatever he passes with it, their answer sets what was asked about.
    out = asyncio.run(tool.run({"action": "list"}, SimpleNamespace(user="Morning.", number=5)))
    assert "07:30 tomorrow" in out and not tool.waiting and len(tool.timers.items) == 1


def test_no_day_takes_the_sooner_a_named_day_asks():
    # "Remind me at five", at 16:00: 17:00 today, not asked (the code review, 1 December).
    import datetime

    from app.timers import TimerTool

    four = datetime.datetime(2026, 12, 1, 16, 0)
    out = TimerTool._their_time({"action": "set", "at": "05:00", "label": "oven"}, "remind me at five", four)
    assert isinstance(out, dict) and out["at"] == "17:00"
    asked = TimerTool._their_time({"action": "set", "at": "17:00", "day": "tomorrow", "label": "oven"},
                                  "remind me at five tomorrow", four)
    assert isinstance(asked, str) and "05:00 or 17:00" in asked
