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
    assert t.handle({"action": "cancel", "label": "the pasta timer"}, NOW) == (
        "Cancelled: pasta, which was due 12:20 today, in 20 minutes.")
    assert t.handle({"action": "cancel", "label": "fish pie"}, NOW).startswith(
        "Not done: there's nothing set called 'fish pie'")
    assert t.handle({"action": "cancel", "label": "all"}, NOW).startswith(
        "Cancelled: ring Mum, which was due 19:30 tomorrow")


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
    assert t.handle({"action": "cancel", "label": "the timer"}, NOW).startswith("Cancelled: tea, which was due")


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


def test_a_weekday_the_talk_gave_another_date_is_asked_about(tmp_path):
    # "Friday lunchtime", the fight just found to be on Friday the 11th: he set Friday the 4th
    # (1 December). Two days it could be: asked, and the answer sets the one they meant.
    import asyncio
    import datetime
    from types import SimpleNamespace

    from app.timers import TimerTool, Timers, other_dates

    now = datetime.datetime(2026, 12, 1, 16, 51)
    talk = "They fight on Friday, December 11, 2026. Ring walks at 1am on Saturday, December 12."
    assert other_dates("Friday", talk, now) == [datetime.date(2026, 12, 11)]
    assert other_dates("Friday 11 December", talk, now) == [] and other_dates("Friday", "no dates", now) == []
    assert other_dates("Friday", "Friday, December 4", now) == []  # the nearer one itself: nothing to ask
    tool = TimerTool(Timers(tmp_path / "t.json"))
    if datetime.date.today() > datetime.date(2026, 12, 3):
        return  # the run's own now decides the nearer Friday; the dates above are 1 December's
    out = asyncio.run(tool.run({"action": "set", "at": "13:00", "day": "Friday", "label": "snacks"},
                               SimpleNamespace(user="Remind me Friday lunchtime.", number=3, talk=lambda: talk)))
    assert out.startswith("Not done:") and "Friday 11 December" in out and not tool.timers.items
    assert tool.answers("The 11th.", 4) and not tool.answers("Hmm.", 4)
    out = asyncio.run(tool.run({"action": "set", "at": "13:00", "day": "Friday", "label": "snacks"},
                               SimpleNamespace(user="The 11th.", number=4, talk=lambda: "")))
    assert "11 December" in out and len(tool.timers.items) == 1


def test_a_weekday_they_said_alone_is_asked_about_whatever_date_he_gave():
    """Told to give the date, he dated the nearer Friday himself ("Friday 4 December"), 4 runs in
    10, and the ask on a bare "Friday" never came (1 December). The crew's words decide: they said
    "Friday" alone, the talk dated another; unless he chose that other, or they said "this Friday"."""
    import datetime

    from app.timers import unsure_day

    now = datetime.datetime(2026, 12, 1, 16, 51)
    talk = "search: They fight on Friday, December 11, 2026.\nholly: Friday 11 December, in Cardiff."
    both = [datetime.date(2026, 12, 4), datetime.date(2026, 12, 11)]
    crew = "Remind me on Friday at lunchtime to get the snacks in."
    assert unsure_day({"at": "12:00", "day": "Friday"}, crew, talk, now) == both
    assert unsure_day({"at": "12:00", "day": "Friday 4 December"}, crew, talk, now) == both
    assert unsure_day({"at": "12:00", "day": "Friday 11 December"}, crew, talk, now) == []
    assert unsure_day({"at": "12:00", "day": "Friday 4 December"}, "Remind me this Friday at noon.", talk, now) == []
    assert unsure_day({"at": "12:00", "day": "Friday 4 December"}, "Remind me on the 4th at noon.", talk, now) == []
    assert unsure_day({"at": "12:00", "day": "Friday"}, crew, "holly: nothing dated", now) == []


def test_a_time_a_lookup_gave_is_when_it_starts():
    """Asked to remind them about the boxing, he set it for the ring walks, 1am, the time the search
    gave (1 December). A time from a lookup, with none from the crew: asked how long before. Not a
    time the crew said, nor his own reminder's, nor when they said "then"."""
    from app.timers import lookup_time

    talk = ("crew: When is the fight on?\nsearch: The ring walks are expected at 1am GMT on Saturday.\n"
            "holly: Ring walks at 1am on the Saturday.\ntimer: Set: the boxing, due 13:00 on Friday 4 December.")
    assert lookup_time("01:00", "Could you remind me about it?", talk)
    assert not lookup_time("01:00", "Remind me then.", talk)
    assert not lookup_time("01:00", "Remind me at 1am.", talk)
    assert not lookup_time("13:00", "Move it to the 11th.", talk)  # his reminder's time, not a lookup's
    assert not lookup_time("01:00", "Remind me about it.", talk + "\ncrew: Wake me at 1am, mind.")
    assert not lookup_time("noon", "Remind me.", talk)


def test_how_long_before_is_asked_and_the_answer_sets_it_that_early(tmp_path):
    import asyncio
    import datetime
    from types import SimpleNamespace

    from app.timers import TimerTool, Timers

    tool = TimerTool(Timers(tmp_path / "t.json"))
    sat = datetime.date.today() + datetime.timedelta(days=(5 - datetime.date.today().weekday()) % 7 or 7) \
        + datetime.timedelta(days=7)
    talk = f"search: The ring walks are expected at 1am GMT on Saturday, {sat:%B} {sat.day}."
    day = f"Saturday {sat.day} {sat:%B}"
    out = asyncio.run(tool.run({"action": "set", "at": "01:00", "day": day, "label": "the boxing"},
                               SimpleNamespace(user="Could you remind me about it?", number=3, talk=lambda: talk)))
    assert out.startswith("Not done, nothing set: 01:00 is when it starts") and not tool.timers.items
    assert tool.answers("Half an hour before.", 4) and tool.answers("Two hours before, please.", 4)
    assert tool.answers("At the start is fine.", 4) and not tool.answers("Hmm.", 4)
    out = asyncio.run(tool.run({"action": "set", "at": "01:00", "day": day, "label": "the boxing"},
                               SimpleNamespace(user="Two hours before, please.", number=4, talk=lambda: talk)))
    fri = sat - datetime.timedelta(days=1)
    assert [i["due"] for i in tool.timers.items] == [f"{fri.isoformat()}T23:00:00"], out


def test_his_weekday_alone_takes_the_date_the_talk_gave():
    """Asked "remind me about it", he passed "Saturday" for the fight's, the talk's only dated
    Saturday, and was made to ask which, 10 runs in 10 (1 December). The crew said no day: it's the
    one he took from the talk. When they said it, or the talk dates two, it's theirs to say."""
    import datetime

    from app.timers import talk_day

    now = datetime.datetime(2026, 12, 1, 16, 51)
    talk = "search: The ring walks are at 1am GMT on Saturday, December 12."
    assert talk_day({"day": "Saturday"}, "Could you remind me about it?", talk, now) == "12 December"
    assert talk_day({"day": "Saturday"}, "Remind me on Saturday.", talk, now) is None
    assert talk_day({"day": "Saturday 12 December"}, "Remind me about it.", talk, now) is None
    assert talk_day({"day": "Saturday"}, "Remind me.", talk + " Or Saturday, December 19.", now) is None
    assert talk_day({"day": "Saturday"}, "Remind me.", "search: nothing dated", now) is None


def test_the_talk_a_tool_sees_says_who_said_each_line_and_goes_back_by_turns():
    """The fight was looked up four turns before "Friday": sixteen messages back, out of a window of
    eight (1 December). By turns, with who said each, a tool's answer named by its call."""
    from app.tools import recent_talk

    history = [{"role": "user", "content": "When's the fight?"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"name": "search"}}]},
               {"role": "tool", "tool_call_id": "a", "content": "Ring walks at 1am\non Saturday."},
               {"role": "assistant", "content": "1am, Saturday."}]
    for i in range(4):
        history += [{"role": "user", "content": f"line {i}"}, {"role": "assistant", "content": "Right."}]
    talk = recent_talk(history)
    assert "search: Ring walks at 1am on Saturday." in talk and "crew: When's the fight?" in talk
    assert "holly: 1am, Saturday." in talk
    assert "When's the fight" not in recent_talk(history, turns=4)


def test_a_time_and_a_duration_both_is_not_guessed(tmp_path):
    """"01:00" and "1 hour", meaning an hour before: a timer went for an hour from now (1 December)."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool, Timers

    tool = TimerTool(Timers(tmp_path / "t.json"))
    out = asyncio.run(tool.run({"action": "set", "at": "01:00", "day": "tomorrow", "duration": "1 hour", "label": "x"},
                               SimpleNamespace(user="Remind me about it.", number=2, talk=lambda: "")))
    assert out.startswith("Not done, nothing set") and not tool.timers.items


def test_the_monitor_warns_in_the_last_tenth_between_a_minute_and_a_quarter_hour(tmp_path):
    t = Timers(tmp_path / "t.json")
    for label, duration in (("eggs", "30 seconds"), ("tea", "5 minutes"), ("pasta", "20 minutes"),
                            ("roast", "2 hours"), ("bread", "10 hours")):
        t.handle({"action": "set", "label": label, "duration": duration}, NOW)
    t.handle({"action": "set", "label": "ring Jo", "at": "19:30", "day": "tomorrow"}, NOW)
    assert all(i["set"] == NOW.isoformat() for i in t.items)
    warn = {i["label"]: dt.datetime.fromisoformat(i["due"]) - dt.datetime.fromisoformat(timers.warn_from(i))
            for i in t.items}
    assert warn == {"eggs": dt.timedelta(seconds=15),  # never more than its last half
                    "tea": dt.timedelta(minutes=1),  # at least a minute
                    "pasta": dt.timedelta(minutes=2),  # its last tenth
                    "roast": dt.timedelta(minutes=12),
                    "bread": dt.timedelta(minutes=15),  # no more than a quarter of an hour
                    "ring Jo": dt.timedelta(minutes=15)}
    # Set before "set" was kept: its last minute.
    assert timers.warn_from({"label": "old", "due": "2026-11-22T12:20:00", "kind": "timer"}) == "2026-11-22T12:19:00"
