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
    # Kept, on disk too, while it's announced, and not due again meanwhile (the code review, 2 December).
    assert [i["label"] for i in due] == ["ring Mum"] and Timers(tmp_path / "t.json").items
    assert not t.due(NOW + dt.timedelta(minutes=6))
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
    # Said: off the list, on disk too.
    t.said(t.due(NOW + dt.timedelta(minutes=9)))
    assert not t.items and not Timers(tmp_path / "t.json").items


def test_one_due_is_not_lost_if_he_stops_while_announcing_it(tmp_path):
    t = Timers(tmp_path / "t.json")
    t.handle({"action": "set", "label": "ring Mum", "at": "12:05"}, NOW)
    t.due(NOW + dt.timedelta(minutes=5))  # and then he stops, nothing said
    again = Timers(tmp_path / "t.json").due(NOW + dt.timedelta(minutes=8))
    assert [i["label"] for i in again] == ["ring Mum"]
    t.handle({"action": "cancel", "label": "ring Mum"}, NOW + dt.timedelta(minutes=8))
    t.put_back(again, NOW + dt.timedelta(minutes=8))  # cancelled meanwhile: stays cancelled
    assert not t.items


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


def test_am_as_and_ah_are_not_durations():
    """"as", "am" and "ah" were a second, a minute and an hour (the code review, 2 December)."""
    from app.timers import parse_duration

    assert parse_duration("as soon as I am back, ah well") is None
    assert parse_duration("an hour and a half") == dt.timedelta(minutes=90)
    assert parse_duration("half an hour") == dt.timedelta(minutes=30)
    assert parse_duration("20m") == dt.timedelta(minutes=20) and parse_duration("1h30") == dt.timedelta(minutes=90)
    assert parse_duration("a minute") == dt.timedelta(minutes=1)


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
    ("at ten past six", ["06:10", "18:10"]), ("at 10 to 7 tonight", ["18:50"]),  # not "at ten" (the review)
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
    # Said with "morning", his 19:30 is refused, naming theirs (not changed for him: the fifth review).
    line = SimpleNamespace(user="Remind me at half past seven tomorrow morning")
    out = asyncio.run(tool.run({"action": "set", "at": "19:30", "day": "tomorrow", "label": "garage"}, line))
    assert out.startswith("Not done, nothing set") and "07:30" in out and len(tool.timers.items) == 1
    out = asyncio.run(tool.run({"action": "set", "at": "07:30", "day": "tomorrow", "label": "garage"}, line))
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

    from app.timers import time_mismatch

    four = datetime.datetime(2026, 12, 1, 16, 0)
    assert time_mismatch({"action": "set", "at": "17:00", "label": "oven"}, "remind me at five", four) is None
    kind, why = time_mismatch({"action": "set", "at": "05:00", "label": "oven"}, "remind me at five", four)
    assert kind == "refuse" and "17:00 today" in why  # told the next five o'clock, not set at 05:00
    kind, asked = time_mismatch({"action": "set", "at": "17:00", "day": "tomorrow", "label": "oven"},
                                "remind me at five tomorrow", four)
    assert kind == "half" and "05:00 or 17:00" in asked
    # His "tomorrow", none of theirs: "Wake me up at seven", at 21:30, is 07:00 (a held-out line).
    late = datetime.datetime(2026, 12, 2, 21, 30)
    assert time_mismatch({"at": "07:00", "day": "tomorrow"}, "Wake me up at seven, would you?", late) is None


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
    # Not asked first (he'd listed the timers instead): "Half an hour before." with the fight's own
    # start passed was set for 01:00 (2 December). Refused, with the sum done for him; his 00:30 is set.
    tool = TimerTool(Timers(tmp_path / "t2.json"))
    half = SimpleNamespace(user="Half an hour before.", number=3, talk=lambda: talk)
    out = asyncio.run(tool.run({"action": "set", "at": "01:00", "day": day, "label": "the boxing"}, half))
    assert out.startswith("Not done, nothing set") and f"00:30 on Saturday {sat.day}" in out and not tool.timers.items
    out = asyncio.run(tool.run({"action": "set", "at": "00:30", "day": f"{sat.day} {sat:%B}", "label": "the boxing"}, half))
    assert [i["due"] for i in tool.timers.items] == [f"{sat.isoformat()}T00:30:00"], out
    # Passed as half an hour from now, or with no time, or his own sum: refused, nothing set (2 December: he
    # listed, asked when, then set half an hour from now).
    for i, args in enumerate(({"action": "set", "duration": "30 minutes", "label": "the boxing"},
                              {"action": "set", "label": "the boxing"},
                              {"action": "set", "at": "16:53", "label": "the boxing"})):
        tool = TimerTool(Timers(tmp_path / f"e{i}.json"))
        out = asyncio.run(tool.run(args, SimpleNamespace(user="Half an hour before.", number=3, talk=lambda: talk)))
        assert out.startswith("Not done") and not tool.timers.items, out
    # Asked to remind them about it, he listed the timers: asked how long before, the time from the talk.
    tool = TimerTool(Timers(tmp_path / "e9.json"))
    out = asyncio.run(tool.run({"action": "list"}, SimpleNamespace(user="Could you remind me about it?", number=3,
                                                                   talk=lambda: talk)))
    assert out.startswith("Not done, nothing set: by what you found, it's at 01:00") and tool.waiting == "how long before"
    guess = TimerTool(Timers(tmp_path / "e8.json"))  # a duration of his own: asked all the same
    out = asyncio.run(guess.run({"action": "set", "day": "Friday", "duration": "2 weeks", "label": "the boxing"},
                                SimpleNamespace(user="Could you remind me about it?", number=3, talk=lambda: talk)))
    assert out.startswith("Not done, nothing set: by what you found") and not guess.timers.items
    # Their answer passed as a duration ("30 minutes" for "Half an hour before."): their answer in the wrong form, so
    # the sum is the tool's (refused, he never set it, 3 runs in 3: the evals, 2 December).
    answer = SimpleNamespace(user="Half an hour before.", number=4, talk=lambda: talk)
    out = asyncio.run(tool.run({"action": "set", "duration": "30 minutes", "label": "the boxing"}, answer))
    assert [(i["due"], i["label"]) for i in tool.timers.items] == [(f"{sat.isoformat()}T00:30:00", "the boxing")], out
    # Not when they name something else, or another lookup gave a time too.
    tool = TimerTool(Timers(tmp_path / "e10.json"))
    out = asyncio.run(tool.run({"action": "set", "duration": "30 minutes", "label": "leaving"},
                               SimpleNamespace(user="Half an hour before I leave.", number=3, talk=lambda: talk)))
    assert not tool.timers.items or tool.timers.items[0]["due"][:10] != sat.isoformat(), out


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


def test_their_day_beats_his_and_a_part_of_the_day_is_kept(tmp_path):
    """"Remind me ... on Tuesday evening", with a memory of a Friday lunchtime reminder beside it: he
    set Friday 12:00 (2 December). Their day stands, and with a part of the day and no time, his
    time outside it is asked about; their answer sets it."""
    import asyncio
    import datetime
    from types import SimpleNamespace

    from app.timers import TimerTool, Timers, day_mismatch, in_part, part_said

    wed = datetime.datetime(2026, 12, 2, 13, 32)
    crew = "Holly, could you remind me that I need to take Jo to get her car MOT'd on Tuesday evening?"

    def mismatch(args, line, talk=""):
        return day_mismatch(args, line, talk, wed)

    assert "Tuesday 8 December" in mismatch({"at": "12:00", "day": "Friday"}, crew)
    assert mismatch({"at": "12:00", "day": "Tuesday"}, crew) is None
    assert mismatch({"at": "12:00", "day": "8 December"}, crew) is None  # the same day, dated
    assert mismatch({"at": "19:00"}, "Remind me at seven to ring Jo, she's back on Tuesday.") is None
    assert "Thursday 3 December" in mismatch({"at": "09:00", "day": "Friday"}, "Remind me tomorrow at nine.")
    assert mismatch({"at": "09:00", "day": "Friday"}, "Not Tuesday, remind me Friday at nine.") is None
    assert "Tuesday 8 December" in mismatch({"at": "09:00", "day": "Friday"}, "Remind me on the 8th of December.")
    assert "Tuesday 8 December" in mismatch({"at": "09:00", "day": "Friday"}, "Remind me on December 8th.")
    # A bare weekday names the day, not the week: his later Friday stands, the one the talk dated.
    fight = "No, not that Friday. Cancel it: I wanted it on the Friday the fight is on."
    dated = "search: Joshua and Fury fight on Friday, December 11, in Cardiff."
    assert mismatch({"at": "13:00", "day": "Friday 11 December"}, fight, dated) is None
    assert mismatch({"at": "13:00", "day": "Saturday 12 December"}, fight, dated)
    # Nothing dating it, nor a word of which week: next week's Friday for "Friday" is told, not set.
    assert "the next Friday is Friday 4 December" in mismatch({"at": "18:00", "day": "11 December"},
                                                              "Remind me on Friday at 6pm to ring Jo")
    for line in ("Remind me on Friday next week at 6pm.", "Remind me a week Friday at 6pm.", "Remind me Friday 11 at 6pm.",
                 "Remind me on the 11th, that's the Friday, at 6pm.", "On Friday, not this Friday, the one after."):
        assert mismatch({"at": "18:00", "day": "11 December"}, line) is None, line
    assert mismatch({"at": "10:00", "day": "11 December"}, "Remind me on Friday at 10am about Sam's 40th.")
    assert part_said(crew) == "evening" and part_said("Morning, Holly, remind me on Friday to ring Jo.") is None
    assert part_said("this afternoon or this evening") is None
    assert not in_part("12:00", "evening") and in_part("16:00", "evening") and in_part("00:30", "tonight")

    tool = TimerTool(Timers(tmp_path / "t.json"))
    out = asyncio.run(tool.run({"action": "set", "at": "12:00", "day": "Friday", "label": "the MOT"},
                               SimpleNamespace(user=crew, number=1, talk=lambda: "")))
    assert out.startswith("Not done, nothing set") and "Tuesday" in out and "evening" in out and not tool.timers.items
    assert not tool.waiting  # told, not a question for the crew: he calls again
    out = asyncio.run(tool.run({"action": "set", "at": "12:00", "day": "Tuesday", "label": "the MOT"},
                               SimpleNamespace(user=crew, number=1, talk=lambda: "")))
    assert out.startswith("Not done, nothing set") and tool.waiting == "what time" and not tool.timers.items
    assert tool.answers("Let's say 4pm.", 2) and tool.answers("Seven.", 2) and not tool.answers("Hmm.", 2)
    out = asyncio.run(tool.run({"action": "set", "at": "12:00", "day": "Tuesday", "label": "the MOT"},
                               SimpleNamespace(user="Seven.", number=2, talk=lambda: "")))  # the one asked about, again
    due = datetime.datetime.fromisoformat(tool.timers.items[0]["due"])
    assert due.weekday() == 1 and due.hour == 19, out


def pin_clock(monkeypatch, when: dt.datetime) -> None:
    """app.timers's clock stopped at `when`."""
    import types

    class Fixed(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromisoformat(when.isoformat())

    monkeypatch.setattr(timers, "datetime", types.SimpleNamespace(
        datetime=Fixed, date=dt.date, timedelta=dt.timedelta, time=dt.time))


import pytest  # noqa: E402


# A Wednesday; a Friday morning, the Friday one due today; a Tuesday morning, the Tuesday one today
# (the code review, 2 December: the weekday said on its own day was always next week's).
@pytest.mark.parametrize("when", [dt.datetime(2026, 12, 2, 13, 32), dt.datetime(2026, 12, 4, 9, 0),
                                  dt.datetime(2026, 12, 8, 9, 0)])
def test_cancel_by_a_name_two_share_takes_the_one_they_said_or_asks(tmp_path, monkeypatch, when):
    """"Cancel the Friday reminder": he passed its label, and the Tuesday one by that name went too
    (2 December). Their words single one out; if they don't, he's to ask; "both" cancels both."""
    import asyncio
    import datetime
    from types import SimpleNamespace

    from app.timers import TimerTool, Timers

    pin_clock(monkeypatch, when)

    def two() -> TimerTool:
        tool = TimerTool(Timers(tmp_path / f"t{len(list(tmp_path.iterdir()))}.json"))
        for day, at in (("Friday", "12:00"), ("Tuesday", "16:00")):
            tool.timers.handle({"action": "set", "at": at, "day": day, "label": "take Jo for the MOT"})
        return tool

    def run(tool, args, user, number=1):
        return asyncio.run(tool.run(args, SimpleNamespace(user=user, number=number, talk=lambda: "")))

    cancel = {"action": "cancel", "label": "take Jo for the MOT"}
    tool = two()
    out = run(tool, cancel, "Could you cancel the Friday reminder that you set?")
    left = [datetime.datetime.fromisoformat(i["due"]).weekday() for i in tool.timers.items]
    assert out.startswith("Cancelled:") and left == [1], out
    tool = two()
    out = run(tool, cancel, "Cancel the MOT reminder.")
    assert out.startswith("Not done, nothing cancelled") and len(tool.timers.items) == 2
    assert tool.answers("The Tuesday one.", 2) and tool.answers("Both.", 2) and not tool.answers("Hmm.", 2)
    out = run(tool, cancel, "The Tuesday one.", 2)
    left = [datetime.datetime.fromisoformat(i["due"]).weekday() for i in tool.timers.items]
    assert out.startswith("Cancelled:") and left == [4], out
    tool = two()
    run(tool, cancel, "Cancel both MOT reminders.")
    assert not tool.timers.items
    tool = two()
    # His day alone doesn't pick one: they named none, so it's his guess, and a wrong guess loses a reminder. Asked
    # (the ninth review; it used to narrow it).
    out = run(tool, dict(cancel, day="Tuesday"), "Cancel the MOT reminder.")
    assert out.startswith("Not done, nothing cancelled") and len(tool.timers.items) == 2, out
    # "No, keep them both" isn't an answer, and "that's all" isn't all of them (the code review).
    tool = two()
    run(tool, cancel, "Cancel the MOT reminder.")
    assert not tool.answers("No, keep them both.", 2)
    tool = two()
    out = run(tool, cancel, "Cancel the Friday MOT reminder, that's all.")
    assert out.startswith("Cancelled:") and len(tool.timers.items) == 1, out
    # A label that's only which one ("the Friday one") still finds it (2 December).
    tool = two()
    out = run(tool, {"action": "cancel", "label": "Friday MOT reminder"}, "Could you cancel the Friday MOT reminder?")
    assert out.startswith("Cancelled:") and [datetime.datetime.fromisoformat(i["due"]).weekday()
                                             for i in tool.timers.items] == [1], out
    tool = two()
    out = run(tool, {"action": "cancel", "label": "Friday one"}, "Cancel the Friday one.")
    assert out.startswith("Cancelled:") and len(tool.timers.items) == 1, out


def test_the_crews_day_and_time_read_carefully(tmp_path, monkeypatch):
    """The code review, 2 December: "June 10 minutes" isn't 10 June; the crew's day stands through
    "morning or evening?"; "seven thirty" is 19:30, not 19:00; "for dinner" or "good morning" isn't a
    part of the day; and on a Tuesday, "Tuesday evening" is today's, not his Friday."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool, day_mismatch, part_said, their_dates

    wed = dt.datetime(2026, 12, 2, 13, 32)
    assert their_dates("Remind me in the morning to ring June 10 minutes before she leaves", wed) == set()
    assert their_dates("Remind me at 7 June needs picking up", wed) == set()
    assert their_dates("Remind me on December 8th", wed) == their_dates("the 8th of December", wed) == {dt.date(2026, 12, 8)}
    assert "Tuesday 8 December" in day_mismatch({"at": "19:00", "day": "Friday"}, "Remind me Tuesday evening", "",
                                                dt.datetime(2026, 12, 8, 9))
    for line in ("remind me on Friday to book a table for dinner", "Remind me tomorrow to buy cereal for breakfast",
                 "Holly, good morning, remind me at 5", "Okay, morning Holly, remind me", "Night, Holly. Remind me"):
        assert part_said(line) is None, line
    assert part_said("Remind me Friday lunchtime") == "lunchtime" and part_said("remind me tonight") == "tonight"

    pin_clock(monkeypatch, dt.datetime(2026, 12, 2, 9, 0))
    tool = TimerTool(timers.Timers(tmp_path / "t.json"))

    def run(args, user, number):
        return asyncio.run(tool.run(args, SimpleNamespace(user=user, number=number, talk=lambda: "")))

    line = "Remind me on Tuesday at half seven about the MOT"
    out = run({"action": "set", "at": "07:30", "day": "Friday", "label": "the MOT"}, line, 1)
    assert out.startswith("Not done, nothing set") and "Tuesday 8 December" in out, out  # their day, told
    out = run({"action": "set", "at": "07:30", "day": "Tuesday", "label": "the MOT"}, line, 1)
    assert "morning or evening" in out and tool.waiting == "which half", out  # asked which half
    run({"action": "set", "at": "19:30", "label": "the MOT"}, "Evening.", 2)
    assert [i["due"] for i in tool.timers.items] == ["2026-12-08T19:30:00"]

    out = run({"action": "set", "at": "12:00", "day": "Tuesday", "label": "the bins"}, "Remind me Tuesday evening about the bins", 3)
    assert out.startswith("Not done, nothing set") and tool.answers("Seven thirty.", 4)
    # His 19:00 for "Seven thirty.": refused, naming 19:30 (not put over his call); his 19:30 then sets it.
    out = run({"action": "set", "at": "19:00", "day": "Tuesday", "label": "the bins"}, "Seven thirty.", 4)
    assert out.startswith("Not done, nothing set") and "19:30" in out, out
    run({"action": "set", "at": "19:30", "day": "Tuesday", "label": "the bins"}, "Seven thirty.", 4)
    assert "2026-12-08T19:30:00" in [i["due"] for i in tool.timers.items if i["label"] == "the bins"]


def test_the_second_reviews_cancels_dates_and_times(tmp_path, monkeypatch):
    """The second code review, 2 December: "cancel all of the Friday ones" took Tuesday's too; a label
    of only "Friday" cancelled a pasta timer; "I don't need them" stopped "cancel them all"; answers
    "not the Tuesday one" and "leave the other"; "December 8th" unread; "early morning"; "nine thirty
    five" read as 21:30; "a 3 hour drive ... earlier" taken as how long before."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool, part_said, their_dates

    wed = dt.datetime(2026, 12, 2, 13, 32)
    pin_clock(monkeypatch, wed)

    def three() -> TimerTool:
        tool = TimerTool(timers.Timers(tmp_path / f"t{len(list(tmp_path.iterdir()))}.json"))
        for day, at in (("4 December", "09:00"), ("4 December", "17:00"), ("8 December", "09:00")):
            tool.timers.handle({"action": "set", "at": at, "day": day, "label": "MOT"}, wed)
        return tool

    def run(tool, args, user):
        return asyncio.run(tool.run(args, SimpleNamespace(user=user, number=1, talk=lambda: "")))

    def left(tool):
        return sorted(i["due"][5:16] for i in tool.timers.items)

    for line in ("cancel all of the Friday ones", "cancel the Friday ones, both of them", "cancel both the Friday ones"):
        tool = three()
        run(tool, {"action": "cancel", "label": "MOT"}, line)
        assert left(tool) == ["12-08T09:00"], line
    tool = three()
    run(tool, {"action": "cancel", "label": "all"}, "cancel all of the Friday ones")
    assert left(tool) == ["12-08T09:00"]
    tool = three()
    run(tool, {"action": "cancel", "label": "MOT"}, "cancel them all, I don't need them")
    assert not tool.timers.items

    pasta = TimerTool(timers.Timers(tmp_path / "pasta.json"))
    pasta.timers.handle({"action": "set", "duration": "20 minutes", "label": "pasta"}, wed)
    assert run(pasta, {"action": "cancel", "label": "Friday"}, "cancel the Friday one").startswith("Not done")
    assert len(pasta.timers.items) == 1

    tool = three()
    assert run(tool, {"action": "cancel", "label": "MOT"}, "cancel the MOT reminders").startswith("Not done")
    picks = {a: [i["due"][5:16] for i in tool._which_one(a, wed) or []] for a in (
        "Not the Tuesday one", "The first one, leave the other", "Both. I don't need either.")}
    assert picks == {"Not the Tuesday one": ["12-04T09:00", "12-04T17:00"],
                     "The first one, leave the other": ["12-04T09:00"],
                     "Both. I don't need either.": ["12-04T09:00", "12-04T17:00", "12-08T09:00"]}
    assert tool._which_one("No, keep them both.", wed) is None

    assert their_dates("remind me December 8th to ring Jo", wed) == {dt.date(2026, 12, 8)}
    # A bare "8 December" isn't read from their words (review 3: "at 7.30 June needs picking up" was a date).
    assert their_dates("remind me 8 December", wed) == set() == their_dates("Remind me at 7.30 June needs picking up", wed)
    assert part_said("remind me Friday early morning") == "morning"
    tool.part = "evening"
    assert [tool._at_time(a) for a in ("nine thirty five", "6 or 7", "Seven thirty.", "Seven thirty, Holly.", "Seven forty-five.")] \
        == ["21:35", None, "19:30", "19:30", "19:45"]
    assert not timers.lead_alone("Remind me about it. I said earlier it's a 3 hour drive")


def test_a_weekday_and_a_date_that_disagree_arent_set(tmp_path, monkeypatch):
    """He passed "Saturday 13 December" for the fight's Saturday, the 12th (2 December): a Sunday. Not
    set on either guess; and asked how long before, the lookup's own date is kept, not his."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool

    pin_clock(monkeypatch, dt.datetime(2026, 12, 2, 15, 0))
    tool = TimerTool(timers.Timers(tmp_path / "t.json"))
    out = asyncio.run(tool.run({"action": "set", "at": "09:00", "day": "Saturday 13 December", "label": "Jo"},
                               SimpleNamespace(user="Remind me to ring Jo.", number=1, talk=lambda: "")))
    assert out.startswith("Not done, nothing set: 13 December is a Sunday") and not tool.timers.items
    talk = "search: The ring walks are expected at 1am GMT on Saturday, December 12."
    out = asyncio.run(tool.run({"action": "set", "at": "01:00", "day": "Saturday 13 December", "label": "boxing"},
                               SimpleNamespace(user="Could you remind me about it?", number=2, talk=lambda: talk)))
    assert tool.waiting == "how long before" and tool.pending["day"] == "12 December", out


def test_the_friday_the_fight_is_on_is_the_talks_friday(tmp_path, monkeypatch):
    """"I wanted it on the Friday the fight is on": the Friday the talk dated, not asked which (2 December:
    "Which Friday? The 4th or the 11th?", 1 in 5)."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool

    pin_clock(monkeypatch, dt.datetime(2026, 12, 2, 15, 0))
    talk = "search: Tyson Fury and Anthony Joshua will fight on Friday, December 11, 2026, in Cardiff."
    tool = TimerTool(timers.Timers(tmp_path / "t.json"))
    said = SimpleNamespace(user="No, not that Friday. I wanted it on the Friday the fight is on.", number=1, talk=lambda: talk)
    out = asyncio.run(tool.run({"action": "set", "at": "13:00", "day": "Friday", "label": "the boxing"}, said))
    assert out.startswith("Not done, nothing set") and "Friday 11 December" in out and not tool.timers.items, out
    out = asyncio.run(tool.run({"action": "set", "at": "13:00", "day": "11 December", "label": "the boxing"}, said))
    assert [i["due"] for i in tool.timers.items] == ["2026-12-11T13:00:00"], out
    tool = TimerTool(timers.Timers(tmp_path / "t2.json"))  # without it, still asked
    out = asyncio.run(tool.run({"action": "set", "at": "13:00", "day": "Friday", "label": "snacks"},
                               SimpleNamespace(user="Remind me on Friday to get the snacks in.", number=1,
                                               talk=lambda: talk)))
    assert out.startswith("Not done: 'Friday' could be")


def test_a_cancel_that_moves_it_sets_the_new_one(tmp_path, monkeypatch):
    """Told "Cancel it: I wanted it on the Friday the fight is on", he cancelled, then asked "Do you want
    it set for the 11th instead?", or said "I've set a new one" and set none, 3 runs in 10 (2 December).
    The tool moves it when the words and the talk say exactly where; else tells him to set it. The same
    one set twice is one."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool

    pin_clock(monkeypatch, dt.datetime(2026, 12, 2, 15, 0))
    talk = "search: Tyson Fury and Anthony Joshua will fight on Friday, December 11, 2026, in Cardiff."
    line = "No, not that Friday. Cancel it: I wanted it on the Friday the fight is on."

    def fresh(name):
        tool = TimerTool(timers.Timers(tmp_path / name))
        tool.timers.handle({"action": "set", "at": "13:00", "day": "Friday", "label": "the boxing"})
        return tool

    tool = fresh("a.json")
    out = asyncio.run(tool.run({"action": "cancel", "label": "boxing"},
                               SimpleNamespace(user=line, number=1, talk=lambda: talk)))
    assert [i["due"] for i in tool.timers.items] == ["2026-12-11T13:00:00"] and "set again" in out, out
    out = asyncio.run(tool.run({"action": "set", "at": "13:00", "day": "11 December", "label": "the boxing"},
                               SimpleNamespace(user=line, number=1, talk=lambda: talk)))
    assert out.startswith("Already set") and len(tool.timers.items) == 1
    tool = fresh("b.json")  # nothing dated: cancelled, and told to set it
    out = asyncio.run(tool.run({"action": "cancel", "label": "boxing"},
                               SimpleNamespace(user=line, number=1, talk=lambda: "")))
    assert not tool.timers.items and out.startswith("Cancelled") and "set" not in out.split(".", 1)[1], out


def test_the_third_reviews_set_and_cancel_nothing_unasked(tmp_path, monkeypatch):
    """The third code review, 2 December: loose patterns over the whole line set or cancelled what nobody
    asked for. A plain timer became a reminder before the fight; "Friday the 11th" went to the 4th;
    "don't move it" moved it; "No, not all of them" and "Both? I thought there was only one" took both;
    "I'm away till Friday" narrowed "all"; "except" turned round; "before I forget" was refused; "remind
    me about it tomorrow morning" was asked how long before; a question was taken for a request."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool, day_mismatch

    wed = dt.datetime(2026, 12, 2, 10, 0)
    pin_clock(monkeypatch, wed)
    fight = "search: The main event ring walks are expected at 1am GMT on Saturday, December 12."

    def tool_with(*sets):
        tool = TimerTool(timers.Timers(tmp_path / f"t{len(list(tmp_path.iterdir()))}.json"))
        for day, at, label in sets:
            tool.timers.handle({"action": "set", "at": at, "day": day, "label": label}, wed)
        return tool

    def run(tool, args, user, talk="", n=1):
        return asyncio.run(tool.run(args, SimpleNamespace(user=user, number=n, talk=lambda: talk)))

    def dues(tool):
        return sorted(i["due"][5:16] for i in tool.timers.items)

    for line in ("Ten minute timer for the pasta, same as before.", "Set a timer for ten minutes before I forget."):
        tool = tool_with()
        run(tool, {"action": "set", "duration": "10 minutes", "label": "pasta"}, line, fight)
        assert dues(tool) == ["12-02T10:10"], line
    assert day_mismatch({"at": "09:00", "day": "11 December"}, "Remind me on Friday the 11th at nine to ring Jo.", "", wed) is None
    assert day_mismatch({"at": "09:00", "day": "11 December"}, "Remind me a week on Friday to ring Jo.", "", wed) is None

    tool = tool_with(("8 December", "13:00", "ring Jo"))
    out = run(tool, {"action": "cancel", "label": "ring Jo"}, "No, don't move it to Friday, just cancel it.")
    assert not tool.timers.items and out.startswith("Cancelled") and "set" not in out.split(".", 1)[1]
    tool = tool_with(("8 December", "13:00", "cake"))
    run(tool, {"action": "cancel", "label": "cake"}, "Cancel the cake reminder, I wanted it for Sam but he's away till Friday.")
    assert not tool.timers.items

    two = (("4 December", "09:00", "MOT"), ("8 December", "09:00", "MOT"))
    tool = tool_with(*two)
    assert run(tool, {"action": "cancel", "label": "MOT"}, "Cancel the MOT reminder.").startswith("Not done")
    for answer in ("No, not all of them.", "Both? I thought there was only one."):
        assert tool._which_one(answer, wed) in (None, []), answer
    tool = tool_with(*two)
    assert run(tool, {"action": "cancel", "label": "MOT"}, "All I want is the MOT reminder cancelled.").startswith("Not done")
    tool = tool_with(*two, ("5 December", "18:00", "Jo"))
    # All, and a day not said of them: asked, not guessed (the user, 2 December: a follow-up over a guess).
    assert run(tool, {"action": "cancel", "label": "all"}, "Cancel all my reminders, I'm away till Friday.").startswith("Not done")
    assert len(tool.timers.items) == 3
    tool = tool_with(*two)
    # Which to leave, asked, not worked out: worked out, it cancelled the one they'd said to keep (the fifth review).
    out = run(tool, {"action": "cancel", "label": "all"}, "Clear all my reminders except the Friday one.")
    assert out.startswith("Not done, nothing cancelled") and dues(tool) == ["12-04T09:00", "12-08T09:00"], out

    tool = tool_with()
    out = run(tool, {"action": "set", "at": "09:00", "day": "tomorrow", "label": "boxing"},
              "Remind me about it tomorrow morning.", fight)
    assert dues(tool) == ["12-03T09:00"], out
    tool = tool_with()
    out = run(tool, {"action": "list"}, "Did you remind me about it?", fight)
    assert not tool.waiting and "set it" not in out


def test_a_cancel_while_it_waits_drops_the_one_never_set(tmp_path, monkeypatch):
    """The real boxing turns, 1 December, replayed: asked how long before 01:00, they said "Could you cancel
    that reminder and set me one for Friday lunchtime", and his cancel call was taken for their answer and
    set it at 01:00. A cancel of the one it waits about drops it; nothing is set."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool

    pin_clock(monkeypatch, dt.datetime(2026, 12, 1, 16, 51))
    talk = "search: The main event ring walks are expected at 1am GMT on Saturday, December 12."
    tool = TimerTool(timers.Timers(tmp_path / "t.json"))
    out = asyncio.run(tool.run({"action": "set", "at": "01:00", "day": "12 December", "label": "Joshua vs Fury"},
                               SimpleNamespace(user="Yes please", number=23, talk=lambda: talk)))
    assert tool.waiting == "how long before", out
    out = asyncio.run(tool.run({"action": "cancel", "label": "Joshua vs Fury"}, SimpleNamespace(
        user="I think I'll need a reminder earlier than that because that's when it starts. Could you cancel that "
             "reminder and set me one for Friday lunchtime instead?", number=24, talk=lambda: talk)))
    assert out.startswith("Nothing to cancel") and not tool.timers.items and not tool.waiting


def test_cancel_the_friday_one_when_only_tuesdays_is_set(tmp_path, monkeypatch):
    """The real turns of 2 December, replayed on the fixed code: no Friday one was ever set, and "Could you
    cancel the Friday reminder that you set?" cancelled the Tuesday one. Not it: said so, nothing cancelled."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool

    pin_clock(monkeypatch, dt.datetime(2026, 12, 2, 13, 33))
    tool = TimerTool(timers.Timers(tmp_path / "t.json"))
    tool.timers.handle({"action": "set", "at": "16:00", "day": "Tuesday", "label": "the MOT"})
    out = asyncio.run(tool.run({"action": "cancel", "label": "the MOT"}, SimpleNamespace(
        user="Could you cancel the Friday reminder that you set?", number=3, talk=lambda: "")))
    assert out.startswith("Not done, nothing cancelled") and len(tool.timers.items) == 1
    out = asyncio.run(tool.run({"action": "cancel", "label": "the MOT"}, SimpleNamespace(
        user="Could you cancel the MOT reminder?", number=4, talk=lambda: "")))
    assert out.startswith("Cancelled") and not tool.timers.items


def test_in_five_minutes_with_his_time_too_is_theirs(tmp_path, monkeypatch):
    """"In five minutes, could you remind me to ring Jo?": he passed a time of day and "5 minutes" both,
    and was refused, 2 runs in 6 (2 December). Said plainly, their duration is the one; without it, refused."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool

    pin_clock(monkeypatch, dt.datetime(2026, 12, 2, 16, 0))
    tool = TimerTool(timers.Timers(tmp_path / "t.json"))
    asyncio.run(tool.run({"action": "set", "at": "12:05", "duration": "5 minutes", "label": "ring Jo"},
                         SimpleNamespace(user="In five minutes, could you remind me to ring Jo?", number=1, talk=lambda: "")))
    assert [i["due"] for i in tool.timers.items] == ["2026-12-02T16:05:00"]
    out = asyncio.run(tool.run({"action": "set", "at": "01:00", "duration": "1 hour", "label": "boxing"},
                               SimpleNamespace(user="An hour before.", number=2, talk=lambda: "")))
    assert out.startswith("Not done, nothing set") and not [i for i in tool.timers.items if "boxing" in i["label"]]


def test_five_minutes_from_now_with_his_rounded_time_is_one_call(tmp_path, monkeypatch):
    """The real snooker turns, 29 November, replayed on the rewrite: "Oh I meant 5 minutes from now", and he
    passed "10:59" and "5 minutes" both at 10:55:34. One moment, rounded: the duration he passed is set."""
    import asyncio
    from types import SimpleNamespace

    from app.timers import TimerTool, said_duration

    assert said_duration("Oh I meant 5 minutes from now, not 5 minutes from the time I spoke about") == "5 minutes"
    pin_clock(monkeypatch, dt.datetime(2026, 11, 29, 10, 55, 34))
    tool = TimerTool(timers.Timers(tmp_path / "t.json"))
    out = asyncio.run(tool.run({"action": "set", "at": "10:59", "duration": "5 minutes", "label": "snooker"},
                               SimpleNamespace(user="Oh I meant 5 minutes from now, not 5 minutes from the time I spoke "
                                                    "about earlier today", number=2, talk=lambda: "")))
    assert out.startswith("Set:") and [i["due"][11:16] for i in tool.timers.items] == ["11:00"], out
