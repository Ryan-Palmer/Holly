"""Day words and times: worked out in code, since Gemma's own sums with dates were off."""

import datetime as dt

import pytest

from app.archive import days_in, spans_in
from app.persona import date_days, day, resolve_day, week_around, when
from app.timers import parse_duration, parse_when, say_when

WED = dt.date(2026, 11, 18)  # a Wednesday
NOW = dt.datetime(2026, 11, 18, 10, 0)  # Wednesday morning


def test_day_and_when():
    assert day(dt.date(2026, 11, 1)) == "Sunday 1 November 2026"
    assert when(dt.datetime(2026, 11, 21, 21, 40)) == "Saturday 21 November 2026 at 9:40 pm"


@pytest.mark.parametrize("words, past, want", [
    ("today", False, WED),
    ("tonight", False, WED),
    ("yesterday", False, dt.date(2026, 11, 17)),
    ("last night", False, dt.date(2026, 11, 17)),
    ("tomorrow", False, dt.date(2026, 11, 19)),
    ("the day after tomorrow", False, dt.date(2026, 11, 20)),
    ("next Tuesday", False, dt.date(2026, 11, 24)),
    ("Wednesday", False, dt.date(2026, 11, 25)),  # said on a Wednesday: the next one
    ("on Monday", True, dt.date(2026, 11, 16)),  # about the past: the last one
    ("last Friday", False, dt.date(2026, 11, 13)),
    ("this Friday", True, dt.date(2026, 11, 20)),  # "this" is ahead, whatever the sentence
])
def test_resolve_day(words, past, want):
    assert resolve_day(words, WED, past) == want


def test_date_days_marks_each_day_word():
    assert date_days("Jo's coming over tomorrow.", dt.date(2026, 11, 21)) == \
        "Jo's coming over tomorrow [Sunday 22 November 2026]."
    # A past sentence takes the last Monday; a future word wins over a past one.
    assert "[Monday 16 November 2026]" in date_days("I went to the dentist on Monday.", WED)
    assert "[Monday 23 November 2026]" in date_days("I said I'll ring on Monday.", WED)


@pytest.mark.parametrize("text, seconds", [
    ("20 minutes", 1200),
    ("1 hour 30 minutes", 5400),
    ("1.5 hours", 5400),
    ("half an hour", 1800),
    ("an hour and a half", 5400),
    ("90 seconds", 90),
    ("1h30", 5400),
    ("15", 900),  # a bare number: minutes
])
def test_parse_duration(text, seconds):
    assert parse_duration(text) == dt.timedelta(seconds=seconds)


@pytest.mark.parametrize("text", ["soon", "", "a while"])
def test_parse_duration_unreadable(text):
    assert parse_duration(text) is None


@pytest.mark.parametrize("at, day_text, want", [
    ("19:30", "", dt.datetime(2026, 11, 18, 19, 30)),
    ("7:30 pm", "", dt.datetime(2026, 11, 18, 19, 30)),
    ("9", "", dt.datetime(2026, 11, 19, 9, 0)),  # gone today: the next 9 o'clock
    ("noon", "", dt.datetime(2026, 11, 18, 12, 0)),
    ("07:00", "tomorrow", dt.datetime(2026, 11, 19, 7, 0)),
    ("12:00", "Friday", dt.datetime(2026, 11, 20, 12, 0)),
    ("10:30", "Wednesday", dt.datetime(2026, 11, 18, 10, 30)),  # today, still to come
    ("09:00", "Wednesday", dt.datetime(2026, 11, 25, 9, 0)),  # today's has gone: next week's
    ("12:00", "25 December", dt.datetime(2026, 12, 25, 12, 0)),
    ("12:00", "1 January", dt.datetime(2027, 1, 1, 12, 0)),
])
def test_parse_when(at, day_text, want):
    assert parse_when(at, day_text, NOW) == want


@pytest.mark.parametrize("at, day_text", [("25:00", ""), ("9", "today"), ("teatime", ""), ("12:00", "someday")])
def test_parse_when_refuses(at, day_text):
    assert parse_when(at, day_text, NOW) is None


def test_say_when():
    assert say_when(NOW + dt.timedelta(minutes=20), NOW) == "10:20 today, in 20 minutes"
    assert say_when(NOW + dt.timedelta(minutes=90), NOW) == "11:30 today, in 1 hour 30 minutes"
    assert say_when(dt.datetime(2026, 11, 19, 7, 0), NOW) == "07:00 tomorrow"
    assert say_when(dt.datetime(2026, 11, 20, 19, 30), NOW) == "19:30 on Friday 20 November"


@pytest.mark.parametrize("left, want", [
    (dt.timedelta(minutes=1), "10:01 today, in 1 minute"),
    (dt.timedelta(seconds=25), "10:00 today, in 25 seconds"),  # under half a minute
    (dt.timedelta(minutes=4, seconds=40), "10:04 today, in 5 minutes"),  # rounded
    (dt.timedelta(hours=1), "11:00 today, in 1 hour"),
    (dt.timedelta(hours=2), "12:00 today, in 2 hours"),
    (dt.timedelta(hours=2, minutes=5), "12:05 today, in 2 hours 5 minutes"),
])
def test_say_when_how_long_is_left(left, want):
    assert say_when(NOW + left, NOW) == want


def test_say_when_tomorrow_but_soon_says_how_long():
    late = dt.datetime(2026, 11, 18, 22, 30)
    assert say_when(dt.datetime(2026, 11, 19, 1, 0), late) == "01:00 tomorrow, in 2 hours 30 minutes"


def test_days_in_looks_back():
    assert days_in("what did we talk about yesterday?", WED) == {dt.date(2026, 11, 17)}
    assert days_in("what did I say on Tuesday?", WED) == {dt.date(2026, 11, 17)}
    assert days_in("on 21 November", WED) == {dt.date(2025, 11, 21)}  # still to come this year
    assert days_in("on 2 November", WED) == {dt.date(2026, 11, 2)}
    assert days_in("what's on tomorrow?", WED) == set()
    # Asked "what I had for food last night", recall searched every day, and missed the tea.
    assert days_in("what did I have for food last night?", WED) == {dt.date(2026, 11, 17)}


def test_last_night_is_the_evening_then_its_day():
    night = ("2026-11-17T17:00:00", "2026-11-18T05:00:00")
    day_ = ("2026-11-17T00:00:00", "2026-11-18T00:00:00")
    assert spans_in("what did I have for food last night?", WED) == [[night, day_]]
    assert spans_in("what did we do yesterday?", WED) == [[day_]]
    assert spans_in("yesterday, and last night?", WED) == [[day_]]  # the day asked about outright: all of it
    assert spans_in("what did I have for tea tonight?", WED)[0][0] == ("2026-11-18T17:00:00", "2026-11-19T05:00:00")


def test_the_week_around_today_counts_the_days():
    """Told only the date, "how many days until Friday?" on a Wednesday got "one day",
    sixteen times in sixteen: the days in between, or counting from tomorrow."""
    week = week_around(WED)
    assert week.startswith("Yesterday was Tuesday 17 November.")
    assert "Thursday 19 November (in 1 day, tomorrow)" in week
    assert "Friday 20 November (in 2 days)" in week
    assert "Saturday 21 November (in 3 days)" in week
    assert "Wednesday 25 November (in 7 days, a week today)" in week
    assert "1 December" in week_around(dt.date(2026, 11, 29))  # into the next month


def test_a_month_used_as_a_month_is_dated_and_a_name_isnt():
    """With an old friend called June in his notes, "Jo's expecting a baby in June!" was noted
    as "June is expecting a baby in June 2027". Dated, a month can't be a person."""
    on = dt.date(2026, 11, 27)
    assert date_days("Jo's expecting a baby in June!", on) == "Jo's expecting a baby in June [June 2027]!"
    assert date_days("June's coming round on Saturday.", on) == \
        "June's coming round on Saturday [Saturday 28 November 2026]."
    assert date_days("Ask June about it.", on) == "Ask June about it."
    assert date_days("June's birthday is in June, on the 14th.", on) == \
        "June's birthday is in June [June 2027], on the 14th."
    assert date_days("June and I are off in May.", on) == "June and I are off in May [May 2027]."
    assert date_days("I may go.", on) == "I may go."
    assert "[June 2026]" in date_days("We went to Whitby in June.", on)  # the past: the last one
    assert "[November 2027]" in date_days("next November", on)
    assert "[November 2025]" in date_days("last November", on)
    assert "[November 2026]" in date_days("this November", on) and "[November 2026]" in date_days("in November", on)
    assert "[January 2027]" in date_days("Back by the end of January.", on)
    # A day before it, the day too: marked with the month alone, "the third of December" lost its third.
    assert date_days("My dentist's on the third of December, at ten.", on) == \
        "My dentist's on the third of December [Thursday 3 December 2026], at ten."
    assert "[Monday 14 June 2027]" in date_days("the 14th of June", on)
    assert "[Thursday 31 December 2026]" in date_days("the thirty-first of December", on)
    assert "[Monday 23 November 2026]" in date_days("We met on the 23rd of November.", on)  # past: this year's


# A date beyond the week in his prompt, counted in code: asked on Saturday 12 December "we've got
# how long left?" until Christmas, he said 19 days, twice; it was 13.
SAT = dt.date(2026, 12, 12)


@pytest.mark.parametrize("said, want", [
    ("It will be Christmas soon, we've got how long left?", "Christmas (Friday 25 December 2026) is 13 days from today."),
    ("How many days until New Year's Eve?", "New Year's Eve (Thursday 31 December 2026) is 19 days from today."),
    ("Only 13 sleeps to go till Christmas", "Christmas (Friday 25 December 2026) is 13 days from today."),
    ("When's Boxing Day?", "Boxing Day (Saturday 26 December 2026) is 14 days from today."),
    ("How long till December the 25th?", "Friday 25 December 2026 is 13 days from today."),
    ("how long until the twenty-fifth of December", "Friday 25 December 2026 is 13 days from today."),
    ("How long till the 3rd of June?", "Thursday 3 June 2027 is 173 days from today."),  # gone this year: next
    ("how many days till the 12th of December", "Saturday 12 December 2026 is today."),
    # Not asking, or no date: nothing
    ("Morning Holly, last week before Christmas", ""),
    ("She would have just heard you give away her Christmas present.", ""),  # "away", not "days away"
    ("Christmas Day was lovely", ""),
    ("When I was a kid, Christmas was magic", ""),
    ("When is June coming round?", ""),  # a name, not a date
    ("ask June 3 times how long", ""),
])
def test_how_long_until_a_date_is_counted(said, want):
    from app.persona import dates_ahead

    assert dates_ahead(said, SAT) == want


def test_the_count_goes_to_him_with_their_line(cfg, monkeypatch):
    from app import persona
    from app.persona import Conversation

    monkeypatch.setattr(persona, "PINNED", dt.datetime(2026, 12, 12, 9, 36))
    c = Conversation(cfg.persona, "", None)
    asked = c.messages_for("It will be Christmas soon, we've got how long left?")[-1]["content"]
    assert "[Christmas (Friday 25 December 2026) is 13 days from today.]" in asked
    assert "days from today" not in c.messages_for("Morning Holly.")[-1]["content"]
