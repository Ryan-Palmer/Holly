"""Holly's timers and reminders: set by a tool, kept on disk, announced when due.

"Set a timer for 20 minutes for the pasta", "remind me at half seven to ring
Mum": Gemma calls the `timer` tool with a duration, or a time of day and
perhaps a day, and the code works out the moment (Gemma's own sums with dates
were off; see persona.resolve_day). They're saved to data/timers.json, so a
reminder survives a restart; one that came due while he was off is announced
when he's next up. When one is due, Holly speaks up unprompted, at the next
pause (app/listen.py, Holly.run).
"""

from __future__ import annotations

import datetime
import json
import os
import re
import types
from pathlib import Path

from .announce import retry_wait
from .console import DIM, RESET
from .decisions import Decision, register, starts, tool_named
from .persona import day, resolve_day, _DAY_WORDS
from .guards import CLOCK_TIME, minutes
from .tools import Tool, Turn

TOOL = {
    "type": "function",
    "function": {
        "name": "timer",
        "description": "Timers and reminders: set one (for a length of time, or for a time of day), "
                       "list what's set, or cancel one. When it's due, you'll be told, and say so.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["set", "list", "cancel"]},
                "label": {"type": "string", "description":
                          "What it's for, in a few words: 'pasta', 'ring Mum'. To cancel: its label, or 'all'."},
                # "For a timer" / "for a reminder", these were: "in five minutes, remind me..." got
                # 'at', a time of day he worked out, and wrong (12:05 at 10:52, 29 November).
                "duration": {"type": "string", "description":
                             "How long from now, for a timer or a reminder: '5 minutes', '1 hour 30 minutes', "
                             "'90 seconds'. Use this whenever they say how long ('in five minutes')."},
                "at": {"type": "string", "description":
                       "A time of day they said, 24-hour, like '19:30' or '07:00'. Never one you've worked "
                       "out: you can't see the clock."},
                "day": {"type": "string", "description":
                        "With 'at', if not the next time it comes round: 'tomorrow', 'Friday', '25 December'."},
            },
            "required": ["action"],
        },
    },
}

_UNITS = {"h": 3600, "hr": 3600, "hour": 3600, "m": 60, "min": 60, "minute": 60, "s": 1, "sec": 1, "second": 1}
# A number and its unit, close ("20m") or apart; "a", "an", "half an" only before a whole word: "as",
# "am" and "ah" were read as a second, a minute and an hour (the code review, 2 December).
_PART = re.compile(r"\b(?:(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)"
                   r"|(an?|half an?)\s+(hours?|hrs?|minutes?|mins?|seconds?|secs?))\b", re.IGNORECASE)
_HALF = re.compile(r"\band a half\b", re.IGNORECASE)  # "an hour and a half": half the unit before it
_H_MM = re.compile(r"\b(\d+)\s*h\s*(\d{1,2})\b(?!\s*[a-z])", re.IGNORECASE)  # "1h30"
# Words in a label that don't tell timers apart, for cancelling: "the pasta timer" is "pasta".
# Words that say which one, not what it's for: "cancel the Friday MOT reminder" matched nothing
# called "take Jo's car for its MOT", and he told them there was no Friday one (2 December). The
# day picks between them afterwards (`narrowed`).
_LABEL_DAYS = {"today", "tomorrow", "tonight", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
               "sunday"}
_LABEL_NOISE = {"the", "a", "an", "my", "timer", "timers", "reminder", "reminders", "for", "to", "about", "one"} | _LABEL_DAYS


def label_words(text: str) -> set[str]:
    """What a label is for, in words: not which one it is (_LABEL_NOISE)."""
    # "Friday's reminder": Friday, not a stray "s" (a held-out line, 2 December).
    return set(re.findall(r"\w+", re.sub(r"'s\b", "", (text or "").lower()))) - _LABEL_NOISE


_AT = re.compile(r"^\s*(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?\s*$", re.IGNORECASE)
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
# A date: "8 December", "8th of December", "December 8th" (the code review, 2 December: "Friday,
# December 11" wasn't read). The day in group "d" or "d2", the month in "mo" or "mo2": date_of.
_DATE = re.compile(r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<mo>" + "|".join(MONTHS) + r")\b"
                   r"|\b(?P<mo2>" + "|".join(MONTHS) + r")\s+(?:the\s+)?(?P<d2>\d{1,2})(?:st|nd|rd|th)?\b", re.IGNORECASE)


def date_of(m: re.Match) -> tuple[int, int]:
    """(day, month) of a _DATE match."""
    return int(m["d"] or m["d2"]), MONTHS.index((m["mo"] or m["mo2"]).lower()) + 1


def parse_duration(text: str, long: bool = False) -> datetime.timedelta | None:
    """'20 minutes', '1 hour 30 minutes', '1.5 hours', 'half an hour', '90 seconds', 'two hours', 'a quarter
    of an hour', '1 hour 30'. "A quarter of an hour" was an hour, "two hours" refused (the seventh review).
    With `long` (his 'duration', not the crew's words: "in a day or two" isn't a length), days and weeks too."""
    text = re.sub(r"\ba couple of\b", "2", text or "", flags=re.I)  # "a couple of hours" (the ninth review)
    if long:  # "1 week", "3 days" (refused, "a timer needs a duration": the ninth review)
        text = re.sub(r"\b(?:a )?fortnight\b", "2 weeks", text, flags=re.I)
        days = re.fullmatch(r"\s*(an?|\d+|" + "|".join(_WORD_NUMBERS) + r")\s+(days?|weeks?)\s*", text, re.I)
        if days:
            n = 1 if days[1].lower() in ("a", "an") else int(days[1]) if days[1].isdigit() else _WORD_NUMBERS[days[1].lower()]
            return datetime.timedelta(days=n * (7 if days[2].lower().startswith("w") else 1)) if n > 0 else None
    text = re.sub(r"\bthree quarters of an hour\b", "45 minutes", text or "", flags=re.I)
    text = re.sub(r"\b(?:a )?quarter of an hour\b", "15 minutes", text, flags=re.I)
    text = re.sub(r"\bhalf (?:an )?hour\b", "30 minutes", text, flags=re.I)
    text = re.sub(r"\b(twenty|thirty|forty|fifty)[\s-]+(one|two|three|four|five|six|seven|eight|nine)\b",
                  lambda w: str(_WORD_NUMBERS[w[1].lower()] + _WORD_NUMBERS[w[2].lower()]), text, flags=re.I)
    text = re.sub(r"\b(" + "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True)) + r")(?=(?:\s+and a half)?[\s-]+(?:hours?|hrs?|minutes?|"
                  r"mins?|seconds?|secs?)\b)", lambda w: str(_WORD_NUMBERS[w[1].lower()]), text, flags=re.I)
    # "An hour 15", "1 hour 30"; "two and a half hours" (the eighth review: an hour, and refused).
    text = re.sub(r"\ban (hours?|hrs?)\b", r"1 \1", text, flags=re.I)
    text = re.sub(r"\b(\d+) and a half (hours?|hrs?|minutes?|mins?)\b", lambda m: f"{int(m[1])}.5 {m[2]}", text, flags=re.I)
    text = re.sub(r"\b(\d+)\s*(hours?|hrs?)\s+(\d{1,2})\b(?!\s*(?:minutes?|mins?|seconds?|secs?|hours?|hrs?))",
                  r"\1 hours \3 minutes", text, flags=re.I)
    text = re.sub(r"(\d)-(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b", r"\1 \2", text, flags=re.I)  # "10-minute"
    text = _H_MM.sub(r"\1 hours \2 minutes", text)
    total = 0.0
    for m in _PART.finditer(text):
        amount, unit = (m[1], m[2]) if m[1] else (m[3], m[4])
        n =0.5 if amount.lower().startswith("half") else 1.0 if amount.lower() in ("a", "an") else float(amount)
        u = unit.lower()
        seconds = _UNITS[u if u in _UNITS else u.rstrip("s")]
        total += n * seconds
        # "an hour and a half" read as an hour: the half goes with this unit. "And a quarter" too (the ninth review).
        if _HALF.match(text[m.end():].lstrip()):
            total += seconds / 2
        elif re.match(r"and a quarter\b", text[m.end():].lstrip(), re.I):
            total += seconds / 4
    if not total and (bare := re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", text or "")):
        total = float(bare.group(1)) * 60  # a bare number: minutes
    return datetime.timedelta(seconds=total) if total > 0 else None


_WORD_NUMBERS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())} | {"thirty": 30, "forty": 40, "forty-five": 45, "fifty": 50,
                                                      "sixty": 60, "ninety": 90}
# How long from now, in what was said: "in five minutes", "in 20 mins", "in half an hour", "in an hour".
# Or "5 minutes from now" (the real turns, 29 November).
# "And a half" kept: "in an hour and a half" was read as an hour (the seventh review).
# One part of a length said: "an hour", "twenty minutes", "1 hour", "half an hour".
_NUM = r"(?:\d+|(?:twenty|thirty|forty|fifty)[- ](?:one|two|three|four|five|six|seven|eight|nine)|" + "|".join(
    sorted(_WORD_NUMBERS, key=len, reverse=True)) + r")"
_ONE_PART = (r"(?:half an hour|(?:a )?quarter of an hour|an? (?:hour|minute)|" + _NUM
             + r"\s+(?:seconds?|secs?|minutes?|mins?|hours?|hrs?))")
# All of it: "an hour and twenty minutes", "1 hour 30 minutes", "an hour and a quarter" (each was read to its first
# unit, an hour: the ninth review).
_LENGTH = (_ONE_PART + r"(?:(?:\s*,\s*|\s+and\s+|\s+)" + _ONE_PART + r")*(?:\s+and a (?:half|quarter))?")
_SAID_DURATION = re.compile(
    r"\bin\s+(" + _LENGTH + r")\b"
    r"|\b(" + _LENGTH + r")\s+from now\b"
    # "A timer for twenty minutes", "a twenty minute timer": how long, too (set for 20:00: the ninth review).
    r"|\b(?:timer|alarm)\s+(?:for|of|on)\s+(" + _LENGTH + r")\b"
    r"|\b(" + _NUM + r"[\s-]+(?:seconds?|secs?|minutes?|mins?|hours?|hrs?))\s+timer\b", re.IGNORECASE)


def said_duration(line: str) -> str | None:
    """How long from now the crew said, as the tool takes it ("5 minutes", "an hour and twenty minutes"), if
    they said one plainly, and only one; else None."""
    found = [next(g for g in groups if g) for groups in _SAID_DURATION.findall(line or "")]
    if len(found) != 1 or not parse_duration(found[0]):
        return None
    words = found[0].lower().replace("-", " ").split()
    if len(words) == 2 and words[0] in _WORD_NUMBERS:  # "five minutes": "5 minutes"
        words[0] = str(_WORD_NUMBERS[words[0]])
    return " ".join(words)


# A time of day as said aloud: "half past seven", "quarter to eight", "ten past six", "at seven",
# "at 7.30", "seven o'clock", "7pm", "19:30". Words for the hour as Whisper writes them.
_HOUR = r"(?:1[0-2]|0?[1-9]|1[3-9]|2[0-3]|" + "|".join(
    ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")) + r")"
_PAST = {"half": 30, "quarter": 15, "five": 5, "ten": 10, "twenty": 20, "twenty-five": 25, "twenty five": 25}
# The minutes said after an hour: "seven thirty", "eight thirty-five", "six forty five" ("thirty-five" was read as
# "thirty", and the 08:35 he passed refused: the ninth review).
_MIN_WORDS = (r"(?:(?:twenty|thirty|forty|fifty)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine)\b)?|ten|eleven|"
              r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)")
# "Half past midnight", "quarter to midnight", "ten past noon": as times (it was "midnight", 00:00: the ninth review).
_PAST_NAMED = re.compile(r"\b(?P<rel>half|quarter|twenty[- ]five|twenty|ten|five|\d{1,2})\s+(?:minutes\s+)?(?P<dir>past|to)\s+"
                         r"(?P<n>midnight|noon|midday)\b", re.I)
_SAID_TIME = re.compile(
    r"\b(?P<rel>half|quarter|twenty[- ]five|twenty|ten|five|\d{1,2})\s+(?:minutes\s+)?(?P<dir>past|to)\s+(?P<rh>" + _HOUR + r")\b"
    r"|\bhalf\s+(?P<hh>" + _HOUR + r")\b"  # "half six": 6:30, as said here
    r"|\b(?P<h>" + _HOUR + r")(?:[:.](?P<m>\d{2}))\s*(?P<ap>am|pm|a\.m\.|p\.m\.)?"
    r"|\b(?P<h2>" + _HOUR + r")\s*(?P<ap2>am|pm|a\.m\.|p\.m\.|o'clock)"
    # Not "at ten" of "at ten past six" (read as 10:00, the code review, 2 December).
    r"|\bat\s+(?P<h3>" + _HOUR + r")(?![:.]\d)(?!\s+(?:minutes\s+)?(?:past|to)\s+" + _HOUR + r"\b)(?:[\s-]+(?P<mw>"
    + _MIN_WORDS + r"))?(?:\s*(?P<ap3>am|pm|o'clock)\b)?\b"
    # "Six-thirty", "eight-fifteen": an hour and its minutes, hyphened ("About six-thirty." was asked again: the ninth review).
    r"|\b(?P<h4>" + _HOUR + r")-(?P<mw4>" + _MIN_WORDS + r")\b(?:\s*(?P<ap4>am|pm)\b)?",
    re.IGNORECASE)


def _word_minutes(words: str) -> int:
    """"thirty-five" is 35, "forty five" 45, "fifteen" 15."""
    return sum(_WORD_NUMBERS.get(w, 0) for w in re.split(r"[- ]+", (words or "").lower()))
# Which half of the day: "am" only after a time ("7am"), not "I am".
_MORNING = re.compile(r"\b(?:morning|a\.m\.|breakfast|dawn|first thing)\b|(?<=\d)\s?am\b", re.IGNORECASE)
_LATER = re.compile(r"\b(?:evening|tonight|p\.m\.|afternoon|night|dinner|tea ?time|supper|lunch ?time)\b|"
                    r"(?<=\d)\s?pm\b", re.IGNORECASE)
_NAMED = {"midday": "12:00", "noon": "12:00", "midnight": "00:00"}


def _hour(text: str) -> int:
    return int(text) if text.isdigit() else _WORD_NUMBERS[text.lower()]


def said_time(line: str) -> list[str] | None:
    """The time of day the crew said, as the tool takes it ("07:30"): one, or the two it could be
    ("07:30", "19:30") when they said a 12-hour time with nothing to say which half of the day.
    None if they said no time, or more than one."""
    # "7 p.m." as "7pm": dotted, it was asked morning or evening (the ninth review).
    line = re.sub(r"\b([ap])\.m\.?(?=\W|$)", r"\1m", line or "", flags=re.I)
    line = re.sub(r"[£$€]\s?\d+(?:[.,]\d+)?", " ", line)
    if len(past_named := list(_PAST_NAMED.finditer(line))) == 1:
        m = past_named[0]
        rel = _PAST.get(m["rel"].lower().replace("-", " "), 0) if not m["rel"].isdigit() else int(m["rel"])
        base = 0 if m["n"].lower() == "midnight" else 12 * 60
        t = (base + (rel if m["dir"].lower() == "past" else -rel)) % (24 * 60)
        rest = line[:m.start()] + " " + line[m.end():]
        if not _SAID_TIME.search(rest) and not any(re.search(rf"\b{k}\b", rest, re.I) for k in _NAMED):
            return [f"{t // 60:02d}:{t % 60:02d}"]
        return None
    named = [v for k, v in _NAMED.items() if re.search(rf"\b{k}\b", line, re.IGNORECASE)]
    found = list(_SAID_TIME.finditer(line))
    if len(found) + len(named) != 1:
        return None
    if named:
        return named
    m = found[0]
    if m["rh"]:
        hour, past = _hour(m["rh"]), (_PAST.get(m["rel"].lower().replace("-", " "), 0) if not m["rel"].isdigit()
                                      else int(m["rel"]))
        hour, mins = (hour, past) if m["dir"].lower() == "past" else ((hour - 1) or 12, 60 - past)
        cue = ""
    elif m["hh"]:
        hour, mins, cue = _hour(m["hh"]), 30, ""
    else:
        hour = _hour(m["h"] or m["h2"] or m["h3"] or m["h4"])
        mins = int(m["m"]) if m["m"] else _word_minutes(m["mw"] or m["mw4"])
        cue = (m["ap"] or m["ap2"] or m["ap3"] or m["ap4"] or "").lower().replace(".", "")
        if hour > 12 or ((m["h"] or "").startswith("0")):  # the 24-hour clock: "19:30", "07:30"
            return [f"{hour:02d}:{mins:02d}"]
    if cue in ("am", "pm"):
        return [f"{hour % 12 + (12 if cue == 'pm' else 0):02d}:{mins:02d}"]
    # Not a greeting's half of the day: "Night, Holly. Wake me at seven tomorrow." was 19:00 (the ninth review).
    rest = _SURE_GREETING.sub("", line)
    morning, later = bool(_MORNING.search(rest)), bool(_LATER.search(rest))
    halves = [f"{hour % 12:02d}:{mins:02d}", f"{hour % 12 + 12:02d}:{mins:02d}"]
    if morning != later:
        # Twelve, at night: midnight ("at twelve tonight" was noon: the ninth review).
        if later and (hour == 12 or hour < 5) and re.search(r"\b(?:tonight|night|midnight)\b", rest, re.I) \
                and not re.search(r"\b(?:lunch|afternoon|evening|dinner|tea)", rest, re.I):
            return [f"{hour % 12:02d}:{mins:02d}"]
        return [halves[1] if later else halves[0]]
    return halves


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_BARE_DAY = re.compile(r"^\W*(?:on\s+)?(" + "|".join(_WEEKDAYS) + r")\W*$", re.I)
_MONTHS_RE = "|".join(m.title() for m in MONTHS)
# A weekday named with its date, in the talk: "Friday, December 11", "Friday 11th December".
_DATED_DAY = re.compile(r"\b(" + "|".join(d.title() for d in _WEEKDAYS) + r"),?\s+(?:the\s+)?(?:(\d{1,2})(?:st|nd|rd|th)?"
                        r"\s+(?:of\s+)?(" + _MONTHS_RE + r")|(" + _MONTHS_RE + r")\s+(\d{1,2}))\b", re.I)


_DAY_WORD = re.compile(r"\b(" + "|".join(_WEEKDAYS) + r")\b", re.I)
# The weekday a week after the next one: "Friday week", "a week on Friday", "a week Friday", "the Friday after next".
# Read as the nearer Friday, "Friday week" set the 4th (the ninth review).
_WEEK_ON = re.compile(r"\b(?P<a>" + "|".join(_WEEKDAYS) + r")(?:'s)?\s+week\b|\ba week (?:on |this |from )?(?P<b>"
                      + "|".join(_WEEKDAYS) + r")\b|\b(?P<c>" + "|".join(_WEEKDAYS) + r")\s+after next\b|\bthe following (?P<d>" + "|".join(_WEEKDAYS) + r")\b", re.I)
_THIS_DAY = re.compile(r"\bthis (?:coming )?(" + "|".join(_WEEKDAYS) + r")\b", re.I)


def _next(want: int, now: datetime.datetime) -> datetime.date:
    """The next day that's this weekday (0 Monday), after today."""
    return now.date() + datetime.timedelta(days=(want - now.weekday()) % 7 or 7)


def _said_alone(crew: str) -> set[str]:
    """The weekdays the crew named without a date ("on Friday", not "Friday the 11th")."""
    dated = [m.span() for m in _DATED_DAY.finditer(crew or "")]
    return {m[1].lower() for m in _DAY_WORD.finditer(crew or "") if not any(a <= m.start() < b for a, b in dated)}


def talk_day(args: dict, crew: str, talk: str, now: datetime.datetime) -> str | None:
    """His weekday alone ("Saturday") when the crew didn't say it and the talk has dated one
    ("Saturday, December 12"): that date ("12 December"), the one he took it from. Told "remind me
    about it", he passed "Saturday" for the fight's, and was made to ask which, 10 runs in 10."""
    bare = _BARE_DAY.match(str(args.get("day") or ""))
    if not bare or bare[1].lower() in _said_alone(crew):
        return None
    others = other_dates(bare[1], talk, now)
    return f"{others[0].day} {others[0]:%B}" if len(others) == 1 else None


def unsure_day(args: dict, crew: str, talk: str, now: datetime.datetime) -> list[datetime.date]:
    """The dates a reminder's day could be, the nearer first, when it could be more than one;
    else none. The crew said a weekday alone ("on Friday"), the talk has just dated another of
    it ("Friday, December 11"), and he passed the weekday alone or the nearer one's date: told
    the rule to give the date, he dated the nearer Friday himself, 4 runs in 10 (1 December).
    Not when they said "this Friday", nor when he chose the other date: he's read the talk."""
    day = str(args.get("day") or "")
    bare = _BARE_DAY.match(day)
    named = _said_alone(crew)
    if bare:
        name = bare[1].lower()
    else:
        due = parse_when(str(args.get("at") or "12:00"), day, now) if day else None
        if not due:
            return []
        name = _WEEKDAYS[due.weekday()]
        if name not in named or due.date() != _next(due.weekday(), now):
            return []
    if any(m[1].lower() == name for m in _THIS_DAY.finditer(crew or "")):
        return []
    others = other_dates(name, f"{talk}\n{crew}", now)
    return [_next(_WEEKDAYS.index(name), now)] + others if others else []


def their_dates(crew: str, now: datetime.datetime) -> set[datetime.date]:
    """The days to come the crew's words name: "Tuesday", "tomorrow", "next Friday", "8 December"
    ("Friday the 11th of December" once, by its date). Not days gone ("yesterday", "last Friday")."""
    crew = crew or ""
    found: set[datetime.date] = set()
    dated = []
    # "Friday week", "a week on Friday": the one after the next (the ninth review: the 4th, not the 11th).
    for m in _WEEK_ON.finditer(crew):
        dated.append(m.span())
        found.add(_next(_WEEKDAYS.index((m["a"] or m["b"] or m["c"] or m["d"]).lower()), now) + datetime.timedelta(days=7))
    # "The first Monday in January": not the next Monday (the ninth review); not read, either.
    for m in re.finditer(r"\b(?:first|second|third|fourth|last)\s+(?:" + "|".join(_WEEKDAYS) + r")\s+(?:in|of)\b", crew, re.I):
        dated.append(m.span())
    # "Saturday the 12th", "on the 15th": that date, its month the next with the day to come (the ninth review: "the
    # 15th" let a Tuesday the 8th through, "Saturday the 12th" Saturday the 5th).
    for m in re.finditer(r"\b(?:(?P<wd>" + "|".join(_WEEKDAYS) + r"),?\s+)?the\s+(?P<n>\d{1,2})(?:st|nd|rd|th)\b"
                         r"(?!\s+(?:of\s+)?(?:" + "|".join(MONTHS) + r")\b)", crew, re.I):
        if any(a <= m.start() < b for a, b in dated) or not 1 <= int(m["n"]) <= 31:
            continue
        if re.match(r"\s+(?:time|thing|one of|go)\b", crew[m.end():], re.I):  # "for the 3rd time"
            continue
        if m["wd"] or re.search(r"\b(?:on|by|until|till)\s+$", crew[:m.start()], re.I) or re.match(r"\W*(?:the\s+)?\d", crew, re.I):
            when = next((d for k in range(0, 3) if (d := _month_day(now.date(), k, int(m["n"]))) and d >= now.date()), None)
            if when:
                dated.append(m.span())
                found.add(when)
    # The tenth review's: "the twelfth", "Thursday next week", "a week today", "Christmas Eve".
    for m in re.finditer(r"\b(?:on|by|until|till)\s+the\s+(\d{1,2})th\b", _ordinals_to_numbers(crew) if re.search(
            r"\b(?:" + "|".join(_ORDINAL_WORDS) + r")\b", crew, re.I) and not re.search(r"\d(?:st|nd|rd|th)", crew) else "", re.I):
        if when := next((d for k in range(0, 3) if (d := _month_day(now.date(), k, int(m[1]))) and d >= now.date()), None):
            found.add(when)
    for m in re.finditer(r"\b(?P<a>" + "|".join(_WEEKDAYS) + r")\s+next week\b|\bnext week\s+on\s+(?P<b>" + "|".join(_WEEKDAYS) + r")\b",
                         crew, re.I):
        dated.append(m.span())
        found.add(now.date() - datetime.timedelta(days=now.weekday()) + datetime.timedelta(days=7 + _WEEKDAYS.index(
            (m["a"] or m["b"]).lower())))
    for m in re.finditer(r"\ba week (today|tomorrow)\b", crew, re.I):
        dated.append(m.span())
        found.add(now.date() + datetime.timedelta(days=7 if m[1].lower() == "today" else 8))
    for m in re.finditer(r"\b(christmas eve|christmas day|boxing day|new year'?s? eve|new year'?s? day)\b", crew, re.I):
        md = {"christmas eve": (12, 24), "christmas day": (12, 25), "boxing day": (12, 26)}.get(
            m[1].lower(), (12, 31) if "eve" in m[1].lower() else (1, 1))
        d = datetime.date(now.year, *md)
        found.add(d if d >= now.date() else d.replace(year=now.year + 1))
    # "In three days", "in a week": that day (the ninth review: Sunday let through for Saturday).
    for m in re.finditer(r"\bin\s+(an?|\d+|" + "|".join(_WORD_NUMBERS) + r")\s+(days?|weeks?|fortnights?)(?:'? time)?\b", crew, re.I):
        n = 1 if m[1].lower() in ("a", "an") else int(m[1]) if m[1].isdigit() else _WORD_NUMBERS[m[1].lower()]
        found.add(now.date() + datetime.timedelta(days=n * {"w": 7, "f": 14}.get(m[2][0].lower(), 1)))
    for m in _DATED_DAY.finditer(crew):
        dated.append(m.span())
        if when := parse_when("12:00", f"{m[2] or m[5]} {m[3] or m[4]}", now.replace(hour=0, minute=0)):
            found.add(when.date())
    for m in _DATE.finditer(crew):
        if not any(a <= m.start() < b for a, b in dated) and a_date_said(crew, m):
            if when := parse_when("12:00", m[0], now.replace(hour=0, minute=0)):
                found.add(when.date())
    for m in _DAY_WORDS.finditer(crew):
        words = m[1].lower()
        if any(a < m.end() and m.start() < b for a, b in dated) or words in ("yesterday", "last night") or words.startswith("last"):
            continue
        words = re.sub(r"^(?:on|by|until|till|coming)\s+", "", words)
        if words == f"this {_WEEKDAYS[now.weekday()]}":  # "this Wednesday", on a Wednesday: today
            found.add(now.date())
            continue
        found.add(resolve_day(words, now.date()))
        # Said on that weekday, it may be today: "the Friday one", on a Friday, with one due at noon
        # (the code review, 2 December: it was only ever next week's). "This Friday", on a Friday, too (the ninth review).
        if re.sub(r"^this\s+", "", words) in _WEEKDAYS and _WEEKDAYS.index(words.split()[-1]) == now.weekday():
            found.add(now.date())
        # "Next Friday": this week's coming one, or the week after's; people mean both (the ninth review).
        if words.startswith("next ") and words.split()[-1] in _WEEKDAYS:
            found.add(_next(_WEEKDAYS.index(words.split()[-1]), now) + datetime.timedelta(days=7))
    return found


_ORDINAL_WORDS = {w: i + 1 for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth "
    "sixteenth seventeenth eighteenth nineteenth twentieth".split())} | {"thirtieth": 30}


def _ordinals_to_numbers(text: str) -> str:
    """"the eleventh" as "the 11th", "twenty-first" as "21st"."""
    text = re.sub(r"\b(twenty|thirty)[- ](first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\b",
                  lambda m: f"{(20 if m[1].lower() == 'twenty' else 30) + _ORDINAL_WORDS[m[2].lower()]}th", text or "", flags=re.I)
    return re.sub(r"\b(" + "|".join(_ORDINAL_WORDS) + r")\b(?!\s+(?:" + "|".join(_WEEKDAYS) + r"|time|thing|one|of them))",
                  lambda m: f"{_ORDINAL_WORDS[m[1].lower()]}th", text, flags=re.I)


def _month_day(today: datetime.date, ahead: int, n: int) -> datetime.date | None:
    """Day `n` of the month `ahead` months on from today's, if there is one."""
    month, year = (today.month - 1 + ahead) % 12 + 1, today.year + (today.month - 1 + ahead) // 12
    try:
        return datetime.date(year, month, n)
    except ValueError:
        return None


def next_weekday_said(crew: str) -> str | None:
    """The weekday of a "next Friday" the crew said, if they said one (it can be this week's or the week after's)."""
    m = re.search(r"\bnext\s+(" + "|".join(_WEEKDAYS) + r")\b", crew or "", re.I)
    return m[1].lower() if m else None


# Before a date in what the crew say, so a name isn't one: "ring June 10 minutes before she leaves" was
# 10 June, and "at 7 June needs picking up" 7 June (the code review, 2 December).
_DATE_BEFORE = re.compile(r"\b(?:on|by|until|till|for|from|" + "|".join(_WEEKDAYS) + r")\W*$", re.I)
_A_UNIT_AFTER = re.compile(r"\s*(?:minutes?|mins?|hours?|hrs?|seconds?|secs?|days?|weeks?|o'clock)\b", re.I)


def a_date_said(crew: str, m: re.Match) -> bool:
    """Is this _DATE match in the crew's words a date? A day number with "th" or "of", or a date word
    before it ("on", a weekday), and no unit after it."""
    if _A_UNIT_AFTER.match(crew[m.end():]):
        return False
    # Only so: "at 7.30 June needs picking up" was 30 June, "3 May was her birthday" 3 May (the third
    # review, 2 December). "Remind me 8 December" isn't read; he passes the day himself.
    return bool(re.search(r"\d(?:st|nd|rd|th)|\bof\b", m[0], re.I) or _DATE_BEFORE.search(crew[:m.start()]))


# Parts of the day, as hours (from, to): what "Tuesday evening" allows. Generous at the edges.
_PARTS = {"morning": (4, 12), "afternoon": (12, 18), "evening": (16, 24), "tonight": (16, 27), "night": (18, 29),
          "lunchtime": (11, 15), "lunch time": (11, 15), "teatime": (16, 21), "tea time": (16, 21),
          "dinner": (16, 22), "breakfast": (5, 11)}
# Said as when: "Tuesday evening", "in the morning", "this afternoon", "at lunchtime", "tonight". Not
# "a table for dinner" or "cereal for breakfast" (the code review, 2 December).
_PART_SAID = re.compile(r"(?:\b(?:" + "|".join(_WEEKDAYS) + r"|tomorrow|today|this|in the|at|by|on|over|before|"
                        r"after|until|till|first thing in the|late in the|early in the)[\s,]+(?:(?:early|late|mid)\s+)?)"
                        r"(" + "|".join(sorted(_PARTS, key=len, reverse=True)) + r")\b|\b(tonight)\b", re.I)
# A greeting first: "Morning, Holly", "Holly, good morning", "Okay, morning Holly", "Night, Holly".
_GREETING = re.compile(r"^\W*(?:(?:hey|hi|ok|okay|right)\W+)?(?:holly\W+)?(?:good\s+)?"
                       r"(?:morning|afternoon|evening|night)\b\W*(?:holly\b\W*)?", re.I)


# A greeting beyond doubt: with his name, or "good" ("Evening, at nine." is an answer, not one).
_SURE_GREETING = re.compile(r"^\W*(?:(?:hey|hi|ok|okay|right)\W+)?(?:holly\W+(?:good\s+)?(?:morning|afternoon|evening|night)"
                            r"|good\s+(?:morning|afternoon|evening|night)(?:\W+holly)?|(?:morning|afternoon|evening|night)"
                            r"\W+holly)\b\W*", re.I)


def part_said(crew: str) -> str | None:
    """The one part of the day the crew named ("evening"), if one; else None. Not a greeting
    ("Morning, Holly, remind me on Friday...")."""
    crew = _GREETING.sub("", crew or "")
    parts = {(m[1] or m[2]).lower().replace("lunch time", "lunchtime").replace("tea time", "teatime")
             for m in _PART_SAID.finditer(crew)}
    return parts.pop() if len(parts) == 1 else None


def in_part(at: str, part: str) -> bool:
    """Is `at` ("12:00") in that part of the day? True if it can't be read."""
    m = _AT.match(at or "")
    if not m:
        return True
    hour = int(m[1]) + (12 if (m[3] or "").lower().startswith("p") and int(m[1]) < 12 else 0)
    start, end = _PARTS[part]
    return start <= hour < end or start <= hour + 24 < end


_WORD_NUMBERS_TO_12 = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                       "twelve")
# "Cancel them all", "both of them": every one by that name, not asked which. Not "that's all", nor
# "keep them both": any "all" in the line took every one (the code review, 2 December).
# Said of them, or the whole answer: "Both? I thought there was only one" and "All I want is the MOT
# one cancelled" took both (the third review, 2 December).
_ALL_OF_THEM = re.compile(r"\b(?:(?:all|both|each|every one) of them|them (?:all|both)|the lot|all (?:the|my|of the) "
                          r"(?:reminders|timers)|every (?:one|reminder|timer)|(?:cancel|delete|clear|scrap|remove) "
                          r"(?:them )?(?:all|both))\b"
                          r"|^\W*(?:(?:yes|yeah|yep)\W+)?(?:all|both)(?:[\s,]+(?:of them|please|then|holly|thanks|cheers|ta))*"
                          r"(?:[.!]|\W*$)",
                          re.I)
# Keeping them: "keep them both", "leave them", "don't cancel", "neither". Not any "not" or "don't": "cancel
# them all, I don't need them" is all of them (the code review, 2 December).
_KEEP = re.compile(r"\b(?:keep (?:them|both|it|the lot|all)|leave (?:them|both|it|the lot|all)|don'?t cancel|"
                   r"do not cancel|neither|none of them|not (?:all|both))\b|^\W*no\W*$", re.I)
# "Not the Tuesday one", "leave the other", "all except the Friday one": which one they don't mean.
_NOT_THAT = re.compile(r"\b(?:not|leave|keep|(?:all|everything|them|reminders|ones|timers)(?:\s+\w+)?\s+(?:except|but|apart from|"
                       r"other than|besides))\s+(?:for\s+)?(?:the\s+)?"
                       r"(?:one\s+(?:on|at|for)\s+)?([\w:']+)(?:\s+ones?)?\b", re.I)
# A day said of one reminder: "the Friday reminder", "Friday's", "the one on Friday".
_THE_DAYS_ONE = re.compile(r"\b(?:" + "|".join(_WEEKDAYS) + r"|tomorrow|today)(?:'s)?\s+(?:one|reminder|timer|alarm)\b"
                           r"|\b(?:one|reminder|timer|alarm)\s+(?:on|for)\s+(?:" + "|".join(_WEEKDAYS) + r"|tomorrow|today)\b",
                           re.I)
# A day that names which ones: "all of the Friday ones", "both of Friday's", "all the reminders on Friday".
# Not a day said in passing: "cancel all my reminders, I'm away till Friday" is all of them.
_WHICH_ONES = re.compile(r"\b(?:the |my )?(?:" + "|".join(_WEEKDAYS) + r"|tomorrow|today)(?:'s)?\s+(?:ones?|reminders?|timers?)\b"
                         r"|\b(?:all|both)(?:\s+of)?\s+(?:the\s+)?(?:" + "|".join(_WEEKDAYS) + r")(?:'s)?\b"
                         r"|\b(?:ones?|reminders?|timers?)\s+(?:on|for)\s+(?:" + "|".join(_WEEKDAYS) + r"|tomorrow|today)\b"
                         r"|\b(?:all|everything|them|reminders|ones|timers)(?:\s+\w+)?\s+(?:except|but|apart from|other than|besides)\b",
                         re.I)


def a_question(said: str) -> bool:
    """A line that asks rather than tells: ends in "?", and isn't a request ("Could you cancel them both?")."""
    return bool(re.search(r"\?\W*$", said or "")) and not re.match(
        r"^\W*(?:(?:holly|so|and|ok|okay|oh)\W+)*(?:could|can|would|will|please|go on)\b", said or "", re.I)


# Any word that leaves one out, for cancelling several: "except", "but keep", "not that one".
# "The Tuesday one's still on", "I still need the Tuesday one" too (the eighth review: that one was cancelled).
_LEAVING = re.compile(r"\b(?:except|apart from|other than|besides|keep|leave|not|but (?:keep|leave|not)|still (?:on|need|want)|"
                      r"still (?:going|happening))\b", re.I)


def all_of_them(said: str) -> bool:
    """Did they say every one ("cancel them both", "all of them", "both"), and not "keep them both",
    "that's all" or "both?"?"""
    said = re.sub(r"\b(?:that's|that is|is that) all\b|\ball right\b|\bat all\b", "", said or "", flags=re.I)
    for sentence in re.split(r"(?<=[.?!])\s+", said):
        if _ALL_OF_THEM.search(sentence) and not _KEEP.search(said) and not a_question(sentence):
            return True
    return False


def narrowed(items: list[dict], crew: str, args: dict, now: datetime.datetime, his: bool = True) -> list[dict]:
    """Of `items` (sharing a label), those the crew's words single out by day or time ("the Friday
    one", "the one at four"), else his 'day' and 'at'; [] if neither does. Told "cancel the Friday
    reminder", he passed only its label, and the Tuesday one by the same name went too (2 December)."""
    def fits(i: dict, dates: set, times: list) -> bool:
        due = datetime.datetime.fromisoformat(i["due"])
        return (not dates or due.date() in dates) and (not times or f"{due:%H:%M}" in times)

    his_day = parse_when(str(args.get("at") or "12:00"), str(args.get("day") or ""), now) if args.get("day") else None
    his_time = parse_when(str(args["at"]), "", now) if args.get("at") else None
    his_at = [f"{his_time:%H:%M}"] if his_time else []
    # "The Friday one, not the Tuesday one": what they don't mean, out of what they do.
    nots = " ".join(m[1] for m in _NOT_THAT.finditer(crew or ""))
    wanted = _NOT_THAT.sub(" ", crew or "")
    unwanted = ((their_dates(nots, now), said_time(nots) or []),) if nots else ()
    # A weekday alone, and two of them on it a week apart: not one ("Cancel the Friday vet", with the 4th's and the
    # 11th's: the 4th's went: the ninth review).
    bare_weekday = not re.search(r"\d|\b(?:this|next|week|tomorrow|today|tonight)\b", wanted, re.I)
    passes = [(their_dates(wanted, now), said_time(wanted) or []), *unwanted]
    # "The evening one", "the later one" (asked: the ninth review).
    part = part_said(wanted) or next((p for p in ("morning", "afternoon", "evening") if re.search(rf"\bthe {p} ones?\b", wanted, re.I)), None)
    if part and not said_time(wanted):
        pick = [i for i in items if in_part(i["due"][11:16], part)
                and (not (d := their_dates(wanted, now)) or datetime.date.fromisoformat(i["due"][:10]) in d)]
        if 0 < len(pick) < len(items):
            return pick
    ordered = sorted(items, key=lambda i: i["due"])
    if len(items) == 2 and re.search(r"\bthe (?:later|earlier) one\b", wanted, re.I):
        return ordered[-1:] if re.search(r"\blater\b", wanted, re.I) else ordered[:1]
    if his:
        passes.append(({his_day.date()} if his_day else set(), his_at))
    for n, (dates, times) in enumerate(passes):
        if dates or times:
            pick = [i for i in items if fits(i, dates, times)]
            if unwanted and (dates, times) == unwanted[0]:
                pick = [i for i in items if i not in pick] if pick else []
            if n == 0 and bare_weekday and dates and any(
                    datetime.date.fromisoformat(o["due"][:10]).weekday() == datetime.date.fromisoformat(i["due"][:10]).weekday()
                    for i in pick for o in items if o not in pick):
                continue
            if 0 < len(pick) < len(items):
                return pick
    return []


# Where a cancel's own words end: "Cancel Biscuit's groomer reminder, I'll ring them myself on Tuesday" (Tuesday's was
# cancelled, for a day said of something else: the ninth review).
_CLAUSE = re.compile(r"[.;!?]\s+|,\s+|\s+[-–—]+\s+|\s+and\s+(?=(?:the|my|her|his|their|that|then|also)\b|\w+'s\b)"
                     r"|\s+(?:because|cos|since|as)\s+", re.I)


def cancel_words(crew: str, label: str, others: set[str] = frozenset()) -> str:
    """The parts of a cancel's line about the reminder: those with its label's words, or else a cancelling word, "one",
    "reminder", "timer"; not a clause about something else ("I'll ring them myself on Tuesday"), nor one naming another
    reminder (`others`: the other set ones' words; "and the Tuesday one for Sam")."""
    words = label_words(label)
    keep = []
    for c in _CLAUSE.split(crew or ""):
        mine = words & label_words(c)
        theirs = (label_words(c) & set(others)) - words
        if mine or (not theirs and re.search(
                r"\b(?:cancel|scrap|delete|remove|drop|clear|get rid|forget|one|ones|reminders?|timers?|alarms?)\b", c, re.I)):
            keep.append(c)
    return " ".join(keep) if keep else (crew or "")


# "The Friday the fight is on", "the Friday it's on": the day the thing talked of is on. Asked "which
# Friday, the 4th or the 11th?" after it, 1 in 5 (2 December).
_THE_DAY_IT_IS_ON = re.compile(r"\bthe (?:" + "|".join(_WEEKDAYS) + r") (?:that |when )?(?:it|the \w+|they)(?:'s| is| are)"
                               r" (?:on|happening|being held)\b", re.I)
# Moving one: "I wanted it on the Friday the fight is on", the day the talk dated, said so. Nothing looser:
# "don't move it to Friday, just cancel it", "I wanted it for Sam but he's away till Friday" and "cancel
# the Friday one instead" each set one nobody asked for (the third review, 2 December).
_THE_DAY_OF = re.compile(r"\bthe (?:" + "|".join(_WEEKDAYS) + r") (?:of|for) the \w+\b", re.I)
_MOVED = re.compile(r"\b(?:i (?:wanted|want|meant|need(?:ed)?) it|(?:move|put) it)\s+(?:on|to|for)\s+" + _THE_DAY_IT_IS_ON.pattern[2:],
                    re.I)
# "Remind me then", "when it starts": the time they want is the event's own.
# "When the darts starts" too (the seventh review: asked how long before).
_AT_THE_START = re.compile(r"\b(?:then|on the dot|at the (?:start|time)|when (?:it|the \w+(?: \w+)?) (?:starts?|begins?|opens?|"
                           r"kicks? off)|"
                           r"that's fine|that's right|just then|at that time)\b", re.I)


def lookup_time(at: str, crew: str, talk: str) -> bool:
    """Is a reminder's time one a lookup gave ("ring walks at 1am", a search's answer), and none
    the crew said? Then it's when the thing starts, not when they want reminding: asked to remind
    them about the boxing, he set it for the ring walks themselves (1 December)."""
    if said_time(crew) or parse_duration(crew) or _AT_THE_START.search(crew or ""):
        return False
    try:
        want = minutes(at)[0]
    except (AttributeError, ValueError, IndexError):
        return False
    lookups, crews = set(), set()
    for line in (talk or "").splitlines():
        who, _, text = line.partition(": ")
        if who in ("holly", "timer", "clock"):
            continue
        for t in CLOCK_TIME.findall(text):
            (crews if who == "crew" else lookups).update(minutes(t)[0])
        if who in ("search", "research"):
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                if not CLOCK_TIME.search(sentence):
                    lookups.update(int(x[:2]) * 60 + int(x[3:]) for x in said_time(sentence) or [])
    return bool(want & lookups) and not want & crews


def other_dates(day: str, talk: str, now: datetime.datetime) -> list[datetime.date]:
    """For a weekday on its own ("Friday"), the dates the talk has just given that weekday that
    aren't the next one to come ("Friday, December 11", with Friday the 4th first): then it's
    two days, not one. None for anything else."""
    bare = _BARE_DAY.match(day or "")
    if not bare:
        return []
    want = _WEEKDAYS.index(bare[1].lower())
    nearest = now.date() + datetime.timedelta(days=(want - now.weekday()) % 7 or 7)
    found = []
    for m in _DATED_DAY.finditer(talk or ""):
        if _WEEKDAYS.index(m[1].lower()) != want:
            continue
        month = MONTHS.index((m[3] or m[4]).lower()) + 1
        d = int(m[2] or m[5])
        for year in (now.year, now.year + 1):
            try:
                date = datetime.date(year, month, d)
            except ValueError:
                continue
            if date > now.date() and date.weekday() == want and date != nearest and date not in found:
                found.append(date)
                break
    return found


def talk_event(talk: str, now: datetime.datetime) -> tuple[str, str] | None:
    """When the thing just looked up is, if a lookup in the talk gave one time for it: ("01:00", "12
    December") from "ring walks at 1am GMT on Saturday, December 12", its date the one nearest the time
    in that line ("" if none). None if no lookup gave a time, or they gave more than one: asked to
    remind them about it, he listed the timers, asked when, and set half an hour from now (2 December)."""
    found = set()
    for line in (talk or "").splitlines():
        who, _, text = line.partition(": ")
        if who not in ("search", "research"):  # not "rain until 15:00", nor "Updated 09:12" (the third review)
            continue
        dates = []
        for m in _DATED_DAY.finditer(text):
            dates.append((m.start(), f"{int(m[2] or m[5])} {(m[3] or m[4]).title()}"))
        for m in _DATE.finditer(text):
            if not any(a == m.start() or a < m.start() < a + 30 for a, _ in dates):
                d, mo = date_of(m)
                dates.append((m.start(), f"{d} {MONTHS[mo - 1].title()}"))
        for m in CLOCK_TIME.finditer(text):
            options, _exact = minutes(m[0])
            if len(options) != 1:  # "7 o'clock": morning or evening, it can't say
                return None
            at = f"{next(iter(options)) // 60:02d}:{next(iter(options)) % 60:02d}"
            # No date in it, but a day ("kick off at 3pm on Saturday", "starts at 6pm tomorrow"): that day, not today
            # (the eighth review: told "15:00 on Wednesday").
            words = [(w.start(), w[1]) for w in _DAY_WORDS.finditer(text)]
            day = (min(dates, key=lambda d: abs(d[0] - m.start()))[1] if dates else
                   re.sub(r"^(?:on|by|this)\s+", "", min(words, key=lambda d: abs(d[0] - m.start()))[1], flags=re.I)
                   if words else "")
            found.add((at, day))
    return found.pop() if len(found) == 1 else None


# "Half an hour before.", "ten minutes before it starts": how long before the thing itself, nothing else
# named. Not "half an hour before I leave".
# The duration is all there is before "before": "Ten minute timer for the pasta, same as before." was
# set before the fight (the third review, 2 December).
# "An hour and a half" and "a quarter of an hour" too (the fifth review, 2 December).
_A_DURATION = (r"(?:(?:half an hour|(?:a |three )?quarters? of an hour|an? (?:hour|minute)|a couple of (?:minutes|hours)|"
               r"a few minutes|(?:\d+|(?:"
               + "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True)) + r")(?:[\s-]+(?:"
               + "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True)) + r"))?)\s+(?:seconds?|secs?|minutes?|mins?|"
               r"hours?|hrs?))(?:\s+and a half)?(?:\s+or so)?)")
_LEAD_ALONE = re.compile(r"^\W*(?:(?:oh|um|er|so|right|ok|okay|yes|yeah)\W+)?(?:about\s+|maybe\s+|around\s+|just\s+|make it\s+)?("
                         + _A_DURATION + r")\s+"
                         r"(?:before|beforehand|early|earlier|ahead)(?:\s+(?:it|that|then|it starts|the start|hand|"
                         r"it begins|it's on|they start))?(?:\W+(?:please|thanks|thank you|cheers|ta|holly))*\W*$", re.I)
# "Half an hour before it starts", "an hour before the fight": how long before something, in a longer line.
_LEAD_IT = re.compile(_A_DURATION + r"\s+(?:before|beforehand)(?:\s+(?:it(?: starts| begins|'s on)?|that|then|the start|hand))?"
                      r"(?=\W*$|\W+(?:please|thanks|holly)\W*$)", re.I)
# Anything named after it: "before Sam's team kick off", "before they kick off", "before curtain up" (each let the
# start itself through: the ninth review).
_LEAD_LOOSE = re.compile(_A_DURATION + r"\s+(?:before|beforehand|ahead of)\s+\w", re.I)
# A question about reminders, not a request for one: "Did you remind me about it?", "What did I ask you to...".
# Not "Could you remind me about it?", which asks him to.
_A_QUESTION_START = re.compile(r"^\W*(?:(?:hey|so|and|oh|ok|okay)\W+)?(?:holly\W+)?(?:did|have|has|had|what|when|which|was|were)\b",
                               re.I)


class _Question:
    """A question about reminders, read in the sentence that says "remind": "Did you remind me about it?" is
    one; "When is it on? Remind me about it, would you." isn't (the fourth review, 2 December)."""

    def search(self, line: str):
        for sentence in re.split(r"(?<=[.?!])\s+", line or ""):
            if re.search(r"\bremind", sentence, re.I):
                return _A_QUESTION_START.search(sentence)
        return _A_QUESTION_START.search(line or "")


_A_QUESTION = _Question()
# "Remind me about it", "can you remind me of that", "remind me when it's on": the thing just talked of.
_REMIND_OF_IT = re.compile(r"\bremind (?:me|us)\s+(?:about |of )?(?:it|that|this)\b|\bremind (?:me|us)\s+when it'?s on\b",
                           re.I)


def a_lead(words: str) -> datetime.timedelta | None:
    """How long a lead said in words is: "half an hour", "twenty minutes", "a quarter of an hour"."""
    # parse_duration reads the words itself: "forty five" one at a time was 40 and 5, five minutes (the eighth review).
    return parse_duration(words or "")


def lead_alone(crew: str) -> datetime.timedelta | None:
    """How long before, if that's all the crew said ("Half an hour before.")."""
    m = _LEAD_ALONE.match(crew or "")
    return a_lead(m[1]) if m else None


# How long before anything, anywhere in the line: "The film's at eight. An hour before, like I said."
_LEAD_ANY = re.compile(r"(" + _A_DURATION + r")\s+(?:before|beforehand|earlier|ahead)\b", re.I)
# Words that only fill a short answer: "Seven thirty, Holly.", "Yes, the evening please."
_FILLER = re.compile(r"\b(?:holly|please|thanks|thank you|cheers|yes|yeah|yep|ok|okay|oh|um|er|erm|so|right|then|"
                     r"the|in|at|just|let's say|say|make it|about|around)\b", re.I)


# A change of mind, or a "not": then the line isn't a plain answer, whatever else is in it. "Not the 4th, the
# 11th" set the 4th; "Forget that. Remind me on the 4th at 9am to ring Sam" set the quiz on the 4th; "Morning.
# Actually, make it 9" set 08:30 (the seventh review, 2 December). A leading "No," alone is fine ("No, the 11th").
_CHANGE = re.compile(r"\b(?:not|no|don'?t|do not|never|forget|actually|but|instead|cancel|scrap|bother|wait|rather|"
                     r"except|apart|sorry|i mean|i meant|hang on|hold on)\b|n't\b", re.I)


def plain_answer(said: str) -> bool:
    """No change of mind or "not" in it: an answer that can be read for what it names."""
    return not _CHANGE.search(re.sub(r"^\W*no\b\W*", "", said or "", flags=re.I))


def short_answer(said: str, most: int = 4) -> bool:
    """Is the line short enough to be nothing but an answer: at most `most` words besides fillers?"""
    return len(re.findall(r"[\w:.'-]*\w[\w:.'-]*", _FILLER.sub(" ", said or ""))) <= most


def _hhmm(at: str, now: datetime.datetime) -> str | None:
    """His 'at' as "HH:MM" ("7pm" is "19:00"), or None if it can't be read."""
    when = parse_when(str(at or ""), "", now)
    return f"{when:%H:%M}" if when else None


def _on(when: datetime.datetime | datetime.date) -> str:
    return f"{when:%A} {when.day} {when:%B}"


# A day of the month said ("the 11th", "Friday 11"), and the words that say which week ("next week", "a
# week Friday", "the one after"): a weekday and his date a week on is theirs, so said.
_DAY_NUMBER = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b|\b(?:" + "|".join(_WEEKDAYS) + r"),?\s+(?:the\s+)?(\d{1,2})\b"
                         r"(?!\s*(?:am|pm|a\.m|p\.m|[:.]\d|o'clock|minutes?|mins?|hours?))", re.I)
_WHICH_WEEK = re.compile(r"\bnext\b|\bweek\b|\bafter\b|\bfortnight\b", re.I)


def day_mismatch(args: dict, crew: str, talk: str, now: datetime.datetime) -> str | None:
    """Their day, and his another: what to tell him, naming both; None if his is theirs, or they named
    none. Told "remind me ... on Tuesday evening", with a memory of a Friday reminder beside it, he set it
    for Friday (2 December). Never changed for him: a misreading here only asks."""
    if not str(args.get("day") or "").strip():
        return None
    his = parse_when(str(args.get("at") or "12:00"), str(args["day"]), now)
    days = their_dates(crew, now)
    if his is None or not days:
        return None
    if his.date() in days:
        # Their day, but the day before it they asked for, or its night, past midnight (the seventh review).
        if re.search(r"\b(?:day|night|evening) before\b", crew or "", re.I):
            want = his - datetime.timedelta(days=1)
            return (f"Not done, nothing set: they said the day before; that's {_on(want)}, and you passed "
                    f"{_on(his)}, the day itself.")
        if his.hour < 5 and re.search(r"\bnight\b", crew or "", re.I) and not re.search(r"\bmorning\b", crew or "", re.I):
            want = his + datetime.timedelta(days=1)
            return (f"Not done, nothing set: they said that night, so {his:%H:%M} is after midnight, on {_on(want)}; you "
                    f"passed {_on(his)}, which is the night before.")
        return None
    # Not told the wrong day (the seventh review): "Tuesday night at 1am" is the Wednesday's 01:00; "the day before
    # June's birthday, on Saturday" is the Friday; "on the 3rd ... tell June the 4th is fine" is the 3rd.
    if his.hour < 5 and his.date() - datetime.timedelta(days=1) in days and re.search(
            r"\b(?:night|tonight|midnight|late)\b", crew or "", re.I):
        return None
    if his.date() + datetime.timedelta(days=1) in days and re.search(r"\b(?:day|night|evening) before\b", crew or "", re.I):
        return None
    if his.day in ({int(n) for n in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)\b(?!\s+time)", crew or "")} - {d.day for d in days}) \
            and (his.date() - now.date()).days <= 31:
        return None
    weekday = _WEEKDAYS[his.weekday()]
    if weekday in {w.lower() for w in _DAY_WORD.findall(crew or "")}:
        # His is a weekday they said, a week or more on: theirs if their words or the talk say so.
        numbers = {int(a or b) for a, b in _DAY_NUMBER.findall(crew or "") if 1 <= int(a or b) <= 31}
        if numbers:
            if his.day in numbers:
                return None
        elif (_WHICH_WEEK.search(crew or "") and his.date() != _next(his.weekday(), now)) or his.date() in other_dates(weekday, f"{talk}\n{crew}", now):
            return None  # "Friday next week", or the Friday the talk dated
        nearest = _next(his.weekday(), now) if his.weekday() != now.weekday() else now.date()
        after = nearest + datetime.timedelta(days=7)
        return (f"Not done, nothing set: they said {weekday.title()}, and the next {weekday.title()} is {_on(nearest)} "
                f"(the one after, {_on(after)}); you passed {_on(his)}. If they didn't say which, ask them, in a "
                "few words.")
    if days and (wds := {w.lower() for w in _DAY_WORD.findall(crew or "")}) and len(wds) == 1:
        # Their weekday, and his another day: the next two of theirs, so "Friday week" isn't sent to a Saturday
        # (a held-out line: he passed 12 December three times over).
        name = wds.pop()
        # Today, if it's that day (their_dates has it then); else the next.
        nearest = min((d for d in days if d.weekday() == _WEEKDAYS.index(name)), default=_next(_WEEKDAYS.index(name), now))
        return (f"Not done, nothing set: they said {name.title()}; the next {name.title()} is {_on(nearest)}, and the "
                f"one after {_on(nearest + datetime.timedelta(days=7))}. You passed {_on(his)}, a {his:%A}. Set it "
                "for the day they said, or ask them which they mean.")
    named = " or ".join(_on(d) for d in sorted(days))
    return (f"Not done, nothing set: they said {named}; you passed {_on(his)}. Set it for the day they said, "
            "or ask them which they mean.")


def time_mismatch(args: dict, crew: str, now: datetime.datetime) -> tuple[str, str] | None:
    """Their time of day against his 'at' (with no duration): ("half", what to tell him) when theirs could
    be morning or evening, both still to come on the day he gave; ("refuse", ...) when his is none of
    theirs; None when his is theirs, or they gave none. Never changed for him."""
    times = said_time(crew)
    his = _hhmm(str(args.get("at") or ""), now)
    if not times or his is None:
        return None
    day = str(args.get("day") or "")
    # How long before a time they said ("the film's at eight, an hour before"): that much earlier is theirs.
    if lead := (a_lead(m[1]) if (m := _LEAD_ANY.search(crew or "")) else None):
        early = [f"{datetime.datetime.combine(now.date(), datetime.time.fromisoformat(t)) - lead:%H:%M}" for t in times]
        if his in early:
            return None
    if his in times:
        dues = [parse_when(t, day, now) for t in times]
        # A day they named, and both halves of it to come: asked. His day alone ("Wake me at seven", at 21:30,
        # his "tomorrow") is the next to come, below (a held-out line, 2 December).
        if len(times) == 2 and day and all(dues) and their_dates(crew, now):
            return "half", (f"Not done: they said a time that could be {times[0]} or {times[1]}. Ask them which, "
                            "morning or evening, in a few words; then set it.")
        # No day of theirs: the next of the two to come round; his, if he passed it, wherever he put the day.
        if len(times) == 2 and not their_dates(crew, now):
            nearer = min((parse_when(t, "", now) for t in times), key=lambda d: d or now)
            if nearer and parse_when(his, day, now) != nearer:
                return "refuse", (f"Not done, nothing set: they said a time that comes next at {say_when(nearer, now)}, "
                                  f"and you passed {his}{' ' + day if day else ''}. If they didn't say morning or "
                                  "evening, ask them.")
        return None
    return "refuse", (f"Not done, nothing set: they said {' or '.join(times)}, and you passed {his}. Set the time "
                      "they said, or ask them.")


def moved_to(gone: list[dict], crew: str, talk: str, now: datetime.datetime) -> tuple[str, str] | None:
    """Where the crew asked a cancelled one to go ("I wanted it on the Friday the fight is on"), if their
    words and the talk say exactly: ("13:00", "11 December"), at its old time unless they gave one; else
    None, for him to set."""
    old = datetime.datetime.fromisoformat(gone[0]["due"])
    times = said_time(crew) or []
    if len(times) > 1:  # "at seven": morning or evening isn't for the tool to choose
        return None
    at = times[0] if times else f"{old:%H:%M}"
    m = _THE_DAY_IT_IS_ON.search(crew)
    others = other_dates(m[0].split()[1], talk, now) if m else []
    days = {others[0]} if len(others) == 1 else set()
    if len(days) != 1:
        return None
    day = days.pop()
    return at, f"{day.day} {day:%B}"


def parse_when(at: str, day_text: str, now: datetime.datetime) -> datetime.datetime | None:
    """A time of day ('19:30', '7:30 pm', '7pm'), on a day if given ('tomorrow',
    'Friday', '25 December'), else the next time it comes round."""
    at = {"noon": "12:00", "midday": "12:00", "midnight": "00:00"}.get((at or "").strip().lower(), at)
    m = _AT.match(at or "")
    if not m:
        return None
    hour, minute = int(m.group(1)), int(m.group(2) or 0)
    if (ampm := (m.group(3) or "").lower().replace(".", "")) == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        return None
    on = None
    day_text = (day_text or "").strip()
    if day_text:
        if dm := _DATE.search(day_text):
            try:
                d, mo = date_of(dm)
                on = datetime.date(now.year, mo, d)
            except ValueError:
                return None
            if on < now.date():
                on = on.replace(year=now.year + 1)
        elif week_on := _WEEK_ON.search(day_text):
            # "Friday week", "a week on Friday", "the Friday after next": the one after the next (the ninth review).
            on = _next(_WEEKDAYS.index((week_on["a"] or week_on["b"] or week_on["c"] or week_on["d"]).lower()), now) + datetime.timedelta(days=7)
        elif wm := _DAY_WORDS.search(day_text):
            words = wm.group(1)
            # Words besides the day that change which ("Friday week", "Friday after next"): not read as the
            # nearer Friday, which "Friday week" was (a held-out line, 2 December). Not read at all.
            rest = (day_text[:wm.start()] + " " + day_text[wm.end():]).lower()
            if re.search(r"[a-z]", re.sub(r"\b(?:on|the|this|coming|at|in|of|morning|afternoon|evening|night|"
                                          r"lunchtime|lunch|teatime|tea|time|first|thing|early|late)\b", " ", rest)):
                return None
            # "Friday", said on a Friday, means today if the time's still to come, else next week.
            if words.lower().split()[-1] == now.strftime("%A").lower() and words.lower().split()[0] != "next":
                on = now.date()
                if datetime.datetime.combine(on, datetime.time(hour, minute)) <= now:
                    on += datetime.timedelta(days=7)
            else:
                on = resolve_day(words, now.date())
        else:
            return None
    when = datetime.datetime.combine(on or now.date(), datetime.time(hour, minute))
    if not on and when <= now:
        when += datetime.timedelta(days=1)  # "at 7": the next 7 o'clock
    return when if when > now else None  # "today at 9" said at 10: gone


def say_when(when: datetime.datetime, now: datetime.datetime) -> str:
    """'19:52 today, in 20 minutes', '07:00 tomorrow', '19:30 on Friday 27 November'."""
    days = (when.date() - now.date()).days
    on = "today" if days == 0 else "tomorrow" if days == 1 else f"on {day(when.date()).rsplit(' ', 1)[0]}"
    left = when - now
    if days == 0 or left < datetime.timedelta(hours=12):
        mins = round(left.total_seconds() / 60)
        span = (f"in {mins // 60} hour{'s' * (mins // 60 != 1)}" + (f" {mins % 60} minutes" if mins % 60 else "")
                if mins >= 60 else f"in {mins} minute{'s' * (mins != 1)}" if mins else
                f"in {round(left.total_seconds())} seconds")
        return f"{when:%H:%M} {on}, {span}"
    return f"{when:%H:%M} {on}"


class Timers:
    """The timers and reminders set, saved to `path` after every change."""

    def __init__(self, path: Path):
        self.path = path
        self.items: list[dict] = []  # {"label", "due" (ISO, local), "kind": "timer" or "reminder"}
        if path.exists():
            try:
                self.items = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError) as e:
                print(f"Couldn't read Holly's timers ({e}); starting with none.", flush=True)

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self.items, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as e:
            print(f"Couldn't save Holly's timers: {e}", flush=True)

    def handle(self, args: dict, now: datetime.datetime | None = None) -> str:
        """Do what the tool call asks; returns what Holly is told."""
        now = (now or datetime.datetime.now()).replace(microsecond=0)
        action = str(args.get("action") or "set").lower()
        label = " ".join(str(args.get("label") or "").split()) or "timer"
        if action == "list":
            if not self.items:
                return "Nothing is set."
            def listed(i: dict) -> str:
                due = datetime.datetime.fromisoformat(i["due"])
                return f"{i['label']} ({i['kind']}), " + (
                    f"due {say_when(due, now)}" if due > now else
                    f"came due at {due:%H:%M} and hasn't been announced yet")

            # With the time now, and to say it as given: told "in 5 minutes", he said "about a
            # minute", counting on from his own guesses a turn before.
            return ("Set: " + "; ".join(listed(i) for i in sorted(self.items, key=lambda i: i["due"]))
                    + f". (It's {now:%H:%M} now. Say how long is left exactly as given here; never work it out "
                    "yourself.)")
        if action == "cancel":
            gone = self._matching(label)
            if not gone:
                return f"Not done: there's nothing set called {label!r}. " + self.handle({"action": "list"}, now)
            return self.cancel(gone, now)
        if duration := parse_duration(str(args.get("duration") or ""), long=True):
            due, kind = now + duration, "timer" if duration < datetime.timedelta(days=1) else "reminder"
        elif args.get("at"):
            due = parse_when(str(args["at"]), str(args.get("day") or ""), now)
            if not due:
                return (f"Not done: nothing set: {args.get('at')!r} (day {args.get('day')!r}) has already passed, or "
                        "isn't a time I can read. If it's a time to come, call the timer tool again with 'at' "
                        "as a 24-hour time like '19:30', and 'day' like 'tomorrow' or a date like '11 December'.")
            kind = "reminder"
        else:
            return ("Not done: a timer needs a 'duration' (like '20 minutes'), or a reminder an 'at' time (like '19:30'). "
                    "Call the timer tool again with one.")
        # The same again (moved by the tool, then set by him too): one, not two.
        if any(i["due"] == due.isoformat() and label_words(i["label"]) == label_words(label) for i in self.items):
            return f"Already set: {label}, due {say_when(due, now)}. Nothing new set; don't set it again."
        item = {"label": label, "due": due.isoformat(), "kind": kind}
        if kind == "timer":
            item["seconds"] = int(duration.total_seconds())
        self.items.append(item)
        self._save()
        return (f"Set: {label}, due {say_when(due, now)}. Tell the crew when it's due, exactly as given here, "
                "in your own words.")

    def cancel(self, gone: list[dict], now: datetime.datetime | None = None) -> str:
        """Takes these off; what Holly is told."""
        now = (now or datetime.datetime.now()).replace(microsecond=0)
        self.items = [i for i in self.items if i not in gone]
        self._save()
        # With when each was due: told only "Cancelled: the boxing.", he moved it to "13:00", which
        # nothing this turn had said, and the guessed-time net cut it (1 December).
        return ("Cancelled: " + "; ".join(
            f"{i['label']}, which was due {say_when(datetime.datetime.fromisoformat(i['due']), now)}"
            for i in gone) + ".")

    def _matching(self, label: str) -> list[dict]:
        """What a cancel for `label` means: 'all'; the one called exactly that; else
        those whose words hold all its words, or all of whose words it holds ("pasta"
        cancels "pasta timer", "the pasta timer" cancels "pasta"). Whole words: a
        substring match had "steam" cancel "tea". No words to go on ("cancel the
        timer"): the only one set, if there's just one."""
        if label.lower() == "all":
            return list(self.items)
        if exact := [i for i in self.items if i["label"].lower() == label.lower()]:
            return exact

        asked = label_words(label)
        if not asked:  # the only one, unless the label named a day: "Friday" isn't a pasta timer
            named_a_day = set(re.findall(r"[a-z]+", label.lower())) & _LABEL_DAYS
            return list(self.items) if len(self.items) == 1 and not named_a_day else []
        return [i for i in self.items if (have := label_words(i["label"])) and (asked <= have or have <= asked)]

    # How long one come due is held while it's announced: then due again, if it was never said.
    HOLD_S = 120

    def due(self, now: datetime.datetime | None = None) -> list[dict]:
        """Timers and reminders whose time has come, oldest first (copies). They stay on the list,
        held for HOLD_S, until said (`said`) or put back: taken off at once, one was lost if he
        stopped mid-announcement (the code review, 2 December)."""
        now = now or datetime.datetime.now()
        ready = [i for i in self.items if datetime.datetime.fromisoformat(i.get("retry") or i["due"]) <= now]
        if not ready:
            return []
        out = [dict(i) for i in sorted(ready, key=lambda i: i["due"])]
        held = (now + datetime.timedelta(seconds=self.HOLD_S)).isoformat()
        for i in ready:
            i["retry"] = held
        self._save()
        return out

    def _same(self, item: dict) -> dict | None:
        return next((i for i in self.items if (i["label"], i["due"], i["kind"]) ==
                     (item["label"], item["due"], item["kind"])), None)

    def said(self, items: list[dict]) -> None:
        """These were announced: off the list."""
        gone = [x for x in (self._same(i) for i in items) if x is not None]
        self.items = [i for i in self.items if all(i is not g for g in gone)]
        self._save()

    def put_back(self, items: list[dict], now: datetime.datetime | None = None) -> None:
        """These came due but weren't announced after all (the reply failed): kept, to try again
        in a minute, then two, then four, up to a quarter of an hour apart. Taken off the list and
        never said, a reminder was simply lost. One cancelled meanwhile stays cancelled."""
        now = now or datetime.datetime.now()
        for item in items:
            if (i := self._same(item)) is not None:
                tries = i.get("tries", 0)
                i.update(tries=tries + 1, retry=(now + datetime.timedelta(seconds=retry_wait(tries))).isoformat())
        self._save()

    def clear(self) -> None:
        self.items = []
        self._save()


def announcement(items: list[dict], now: datetime.datetime | None = None) -> str:
    """What Holly is told, as the crew's turn, when timers or reminders come due."""
    now = now or datetime.datetime.now()
    lines = []
    for i in items:
        due = datetime.datetime.fromisoformat(i["due"])
        late = now - due
        # Late because he was off, or (tried before) because he couldn't get the words out.
        why = ", and you couldn't say so then" if i.get("tries") else ", while you were switched off"
        when = (f"it came due at {due:%H:%M}" + (f" on {day(due.date())}" if due.date() != now.date() else "")
                + why) if late > datetime.timedelta(minutes=2) else "it's due now"
        lines.append(f"The {i['kind']} '{i['label']}': {when}.")
    # Told only to tell the crew, a timer for "play some Metallica in 10 seconds"
    # came due with "Time for Metallica" and no music: he announced it, as told.
    return ("[" + " ".join(lines) + " If it's for something you do with a tool (playing music, say), "
            "call the tool now and do it; otherwise tell the crew, in a sentence or two, in your own words. "
            "Nobody has spoken: you're speaking up by yourself.]")


# Is a label come due a job for one of his tools? Asked only of labels with a tool's word in
# them (guards.ACTION_WORDS): words alone took "go to Jo's school play" for music.
TO_DO_PROMPT = """\
A timer or reminder the crew set has come due. Holly, the household computer, has tools: music on Spotify, the \
weather, the news, the clock and web search.
DO: the label is something for Holly himself to do now with one of those ("play some Metallica", "put my liked \
songs on", "check the weather in Keswick", "read me the headlines", "tell me the time").
SAY: anything else: something for the crew to do or be reminded of ("pasta", "go to Jo's school play", "play \
football with Sam", "search for my keys", "watch the news at six").
Reply with one word: DO or SAY."""


TO_DO = register(Decision("to_do", TO_DO_PROMPT, lambda label: f"The label: {label}", "DO / SAY", starts("DO")))


def to_do(lm, model: str | None, labels: list[str], quiet: bool = True) -> bool:
    """Is any of these labels something he does with a tool? If it can't be asked, False
    (the note still tells him to do it, as before), or with `quiet` off (the evals), the error."""
    try:
        return any(TO_DO.ask(lm, model, label, quiet=False) for label in labels)
    except Exception:
        if not quiet:
            raise
        return False


# A job for when it goes off, asked for with the timer or reminder: "set a timer for five minutes
# and then play the final countdown once it goes off" set the timer and played it at once, 8
# replays in 8; "remind me at midday ... could you play some Christmas music when you remind me?"
# set the reminder without the music (28 November). A regex on "once it goes off" missed "when
# you remind me": every new wording would have wanted another. If so, his request says so
# (persona/notes.toml's when_it_goes_off). Asked only on lines about a timer or reminder
# (guards.TIMER_ASKED_FOR).
LATER_JOB_PROMPT = """\
Someone is talking to Holly, the household computer, about a timer or a reminder. Besides timers, his tools \
play music, give the weather, read the news and look things up.
YES: they want him to do one of those things with a tool when the timer or reminder goes off, not now ("and \
play some Queen when it goes off", "remind me at six, and read me the news when you do", "wake me at seven \
with some Bowie"; "then" after a timer means when it's up: "half an hour, then the news"; and "at the \
same time" with a reminder means when it goes off).
NO: anything else: a timer or reminder alone; a reminder of something they'll do themselves, whatever it is \
("remind me to play football at six", "remind me to check the oven"); something they want now as well as \
the timer ("play some music, and set a timer for the pasta"); a question about a timer, or cancelling one.
Reply with one word: YES or NO."""

LATER_JOB = register(Decision("later_job", LATER_JOB_PROMPT, lambda line: f"They say: {line}", "YES / NO",
                              starts("YES")))


def later_job(lm, model: str | None, line: str, quiet: bool = True) -> bool:
    """Do they want something done with a tool when the timer or reminder they're asking for
    goes off? If it can't be asked, False (no note, as before), or with `quiet` off, the error."""
    return LATER_JOB.ask(lm, model, line, quiet=quiet)


# Which tool a timer's job needs, once it's a job (to_do). Made only to call one, he called the
# timer tool now and then, found the timer gone ("There's nothing set"), and once gave a
# forecast he never looked up ("overcast with light rain, 7 degrees"): about 1 run in 15.
# Named in his request, as for an offer taken up (app/offers.py).
JOB_TOOL_PROMPT = """\
A timer or reminder the crew set has come due, and its label is a job for Holly, the household computer, to do now
with one of his tools. Which tool does it need?
spotify: music. weather: a forecast. news: the headlines or a story. clock: the time.
search: anything else to look up on the web (a score, a price, a fact).
Reply with one word: the tool's name, or NONE if it's unclear."""


JOB_TOOL = register(Decision("job_tool", JOB_TOOL_PROMPT, lambda label, tools: f"The label: {label}",
                             "a tool's name, or NONE", lambda text, label, tools: tool_named(text, tools),
                             fallback=None))


def job_tool(lm, model: str | None, label: str, tools, quiet: bool = True) -> str | None:
    """The tool a timer job (`label`) needs: one of `tools` (those he has), or None if the
    model can't say (then he's left to choose, as before), or with `quiet` off (the evals),
    the error."""
    return JOB_TOOL.ask(lm, model, label, tools, quiet=quiet)


# A correction leading a sentence: "No, evening.", "Sorry, I mean morning.", "No, hang on, the 11th."
_CORRECTION = re.compile(r"^\W*(?:(?:no|sorry|i mean|i meant|actually|wait|hang on|hold on|make that|or rather)\b\W*)+", re.I)
# Where a line's answer ends and a new request starts: a sentence, or ", and remind me...".
_REQUEST_SPLIT = re.compile(r"(?<=[.!?])\s+|,?\s+(?:oh,?\s+)?and\s+(?=(?:also\s+)?(?:can you\s+|could you\s+|please\s+)?"
                            r"(?:remind|set|put|cancel|scrap|delete|move|get rid|wake|[\w']+ needs? reminding))", re.I)
# A new request in a line, not an answer: "remind me", "set a timer", "cancel", "a ten minute timer".
_NEW_REQUEST = re.compile(r"\b(?:remind (?:me|us|him|her|them)|needs? reminding|set (?:a|an|me|us|another)\b|put (?:a|an|another)\s|(?:a|an|another)\s+"
                          r"(?:[\w-]+\s+){0,2}(?:timer|reminder|alarm)\b|timer for\b|cancel|scrap|delete|get rid of|move)\b", re.I)


# A time of day said, whether or not said_time can read it: "7pm", "10 to 12", "at about seven", "£5.50"'s digits.
_TIME_HINT = re.compile(r"\d[:.]\d{2}|\b\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.)|\bo'clock\b|\b(?:noon|midday|midnight)\b|"
                        r"\b(?:half|quarter)\s+(?:past|to)\b|\bhalf\s+(?:" + "|".join(_WORD_NUMBERS_TO_12) + r")\b|"
                        r"\b(?:at|for|by|around|about|until|till)\s+(?:about\s+|around\s+|roughly\s+)?(?:\d{1,2}|"
                        + "|".join(_WORD_NUMBERS_TO_12) + r")\b(?!\s*(?:and a (?:half|quarter)\s+)?(?:minutes?|mins?|hours?|hrs?|seconds?|days?|weeks?|"
                        r"people|of|times?|st|nd|rd|th)\b)", re.I)
# A length said: a number or "a"/"an"/"half a" and a unit.
_LENGTH_HINT = re.compile(r"\b(?:\d+|an?|half an?|" + "|".join(_WORD_NUMBERS) + r"|couple of|few)\s+(?:seconds?|secs?|"
                          r"minutes?|mins?|hours?|hrs?|days?|weeks?|fortnight)\b|\bfortnight\b", re.I)
# A day said in words the day readers don't know: holidays, "end of the month", "a week today".
_DAY_HINT = re.compile(r"\b(?:christmas (?:eve|day|morning|night)|(?:on|by|before|after|till|until|at) christmas\b|boxing day|"
                       r"new year'?s? (?:eve|day)|easter (?:sunday|monday|weekend)|good friday|halloween|bank holiday|"
                       r"end of (?:the )?(?:month|week|year)|"
                       r"start of (?:the )?(?:month|week)|beginning of|middle of|a week (?:today|tomorrow|on \w+day)|"
                       r"(?:\d{1,2})/(?:\d{1,2}))\b", re.I)


def unread(crew: str, args: dict, now: datetime.datetime) -> str | None:
    """What of their words saying when the readers can't read in full, if his set depends on it: "the time", "how long",
    "the day"; None if all of it is read (or he passed nothing it bears on)."""
    crew = re.sub(r"[£$€]\s?\d+(?:[.,]\d+)?", " ", crew or "")  # prices aren't times
    # How long before something: the lead is read by the event checks, not here.
    plain = re.sub(_A_DURATION + r"(?:\s+or so)?\s+(?:before|after|beforehand|earlier|later|early|late)\b", " ", crew, flags=re.I)
    at, duration = args.get("at"), args.get("duration")
    if (at or duration) and _TIME_HINT.search(plain) and said_time(plain) is None and not said_duration(plain):
        cued = [said_time(m[0]) for m in _SAID_TIME.finditer(plain) if re.search(r"am|pm|a\.m|p\.m|\d[:.]\d", m[0], re.I)]
        if not (at and [_hhmm(str(at), now)] in cued):
            return "the time"
    # A length with a piece left over that the readers don't take: "an hour and 10", "2 hours 30".
    if duration or (at and not args.get("day")):
        his_len = (parse_duration(str(duration), long=True) if duration else
                   (w - now if (w := parse_when(str(at), "", now)) else None))
        for m in re.finditer(_LENGTH, plain, re.I):
            if more := re.match(r"\s*(?:and\s+)?\d{1,2}\b(?!\s*(?:am|pm|[:.]\d|st|nd|rd|th|minutes?|mins?|seconds?))",
                                plain[m.end():], re.I):
                whole = parse_duration(re.sub(r"\band\b", " ", m[0] + more[0], flags=re.I))
                if not (whole and his_len and abs(whole - his_len) <= datetime.timedelta(minutes=1)):
                    return "how long"
        if re.search(r"\bhalf a minute\b", plain, re.I) and not (his_len and his_len == datetime.timedelta(seconds=30)):
            return "how long"
        if (f := re.search(r"\bin\s+(?:a|one|two|\d)\s+fortnights?\b", plain, re.I)) and not (
                his_len and abs(his_len - datetime.timedelta(days=14 * (2 if re.search(r"two|2", f[0]) else 1))) < datetime.timedelta(days=1)):
            return "how long"
    if at and _DAY_HINT.search(plain):
        return "the day"
    return None


def minutes_said(text: str) -> set[int]:
    """The times of day in a line, as minutes past midnight, every reading ("8pm" 1200; "at nine" 540 and 1260)."""
    out = set()
    for m in CLOCK_TIME.findall(text or ""):
        out |= minutes(m)[0]
    for t in said_time(text) or []:
        out.add(int(t[:2]) * 60 + int(t[3:]))
    return out


def answer_time(said: str) -> list[str]:
    """The time in a short answer: as said_time reads it, or an hour said alone with "make it", "say" or a part of the
    day ("Make it nine", "Eight in the morning": the first was unread, the second the 07:30 asked about: the ninth
    review). Only for an answer: in a longer line, "nine" is just a number."""
    if times := said_time(said):
        return times
    if not short_answer(said, 5):
        return []
    # (Not "7th", nor "two hours"; "seven thirty" is an hour: "th" of "thirty" was taken for an ordinal's.)
    hours = re.findall(r"\b(1[0-2]|0?[1-9]|" + "|".join(_WORD_NUMBERS_TO_12) + r")(?!(?:st|nd|rd|th)\b)\b"
                       r"(?!\s*(?:minutes?|mins?|hours?|days?)\b)", said or "", re.I)
    first = re.match(r"\W*(?:(?:at|um|er|oh|so|ok|okay)\W+)?([\w-]+)", said or "")
    if len(hours) != 1 or not (re.search(r"\b(?:make it|say|morning|evening|afternoon|night|tonight|o'clock)\b", said or "", re.I)
                               or (first and first[1].lower() == hours[0].lower() and not re.search(
                                   r"\d(?!\d?(?:st|nd|rd|th))|(?:" + "|".join(_WORD_NUMBERS) + r"|half|quarter)",
                                   said[first.end():], re.I))):
        return []
    return said_time(re.sub(rf"\b{re.escape(hours[0])}\b", f"at {hours[0]}", said, count=1, flags=re.I)) or []


class TimerTool(Tool):
    acts = True  # (tools.Tool.acts)
    name, schema, rules, local = "timer", TOOL, "timers", True

    def __init__(self, timers: Timers):
        self.timers = timers
        self.waiting = ""  # "which half": it asked morning or evening (tools.Tool.waiting)
        self.asked_turn: int | None = None
        self.pending: dict | None = None  # the set it asked about, with both times it could be
        self.halves: list[str] = []
        self.days: list[str] = []  # "which day": the dates it asked between, ISO, the nearer first
        self.part: str | None = None  # "what time": the part of the day they'd said ("evening")
        self.choices: list[dict] = []  # "which one": the ones by that name it asked between, to cancel
        self.acted = ""  # "answer", "narrowed" or "moved": how the last call went beyond his args, if it did

    def answers(self, said: str, turn_number: int) -> bool:
        """Their answer to "morning or evening?", "which Friday?" or "how long before?", the turn
        after: a half of the day or a time; a day, a date, "this one" or "the other"; how long, or
        "at the start"."""
        if self.asked_turn is None or turn_number - self.asked_turn != 1:
            return False
        if self.waiting == "which half":
            return bool(_MORNING.search(said or "") or _LATER.search(said or "") or said_time(said))
        if self.waiting == "which day":
            return self._which_day(said) is not None
        if self.waiting == "how long before":
            return self._before(said) is not None
        if self.waiting == "what time":
            return self._at_time(said) is not None
        if self.waiting == "which one":
            return self._which_one(said) is not None
        return False

    def _which_day(self, said: str) -> str | None:
        """Of the days it asked between (self.days: the nearer first), the one their words name."""
        words = (said or "").lower()
        # "I wanted it on the Friday the fight is on": named outright, whatever else they said.
        # "The Friday of the fight" too (the ninth review: the 4th).
        if _THE_DAY_IT_IS_ON.search(said or "") or _THE_DAY_OF.search(said or ""):
            return self.days[-1]
        if (not plain_answer(said) and not (len(self.days) == 2 and re.match(r"\W*(?:no\W+)?not this\b", said or "", re.I))) \
                or a_question(said):
            return None
        # "The 11th" in a short answer; "11" only as the whole of it ("at 11" is a time).
        if not short_answer(said, 6):
            return None
        words = _ordinals_to_numbers(words)
        if len(self.days) == 2 and re.match(r"\W*(?:no\W+)?not (?:this|the (?:first|nearer|nearest)|that)\b", words):
            return self.days[-1]
        # A time said with it isn't a date: "The 11th at 4 pm" set the 4th (the eighth review).
        words = re.sub(r"\b\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.|o'clock)\b|\bat \d{1,2}(?:[:.]\d{2})?\b", " ", words)
        numbers = {int(n) for n in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)\b" if not short_answer(words, 3)
                                              else r"\b(\d{1,2})(?:st|nd|rd|th)?\b", words)}
        for d in self.days:
            if datetime.date.fromisoformat(d).day in numbers:
                return d
        # A day of theirs ("the one tomorrow", "Friday week"): the one that is it, if one is.
        if named := [d for d in self.days if datetime.date.fromisoformat(d) in their_dates(said, datetime.datetime.now())]:
            return named[0] if len(named) == 1 else None
        if re.search(r"\bthis\b|\bnearer\b|\bnearest\b|\bfirst\b|\bsooner\b|\bsoonest\b|\bthis week\b", words):
            return self.days[0]
        # Not "the one": "The one tomorrow" and "The one coming up" were the later (the eighth review).
        if re.search(r"\bother\b|\blater\b|\bfollowing\b|\bone after\b|\bafter that\b|\bsecond\b|\bit's on\b|\bits on\b|\bthe day\b|\bnext week\b|\bweek after\b", words):
            return self.days[-1]
        return None

    def _before(self, said: str, now: datetime.datetime | None = None) -> dict | None:
        """The set asked about, moved as early as they said ("half an hour before"), at a time they
        gave, or as it was ("at the start"); None if they said none of those."""
        if not self.pending or not plain_answer(said):
            return None
        now = now or datetime.datetime.now()
        start = parse_when(str(self.pending.get("at")), str(self.pending.get("day") or ""), now)
        # The whole line, or nothing: "Hang on, set a ten minute timer for the pasta first" and "I'll be back
        # in twenty minutes" were each taken for how long before (the fifth review, 2 December). "Half an
        # hour." alone is how long before, too (the seventh review).
        alone = re.fullmatch(r"\W*(?:(?:about|maybe|around|oh|um|er|so|ok|okay|yes|yeah|just|make it)\W+)*(" + _A_DURATION
                             + r")(?:\W+(?:please|thanks|thank you|cheers|ta|holly))*\W*", said or "", re.I)
        # "Ten minutes before the curtain goes up": how long before, of the thing asked about (the eighth review).
        named = re.match(r"\W*(?:just\s+|make it\s+)?(" + _A_DURATION + r")\s+before\b(.*)", said or "", re.I) if short_answer(said, 8) else None
        # Before something else: "Ten minutes before Jo leaves" was ten minutes before the fight (the ninth review).
        # The thing must be "it", or named in what was found ("the curtain goes up", the panto's "Curtain up").
        if named and not re.fullmatch(r"\W*(?:(?:it|that|then|hand|the start|it starts|it begins|it's on)\b)?\W*(?:please|thanks|holly)?\W*",
                                      named[2], re.I):
            found = {w for line in (getattr(self, "talk_now", "") or "").splitlines() if line.partition(": ")[0] in ("search", "research")
                     for w in re.findall(r"[a-z]{4,}", line.lower())}
            thing = re.match(r"\W*(?:the|they|it)\b", named[2], re.I)
            if not thing and not ({w for w in re.findall(r"[a-z]{4,}", named[2].lower())} - {"goes", "starts", "begins", "start"}) & found:
                named = None
        if lead := lead_alone(said) or (a_lead(alone[1]) if alone else None) or (a_lead(named[1]) if named else None):
            if start:
                due = start - lead
                return dict(self.pending, at=f"{due:%H:%M}", day=f"{due.day} {due:%B}")
            return None
        if not short_answer(said) or re.search(r"\?\s*$", said or ""):
            return None
        # "The night before, at nine": not on the day of it, and not this answer's to read (the seventh review:
        # set for 21:00 after the darts, which start at 20:00).
        if re.search(r"\b(?:day|night|evening|morning|week) before\b", said or "", re.I):
            return None
        # A time, before the thing: of two readings ("Half one", the darts at 14:00), the one before it.
        # Within twelve hours of it, too: "Make it six o'clock", for a concert at seven, is 18:00 (the ninth review).
        # On the day of it, or the night before ("Half eleven", for ring walks at 01:00: the tenth review).
        found = []
        for t in answer_time(said):
            if start:
                tod = datetime.time.fromisoformat(t)
                for d in (start.date(), start.date() - datetime.timedelta(days=1)):
                    at = datetime.datetime.combine(d, tod)
                    if now < at <= start and start - at < datetime.timedelta(hours=12):
                        found.append((t, at))
            elif at := parse_when(t, str(self.pending.get("day") or ""), now):
                found.append((t, at))
        if len(found) == 1:
            t, at = found[0]
            return dict(self.pending, at=t, day=f"{at.day} {at:%B}")
        if answer_time(said):
            return None
        if _AT_THE_START.search(said or ""):
            return dict(self.pending)
        return None

    def _which_one(self, said: str, now: datetime.datetime | None = None) -> list[dict] | None:
        """Of the ones it asked between (self.choices), those their words name: all of them, those on
        the day or at the time they said, or the first or the other; None if they said none of those."""
        if not self.choices or a_question(said):  # "Yeah, both?", "All of them?" (the fifth review)
            return None
        # All but some ("All of them except the Friday and Tuesday ones"): asked again, not worked out. It
        # cancelled Tuesday's, one they'd said to keep (the seventh review).
        if _LEAVING.search(said or "") and (all_of_them(said) or len(_DAY_WORD.findall(said or "")) > 1):
            return None
        now = now or datetime.datetime.now()
        if all_of_them(said):
            return narrowed(self.choices, said, {}, now) or list(self.choices)
        if _KEEP.search(said or ""):  # "no, keep them both": nothing to cancel, and not an answer
            return None
        # One, said as one ("The Friday one"), and two fit: asked again, not both cancelled (the eighth review).
        # (Of the ones wanted: in "Not the Tuesday one", the one is the one left.)
        wanted_words = _NOT_THAT.sub(" ", said or "")
        one = re.search(r"\bone\b", wanted_words, re.I) and not re.search(r"\bones\b|\bboth\b|\ball\b", said or "", re.I)
        if (pick := narrowed(self.choices, said, {}, now)) and not (one and len(pick) > 1):
            return pick
        # "The one on the 4th", "the morning one" (the eighth review: asked again).
        days = {int(n) for n in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)\b", said or "")}
        part = part_said(said) or next((p for p in ("morning", "afternoon", "evening", "night", "lunchtime")
                                         if re.search(rf"\b{p}\b", said or "", re.I)), None)
        # With the day they said: "The Friday afternoon one", of two on Friday and one on a Tuesday afternoon (the ninth
        # review: asked again).
        dates = their_dates(wanted_words, now) if part else set()
        if days or part:
            pick = [i for i in self.choices if (not days or int(i["due"][8:10]) in days)
                    and (not part or in_part(i["due"][11:16], part))
                    and (not dates or datetime.date.fromisoformat(i["due"][:10]) in dates)]
            if 0 < len(pick) < len(self.choices) and not (one and len(pick) > 1):
                return pick
        ordered = sorted(self.choices, key=lambda i: i["due"])
        wanted = _NOT_THAT.sub(" ", said or "")  # "the first one, leave the other": the first
        if len(self.choices) > 2 and (two := re.search(r"\b(first|last|later|earlier) two\b", wanted, re.I)):
            return ordered[:2] if two[1].lower() in ("first", "earlier") else ordered[-2:]
        if re.search(r"\b(?:first|earlier|sooner|nearer|this week)\b", wanted, re.I):
            return ordered[:1]
        if re.search(r"\b(?:second|later|last|other|next week)\b", wanted, re.I):
            return ordered[-1:]
        return None

    def _at_time(self, said: str) -> str | None:
        """Their answer to "what time?", in the part of the day they'd said (self.part): "4pm", "half
        seven", "seven", "7". None if they gave no one time."""
        # "At seven, no wait, eight" (the fifth review). A whole time said out, up to six words ("Half past six in
        # the evening": the eighth review asked it again).
        if not plain_answer(said) or not (short_answer(said, 3) or (short_answer(said, 6) and len(said_time(said) or []) == 1)):
            return None
        times = said_time(said) or []
        # Their own half of the day, said in it, over the one asked about: "Make it eight in the morning", asked
        # about an evening, was 20:00 (the eighth review).
        part = ("morning" if _MORNING.search(said or "") and not _LATER.search(said or "") else
                "evening" if _LATER.search(said or "") and not _MORNING.search(said or "") else self.part)
        # "Seven thirty": as "at seven thirty", when the answer is a time and nothing else ("nine thirty
        # five" and "6 or 7" aren't one time: the code review, 2 December).
        # Every word read, or asked again: "Seven thirty, Holly." was 19:00, "Seven forty-five." nothing
        # (the third review, 2 December).
        if re.search(r"\d\s*,\s*\d|(?:" + "|".join(_WORD_NUMBERS) + r")\s*,\s*(?:" + "|".join(_WORD_NUMBERS) + ")",
                     said or "", re.I):
            return None  # "Seven, seven thirty": two times, asked again
        spoken = re.sub(r"\b(?:please|then|thanks|pm|am|o'clock|at|holly|tonight|in the (?:morning|afternoon|evening)|"
                        r"let's say|let us say|say|about|around|roughly|make it|um|er|erm|ish)\b"
                        r"|[^\w\s:.'-]", " ", said or "", flags=re.I).replace(". ", " ").strip(" .").split()
        spoken = [w for part in spoken for w in (part.split("-") if part.lower().endswith("-ish") else [part])
                  if w.lower() != "ish"]
        number = r"\d{1,2}(?:[:.]\d{2})?|(?:" + "|".join(_WORD_NUMBERS) + r")(?:-(?:" + "|".join(_WORD_NUMBERS) + r"))?"
        if not times and spoken and all(re.fullmatch(number, w, re.I) for w in spoken):
            if len(spoken) > 1:  # an hour and its minutes, as said: "seven thirty", "seven forty-five"
                hour = _hour(spoken[0]) if re.fullmatch("|".join(_WORD_NUMBERS_TO_12) + r"|\d{1,2}", spoken[0], re.I) else None
                tail = [p.lower() for w in spoken[1:] for p in w.split("-")]
                # One minute number: "thirty", "forty-five", "thirty five" (a tens word and a unit), "05".
                if len(tail) == 2 and not (tail[0] in ("twenty", "thirty", "forty", "fifty") and
                                           _WORD_NUMBERS.get(tail[1], 99) < 10):
                    return None
                mins = sum(int(p) if p.isdigit() else _WORD_NUMBERS.get(p, 99) for p in tail)
                if hour is None or len(tail) > 2 or not 0 <= mins < 60:
                    return None
                times = [f"{hour % 12:02d}:{mins:02d}", f"{hour % 12 + 12:02d}:{mins:02d}"]
        elif not times and spoken:  # words besides a time: not guessed
            return None
        if not times:
            hours = re.findall(r"\b(1[0-2]|0?[1-9]|" + "|".join(_WORD_NUMBERS_TO_12) + r")\b", said or "", re.I)
            if len(hours) != 1:
                return None
            h = _hour(hours[0])
            times = [f"{h % 12:02d}:00", f"{h % 12 + 12:02d}:00"]
        fitting = [t for t in times if in_part(t, part)] if part else []
        if len(fitting) == 1:
            return fitting[0]
        return times[0] if len(times) == 1 else None

    def _answered(self, said: str) -> dict | None:
        """The set asked about, at the half of the day they chose; None if they didn't say."""
        # "Forget it, remind me at 8pm tonight to ring Sam"; "Not the morning."; "Morning. Actually, make it 9."
        if not short_answer(said) or a_question(said) or not plain_answer(said):
            return None
        # "PM." alone, or "AM." (the eighth review: asked again); "AM, please." (the ninth).
        bare = _FILLER.sub(" ", said or "")
        morning = bool(_MORNING.search(said or "") or re.fullmatch(r"\W*(?:am|a\.m\.)\W*", bare, re.I))
        later = bool(_LATER.search(said or "") or re.fullmatch(r"\W*(?:pm|p\.m\.)\W*", bare, re.I))
        times = answer_time(said)
        if morning == later:
            return dict(self.pending, at=times[0]) if len(times) == 1 else None
        # A time of their own with it ("Evening, at nine"): that one, not the one asked about (the eighth review:
        # 20:45 was set over "at nine").
        if times:
            return dict(self.pending, at=times[0]) if len(times) == 1 else None
        if later and self.halves and self.halves[0].startswith("00") and re.search(r"\b(?:night|tonight)\b", said or "", re.I):
            return None
        return dict(self.pending, at=self.halves[1 if later else 0])

    @staticmethod
    def _answer_text(said: str, read) -> str:
        """The part of their line that answers: its first sentence, if that reads as the answer and the rest is talk
        ("Tuesday's. Sam's taking him on Friday morning anyway.": Friday's went; "Evening, thanks. Did Biscuit eat much
        today?" was refused for "today": the ninth review). Else the whole line."""
        parts = re.split(r"(?<=[.!?])\s+", (said or "").strip())
        rest = " ".join(parts[1:])
        if len(parts) > 1 and (fix := _CORRECTION.match(parts[-1])):
            again = parts[-1][fix.end():]
            if not _CHANGE.search(again) and not _NEW_REQUEST.search(again) and read(again) is not None:
                return again
        if len(parts) > 1 and not _CHANGE.search(rest) and not _NEW_REQUEST.search(rest) and read(parts[0]) is not None:
            return parts[0]
        # One sentence of it answers, the others ask for something else ("Evening. And cancel the vet one."): that one.
        if len(parts) > 1 and read(said) is None:
            reads = [p for p in parts if plain_answer(p) and not _NEW_REQUEST.search(p) and read(p) is not None]
            # (Every other sentence a request: "Morning. Actually, make it 9." is a change of mind, not this.)
            if len(reads) == 1 and all(_NEW_REQUEST.search(p) for p in parts if p is not reads[0]):
                return reads[0]
        return said

    def _read_answer(self, why: str, said: str, pending: dict, now: datetime.datetime) -> dict | None:
        """The set asked about, as their answer has it: what was asked, and a day or time said with it, if each is read
        in full; None if any of it isn't ("The 11th, at 5pm" set 18:00; "Evening, on Sunday" Saturday: the ninth review)."""
        chosen = None
        if why == "which day":
            d = self._which_day(said)
            chosen = dict(pending, day=f"{int(d[8:])} {MONTHS[int(d[5:7]) - 1].title()}") if d else None
            times = answer_time(said)
            if chosen and times:
                # One time, or the two halves of the one asked about: else not read.
                if len(times) == 1:
                    chosen["at"] = times[0]
                elif _hhmm(str(pending.get("at") or ""), now) not in times:
                    return None
        elif why == "how long before":
            chosen = self._before(said, now)
        elif why == "what time":
            at = self._at_time(said)
            chosen = dict(pending, at=at) if at else None
            # Past midnight, in a night they named: "Tuesday night", "Midnight." is the Wednesday's 00:00.
            # Only past midnight in a part that runs past it: "6pm" for "tomorrow afternoon" was rolled to the
            # day after (the eighth review).
            start, end = _PARTS.get(self.part or "", (0, 24))
            if at and end >= 24 and int(at[:2]) < start and int(at[:2]) + 24 <= end:
                on = (parse_when("23:59", str(pending.get("day") or ""), now) or now).date() + datetime.timedelta(days=1)
                chosen["day"] = f"{on.day} {on:%B}"
        else:
            chosen = self._answered(said)
        if chosen is not None and why in ("which half", "what time"):
            days = their_dates(said, now)
            if len(days) > 1:
                return None
            if days:  # "Evening, on Sunday", "Tomorrow at seven": their day, too
                d = days.pop()
                chosen["day"] = f"{d.day} {d:%B}"
        return chosen

    def _says_theirs(self, args: dict, said: str, pending: dict, now: datetime.datetime) -> bool:
        """Is his set what their words say, in full: their one time, on their one day or the day asked about?"""
        if str(args.get("action") or "").lower() != "set" or not args.get("at"):
            return False
        mine = _hhmm(str(args["at"]), now)
        times = answer_time(said)
        if len(times) == 2 and self.part:  # "Seven, on the 7th", asked what time in the evening
            times = [t for t in times if in_part(t, self.part)]
        later, morning = bool(_LATER.search(said or "")), bool(_MORNING.search(said or ""))
        if not times and re.search(r"\d|\b(?:" + "|".join(w for w in _WORD_NUMBERS if w != "one")  # "the one coming up"
                                   + r"|half|quarter|noon|midnight)\b",
                                   re.sub(r"\b\d{1,2}(?:st|nd|rd|th)\b", " ", _ordinals_to_numbers(said or "")), re.I):
            return False
        if not times:  # their day alone: his time the one asked about, or its half they named
            halves = self.halves if self.waiting == "which half" else []
            times = ([halves[1 if later else 0]] if halves and later != morning else
                     [] if halves else [_hhmm(str(pending.get("at") or ""), now)])
        if len(times) != 1 or mine != times[0]:
            return False
        his = parse_when(str(args["at"]), str(args.get("day") or ""), now)
        days = their_dates(_NOT_THAT.sub(" ", said or ""), now)
        if days:
            return len(days) == 1 and his is not None and his.date() in days
        asked = parse_when(str(args["at"]), str(pending.get("day") or ""), now)
        return his is not None and asked is not None and his == asked

    def _cancel(self, gone: list[dict], turn: Turn, now: datetime.datetime | None = None, why: str = "narrowed") -> str:
        """Cancels these. If they asked for it at another time ("Cancel it: I wanted it on the Friday the
        fight is on") and their words and the talk say exactly when, it's set there too, the same label
        and time: told to set it, he asked "Do you want it set for the 11th instead?", or said "I've set a
        new one" and set none, 3 runs in 10 (2 December). If they don't say exactly, he's told to set it."""
        now = now or datetime.datetime.now()
        said = getattr(turn, "user", "") or ""
        # A move of one picked out of several ("Cancel the Tuesday vet, I wanted it on the Friday the fight is on", with
        # a Friday vet too): neither cancelled nor moved; asked (the ninth review).
        if (getattr(self, "from_several", False) and not getattr(self, "no_move", False) and _MOVED.search(said)
                and not re.search(r"\b(?:don'?t|do not|not)\s+(?:move|put|want)\b", said, re.I)):
            return ("Not done, nothing cancelled: they asked to move one of several by that name. Check with them which, "
                    "and where to, in a few words; then cancel it and set it.")
        self.acted = why  # which of the three ways beyond his call, if any (tests: the table's invariant)
        self.cancelled_turn = getattr(turn, "number", None)
        result = self.timers.cancel(gone, now)
        print(f"{DIM}  (timer) {result}{RESET}", flush=True)
        crew = getattr(turn, "user", "") or ""
        if (not _MOVED.search(crew) or re.search(r"\b(?:don'?t|do not|not)\s+(?:move|put|want)\b", crew, re.I)
                or getattr(self, "no_move", False)):
            return result
        where = moved_to(gone, crew, getattr(turn, "talk", lambda: "")(), now) if len(gone) == 1 else None
        if where:
            at, day = where
            print(f"{DIM}  (timer: moved, as they asked, to {at} on {day}){RESET}", flush=True)
            self.acted = "moved"
            moved = self.timers.handle({"action": "set", "at": at, "day": day, "label": gone[0]["label"]}, now)
            if moved.startswith("Set:"):
                # Not "don't set it again": he took that for "don't set it", and told them he hadn't (the evals).
                return (result + " Then set again, as they asked: " + moved.split(": ", 1)[1].split(". Tell")[0]
                        + ". So it's moved there, done. Tell the crew it's moved, and when to, in a few words.")
            if moved.startswith("Already set:"):
                return result + " One was already set where they asked; nothing more to set."
        return result

    @staticmethod
    def _due(args: dict, now: datetime.datetime) -> datetime.datetime | None:
        """When a set would be due: its duration from now, or its time on its day; None if it can't be read."""
        if lasts := parse_duration(str(args.get("duration") or ""), long=True):
            return now + lasts
        return parse_when(str(args.get("at") or ""), str(args.get("day") or ""), now) if args.get("at") else None

    def _ask(self, why: str, question: str, args: dict, turn: Turn) -> str:
        """Asks him to ask them, and waits on their answer (tools.Tool.waiting)."""
        self.waiting, self.asked_turn, self.pending, self.retry = why, getattr(turn, "number", None), dict(args), False
        return question

    async def run(self, args: dict, turn: Turn) -> str:
        """Does what he passed, or tells him why not, naming what doesn't fit; it never does something
        else in its place. Only three things act beyond his call: their answer to the tool's own question,
        a cancel narrowed to the one their words name, and a move they asked for in so many words
        (moved_to). Each round of rescues read from their words broke more of his right calls: 4, then 7,
        then 15 on the case table (the fifth review, 2 December)."""
        number = getattr(turn, "number", None)
        crew = getattr(turn, "user", "") or ""
        talk = getattr(turn, "talk", lambda: "")()
        self.talk_now = talk  # for reading an answer against what was found (_before)
        if number is not None and getattr(self, "answered", None) and self.answered[0] == number and self.answered[1].strip():
            crew = crew.replace(self.answered[1], " ")
        now = datetime.datetime.now()
        action = str(args.get("action") or "").lower()
        settled, self.acted, self.from_several = "", "", False
        # Their answer to what it asked, the turn after, read as the whole line: the set it asked about, as they
        # said. Anything else drops the question, and his call goes through the checks as passed.
        if (self.waiting and self.pending and self.asked_turn is not None and number is not None
                and (number - self.asked_turn == 1 or (number == self.asked_turn and getattr(self, "retry", False)))):
            why, pending = self.waiting, self.pending
            if why == "which one":
                if answer_part := " ".join(p for p in _REQUEST_SPLIT.split(crew) if p and p.strip() and not _NEW_REQUEST.search(p)
                                           or re.match(r"\W*(?:cancel|scrap|delete)\b.{0,30}\bones?\b", p or "", re.I)):
                    crew_which = answer_part
                else:
                    crew_which = crew
                text = self._answer_text(crew_which, lambda t: self._which_one(t, now))
                which = self._which_one(text, now)
                asked_of = set().union(*(label_words(i["label"]) for i in self.choices)) if self.choices else set()
                choices = self.choices
                self.waiting, self.pending, self.choices = "", None, []
                # Of the ones asked about: "No, not those, the vet one on Friday", his cancel of the vet, took a
                # Friday "ring Sam" one (the seventh review). Another label is his call, below.
                his = label_words(str(args.get("label") or ""))
                if which and action == "cancel" and (not his or his & asked_of or str(args.get("label")).lower() == "all"):
                    # His day or time, and none of theirs on it: asked, naming both (the ninth review: "The Friday
                    # one", and he passed Tuesday; the Friday one went).
                    if (args.get("day") or args.get("at")) and not narrowed(which + [{"due": "1900-01-01T00:00"}], "", args, now):
                        named = "; ".join(f"{i['label']}, due {say_when(datetime.datetime.fromisoformat(i['due']), now)}"
                                          for i in which)
                        self.choices = choices
                        return self._ask("which one", f"Not done, nothing cancelled: their answer, {crew.strip()!r}, is "
                                         f"{named}, and you passed {args.get('day') or ''} {args.get('at') or ''}".rstrip()
                                         + ". Cancel the one their answer means; if it isn't clear, ask them, in a few words.",
                                         args, turn)
                    return self._cancel(which, turn, why="answer")
            elif (action == "cancel" and label_words(str(args.get("label") or ""))
                  and not label_words(str(args.get("label") or "")) & label_words(str(pending.get("label") or ""))
                  and str(args.get("label")).lower() != "all"):
                # Another one, by name, cancelled while it waits: his, and the question stays open for his next call
                # this turn ("The Friday the quiz is on. And cancel the vet one": the vet one stayed, and the answer
                # was set in its place: the ninth review).
                saved = (self.waiting, self.pending, self.asked_turn, list(self.days), self.part, list(self.halves))
                self.waiting, self.pending, self.no_move = "", None, True
                try:
                    result = await self.run(args, types.SimpleNamespace(user=crew, number=None, talk=lambda: talk))
                finally:
                    self.no_move = False
                if self.waiting:  # it asked which of them: that's the question now
                    self.asked_turn = number
                else:
                    self.waiting, self.pending, self.asked_turn, self.days, self.part, self.halves = saved
                return result
            elif action == "cancel" and not (why == "which day" and self._which_day(crew)):
                # A cancel of the one it asked about, never set: dropped. "Could you cancel that reminder and set
                # me one for Friday lunchtime" became a set at 01:00 (the real boxing turns, 1 December), and
                # with no label it took a Friday one set for something else (the fifth review).
                self.waiting, self.pending = "", None
                label = " ".join(str(args.get("label") or "").split())
                # No words of its own and no day ("reminder", "that"): the one asked about. "Cancel that, and set
                # me one for Friday lunchtime" took a Friday one set for the vet (the seventh review).
                # Or a day they said of one ("Forget that. Cancel the Friday one instead": the eighth review was told
                # there was nothing to cancel).
                # Not "set me one for Friday lunchtime", the new one (the seventh review's row).
                of_one = " ".join(m[0] for m in re.finditer(r"\bthe (?:" + "|".join(_WEEKDAYS) + r")(?:'s)? (?:one|reminder)\b",
                                                            crew, re.I))
                named_day = set(re.findall(r"[a-z]+", label.lower())) & _LABEL_DAYS or args.get("day") or of_one
                set_one = (self.timers._matching(label) if label_words(label) else
                           [i for i in self.timers.items if datetime.date.fromisoformat(i["due"][:10])
                            in their_dates(f"{label} {args.get('day') or ''} {of_one}", now)] if named_day else [])
                if not set_one:
                    return ("Nothing to cancel: that one was never set (it was waiting on their answer), and it's "
                            "dropped. If they asked for another, set that.")
                if label_words(label) & label_words(str(pending.get("label") or "")):
                    named = "; ".join(f"{i['label']}, due {say_when(datetime.datetime.fromisoformat(i['due']), now)}"
                                      for i in sorted(set_one, key=lambda i: i["due"]))
                    return ("Not done, nothing cancelled: the one you were asking them about was never set, and it's "
                            f"dropped. One by that name is set already: {named}. If they meant that one too, ask them, "
                            "in a few words.")
                # Something set by it ("forget that, cancel the Friday one"): on to the cancel, below.
            else:
                parts = [p for p in _REQUEST_SPLIT.split(crew) if p and p.strip()]
                asks = [p for p in parts if _NEW_REQUEST.search(p)]
                answer = " ".join(p for p in parts if not _NEW_REQUEST.search(p))
                if asks and answer.strip() and action != "cancel":  # (a cancel with the answer: below, as before)
                    text = self._answer_text(answer, lambda t: self._read_answer(why, t, pending, now))
                    chosen = self._read_answer(why, text, pending, now)
                    theirs = label_words(str(pending.get("label") or ""))
                    his_due = self._due(args, now) if action == "set" else None
                    about_it = action == "set" and (
                        bool(theirs & label_words(str(args.get("label") or "")))
                        or his_due == self._due(pending, now)
                        or (chosen is not None and his_due is not None and self._due(chosen, now) is not None
                            and his_due.date() == self._due(chosen, now).date()))
                    if not about_it:
                        # The new request: his, checked against its own words; the question stays open for his next call.
                        saved = (self.waiting, self.pending, self.asked_turn, list(self.days), self.part, list(self.halves))
                        self.waiting, self.pending, self.no_move = "", None, True
                        try:
                            result = await self.run(args, types.SimpleNamespace(user=" ".join(asks), number=None,
                                                                                talk=lambda: talk))
                        finally:
                            self.no_move = False
                        if self.waiting:
                            self.asked_turn = number
                        else:
                            self.waiting, self.pending, self.asked_turn, self.days, self.part, self.halves = saved
                            if chosen is not None and (when := self._due(chosen, now)):
                                result += (f" (Their answer to your question, {answer.strip()!r}, is still to set: "
                                           f"{chosen.get('label') or 'it'} at {say_when(when, now)}.)")
                        return result
                    crew = answer  # his call about the one asked about: read against their answer alone
                text = self._answer_text(crew, lambda t: self._read_answer(why, t, pending, now))
                # A new request in the line ("Forget that, remind me at 7pm to ring Sam", "Set a ten minute timer for the
                # oven"): his call, as passed, whatever its label. Read from their words, not his label: a reworded label
                # skipped the check against their answer, and a new one sharing a word was held as a bad answer (the
                # ninth review; the seventh's "Forget that. Remind me on the 4th at 9am to ring Sam" set the quiz).
                new_request = (bool(_NEW_REQUEST.search(crew)) and action != "cancel"
                               and not (action == "set" and self._due(args, now) == self._due(pending, now)))
                chosen = None if new_request else self._read_answer(why, text, pending, now)
                if chosen is not None and why == "how long before" and not chosen.get("label"):  # asked from a list
                    chosen["label"] = args.get("label") or "the reminder"
                # His call says when, and not just what was asked about again: checked against their answer, not
                # replaced by it. The same moment: his, as passed. Another: asked, naming both. Replaced, a right
                # call of his was broken whenever the answer was misread: 12 times in 43 lines (the eighth review:
                # "The 11th at 4 pm" set the 4th; "Evening, at nine" set 20:45 over his 21:00).
                if chosen is not None and action == "set" and (args.get("at") or args.get("duration")):
                    his_due, want = self._due(args, now), self._due(chosen, now)
                    # His time, with the day left out ("Evening." and he passed 19:30 alone): the time is checked,
                    # and the day asked about is what he left out, filled in.
                    # Or a bare weekday that is the asked-about date's ("Saturday" for the fight's, the 12th: his
                    # "00:30 Saturday" was refused as the 5th, 3 runs in 5, the evals).
                    bare = _BARE_DAY.match(str(args.get("day") or ""))
                    asked_day = parse_when(str(chosen.get("at") or "12:00"), str(chosen.get("day") or ""), now)
                    if (args.get("at") and chosen.get("day") and not args.get("duration")
                            and (not args.get("day") or (bare and asked_day and _WEEKDAYS[asked_day.weekday()] == bare[1].lower()))
                            and _hhmm(str(args["at"]), now) == _hhmm(str(chosen.get("at") or ""), now)):
                        his_due = None
                    # Asked how long before, he passed their answer as a duration ("30 minutes" for "Half an hour
                    # before."): their answer, in the wrong form, not another; the sum is the tool's. Refused, he
                    # never set it, 3 runs in 3 (the evals, 2 December).
                    start = self._due(pending, now)
                    if (why == "how long before" and args.get("duration") and start and want
                            and parse_duration(str(args["duration"])) == start - want):
                        his_due = None
                    # The same call again (filled in) only as passed before: "Friday 4 December" for "Friday" is his
                    # reading of it, checked (the ninth review: "The 11th" set over it, his call replaced).
                    # (Asked which day, the day is the question: his own date for it is an answer, not the call again.)
                    again = (his_due == self._due(pending, now) and (why != "which day" or " ".join(
                        str(args.get("day") or "").lower().split()) == " ".join(str(pending.get("day") or "").lower().split())))
                    if his_due and not again:
                        if want and abs(his_due - want) <= datetime.timedelta(minutes=1):
                            chosen, settled = None, why  # his, as passed: it is their answer
                        else:
                            out = self._ask(why, f"Not done, nothing set: their answer, {crew.strip()!r}, reads as "
                                            + (say_when(want, now) if want else "something else")
                                            + f", and you passed {say_when(his_due, now)}. Set the one their answer means; "
                                            "if it isn't clear, ask them, in a few words.", dict(pending), turn)
                            self.retry = True
                            return out
                # Not read, and short, and of the one asked about ("Seven, seven thirty", "At seven, no wait,
                # eight"): asked again, not his reading of it (the user, 2 December: "I'd always prefer a follow
                # up for clarification than a shaky guess"). Unless his call is what their words say ("Actually make
                # it 9pm", "7pm, on Tuesday actually": asked again, the ninth review): then it goes through the checks.
                if chosen is None and not settled and not new_request and self._says_theirs(args, text, pending, now):
                    settled = why
                if chosen is not None or settled:
                    self.answered = (number, text)
                if (chosen is None and not settled and not new_request
                        and ((action == "set" and args.get("at") and not args.get("duration")) or action == "list")
                        and short_answer(text, 8) and not a_question(text)):
                    again = {"which half": "Ask them again: morning or evening? In a few words; then set it.",
                             "which day": "Ask them again which day, in a few words; then set it.",
                             "how long before": "Ask them again how long before they want reminding, in a few words; "
                                                "then set it.",
                             "what time": f"Ask them again what time in the {self.part}, in a few words; then set it."}
                    return self._ask(why, "Not done, nothing set: their answer didn't say clearly. " + again[why],
                                     dict(pending), turn)
                self.waiting, self.pending = "", None
                if chosen is not None:
                    args, settled, action = chosen, why, "set"
                    self.acted = "answer"
        if (self.waiting and self.pending and number is not None and self.asked_turn == number and action == "set"
                and label_words(str(args.get("label") or "")) & label_words(str(self.pending.get("label") or ""))):
            return "Not done, nothing set: you've just asked them about this one. Wait for their answer; then set it."
        self.waiting, self.pending = "", None
        # Several by the name he gave, and the crew didn't say all: the ones their words single out, or
        # asked which. Not all of them, unasked (2 December: narrowed).
        if action == "cancel":
            # No label, and his day: by that day ("cancel Friday's reminder" as {"day": "Friday"}, a held-out line).
            label = " ".join(str(args.get("label") or args.get("day") or "").split())
            same = self.timers._matching(label) if label else []
            others = set().union(*(label_words(i["label"]) for i in self.timers.items if i not in same)) if self.timers.items else set()
            about = cancel_words(crew, label, others)
            # Which one their words name, by its label: none of his (the tenth review: "Cancel Sam's call", and he passed
            # the vet; "ring Jo's mum", and he passed "ring Jo"). Asked, naming both.
            said_words = label_words(re.sub(r"\b(?:cancel|scrap|delete|remove|drop|clear|get rid of|forget|all|every|everything|"
                                            r"please|holly|could|can|you|would|that|it|this)\b", " ", about, flags=re.I))
            covered = [i for i in self.timers.items if (lw := label_words(i["label"])) and lw <= said_words]
            touched = [i for i in self.timers.items if label_words(i["label"]) & said_words]
            best = max(covered, key=lambda i: len(label_words(i["label"])), default=None)
            named_items = ([i for i in covered if label_words(i["label"]) == label_words(best["label"])] if best
                           else touched if len({i["label"].lower() for i in touched}) == 1 else [])
            # Or by its length: "the ten minute timer".
            if not named_items and (length := re.search(r"\b(" + _NUM + r")[\s-]+(?:minutes?|mins?|hours?|hrs?|seconds?|secs?)\s+(?:timer|one)\b",
                                                         about, re.I)):
                lasts = parse_duration(length[0].rsplit(" ", 1)[0])
                named_items = [i for i in self.timers.items if lasts and i.get("seconds") == int(lasts.total_seconds())]
            if label.lower() != "all" and same and named_items and not any(i in same for i in named_items):
                listed = "; ".join(f"{i['label']}, due {say_when(datetime.datetime.fromisoformat(i['due']), now)}"
                                   for i in named_items)
                return (f"Not done, nothing cancelled: they named {listed}, and you passed {label!r}. Cancel the one they "
                        "named; if it isn't clear, ask them, in a few words.")
            asked = label_words(label)
            if (same and asked and str(label).lower() != "all" and not any(i["label"].lower() == label.lower() for i in same)
                    and all(label_words(i["label"]) < asked for i in same)):
                named = "; ".join(f"{i['label']}, due {say_when(datetime.datetime.fromisoformat(i['due']), now)}" for i in same)
                return (f"Not done, nothing cancelled: none is called {label!r}; set is {named}. If that's the one they "
                        "mean, cancel it by that name; if it isn't clear, ask them, in a few words.")
            # Nothing but which one ("the Friday one"): those on the day it and their words name. One
            # alone isn't it unless it's on that day: "Friday" cancelled a pasta timer (the code review).
            if label and not same and not label_words(label) and self.timers.items:
                days = their_dates(f"{crew} {label}", now)
                same = ([i for i in self.timers.items if datetime.date.fromisoformat(i["due"][:10]) in days] if days
                        else list(self.timers.items) if len(self.timers.items) > 1 else [])
                if len(same) == 1:
                    return self._cancel(same, turn)
                # None on that day: said so, not the only one cancelled instead (the seventh review: "Cancel
                # Friday's reminder" took the Tuesday one, the only one set).
                if not same and days:
                    return ("Not done, nothing cancelled: there's none on " + " or ".join(_on(d) for d in sorted(days))
                            + ". " + self.timers.handle({"action": "list"}))
            # One by that name, on another day than the one they said: not it. "Cancel the Friday reminder"
            # took the Tuesday one, the only one set (the real turns, 2 December, replayed).
            # The day said of the reminder itself ("the Friday reminder", "the one on Friday"), not one in
            # passing: "don't move it to Friday, just cancel it" is the one set.
            # Or the day said in its own words: "Cancel the Tuesday vet", "the vet on Wednesday" (the ninth review: the
            # Friday one went).
            named = " ".join(m[0] for m in _THE_DAYS_ONE.finditer(_NOT_THAT.sub(" ", crew)))
            if not re.search(r"\b(?:move|put|wanted|want|meant|instead)\b", about, re.I):
                named = f"{named} {_NOT_THAT.sub(' ', about)}"
            said_days = their_dates(named, now)
            weekdays = {w.lower() for w in re.findall("|".join(_WEEKDAYS), named, re.I)}
            due_day = datetime.date.fromisoformat(same[0]["due"][:10]) if len(same) == 1 else None
            # "This Friday's", "Friday the 4th": that one, not any Friday (the fifth review).
            numbers = {int(a or b) for a, b in _DAY_NUMBER.findall(crew) if 1 <= int(a or b) <= 31}
            if due_day and ((said_days and due_day not in said_days
                             and not (weekdays and _WEEKDAYS[due_day.weekday()] in weekdays and not _THIS_DAY.search(crew)))
                            or (numbers and _THE_DAYS_ONE.search(crew) and due_day.day not in numbers)):
                due = datetime.datetime.fromisoformat(same[0]["due"])
                return (f"Not done, nothing cancelled: the one called {same[0]['label']!r} is due {say_when(due, now)}, "
                        "not on the day they said, and there's none then. Tell them, and ask if they mean that one.")
            if label.lower() == "all":  # all he said; of them, those their words name
                same = list(self.timers.items)
                qualifier = said_words - _LABEL_DAYS - {"to", "do", "with", "of", "them", "on", "in", "set", "ones", "things", "stuff",
                                                        "those", "these", "both", "lot", "i", "need", "don", "t", "want", "s"}
                if qualifier:
                    hit = [i for i in same if label_words(i["label"]) & qualifier]
                    if not hit:
                        return (f"Not done, nothing cancelled: none set is for {' '.join(sorted(qualifier))!r}. "
                                + self.timers.handle({"action": "list"}, now))
                    if len(hit) < len(same):
                        if len(hit) == 1 or all_of_them(crew) or re.search(r"\b(?:everything|reminders|timers|ones)\b", about, re.I):
                            return self._cancel(hit, turn)
                        same = hit
                # His "all" for their "the reminder", one: asked which, not every one cancelled (the seventh review).
                if len(same) > 1 and not all_of_them(crew) and not re.search(r"\b(?:reminders|timers|everything)\b", crew, re.I):
                    self.choices = same
                    named = "; ".join(f"{i['label']}, due {say_when(datetime.datetime.fromisoformat(i['due']), now)}"
                                      for i in sorted(same, key=lambda i: i["due"]))
                    return self._ask("which one", f"Not done, nothing cancelled: they said one, and {len(same)} are set: "
                                                  f"{named}. Ask them which, in a few words; then cancel it.", args, turn)
            # Which they don't mean ("all except the Friday one", "but keep the Tuesday one"): asked, not worked
            # out. Read in code, it cancelled the very one they'd said to keep, 4 lines in 5 (the fifth review).
            if len(same) > 1 and _LEAVING.search(crew):
                self.choices = same
                named = "; ".join(f"{i['label']}, due {say_when(datetime.datetime.fromisoformat(i['due']), now)}"
                                  for i in sorted(same, key=lambda i: i["due"]))
                return self._ask("which one", f"Not done, nothing cancelled: {len(same)} are set: {named}. They said one "
                                              "to leave; check with them which to cancel, in a few words; then "
                                              "cancel it.", args, turn)
            # Timers and reminders both set, and they said one kind ("Cancel all my timers", "the pasta timer": the
            # reminders went too: the ninth review): asked, not picked by kind. Its kind is how he passed it, not how
            # they said it: "remind me in 20 minutes" is kept as a timer.
            if len({i.get("kind") for i in same}) > 1 and re.search(r"\b(?:timers?|reminders?)\b", about, re.I) \
                    and not narrowed(same, about, args, now, his=False):
                self.choices = same
                named = "; ".join(f"{i['label']} ({i['kind']}), due {say_when(datetime.datetime.fromisoformat(i['due']), now)}"
                                  for i in sorted(same, key=lambda i: i["due"]))
                return self._ask("which one", f"Not done, nothing cancelled: {len(same)} are set: {named}. Ask them which "
                                              "they mean, in a few words; then cancel it.", args, turn)
            if len(same) > 1:
                # Picked out of several, it isn't moved too (asked, rather: the ninth review's move-fight row).
                self.from_several = True
                # Their words only: his day or time, with nothing of theirs to say which, is a guess (the ninth review:
                # "Cancel the vet one" and he passed 16:00).
                pick = narrowed(same, about, args, now, his=False)
                # All of them, of those their words name ("all of the Friday ones", "all except the Friday
                # one"); a day said in passing doesn't narrow it ("I'm away till Friday"). Named, and none
                # fits, it's asked: "all of the Tuesday MOT ones", with none on Tuesday, took every MOT.
                if all_of_them(crew) or label.lower() == "all":
                    if not _WHICH_ONES.search(crew) and not their_dates(crew, now):
                        return self._cancel(same, turn)
                    if _WHICH_ONES.search(crew) and pick:
                        return self._cancel(pick, turn)
                    pick = []  # a day said, not of which ones ("all of them on Friday", "away till Friday"): asked
                pick = pick or same
                if len(pick) == 1:
                    return self._cancel(pick, turn)
                self.choices = pick
                named = "; ".join(f"{i['label']}, due {say_when(datetime.datetime.fromisoformat(i['due']), now)}"
                                  for i in sorted(pick, key=lambda i: i["due"]))
                return self._ask("which one", f"Not done, nothing cancelled: {len(pick)} are set by that name: {named}. "
                                              "Ask them which, or whether all of them, in a few words; then cancel it.",
                                 args, turn)
        if action == "set" and not settled:
            if why_not := self._check(args, crew, talk, now, turn):
                return why_not
        elif action == "list" and not settled and not a_question(crew) and not _A_QUESTION.search(crew):
            if why_not := self._check_event(args, crew, talk, now, turn):
                return why_not
        # A weekday and a date that disagree ("Saturday 13 December", a Sunday): not set on either guess.
        day_text = str(args.get("day") or "")
        if action == "set" and (wd := _DAY_WORD.search(day_text)) and _DATE.search(day_text) and (
                due := parse_when(str(args.get("at") or "12:00"), day_text, now)) and \
                _WEEKDAYS[due.weekday()] != wd[1].lower():
            return (f"Not done, nothing set: {due.day} {due:%B} is a {due:%A}, not a {wd[1].title()}. Check the date "
                    "they mean (or what you found says), and set it again.")
        if action == "cancel" and (gone := self.timers._matching(" ".join(str(args.get("label") or "").split()))):
            return self._cancel(gone, turn, now, why="")
        result = self.timers.handle(args)
        # Asked to be reminded, he listed the timers instead, and then asked what for (2 December).
        if (action == "list" and not settled and not _A_QUESTION.search(crew) and not a_question(crew)
                and re.search(r"\bremind me\b(?! (?:what|who|where|how|why|which))", crew, re.I)):
            result += (" They asked you to remind them of something: set it. If the talk says when it is, "
                       "set 'at' that time; if not, ask them when.")
        print(f"{DIM}  (timer{', answered' if settled else ''}) {result.split('. Tell the crew')[0]}{RESET}",
              flush=True)
        return result

    def _check_event(self, args: dict, crew: str, talk: str, now: datetime.datetime, turn: Turn) -> str | None:
        """Against the thing just looked up (talk_event): how long before it they said, and his time; or
        "remind me about it", and how long before, asked. None if neither, or his is theirs."""
        if said_time(crew) or said_duration(crew) or _A_QUESTION.search(crew) or a_question(crew):
            return None
        event = talk_event(talk, now)
        start = parse_when(event[0], event[1], now) if event else None
        if not start:
            return None
        action = str(args.get("action") or "").lower()
        his = (parse_when(str(args["at"]), str(args.get("day") or ""), now)
               if action == "set" and args.get("at") and not args.get("duration") else None)
        # How long before it ("half an hour before it starts"), or before something named ("an hour before
        # the film"): that long before what was found is theirs; else he's told the sum, not given it.
        m = _LEAD_ALONE.match(crew) or _LEAD_IT.search(crew) or _LEAD_LOOSE.search(crew)
        if m:
            words = re.match(_A_DURATION, m[0].strip(" ,.!?"), re.I) or re.search(_A_DURATION, m[0], re.I)
            lead = a_lead(words[0]) if words else None
            if not lead:
                return None
            due = start - lead
            if his == due:
                return None
            named = not (_LEAD_ALONE.match(crew) or _LEAD_IT.search(crew))
            return (f"Not done, nothing set: they asked for {words[0]} before {'something' if named else 'it'}. "
                    f"By what you found, it starts at {start:%H:%M} on {_on(start)}, so {words[0]} before that is "
                    f"{due:%H:%M} on {_on(due)}."
                    + (f" You passed {his:%H:%M} on {_on(his)}." if his else "")
                    + (" If what you found isn't the thing they mean, ask them when it is." if named else ""))
        # About it, and they gave no time nor how long: how long before, asked. Whatever he passed is his
        # guess ("2 weeks" for a fight in nine days). Not "remind me about it tomorrow morning".
        if (_REMIND_OF_IT.search(crew) and not (his and lookup_time(str(args["at"]), "", talk))
                and not their_dates(crew, now) and not part_said(crew)):
            pending = {"action": "set", "at": event[0], "day": event[1], "label": args.get("label") or ""}
            return self._ask("how long before", f"Not done, nothing set: by what you found, it's at {event[0]}"
                             + (f" on {event[1]}" if event[1] else "") + ". Ask them how long before they want "
                             "reminding, in a few words; then set it.", pending, turn)
        return None

    def _check(self, args: dict, crew: str, talk: str, now: datetime.datetime, turn: Turn) -> str | None:
        """His set, against what the crew said: None if nothing they said is against it; else what to tell
        him (naming what they said and what he passed), or a question for them. Never changes his call."""
        if why_not := self._check_event(args, crew, talk, now, turn):
            return why_not
        # How long before something that isn't what was found, or whose time nobody gave ("an hour before bed", "before it
        # finishes", "before Sam's match" with the film found): asked, not his guess (the tenth review).
        crew_times = {t for line in (talk or "").splitlines() if line.partition(": ")[0] == "crew"
                      for t in minutes_said(line.partition(": ")[2])}
        if (lead := _LEAD_ANY.search(crew)) and args.get("at") and crew_times and not said_time(crew) and (
                his_at := parse_when(str(args["at"]), str(args.get("day") or ""), now)):
            start = his_at + a_lead(lead[1])
            if start.hour * 60 + start.minute not in crew_times:
                return (f"Not done, nothing set: they said {lead[0]}, and you passed {his_at:%H:%M}, {lead[1]} before "
                        f"{start:%H:%M}; the time they gave was {', '.join(f'{t // 60:02d}:{t % 60:02d}' for t in sorted(crew_times))}. "
                        "Set it that long before the time they gave, or ask them.")
        if (lead := _LEAD_ANY.search(crew)) and (args.get("at") or args.get("duration")):
            thing = crew[lead.end():]
            found = {w for line in (talk or "").splitlines() if line.partition(": ")[0] in ("search", "research")
                     for w in re.findall(r"[a-z]{4,}", line.lower())}
            mine = {w for w in re.findall(r"[a-z]{4,}", thing.lower())} - {"starts", "start", "begins", "goes", "please", "holly",
                                                                            "thanks", "remind", "reminder"}
            ends = re.search(r"\b(?:end|ends|finish|finishes|over|whistle|full time|closes|stops)\b", thing, re.I)
            it = re.match(r"\W*(?:(?:it|that|then|hand|the start|they)\b|$)", thing, re.I)
            if re.match(r"\W*(?:i|we|you) forget\b|\W*it'?s too late\b", thing, re.I):
                pass
            elif ends or not (it or (mine & found) or (not found and re.match(r"\W*the\b", thing, re.I))):
                return (f"Not done, nothing set: they said {lead[0]} {thing.strip(' .!?')!r}, and I don't know when that is "
                        "for certain. Ask them what time, in a few words; then set it.")
        # Several times found, and how long before (or "remind me about it"), with none said: which is the thing? Asked.
        found_times = set()
        for line in (talk or "").splitlines():
            if line.partition(": ")[0] in ("search", "research"):
                for t in CLOCK_TIME.findall(line):
                    found_times.add(t.strip().lower())
        his_at = parse_when(str(args.get("at") or ""), str(args.get("day") or ""), now) if args.get("at") else None
        lead_len = a_lead(lm[1]) if (lm := _LEAD_ANY.search(crew)) else None
        named_time = False
        if his_at and lead_len:  # the time found beside the thing they named ("Curtain up at 7.30pm")
            thing_words = {w for w in re.findall(r"[a-z]{4,}", crew[lm.end():].lower())}
            for line in (talk or "").splitlines():
                if line.partition(": ")[0] in ("search", "research"):
                    for sentence in re.split(r"(?<=[.!?])\s+", line):
                        if thing_words & set(re.findall(r"[a-z]{4,}", sentence.lower())) and any(
                                (his_at + lead_len).hour * 60 + (his_at + lead_len).minute in minutes(t)[0]
                                for t in CLOCK_TIME.findall(sentence)):
                            named_time = True
        if (len(found_times) > 1 and not said_time(crew) and (_LEAD_ANY.search(crew) or _REMIND_OF_IT.search(crew))
                and talk_event(talk, now) is None and args.get("at") and not named_time):
            return (f"Not done, nothing set: what you found gives more than one time ({', '.join(sorted(found_times))}). Ask "
                    "them which it's for, and how long before, in a few words; then set it.")
        # Two days said, and his one of them: the one with the time is the reminder's, if one is; else asked ("tomorrow at
        # 9am to wash Sam's kit, Saturday's the match" set Saturday: the tenth review).
        days_said = their_dates(_NOT_THAT.sub(" ", crew), now)
        numbered = {d for d in days_said if str(d.day) in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", crew)}
        days_said = {d for d in days_said if d in numbered or d.weekday() not in {n.weekday() for n in numbered}}
        if (args.get("at") and len(days_said) > 1 and len({d.weekday() for d in days_said}) > 1
                and not next_weekday_said(crew) and not re.search(r"\b(?:move|instead|make (?:it|the))\b", crew, re.I)
                and (his_day := parse_when(str(args["at"]), str(args.get("day") or ""), now)) and his_day.date() in days_said):
            near = None
            if (tm := _SAID_TIME.search(crew)):
                window = crew[max(0, tm.start() - 30):tm.end() + 3]
                near = their_dates(window, now) if len(their_dates(window, now)) == 1 else None
            if not near or his_day.date() not in near:
                named = " or ".join(_on(d) for d in sorted(days_said))
                return (f"Not done, nothing set: they said more than one day ({named}); which is the reminder's isn't certain. "
                        "Ask them, in a few words; then set it.")
        if what := unread(crew, args, now):
            return (f"Not done, nothing set: I can't read {what} in what they said ({crew.strip()!r}) for certain. Ask them, "
                    "in a few words; then set it.")
        if re.search(r"\b(?:move|push|bring|shift|put (?:it|that|the \w+) (?:back|forward)|change it|make it (?:on|for)|"
                     r"instead)\b", crew, re.I) and (mine := label_words(str(args.get("label") or ""))):
            old = [i for i in self.timers.items if label_words(i["label"]) == mine]
            # Already where he'd put it: "Already set", not a move to make (the real boxing turns: "set that timer on
            # Friday the 11th instead", with it there).
            if (want := self._due(args, now)) and any(i["due"] == want.isoformat() for i in old):
                old = []
            if (old and not getattr(self, "no_move", False)
                    and not (getattr(turn, "number", None) is not None and getattr(self, "cancelled_turn", None) == turn.number)):
                listed = "; ".join(f"{i['label']}, due {say_when(datetime.datetime.fromisoformat(i['due']), now)}" for i in old)
                return (f"Not done, nothing set: {listed} is set already, and they asked to move it. Cancel that one first, "
                        "then set the new time; if it isn't clear which, ask them.")
        at, duration, day = str(args.get("at") or ""), str(args.get("duration") or ""), str(args.get("day") or "")
        said = said_duration(crew)
        # A time of day and how long, both: told to ask how long before 01:00, he passed "01:00" and "1 hour",
        # meaning an hour before, and a timer went for an hour from now (1 December). Both the same moment
        # ("12:05" and "5 minutes" at 12:00) is one call.
        # "Half an hour before" is before something, not from now: passed as a duration, a timer went off in half
        # an hour, not before the boxing (2 December); with a time too, it went at noon (a held-out line).
        if duration and (lead_alone(crew) or _LEAD_IT.search(crew)):
            return ("Not done, nothing set: they said how long BEFORE something, not from now. Set 'at' that "
                    "much before the time it starts, if the talk says, or ask them when it is.")
        if at and duration:
            # The tool takes the duration when given both: his own, as passed, if it's the one they said, or the
            # same moment as his time (2 December: refused, he gave up on it 2 runs in 6).
            his, lasts = parse_when(at, day, now), parse_duration(duration)
            # (Within two minutes: "10:59" and "5 minutes", at 10:55:34, is one moment, rounded: the real turns.)
            if lasts and ((his and abs(now + lasts - his) <= datetime.timedelta(minutes=2))
                          or (said and parse_duration(said) == lasts)):
                return None
            return ("Not done, nothing set: give 'at' (a time of day) or 'duration' (how long from now), not both."
                    + (f" They said 'in {said}'." if said else " If they haven't said which they want, ask them."))
        if duration:
            # How long they said, and he passed another: "ninety seconds" as 90 minutes (the ninth review).
            lasts = parse_duration(duration, long=True)
            if said and lasts and parse_duration(said) != lasts:
                return (f"Not done, nothing set: they said {said}, and you passed {duration!r}. Pass 'duration' as they "
                        "said it.")
            return None
        if not at:
            return None
        his = parse_when(at, day, now)
        # Told how long ("in five minutes"), he gave a time of day he'd worked out instead, and wrong: 12:05
        # at 10:52, from another reminder set for 12:00 (29 November). Theirs is the duration.
        if said and his and not (said_time(crew) and _hhmm(at, now) in (said_time(crew) or [])):
            want = now + parse_duration(said)
            if abs(want - his) > datetime.timedelta(minutes=1):
                return (f"Not done, nothing set: they said in {said}, which is {say_when(want, now)}; you passed "
                        f"{say_when(his, now)}. For how long from now, pass 'duration' as they said it.")
        # "Next Thursday": tomorrow, or the week after's. His weekday alone, or "next Thursday" again, is the nearer
        # read for them: asked (the ninth review: set for tomorrow). His date, either, is his reading.
        if (wd := next_weekday_said(crew)) and his and not re.search(r"\d", day) and _WEEKDAYS[his.weekday()] == wd:
            first = _next(_WEEKDAYS.index(wd), now)
            self.days = [first.isoformat(), (first + datetime.timedelta(days=7)).isoformat()]
            return self._ask("which day", f"Not done: 'next {wd.title()}' could be {_on(first)} or "
                             f"{_on(first + datetime.timedelta(days=7))}. Ask them which, in a few words; then set it.",
                             args, turn)
        # Their day, not his: they said Tuesday, he passed Friday (from a memory beside it).
        if why_not := day_mismatch(args, crew, talk, now):
            # Everything that doesn't fit, at once: "Tuesday evening", and he passed Friday at 12:00.
            if (part := part_said(crew)) and not said_time(crew) and not in_part(at, part):
                why_not += f" They said the {part}, too, and {at} isn't."
            return why_not
        # A time of day: theirs, not his reading of it. "Half past seven tomorrow" was set for 19:30, where
        # they meant the morning (the simulated crew, 1 December). Both halves still to come: asked.
        from_now = said and his and abs(now + parse_duration(said) - his) <= datetime.timedelta(minutes=1)
        if (not said or (said_time(crew) and not from_now)) and (out := time_mismatch(args, crew, now)):
            kind, why_not = out
            if kind == "half":
                self.halves = said_time(crew) or []
                return self._ask("which half", why_not, args, turn)
            return why_not
        # A part of the day they said, and no time: his time must be in it. Told "Tuesday evening", he set
        # 12:00, a lunchtime from a memory (2 December). Asked, not guessed.
        if (part := part_said(crew)) and not said_time(crew) and not said and not in_part(at, part):
            self.part = part
            return self._ask("what time", f"Not done, nothing set: they said the {part}, and {at} isn't. "
                                          f"Ask them what time in the {part}, in a few words; then set it.", args, turn)
        # How long before, said, and his time the one a lookup gave: that's when it starts. Not asked first (he'd
        # listed the timers instead), "Half an hour before." was set for the fight's own start (2 December).
        if ((lead := lead_alone(crew) or (a_lead(m[1]) if (m := _LEAD_ANY.search(crew)) else None)) and his
                and lookup_time(at, "", talk) and not lookup_time(f"{his + lead:%H:%M}", "", talk)):
            due = his - lead
            return (f"Not done, nothing set: they said how long before, and {at} is when it starts, by what you "
                    f"found; that long before is {due:%H:%M} on {_on(due)}.")
        # A time a lookup gave, and none of theirs: when the thing starts, not when they want reminding.
        if lookup_time(at, crew, talk):
            pending = dict(args)
            # The question is of the thing found: its day, if the time is its time.
            if (event := talk_event(talk, now)) and event[1] and minutes(event[0])[0] & minutes(at)[0]:
                pending["day"] = event[1]
            return self._ask("how long before", f"Not done, nothing set: {at} is when it starts, by what you found. "
                                                "Ask them how long before they want reminding, in a few words; then "
                                                "set it.", pending, turn)
        # His weekday alone ("Saturday"), which they didn't say, and the talk has dated another: he means that
        # one, most likely, but "Saturday" alone is the next. Told so, not changed.
        if dated := talk_day(args, crew, talk, now):
            return (f"Not done, nothing set: '{day}' on its own is the next one, {_on(_next(_WEEKDAYS.index(day.strip().lower()), now))}"
                    f"; what you found dated {day.strip().title()} {dated}. Pass the date you mean.")
        # A weekday that could be two days: they said "Friday", and the talk has just dated another Friday
        # ("Friday, December 11"). Asked, not the nearer one guessed (unsure_day).
        if days := unsure_day(args, crew, talk, now):
            if m := _THE_DAY_IT_IS_ON.search(crew):
                return (f"Not done, nothing set: they said {m[0]!r}, and by what you found that's {_on(days[-1])}; "
                        f"you passed {day!r}, which is {_on(days[0])}. Pass the date.")
            self.days = [d.isoformat() for d in days]
            named = " or ".join(_on(d) for d in days)
            return self._ask("which day", f"Not done: '{day}' could be {named}. Ask them which, in a few words; then "
                                          "set it.", args, turn)
        return None
