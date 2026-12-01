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
from pathlib import Path

from .announce import retry_wait
from .console import DIM, RESET
from .decisions import Decision, register, starts, tool_named
from .persona import day, resolve_day, _DAY_WORDS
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
_PART = re.compile(r"\b(\d+(?:\.\d+)?|an?|half an?)\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b",
                   re.IGNORECASE)
_HALF = re.compile(r"\band a half\b", re.IGNORECASE)  # "an hour and a half": half the unit before it
_H_MM = re.compile(r"\b(\d+)\s*h\s*(\d{1,2})\b(?!\s*[a-z])", re.IGNORECASE)  # "1h30"
# Words in a label that don't tell timers apart, for cancelling: "the pasta timer" is "pasta".
_LABEL_NOISE = {"the", "a", "an", "my", "timer", "timers", "reminder", "reminders", "for", "to", "about"}
_AT = re.compile(r"^\s*(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?\s*$", re.IGNORECASE)
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
_DATE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(MONTHS) + r")", re.IGNORECASE)


def parse_duration(text: str) -> datetime.timedelta | None:
    """'20 minutes', '1 hour 30 minutes', '1.5 hours', 'half an hour', '90 seconds'."""
    text = _H_MM.sub(r"\1 hours \2 minutes", text or "")
    total = 0.0
    for m in _PART.finditer(text):
        amount, unit = m.groups()
        n = 0.5 if amount.lower().startswith("half") else 1.0 if amount.lower() in ("a", "an") else float(amount)
        u = unit.lower()
        seconds = _UNITS[u if u in _UNITS else u.rstrip("s")]
        total += n * seconds
        # "an hour and a half" read as an hour: the half goes with this unit.
        if _HALF.match(text[m.end():].lstrip()):
            total += seconds / 2
    if not total and (bare := re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", text or "")):
        total = float(bare.group(1)) * 60  # a bare number: minutes
    return datetime.timedelta(seconds=total) if total > 0 else None


_WORD_NUMBERS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())} | {"thirty": 30, "forty": 40, "forty-five": 45, "fifty": 50,
                                                      "sixty": 60, "ninety": 90}
# How long from now, in what was said: "in five minutes", "in 20 mins", "in half an hour", "in an hour".
_SAID_DURATION = re.compile(
    r"\bin\s+(half an hour|an? (?:hour|minute)|(?:\d+|" + "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True))
    + r")\s+(?:seconds?|secs?|minutes?|mins?|hours?|hrs?))\b", re.IGNORECASE)


def said_duration(line: str) -> str | None:
    """How long from now the crew said, as the tool takes it ("5 minutes"), if they said one
    plainly, and only one; else None."""
    found = _SAID_DURATION.findall(line or "")
    if len(found) != 1:
        return None
    words = found[0].lower().split()
    if words[0] in _WORD_NUMBERS:
        words[0] = str(_WORD_NUMBERS[words[0]])
    return " ".join(words)


# A time of day as said aloud: "half past seven", "quarter to eight", "ten past six", "at seven",
# "at 7.30", "seven o'clock", "7pm", "19:30". Words for the hour as Whisper writes them.
_HOUR = r"(?:1[0-2]|0?[1-9]|1[3-9]|2[0-3]|" + "|".join(
    ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")) + r")"
_PAST = {"half": 30, "quarter": 15, "five": 5, "ten": 10, "twenty": 20, "twenty-five": 25, "twenty five": 25}
_SAID_TIME = re.compile(
    r"\b(?P<rel>half|quarter|twenty[- ]five|twenty|ten|five|\d{1,2})\s+(?:minutes\s+)?(?P<dir>past|to)\s+(?P<rh>" + _HOUR + r")\b"
    r"|\bhalf\s+(?P<hh>" + _HOUR + r")\b"  # "half six": 6:30, as said here
    r"|\b(?P<h>" + _HOUR + r")(?:[:.](?P<m>\d{2}))\s*(?P<ap>am|pm|a\.m\.|p\.m\.)?"
    r"|\b(?P<h2>" + _HOUR + r")\s*(?P<ap2>am|pm|a\.m\.|p\.m\.|o'clock)"
    r"|\bat\s+(?P<h3>" + _HOUR + r")(?![:.]\d)(?:\s+(?P<mw>thirty|fifteen|forty-five|forty five|forty|twenty|ten|fifty))?\b",
    re.IGNORECASE)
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
    line = line or ""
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
        hour = _hour(m["h"] or m["h2"] or m["h3"])
        mins = int(m["m"]) if m["m"] else _WORD_NUMBERS.get((m["mw"] or "").lower().replace(" ", "-"), 0)
        cue = (m["ap"] or m["ap2"] or "").lower().replace(".", "")
        if hour > 12 or (m["h"] and m["h"].startswith("0")):  # the 24-hour clock: "19:30", "07:30"
            return [f"{hour:02d}:{mins:02d}"]
    if cue in ("am", "pm"):
        return [f"{hour % 12 + (12 if cue == 'pm' else 0):02d}:{mins:02d}"]
    morning, later = bool(_MORNING.search(line)), bool(_LATER.search(line))
    halves = [f"{hour % 12:02d}:{mins:02d}", f"{hour % 12 + 12:02d}:{mins:02d}"]
    if morning != later:
        return [halves[1] if later else halves[0]]
    return halves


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
                on = datetime.date(now.year, MONTHS.index(dm.group(2).lower()) + 1, int(dm.group(1)))
            except ValueError:
                return None
            if on < now.date():
                on = on.replace(year=now.year + 1)
        elif wm := _DAY_WORDS.search(day_text):
            words = wm.group(1)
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
            self.items = [i for i in self.items if i not in gone]
            self._save()
            return "Cancelled: " + ", ".join(i["label"] for i in gone) + "."
        if duration := parse_duration(str(args.get("duration") or "")):
            due, kind = now + duration, "timer"
        elif args.get("at"):
            due = parse_when(str(args["at"]), str(args.get("day") or ""), now)
            if not due:
                return (f"Not done: nothing set: {args.get('at')!r} (day {args.get('day')!r}) has already passed, or "
                        "isn't a time I can read. If it's a time to come, call the timer tool again with 'at' "
                        "as a 24-hour time like '19:30', and 'day' like 'tomorrow'.")
            kind = "reminder"
        else:
            return ("Not done: a timer needs a 'duration' (like '20 minutes'), or a reminder an 'at' time (like '19:30'). "
                    "Call the timer tool again with one.")
        self.items.append({"label": label, "due": due.isoformat(), "kind": kind})
        self._save()
        return (f"Set: {label}, due {say_when(due, now)}. Tell the crew when it's due, exactly as given here, "
                "in your own words.")

    def _matching(self, label: str) -> list[dict]:
        """What a cancel for `label` means: 'all'; the one called exactly that; else
        those whose words hold all its words, or all of whose words it holds ("pasta"
        cancels "pasta timer", "the pasta timer" cancels "pasta"). Whole words: a
        substring match had "steak" cancel "tea". No words to go on ("cancel the
        timer"): the only one set, if there's just one."""
        if label.lower() == "all":
            return list(self.items)
        if exact := [i for i in self.items if i["label"].lower() == label.lower()]:
            return exact

        def words(text: str) -> set[str]:
            return set(re.findall(r"\w+", text.lower())) - _LABEL_NOISE

        asked = words(label)
        if not asked:
            return list(self.items) if len(self.items) == 1 else []
        return [i for i in self.items if (have := words(i["label"])) and (asked <= have or have <= asked)]

    def due(self, now: datetime.datetime | None = None) -> list[dict]:
        """Timers and reminders whose time has come, oldest first; taken off the list."""
        now = now or datetime.datetime.now()
        ready = [i for i in self.items if datetime.datetime.fromisoformat(i.get("retry") or i["due"]) <= now]
        if ready:
            self.items = [i for i in self.items if i not in ready]
            self._save()
        return sorted(ready, key=lambda i: i["due"])

    def put_back(self, items: list[dict], now: datetime.datetime | None = None) -> None:
        """These came due but weren't announced after all (the reply failed): keep
        them, to try again in a minute, then two, then four, up to a quarter of an
        hour apart. Taken off the list and never said, a reminder was simply lost."""
        now = now or datetime.datetime.now()
        for i in items:
            tries = i.get("tries", 0)
            self.items.append({**i, "tries": tries + 1,
                               "retry": (now + datetime.timedelta(seconds=retry_wait(tries))).isoformat()})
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


class TimerTool(Tool):
    acts = True  # (tools.Tool.acts)
    name, schema, rules, local = "timer", TOOL, "timers", True

    def __init__(self, timers: Timers):
        self.timers = timers
        self.waiting = ""  # "which half": it asked morning or evening (tools.Tool.waiting)
        self.asked_turn: int | None = None
        self.pending: dict | None = None  # the set it asked about, with both times it could be
        self.halves: list[str] = []

    def answers(self, said: str, turn_number: int) -> bool:
        """Their answer to "morning or evening?", the turn after: a half of the day, or a time."""
        return (self.waiting == "which half" and self.asked_turn is not None and turn_number - self.asked_turn == 1
                and bool(_MORNING.search(said or "") or _LATER.search(said or "") or said_time(said)))

    def _answered(self, said: str) -> dict | None:
        """The set asked about, at the half of the day they chose; None if they didn't say."""
        morning, later = bool(_MORNING.search(said or "")), bool(_LATER.search(said or ""))
        if morning == later:
            times = said_time(said) or []
            return dict(self.pending, at=times[0]) if len(times) == 1 else None
        return dict(self.pending, at=self.halves[1 if later else 0])

    async def run(self, args: dict, turn: Turn) -> str:
        # Their answer to its "morning or evening?": the set it asked about, at the half they chose,
        # whatever he passed (asked, "Morning." got "Done." and no timer, 1 December).
        number = getattr(turn, "number", None)
        if (self.waiting and self.pending and self.asked_turn is not None and number is not None
                and number - self.asked_turn == 1):
            chosen = self._answered(turn.user)
            self.waiting, self.pending = "", None
            if chosen is not None:
                result = self.timers.handle(chosen)
                print(f"{DIM}  (timer, answered) {result.split('. Tell the crew')[0]}{RESET}", flush=True)
                return result
        self.waiting, self.pending = "", None
        # Told how long ("in five minutes"), he gave a time of day he'd worked out instead, and wrong:
        # 12:05 at 10:52, from another reminder set for 12:00 (29 November). The tool's words for
        # 'duration' and 'at' (TOOL) got that to half; this, the rest: their duration, not his sum.
        if (str(args.get("action") or "").lower() == "set" and args.get("at") and not args.get("duration")
                and (said := said_duration(turn.user))):
            print(f"{DIM}  (timer: set for {args['at']!r}, but they said 'in {said}': that used){RESET}",
                  flush=True)
            args = {k: v for k, v in args.items() if k not in ("at", "day")} | {"duration": said}
        # A time of day: theirs, not his reading of it. "Half past seven tomorrow" was set for 19:30,
        # where they meant the morning (the simulated crew, 1 December). Said with nothing to tell
        # morning from evening, and both still to come, it's asked, not guessed.
        if str(args.get("action") or "").lower() == "set" and args.get("at") and not args.get("duration"):
            if (out := self._their_time(args, turn.user)) is not None:
                if isinstance(out, str):  # asked which: waits on their answer
                    self.waiting, self.asked_turn, self.pending = "which half", getattr(turn, "number", None), dict(args)
                    self.halves = said_time(turn.user) or []
                    return out
                args = out
        result = self.timers.handle(args)
        print(f"{DIM}  (timer) {result.split('. Tell the crew')[0]}{RESET}", flush=True)
        return result

    @staticmethod
    def _their_time(args: dict, said: str, now: datetime.datetime | None = None) -> dict | str | None:
        """The 'at' from their words (said_time): `args` with it, if theirs is one time; what to tell
        him, if it's two both still to come; None if they said no time (his stands)."""
        times = said_time(said)
        if not times:
            return None
        now = now or datetime.datetime.now()
        day = str(args.get("day") or "")
        dues = {t: parse_when(t, day, now) for t in times}
        to_come = [t for t in times if dues[t]]
        if len(to_come) == 2 and not day:
            # No day named: the next to come round, as said ("at five", at 16:00, is 17:00 today).
            # Asking every time grated (the code review, 1 December).
            to_come = [min(to_come, key=lambda t: dues[t])]
        if len(to_come) == 2:
            return (f"Not done: they said a time that could be {to_come[0]} or {to_come[1]}. Ask them which, "
                    "morning or evening, in a few words; then set it.")
        chosen = (to_come or times)[0]
        if chosen != str(args["at"]).strip():
            print(f"{DIM}  (timer: set for {args['at']!r}, but they said {chosen}: that used){RESET}", flush=True)
        return dict(args, at=chosen)
