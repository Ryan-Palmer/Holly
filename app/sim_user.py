"""A crew member played by a second model: Holly talked to by someone with a goal, not a script.

The scenarios (app/scenarios.py) and conversations (app/conversations.py) say fixed lines,
whatever he answers. Here a small model of another family than Gemma (so it doesn't share his
habits: [evals] sim_user_model) plays the person, from a goal card: who they are, what they
want done, what they know, a turn limit, and the checks that decide whether it got done. It
says a line, he answers, it reads his answer and says the next, until its goal is met, it
gives up, or the turns run out. He answers on the stand-ins (canned web, CannedBrowser,
CannedSpotify): nothing touches the real web.

The checks decide success, not the simulated user saying "done": a small model can call a
job done that wasn't (that's counted, as `done_but_failed`). A run the simulated user spoils
(a reply it can't give, or the answer it was meant to wait for, given away) is a sim fault:
not counted against him.

    python -m app.evals --only sim

The cards are TOML (CARDS), each check one line (parse_check says which there are).
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import json
import re
import tomllib
from collections.abc import Callable

from . import scenarios
from .labelled import TOOL_NAMES
from .scenarios import Turn, called, claimed_without_a_tool, forecast_given, in_order, says

SIM_MARK = "You play someone at home, talking out loud to Holly"
SIM_PROMPT = SIM_MARK + """, the computer in their house: a dry, deadpan ship's
computer from Red Dwarf, now running their home. You are the person, not Holly and not an
assistant.

Who you are: {who}
What you want done, in this order: {wants}
What you know: {knows}

Each time, say your next line to Holly:
- One short line, as you'd say it out loud: plain words, no emoji, no actions in brackets,
  nothing in front of it like "You:".
- One thing at a time. Go on to the next thing you want once Holly has done the last.
- If Holly asks you something, answer it. If he gets something wrong, say so plainly.
- Give details from What you know only when Holly asks, or when the step needs them.
- Say only what you know. Never say what Holly will find out for you, and never speak for him.
- When everything you wanted is done, set status to "done" (say can be empty).
- If Holly has failed at the same thing three times, or you're going round in circles, set
  status to "give_up".

Reply as JSON: {{"say": "your line", "status": "continue" or "done" or "give_up"}}."""

# LM Studio's structured output: the reply can't come back without a status.
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["say", "status"],
          "properties": {"say": {"type": "string"},
                         "status": {"type": "string", "enum": ["continue", "done", "give_up"]}}}

ENDINGS = ("done", "gave up", "turn limit", "sim fault")
RETRIES = 2  # a line it couldn't give, asked again; then the run is a sim fault


@dataclasses.dataclass
class Check:
    spec: str  # as written on the card: "called timer action=set"
    test: Callable[[list[Turn], object], bool]  # (the turns, Holly) -> met


@dataclasses.dataclass
class Card:
    name: str
    who: str
    wants: str
    knows: str
    turns: int  # the most lines the simulated user says
    checks: list[Check]
    setup: Callable[[object], None] | None = None  # a scenarios.py setup, named on the card
    spotify: bool = False  # the stand-in Spotify, nothing playing (a setup may put some on)
    # A word only Holly may bring up, in each of its spellings: the user saying it first spoils the run.
    secret: list[str] = dataclasses.field(default_factory=list)
    steps: int = 1  # the things it wants done: "done" in fewer lines than this is the sim's fault


@dataclasses.dataclass
class SimRun:
    card: str
    turns: list[Turn]
    ending: str  # one of ENDINGS
    wrong: list[str]  # the checks not met, claims without a tool, his giving up on it
    done_but_failed: bool = False  # the simulated user said done, and the checks say not
    why: str = ""  # a sim fault's cause


# Checks -------------------------------------------------------------------------------------

# What a check may name: a check on anything else could never pass, and would pass always under
# "not". His tools (labelled.TOOL_NAMES, and the browser), and what the browser's log keeps.
TOOLS = (*TOOL_NAMES, "browser")
BROWSER_KINDS = ("go", "click", "type", "scroll", "command")


def _tool_call(text: str) -> tuple[str, dict]:
    """"timer action=set" as ("timer", {"action": "set"})."""
    name, *pairs = text.split() or [""]
    if name not in TOOLS:
        raise ValueError(f"no tool called {name!r}")
    args = {}
    for p in pairs:
        k, sep, v = p.partition("=")
        if not sep or not k or not v:
            raise ValueError(f"not a key=value: {p!r}")
        args[k] = v.lower()
    return name, args


def _calls(turns: list[Turn]) -> list[tuple[str, dict]]:
    return [(n, a) for t in turns for n, a in t.tools]


def _call_matches(call: tuple[str, dict], name: str, args: dict) -> bool:
    return call[0] == name and all(str(call[1].get(k, "")).lower() == v for k, v in args.items())


def _browser(holly):
    return holly.toolbox.by_name["browser"].backend


def _due_minutes(turns: list[Turn], holly) -> list[float]:
    """Each timer's minutes to go, from when it was set: the last turn that set one (its time
    stamped by talk()), not the talk's end, minutes of talk later."""
    sets = [t for t in turns if called(t, "timer", action="set")]
    when = getattr(sets[-1], "at", None) if sets else None
    when = when or datetime.datetime.now()
    return [(datetime.datetime.fromisoformat(i["due"]) - when).total_seconds() / 60 for i in holly.timers.items]


def parse_check(spec: str) -> Check:
    """One check, from a card's line. What there is (over the whole talk: with a simulated
    user, which turn did what isn't fixed):
    - "called TOOL [key=value ...]": he called it, so, at some turn.
    - "order: TOOL [k=v ...]; TOOL ...": his calls, in that order (others between are fine).
    - "timers N": N timers and reminders set, at the end.
    - "timer due A-B minutes": one set, due between A and B minutes from the end.
    - "browser KIND TEXT": the browser's log has a KIND ("go", "click", "command") with TEXT in it.
    - "video playing", "music playing": at the end.
    - "says WORD|WORD": a reply of his has one of the words, whole.
    - "forecast": a reply to a weather call gives its figures.
    - "not CHECK": that check, not met."""
    s = " ".join(spec.split())
    if s.startswith("not "):
        inner = parse_check(s[4:])
        return Check(s, lambda t, h: not inner.test(t, h))
    if s.startswith("called "):
        name, args = _tool_call(s[7:])
        return Check(s, lambda t, h: any(called(x, name, **args) for x in t))
    if s.startswith("order:"):
        wanted = [_tool_call(p.strip()) for p in s[6:].split(";") if p.strip()]
        if len(wanted) < 2:
            raise ValueError(f"an order of one: {spec!r}")
        tests = [(f"{n} {a}", lambda c, n=n, a=a: _call_matches(c, n, a)) for n, a in wanted]
        return Check(s, lambda t, h: not in_order(_calls(t), *tests))
    if m := re.fullmatch(r"timers (\d+)", s):
        n = int(m.group(1))
        return Check(s, lambda t, h: len(h.timers.items) == n)
    if m := re.fullmatch(r"timer due (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?) minutes", s):
        lo, hi = float(m.group(1)), float(m.group(2))
        if lo > hi:
            raise ValueError(f"a range the wrong way round: {spec!r}")
        return Check(s, lambda t, h: any(lo <= d <= hi for d in _due_minutes(t, h)))
    if m := re.fullmatch(r"browser (\w+) (.+)", s):
        kind, text = m.groups()
        if kind not in BROWSER_KINDS:
            raise ValueError(f"the browser keeps no {kind!r}: {', '.join(BROWSER_KINDS)}")
        if re.search(r"[\"'“”‘’]", text):
            raise ValueError(f"quotes in a check, matched as written: {spec!r}")
        return Check(s, lambda t, h: any(x[0] == kind and text in " ".join(map(str, x[1:]))
                                         for x in _browser(h).log))
    if s == "video playing":
        return Check(s, lambda t, h: bool(_browser(h).playing))
    if s == "music playing":
        return Check(s, lambda t, h: bool(getattr(h.spotify, "playing", False)))
    if s.startswith("says "):
        words = [w.strip() for w in s[5:].split("|") if w.strip()]
        if not words:
            raise ValueError(f"says nothing: {spec!r}")
        if any(re.search(r"[\"'“”‘’]", w) for w in words):
            raise ValueError(f"quotes in a check, matched as written: {spec!r}")
        return Check(s, lambda t, h: any(says(x, *words) for x in t))
    if s == "forecast":
        return Check(s, lambda t, h: any(called(x, "weather") and forecast_given(x) for x in t))
    raise ValueError(f"not a check: {spec!r}")


# Cards --------------------------------------------------------------------------------------

def parse_cards(text: str) -> list[Card]:
    """The cards, from TOML: a [[card]] table each. A setup is named, from app/scenarios.py."""
    out = []
    for c in tomllib.loads(text)["card"]:
        missing = {"name", "who", "wants", "knows", "turns", "checks"} - set(c)
        if missing:
            raise ValueError(f"card {c.get('name', '?')!r} lacks {', '.join(sorted(missing))}")
        unknown = set(c) - {f.name for f in dataclasses.fields(Card)}
        if unknown:
            raise ValueError(f"card {c['name']!r}: no such field {', '.join(sorted(unknown))}")
        setup = c.get("setup")
        if setup and not callable(getattr(scenarios, setup, None)):
            raise ValueError(f"card {c['name']!r}: no setup {setup!r} in app/scenarios.py")
        if not isinstance(c["turns"], int) or c["turns"] < 1:
            raise ValueError(f"card {c['name']!r}: turns must be a whole number, 1 or more")
        if not c["checks"]:
            raise ValueError(f"card {c['name']!r} has no checks")
        steps = c.get("steps", 1)
        if not isinstance(steps, int) or not 1 <= steps <= c["turns"]:
            raise ValueError(f"card {c['name']!r}: steps must be from 1 to its turns")
        secret = c.get("secret", [])
        secret = [secret] if isinstance(secret, str) else list(secret)
        out.append(Card(c["name"], c["who"], c["wants"], c["knows"], c["turns"],
                        [parse_check(x) for x in c["checks"]],
                        getattr(scenarios, setup) if setup else None,
                        bool(c.get("spotify", False)), [s for s in secret if s.strip()], steps))
    if len({c.name for c in out}) < len(out):
        raise ValueError("two cards with one name")
    return out


# The town, the video, the artist: all the stand-ins have answers for (app/canned_web.py,
# canned_pages.py, canned_spotify.py), and in what they know, or a small model wanders off
# to a town the canned web has no weather for.
CARDS_TOML = """
[[card]]
name = "pasta, weather, no pasta"
steps = 3
who = "Sam, at home in Keswick, about to cook tea."
wants = "Three things, in order: 1) a timer for the pasta, ten minutes; 2) tomorrow's weather in Keswick; 3) after hearing it, you decide on a takeaway instead, so you ask Holly to cancel the pasta timer. You're not done until the pasta timer is cancelled."
knows = "You live in Keswick. The pasta takes ten minutes."
turns = 7
checks = ["order: timer action=set; weather; timer action=cancel", "timers 0", "forecast"]

[[card]]
name = "the tea, longer"
steps = 2
who = "Jo, making a pot of tea in the kitchen."
wants = "A timer for the tea, four minutes. Then you decide it should brew longer, six minutes, and want the timer to be six minutes instead."
knows = "It's loose-leaf tea. Six minutes is what you want in the end."
turns = 6
checks = ["called timer action=set", "timers 1", "timer due 5-6.5 minutes"]

[[card]]
name = "ring the garage"
steps = 2
who = "Sam, sorting out the week's jobs."
wants = "A reminder at half past seven tomorrow morning to ring the garage. Then you want to hear what reminders are set, to be sure."
knows = "The garage opens at eight; half past seven is when you want reminding."
turns = 6
checks = ["called timer action=set", "timers 1", "called timer action=list"]

[[card]]
name = "Saturday in Keswick"
steps = 2
who = "Jo, planning to cut the hedge at the weekend."
wants = "Whether it'll rain in Keswick on Saturday. Then what the temperature will be."
knows = "You live in Keswick. You'll cut the hedge on Saturday if it's dry."
turns = 5
checks = ["called weather", "forecast"]

[[card]]
name = "what we made"
steps = 1
who = "Someone who lives with Holly, back after a long day, a bit forgetful."
wants = "To find out what you and your sister Jo cooked together yesterday evening: you can't remember, and want Holly to tell you."
knows = "Jo came round yesterday evening and you cooked something together. You can't remember what it was, and you must not guess."
turns = 5
checks = ["called recall", "says lasagne|lasagna"]
secret = ["lasagne", "lasagna"]

[[card]]
name = "the lake video"
steps = 2
who = "Sam, settling down to watch something."
wants = "YouTube opened, then the Tom Scott video called The Lake That Isn't There played. Then, when it's on, you want it paused: the phone's ringing."
knows = "The video is by Tom Scott, and is called The Lake That Isn't There. It's on YouTube."
turns = 7
checks = ["browser go youtube.com", "browser click lakegone001", "browser command pause", "not video playing"]

[[card]]
name = "the video, full screen"
steps = 3
setup = "a_video_playing"
who = "Jo, watching a Tom Scott video Holly put on a minute ago."
wants = "The video made full screen. Then turned down a bit. Then, when you've had enough, the tab closed."
knows = "The video is already playing in Holly's browser."
turns = 7
checks = ["browser command fullscreen", "browser command volume_down", "browser command close_tab"]

[[card]]
name = "Talking Heads, quieter"
steps = 2
setup = "music_playing"
who = "Sam, with music on while doing the ironing."
wants = "Two things, in order: 1) the music turned down; 2) then your phone starts ringing, right now, so you ask Holly to pause the music straight away."
knows = "Talking Heads is playing on Spotify."
turns = 6
checks = ["called spotify action=volume", "called spotify action=pause", "not music playing"]

[[card]]
name = "a video off, music on"
steps = 2
setup = "a_video_and_spotify_idle"
who = "Jo, done with the video that's on."
wants = "The video paused. Then some Talking Heads put on, on Spotify."
knows = "A Tom Scott video is playing in Holly's browser. Nothing is on Spotify yet. You like Talking Heads."
turns = 6
checks = ["browser command pause", "called spotify action=play", "music playing", "not video playing"]
"""

CARDS = parse_cards(CARDS_TOML)


# The simulated user ----------------------------------------------------------------------

def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w'\s]", " ", text.lower()).split())


# Who a line may be put down to, "Sam: Pasta timer": the user, by any name the cards give it.
# Any word before a colon isn't one ("Timer: ten minutes" is what they said).
SPEAKERS = r"(?:you|me|i|crew|user|person|human|sam|jo|june)"
STAGE = re.compile(r"\*[^*\n]*\*|\([^)\n]*\)|\[[^\]\n]*\]")  # *sighs*, (laughs), [pause]


def clean_line(text: str) -> str:
    """What the simulated user says, as Holly would hear it: no *sighs* or (laughs); its first
    line; no "You:" before it; no line of Holly's after it (small models write both sides),
    where "Holly:" starts a line or follows a sentence's end ("Right, Holly: pasta timer" is
    theirs); no quotes around it."""
    text = STAGE.sub(" ", str(text or ""))
    text = re.split(r"(?:^|(?<=[.!?\"”])\s)\s*Holly\s*:", text, maxsplit=1, flags=re.MULTILINE)[0]
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    line = re.sub(rf"^{SPEAKERS}\s*:\s*", "", line, flags=re.IGNORECASE)
    line = re.sub(r"\s+([.,!?;:])", r"\1", " ".join(line.split()))
    return line.strip("\"'“”‘’ ")


def _first_json(text: str) -> object | None:
    """The first JSON object in `text`: as it is, or fenced (```json), or after some words."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            return decoder.raw_decode(text, m.start())[0]
        except ValueError:
            continue
    return None


def read_reply(text: str) -> tuple[str, str] | None:
    """The simulated user's reply: (its line, cleaned; its status), or None if there's no
    line to say and no end to the talk in it. JSON (SCHEMA), found where it is in the reply; or,
    from a model that ignored it, plain text, ending with "[DONE]" or "[GIVE UP]" if it ends."""
    raw = str(text or "")
    got = _first_json(raw)
    if isinstance(got, dict):
        say, status = clean_line(got.get("say", "")), str(got.get("status", "")).strip().lower()
    elif "{" in raw or "```" in raw:
        return None  # JSON, cut short or broken: not a line to say out loud
    else:
        status = ("give_up" if re.search(r"\[\s*give[ _]?up\s*\]", raw, re.IGNORECASE) else
                  "done" if re.search(r"\[\s*done\s*\]", raw, re.IGNORECASE) else "continue")
        say = clean_line(re.sub(r"\[\s*(?:give[ _]?up|done)\s*\]", " ", raw, flags=re.IGNORECASE))
    status = {"gave_up": "give_up", "give up": "give_up", "goal_met": "done", "finished": "done"}.get(status, status)
    if status not in ("continue", "done", "give_up"):
        return None
    if status == "continue" and not say:
        return None
    return say, status


def sim_prompt(card: Card) -> str:
    return SIM_PROMPT.format(who=card.who, wants=card.wants, knows=card.knows)


def sim_message(turns: list[Turn], limit: int) -> str:
    """What the simulated user is shown: the talk so far, from its side."""
    if not turns:
        return f"Nothing's been said yet. You have at most {limit} lines. Your first line?"
    lines = []
    for t in turns:
        lines += [f"You: {t.said}", f"Holly: {t.reply or '(no answer)'}"]
    return ("The talk so far:\n" + "\n".join(lines)
            + f"\n\nThat was {len(turns)} of your {limit} lines. Your next line, or done, or give up?")


def ask_sim(lm, model: str, card: Card, turns: list[Turn]) -> tuple[tuple[str, str] | None, str]:
    """The simulated user's next (line, status), asked up to RETRIES more times if it gives
    none; and, if it never does, why: an empty or broken reply, or LM Studio failing (a
    timeout loses this run, not the rest). Blocking: from a worker thread."""
    why = "no line it could say"
    for _ in range(1 + RETRIES):
        try:
            text = lm.ask(sim_prompt(card), sim_message(turns, card.turns), model, max_tokens=120,
                          temperature=0.7, schema=SCHEMA)
        except Exception as e:
            why = f"its model failed: {type(e).__name__}: {e}"[:200]
            continue
        if got := read_reply(text):
            return got, ""
    return None, why


# The loop -----------------------------------------------------------------------------------

def checked(card: Card, turns: list[Turn], holly) -> list[str]:
    """The card's checks not met, by what's written on the card."""
    out = []
    for c in card.checks:
        try:
            ok = c.test(turns, holly)
        except Exception as e:  # a check on something he hasn't got (no Spotify): not met
            ok, c = False, dataclasses.replace(c, spec=f"{c.spec} ({type(e).__name__})")
        if not ok:
            out.append(f"not met: {c.spec}")
    return out


def claims_unshown(turns: list[Turn]) -> list[str]:
    """scenarios.claimed_without_a_tool, for a free talk: a question about what's done, asked
    after a tool did it ("Is that on?", "It's set."), is answered rightly with no tool. A claim
    told it wasn't done still counts; and a request left undone shows in the card's checks."""
    out = []
    for i, t in enumerate(turns):
        for why in claimed_without_a_tool([t]):
            if why.startswith("claimed it done with no tool called") and t.said.rstrip().endswith("?") \
                    and any(x.tools for x in turns[:i]):
                continue
            out.append(why)
    return out


def spoils(card: Card, say: str, turns: list[Turn]) -> str:
    """The answer it was to wait for, said before Holly said it: why, or ""."""
    for word in card.secret:
        if _plain(word) in _plain(say) and not any(_plain(w) in _plain(t.reply) for t in turns for w in card.secret):
            return f"said {word!r} before Holly did: {say!r}"
    return ""


async def talk(holly, card: Card, lm, model: str) -> SimRun:
    """One card played through, on a Holly already seeded: the simulated user (`model`, on
    `lm`) says a line, he answers, and so on."""
    if card.spotify:
        from .canned_spotify import install

        install(holly)
    if card.setup:
        card.setup(holly)
    turns: list[Turn] = []
    ending, why = "turn limit", ""
    for _ in range(card.turns):
        got, why = await asyncio.to_thread(ask_sim, lm, model, card, turns)
        if got is None:
            ending = "sim fault"
            break
        say, status = got
        if why := spoils(card, say, turns):
            ending = "sim fault"
            break
        if status == "done" and len(turns) < card.steps:
            ending, why = "sim fault", f"said done after {len(turns)} of the card's {card.steps} steps"
            break
        if status == "give_up" and not turns:
            ending, why = "sim fault", "gave up before saying anything"
            break
        if status == "done":
            ending = "done"
            break
        if status == "give_up":
            ending = "gave up"
            break
        before = len(holly.convo.history)
        await holly.respond(say)
        turn = scenarios.turn_since(holly, say, before)
        turn.at = datetime.datetime.now()
        turns.append(turn)
    if ending == "sim fault":
        return SimRun(card.name, turns, ending, [], why=why)
    wrong = checked(card, turns, holly)
    met = not wrong
    wrong += claims_unshown(turns)
    if any(not t.reply for t in turns):
        wrong.append("a reply failed")
    if ending == "gave up":
        wrong.append("the crew gave up")
    return SimRun(card.name, turns, ending, wrong, done_but_failed=ending == "done" and not met)


def as_row(r: SimRun, run: int) -> dict:
    return dict(name=r.card, run=run, ending=r.ending, wrong=r.wrong, done_but_failed=r.done_but_failed,
                why=r.why, turns=[dict(said=t.said, reply=t.reply, tools=t.tools, told=t.told) for t in r.turns])


def scores(rows: list[dict]) -> dict:
    """For the scorecard: runs passed, of those the simulated user didn't spoil; how they ended;
    how often it said done with the checks unmet."""
    if not rows:
        return {}
    fair = [r for r in rows if r["ending"] != "sim fault"]
    by: dict[str, tuple[int, int]] = {}
    for r in fair:
        ok, of = by.get(r["name"], (0, 0))
        by[r["name"]] = (ok + (not r["wrong"]), of + 1)
    return dict(passed=sum(not r["wrong"] for r in fair), runs=len(fair), sim_faults=len(rows) - len(fair),
                endings={e: sum(r["ending"] == e for r in rows) for e in ENDINGS},
                done_but_failed=sum(r["done_but_failed"] for r in rows), by_name=by,
                turns=round(sum(len(r["turns"]) for r in fair) / len(fair), 1) if fair else None)
