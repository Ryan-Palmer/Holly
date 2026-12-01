"""His tools as Gemma sees them, and their arguments as they come back.

Gemma 4's chat template (in the model file, tokenizer.chat_template) writes each tool's
parameters in its own format and keeps only some JSON-schema keys: description, type,
properties, required, nullable, items, and enum on a string. Anything else (a default,
a minimum, an enum on a number, anyOf) is silently dropped, so he'd never see it."""

import asyncio
import importlib
import pkgutil
from types import SimpleNamespace

import app
from app.tools import Tool, Toolbox

KEPT = {"description", "type", "properties", "required", "nullable", "items", "enum"}


def every_tool():
    for m in pkgutil.iter_modules(app.__path__):
        try:
            importlib.import_module(f"app.{m.name}")
        except Exception:  # a module that needs hardware or a library this machine lacks
            pass
    seen, todo = [], list(Tool.__subclasses__())
    while todo:
        t = todo.pop()
        todo += t.__subclasses__()
        if t.schema and t not in seen:
            seen.append(t)
    return seen


def dropped(params: dict, where: str) -> list[str]:
    out = []
    for name, p in (params.get("properties") or {}).items():
        here = f"{where}.{name}"
        out += [f"{here}: {k}" for k in p if k not in KEPT]
        if "enum" in p and str(p.get("type", "")).lower() != "string":
            out.append(f"{here}: enum on a {p.get('type')}")
        if str(p.get("type", "")).lower() == "object":
            out += dropped(p, here)
        if isinstance(p.get("items"), dict) and p["items"].get("properties"):
            out += dropped(p["items"], here + "[]")
    return out


def test_found_the_tools():
    names = {t.schema["function"]["name"] for t in every_tool()}
    assert {"weather", "search", "timer", "browser", "spotify"} <= names


def test_schemas_keep_to_what_gemma_reads():
    problems = []
    for t in every_tool():
        f = t.schema["function"]
        problems += dropped(f.get("parameters") or {}, f["name"])
        problems += [f"{f['name']}: required {r!r} isn't a property" for r in (f.get("parameters") or {}).get(
            "required", []) if r not in (f["parameters"].get("properties") or {})]
    assert not problems, problems


def test_a_tool_with_no_answer_says_not_done():
    class Mute(Tool):
        name = "mute"
        local = True

        async def run(self, args, turn):
            return ""

    out = asyncio.run(Toolbox([Mute()], max_lookups=3).run({"name": "mute", "arguments": "{}"}, SimpleNamespace(), 1))
    assert out.startswith("Not done:")


def test_side_effect_failures_say_not_done(tmp_path):
    """Spotify's and the timer's failures start "Not done:", as the browser's do, so the claim
    checks (scenarios.NOT_DONE_TOLD, and live) know them."""
    from app.canned_spotify import CannedSpotify
    from app.scenarios import NOT_DONE_TOLD
    from app.timers import Timers
    import datetime

    s = CannedSpotify()
    for action in ("pause", "volume", "next", "previous", "nonsense"):
        assert NOT_DONE_TOLD.search(s.handle({"action": action, "query": "up"})), action
    now = datetime.datetime(2026, 12, 1, 12, 0)
    t = Timers(tmp_path / "timers.json")
    assert NOT_DONE_TOLD.search(t.handle({"action": "cancel", "label": "fish pie"}, now))
    assert NOT_DONE_TOLD.search(t.handle({"action": "set", "label": "x"}, now))
    assert NOT_DONE_TOLD.search(t.handle({"action": "set", "label": "x", "at": "09:00", "day": "yesterday"}, now))


def test_spotify_not_ready_says_not_done():
    """Not open, not signed in: a failure too (the code review, 1 December)."""
    from app import spotify
    from app.scenarios import NOT_DONE_TOLD

    s = spotify.Spotify.__new__(spotify.Spotify)

    def closed(args):
        raise spotify.NotReady("Spotify isn't open anywhere: not on this PC, a phone or a speaker.")

    s._pause = closed
    out = s.handle({"action": "pause"})
    assert NOT_DONE_TOLD.search(out) and "isn't open anywhere" in out


def test_null_arguments_are_left_out():
    got = {}

    class Echo(Tool):
        name = "echo"
        local = True

        async def run(self, args, turn):
            got.update(args)
            return "ok"

    box = Toolbox([Echo()], max_lookups=3)
    asyncio.run(box.run({"name": "echo", "arguments": '{"place": "Keswick", "day": null}'},
                        SimpleNamespace(), 1))
    assert got == {"place": "Keswick"}
