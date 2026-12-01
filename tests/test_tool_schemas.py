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
