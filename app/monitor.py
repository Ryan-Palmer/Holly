"""A window into Holly as he works: a page, on this PC only, showing each turn as it
happens (what was heard, the side checks, what he was sent, his tools, what he said, the
nets, the times) and, beside it, his notes, his history as he's sent it, his timers and
his research.

    python -m app.monitor                 then open http://127.0.0.1:8765
    python -m app.monitor --day 2026-11-28
    python -m app.monitor --data FOLDER   another Holly's memory folder (memory.json,
                                          events/, timers.json, research/): a test's

It reads his event log (app/events.py) and his memory files; it never touches Holly, so
it can be started and stopped while he runs, and shows an old day as well as today. It
shows your conversations, so it listens on this PC only, unless --host says otherwise.
The page is app/monitor.html."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import html
import sqlite3

from markdown_it import MarkdownIt
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from . import citations, context, events as ev
from .config import load_config

PAGE = Path(__file__).with_name("monitor.html")
SHIP = Path(__file__).with_name("monitor_ship.js")  # the waiting screen's ship; the page does without it
POLL_S = 0.3
# A day's log by name: a date and nothing else. "?day=../.." read any .jsonl file (the code review,
# 2 December).
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
# The names this PC answers to. Another site's page, its name pointed at 127.0.0.1 (DNS rebinding),
# could read the conversations: a request by any other name is refused.
LOCAL_NAMES = ["127.0.0.1", "localhost", "[::1]", "::1"]


def days(folder: Path) -> list[str]:
    return sorted((f.stem for f in folder.glob("*.jsonl")), reverse=True)


def reports(cfg) -> list[dict]:
    """His finished reports, newest first: from the report index, read only."""
    path = cfg.research.dir / "reports.db"
    if not path.exists():
        return []
    try:
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        try:
            rows = db.execute("SELECT n, title, request, summary, finished FROM reports WHERE stage = 'done' "
                              "AND file IS NOT NULL ORDER BY finished DESC").fetchall()
        finally:
            db.close()
    except sqlite3.Error:
        return []
    return [dict(n=n, title=t or "", request=r or "", summary=s or "", finished=f or "") for n, t, r, s, f in rows]


REPORT_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>
:root {{ --bg: #020a05; --fg: #b6ffc8; --dim: #5aa874; --bright: #dcffe6; --line: #1c6b3c; --link: #8fdcff; }}
body {{ margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.65 "Cascadia Mono", Consolas, monospace; }}
main {{ max-width: 74ch; margin: 0 auto; padding: 28px max(16px, env(safe-area-inset-left)) 60px; }}
h1, h2, h3 {{ color: var(--bright); line-height: 1.3; text-wrap: balance; }}
h1 {{ letter-spacing: .06em; border-bottom: 1px solid var(--line); padding-bottom: 8px; }}
h2 {{ margin-top: 1.8em; }} a {{ color: var(--link); }} li {{ margin: .3em 0; }}
blockquote {{ border-left: 3px solid var(--line); margin-left: 0; padding-left: 14px; color: var(--dim); }}
code {{ color: var(--bright); }} .meta {{ color: var(--dim); font-size: 12px; letter-spacing: .12em; }}
</style></head><body><main><div class="meta">HOLLY · RESEARCH · {finished}</div>{body}</main></body></html>"""


def report_page(cfg, n: int) -> str | None:
    """A finished report, as a page; None if there's no such report."""
    path = cfg.research.dir / "reports.db"
    if not path.exists():
        return None
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        row = db.execute("SELECT title, file, finished FROM reports WHERE n = ? AND stage = 'done'", (n,)).fetchone()
    finally:
        db.close()
    if not row or not row[1]:
        return None
    folder = cfg.research.dir.resolve()
    file = (folder / row[1]).resolve()
    if folder not in file.parents or not file.exists():  # only his own reports' files
        return None
    body = MarkdownIt("commonmark", {"html": False}).enable("table").render(file.read_text(encoding="utf-8"))
    return REPORT_PAGE.format(title=html.escape(row[0] or "Report"), finished=html.escape((row[2] or "")[:16]
                                                                                           .replace("T", " ")),
                              body=body)


def state(cfg) -> dict:
    """His notes and history (as kept, and as he's sent them), timers and research."""
    out: dict = dict(model=cfg.llm.model, context_length=cfg.llm.context_length, notes="", history=[], sent=[],
                     timers=[], research=[], last_spoke=None, reports=len(reports(cfg)))
    memory = cfg.persona.memory_file
    if memory and memory.exists():
        try:
            saved = json.loads(memory.read_text(encoding="utf-8"))
            notes = context.load_notes(cfg.persona.notes)
            # His notes as he reads them: without the archive rows they cite (app/citations.py).
            out.update(notes=citations.strip(saved.get("memory") or ""), history=saved.get("history") or [],
                       last_spoke=saved.get("last_spoke"))
            out["sent"] = context.history_as_sent(out["history"], True, notes)
        except (ValueError, OSError):
            pass  # mid-write: the next poll has it
    for key, path in (("timers", cfg.timers.file), ("research", cfg.research.dir / "jobs.json")):
        try:
            got = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        except (ValueError, OSError):
            got = []
        if key == "research":  # each job's title, stage and progress, not its notes
            got = [dict(title=j.get("title", ""), stage=j.get("stage", ""), request=j.get("request", ""),
                        questions=len(j.get("questions") or []),
                        done=sum(bool(q.get("done")) for q in j.get("questions") or []),
                        finished=j.get("finished")) for j in got if isinstance(j, dict)]
        out[key] = got
    return out


async def follow(folder: Path, day: str | None, request: Request):
    """Server-sent events: the day's file as it is, a line an event, then each line added,
    as it's added. Following today (no `day`), a new day's file is followed when it starts:
    a "day" event says so, and the page begins again."""
    path = folder / f"{day}.jsonl" if day else None
    pos, partial = 0, b""
    while not await request.is_disconnected():
        if not day:
            newest = days(folder)[:1]
            want = folder / f"{newest[0]}.jsonl" if newest else None
            if want and want != path:
                path, pos, partial = want, 0, b""
                yield f"event: day\ndata: {json.dumps(want.stem)}\n\n"
        if path and path.exists():
            if path.stat().st_size < pos:  # cleared (/reset): from the start
                pos, partial = 0, b""
                yield f"event: day\ndata: {json.dumps(path.stem)}\n\n"
            with path.open("rb") as f:
                f.seek(pos)
                got = f.read()
            pos += len(got)
            *lines, partial = (partial + got).split(b"\n")
            for line in lines:
                if line.strip():
                    yield f"data: {line.decode('utf-8', 'replace')}\n\n"
        await asyncio.sleep(POLL_S)


def app(folder: Path, cfg, day: str | None = None, hosts: list[str] | None = None) -> Starlette:
    """The monitor, answering only to `hosts` (default: this PC's own names)."""
    async def page(request: Request):
        return FileResponse(PAGE)

    async def ship(request: Request):
        if SHIP.exists():
            return FileResponse(SHIP, media_type="text/javascript")
        return Response("", media_type="text/javascript")  # no ship: the plain text

    async def stream(request: Request):
        asked = request.query_params.get("day") or day
        if asked and not DAY.fullmatch(asked):
            return Response("No such day.", status_code=404)
        return StreamingResponse(follow(folder, asked, request),
                                 media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    async def now(request: Request):
        return JSONResponse(state(cfg))

    async def listed(request: Request):
        return JSONResponse(days(folder) if folder.exists() else [])

    async def finished(request: Request):
        return JSONResponse(reports(cfg))

    async def one(request: Request):
        got = report_page(cfg, request.path_params["n"])
        return HTMLResponse(got) if got else Response("No such report.", status_code=404)

    return Starlette(routes=[Route("/", page), Route("/ship.js", ship), Route("/events", stream), Route("/state", now),
                             Route("/days", listed), Route("/reports", finished),
                             Route("/report/{n:int}", one)],
                     middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=hosts or LOCAL_NAMES)])


def exit_with(pid: int) -> None:
    """Wait for Holly's process to end (however it ends: a crash runs no cleanup), then
    exit, as his face does (face/server.py)."""
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE: enough to wait on it
        if not handle:
            if ctypes.get_last_error() != 87:  # 87: no such process; else it can't be watched
                return
        else:
            kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0xFFFFFFFF)
    else:
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            except PermissionError:
                pass
            time.sleep(1)
    os._exit(0)


def main() -> None:
    p = argparse.ArgumentParser(description="A page that shows Holly as he works")
    p.add_argument("--day", help="a day's log (2026-11-28); default: today's, followed live")
    p.add_argument("--data", type=Path, help="another memory folder, as the tests and evals keep one "
                                              "(default: holly.toml's)")
    p.add_argument("--host", default="127.0.0.1", help="where to listen (default: this PC only)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--parent", type=int, default=0, help="Holly's process ID: the monitor exits when it ends")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import uvicorn

    if args.parent:
        threading.Thread(target=exit_with, args=(args.parent,), daemon=True, name="parent").start()
    cfg = load_config()
    if args.data:
        from .scenarios import quiet_config

        cfg = quiet_config(args.data.resolve(), cfg)
    folder = cfg.persona.memory_file.with_name("events")
    print(f"Holly's monitor: http://{args.host}:{args.port}  (reading {folder})", flush=True)
    if args.day and not DAY.fullmatch(args.day):
        p.error(f"--day: a date like 2026-11-28, not {args.day!r}")
    # Listening beyond this PC (--host), it's asked for by that name, or any on the network ("*").
    hosts = LOCAL_NAMES + ([args.host] if args.host not in ("0.0.0.0", "::") else ["*"])
    uvicorn.run(app(folder, cfg, args.day, hosts), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
