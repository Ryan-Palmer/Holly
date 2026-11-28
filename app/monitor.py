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
import sys
import threading
import time
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from . import context, events as ev
from .config import load_config

PAGE = Path(__file__).with_name("monitor.html")
POLL_S = 0.3


def days(folder: Path) -> list[str]:
    return sorted((f.stem for f in folder.glob("*.jsonl")), reverse=True)


def state(cfg) -> dict:
    """His notes and history (as kept, and as he's sent them), timers and research."""
    out: dict = dict(model=cfg.llm.model, context_length=cfg.llm.context_length, notes="", history=[], sent=[],
                     timers=[], research=[], last_spoke=None)
    memory = cfg.persona.memory_file
    if memory and memory.exists():
        try:
            saved = json.loads(memory.read_text(encoding="utf-8"))
            notes = context.load_notes(cfg.persona.notes)
            out.update(notes=saved.get("memory") or "", history=saved.get("history") or [],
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


def app(folder: Path, cfg, day: str | None = None) -> Starlette:
    async def page(request: Request):
        return FileResponse(PAGE)

    async def stream(request: Request):
        return StreamingResponse(follow(folder, request.query_params.get("day") or day, request),
                                 media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    async def now(request: Request):
        return JSONResponse(state(cfg))

    async def listed(request: Request):
        return JSONResponse(days(folder) if folder.exists() else [])

    return Starlette(routes=[Route("/", page), Route("/events", stream), Route("/state", now),
                             Route("/days", listed)])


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
    uvicorn.run(app(folder, cfg, args.day), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
