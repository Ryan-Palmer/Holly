"""The monitor (app/monitor.py): what it serves, from a made-up Holly's files."""

import asyncio
import json

from starlette.testclient import TestClient

from app import monitor
from conftest import FakeLm


def talked(make_holly):
    holly = make_holly(FakeLm(["Evening. You again.", [("timer", {"action": "list"})], "None set. Shocking."]))
    asyncio.run(holly.respond("Evening, Holly."))
    asyncio.run(holly.respond("Any timers going?"))
    return holly


def test_every_kind_the_page_shows_is_written(make_holly):
    holly = talked(make_holly)
    lines = [json.loads(x) for x in next(holly.events.folder.glob("*.jsonl")).read_text(encoding="utf-8").splitlines()]
    kinds = {x["kind"] for x in lines}
    assert {"msg", "state", "heard", "check", "request", "wrote", "tool", "tool_result", "said", "turn"} <= kinds
    result = next(x for x in lines if x["kind"] == "tool_result")
    assert result["name"] == "timer" and result["turn"] == 2 and "ms" in result
    done = [x for x in lines if x["kind"] == "turn"][-1]
    assert done["times"]["context_length"] and "first_sentence" in done["times"]


def test_the_page_and_his_state(make_holly, cfg):
    holly = talked(make_holly)
    holly.convo.memory = "Jo is coming on Friday."
    holly.convo.save()
    client = TestClient(monitor.app(holly.events.folder, cfg), base_url="http://127.0.0.1")
    assert "HOLLY" in client.get("/").text
    assert client.get("/days").json() == [next(holly.events.folder.glob("*.jsonl")).stem]
    s = client.get("/state").json()
    assert s["notes"] == "Jo is coming on Friday." and len(s["history"]) == len(holly.convo.history)
    assert s["sent"][-1]["role"] == "assistant" and all("at" not in m for m in s["sent"])  # as he's sent it


def test_the_log_is_streamed_line_by_line_then_followed(make_holly, monkeypatch):
    holly = talked(make_holly)
    path = next(holly.events.folder.glob("*.jsonl"))

    class Request:
        calls = 0

        async def is_disconnected(self):
            Request.calls += 1
            if Request.calls == 2:  # between polls: a line added, and half of another
                with path.open("a", encoding="utf-8") as f:
                    f.write('{"kind": "doze"}\n{"kind": "wa')
            return Request.calls > 3

    async def collect():
        return [x async for x in monitor.follow(holly.events.folder, None, Request())]

    monkeypatch.setattr(monitor, "POLL_S", 0)
    got = asyncio.run(collect())
    assert got[0] == f'event: day\ndata: "{path.stem}"\n\n'
    data = [json.loads(x[len("data: "):]) for x in got[1:]]
    assert len(data) == len(path.read_text(encoding="utf-8").splitlines()) - 1  # the half line waits
    assert data[-1] == {"kind": "doze"}


def wait_for(url: str, seconds: float = 20.0) -> str | None:
    import time
    import urllib.request

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            return urllib.request.urlopen(url, timeout=1).read().decode("utf-8")
        except OSError:
            time.sleep(0.2)
    return None


def test_he_starts_the_monitor_and_it_goes_with_him(make_holly, cfg):
    import dataclasses
    import subprocess
    import sys

    port = 8799
    cfg = dataclasses.replace(cfg, monitor=dataclasses.replace(cfg.monitor, port=port))
    holly = make_holly(FakeLm(), cfg=cfg)
    holly.start_monitor()
    try:
        assert holly.monitor and "HOLLY" in (wait_for(f"http://127.0.0.1:{port}/") or "")
        again = make_holly(FakeLm(), cfg=cfg)
        again.start_monitor()  # one's running there already: not another
        assert again.monitor is None
    finally:
        holly.stop_monitor()
    assert holly.monitor is None
    # And if Holly dies without stopping it, it goes by itself.
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    child = subprocess.Popen([sys.executable, "-m", "app.monitor", "--port", str(port), "--parent", str(parent.pid),
                              "--data", str(cfg.persona.memory_file.parent)])
    try:
        assert wait_for(f"http://127.0.0.1:{port}/days") is not None
        parent.kill()
        assert child.wait(15) == 0
    finally:
        parent.kill()
        child.kill()


def test_no_monitor_turns_it_off(make_holly):
    assert make_holly(FakeLm(), monitor=False).cfg.monitor.enabled is False
    assert make_holly(FakeLm()).cfg.monitor.enabled is True


def test_the_page_opens_in_the_browser_once_its_up(monkeypatch):
    import socket
    import threading

    from app import speak

    opened = []
    monkeypatch.setattr(speak.webbrowser, "open", lambda url: opened.append(url) or True)

    class Running:
        def poll(self):
            return None

    class Stopped:
        def poll(self):
            return 1

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        assert not speak.open_when_up(f"http://127.0.0.1:{port}", Stopped())  # it stopped: not opened
        threading.Timer(0.5, s.listen).start()  # up half a second later
        assert speak.open_when_up(f"http://127.0.0.1:{port}", Running(), wait_s=5)
    assert opened == [f"http://127.0.0.1:{port}"]


def test_he_doesnt_open_it_when_told_not_to(make_holly, cfg, monkeypatch):
    import dataclasses

    from app import speak

    started = []
    monkeypatch.setattr(speak.threading, "Thread", lambda **kw: started.append(kw) or type("T", (), {"start": lambda s: None})())
    monkeypatch.setattr(speak.subprocess, "Popen", lambda *a, **kw: type("P", (), {"pid": 1, "poll": lambda s: None,
                                                                                    "terminate": lambda s: None})())
    monkeypatch.setattr(speak.cpu, "free", lambda p: None)
    for open_, want in ((False, 0), (True, 1)):
        c = dataclasses.replace(cfg, monitor=dataclasses.replace(cfg.monitor, port=8798, open=open_))
        make_holly(FakeLm(), cfg=c).start_monitor()
        assert len(started) == want


def test_finished_reports_are_listed_and_open_as_pages(make_holly, cfg):
    holly = make_holly(FakeLm())
    d = holly.cfg.research.dir
    for n, (title, file) in enumerate([("Puppy training basics", "puppy.md"), ("Budget espresso machines", "coffee.md")]):
        (d / file).write_text(f"# {title}\n\n## Summary\nIt <b>works</b>.\n", encoding="utf-8")
        holly.research.shelf.add({"id": file, "title": title, "request": "?", "stage": "done", "asked": f"2026-11-2{n}",
                                  "finished": f"2026-11-2{n}T10:00:00", "file": file, "summary": "It works.",
                                  "announced": True}, "It works.")
    holly.research.shelf.add({"id": "away", "title": "Outside", "request": "?", "stage": "done", "asked": "2026-11-23",
                              "finished": "2026-11-23T10:00:00", "file": "../memory.json", "summary": "",
                              "announced": True}, "")
    client = TestClient(monitor.app(holly.events.folder, cfg), base_url="http://127.0.0.1")
    listed = client.get("/reports").json()
    assert [r["title"] for r in listed] == ["Outside", "Budget espresso machines", "Puppy training basics"]  # newest first
    assert client.get("/state").json()["reports"] == 3
    page = client.get(f"/report/{listed[1]['n']}")
    assert page.status_code == 200 and "<h1>Budget espresso machines</h1>" in page.text
    assert "<b>works</b>" not in page.text  # a report's own HTML isn't run
    assert client.get(f"/report/{listed[0]['n']}").status_code == 404  # only files in his research folder
    assert client.get("/report/999").status_code == 404


def test_the_waiting_ship_is_served_and_the_page_does_without_it(make_holly, cfg, tmp_path, monkeypatch):
    holly = make_holly(FakeLm())
    client = TestClient(monitor.app(holly.events.folder, cfg), base_url="http://127.0.0.1")
    assert '<script src="/ship.js">' in client.get("/").text
    ship = tmp_path / "ship.js"
    ship.write_text("window.SHIP = { v: [], e: [] };", encoding="utf-8")
    monkeypatch.setattr(monitor, "SHIP", ship)
    got = client.get("/ship.js")
    assert got.status_code == 200 and "javascript" in got.headers["content-type"] and "window.SHIP" in got.text
    monkeypatch.setattr(monitor, "SHIP", tmp_path / "gone.js")  # kept local, not in this clone
    got = client.get("/ship.js")
    assert got.status_code == 200 and got.text == ""  # no ship: the plain "AWAITING SIGNAL"


def test_timers_show_amber_while_pending_and_red_once_due():
    page = monitor.PAGE.read_text(encoding="utf-8")
    assert ".timers li, .timers li .left, .timers li .when { color: var(--warn); }" in page
    assert ".timers li.due, .timers li.due .left, .timers li.due .when { color: var(--bad); }" in page
    assert 'li.classList.toggle("due", ms <= 0);' in page  # due or overdue, and still on the list


def test_his_notes_and_history_scroll_in_their_own_boxes():
    # Open, a long history ran off the bottom of the side panel (the user, 1 December).
    page = monitor.PAGE.read_text(encoding="utf-8")
    assert ".scrolls { max-height: 60vh; overflow-y: auto;" in page
    assert 'key === "notes" || key === "history" ? "scrolls" : ""' in page


def test_only_a_days_name_and_only_this_pcs_names(make_holly, cfg, tmp_path):
    """From the code review (2 December): "?day=../.." read any .jsonl file, and a page on another
    site, its name pointed at 127.0.0.1, could read the conversations."""
    holly = talked(make_holly)
    (tmp_path / "secret.jsonl").write_text('{"x": 1}\n', encoding="utf-8")
    client = TestClient(monitor.app(holly.events.folder, cfg), base_url="http://127.0.0.1")
    rel = "../" * len(holly.events.folder.parts) + str(tmp_path / "secret").lstrip("/\\")
    assert client.get("/events", params={"day": rel}).status_code == 404
    assert client.get("/events", params={"day": "2026-11-28x"}).status_code == 404
    assert TestClient(monitor.app(holly.events.folder, cfg), base_url="http://localhost").get("/state").status_code == 200
    evil = TestClient(monitor.app(holly.events.folder, cfg), base_url="http://evil.example")
    assert evil.get("/state").status_code == 400 and evil.get("/").status_code == 400
    lan = TestClient(monitor.app(holly.events.folder, cfg, hosts=monitor.LOCAL_NAMES + ["192.168.1.5"]),
                     base_url="http://192.168.1.5")
    assert lan.get("/state").status_code == 200


def test_a_done_line_is_drawn_though_other_utterances_arent():
    # "Cool, thank you" sent him to sleep with no turn, so the page showed nothing of it (15 December).
    page = monitor.PAGE.read_text(encoding="utf-8")
    done = page.index('k === "utterance" && e.outcome === "done"')
    assert done < page.index('if (k === "utterance" || k === "devices"')  # before the rest are skipped
    assert 'add(card("you", "YOU", e.text || "", clock(e.at) + " · back to sleep", null));' in page
