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
    client = TestClient(monitor.app(holly.events.folder, cfg))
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
