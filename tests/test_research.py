"""Research: the tool's actions, and a job through every step, with a stand-in for
Gemma and for the web."""

import asyncio
import datetime as dt
import json
import threading

import pytest

from app import research as R
from app.search import Result
from conftest import FakeLm

REPORT = ("# Heat pumps for an old house\n\n## Summary\nThey move heat [1]. Old houses need insulation [2].\n\n"
          "## How they work\nThey move heat from outside air [1].")


def gemma(system: str, user: str) -> str:
    """Each research step's answer, told apart by its prompt."""
    if "plan the research" in system:
        return "1. What is a heat pump and how does it work?\n2. Do heat pumps suit old houses?"
    if "researching one question" in system:
        return "READ: 1, 2" if "(none yet)" in user and "READ:" in system else "DONE: enough"
    if "take notes" in system:
        return "- Heat pumps move heat from outside air into the house.\n- NOTHING\n- They suit low flow temperatures."
    if "important parts" in system:
        return "COMPLETE" if "grants" in user else "GAP: What grants are there for heat pumps in the UK?"
    if "Write a report" in system or "Check every statement" in system:
        return REPORT
    if "Sum up" in system:
        return "Heat pumps move heat from outside into the house. Old houses need insulating first."
    if "referring, in a few words" in system:
        return ""
    raise AssertionError(system[:80])


@pytest.fixture
def web(monkeypatch):
    """No network: made-up results and pages."""
    monkeypatch.setitem(R.PROVIDERS, "ddgs", lambda q, c: [
        Result(f"Page {i} about {q}", f"https://example.org/{abs(hash(q)) % 1000}/{i}", "snippet") for i in range(3)])
    monkeypatch.setattr(R, "wiki_search", lambda q, c: [{
        "title": "Heat pump (Wikipedia)", "url": "https://en.wikipedia.org/wiki/Heat_pump", "snippet": "A heat pump",
        "wiki": "Heat pump"}])
    monkeypatch.setattr(R, "wiki_page", lambda t, c: "A heat pump is a device that moves heat. " * 20)
    monkeypatch.setattr(R, "fetch_page", lambda url, c, chars=6000: "Text about heat pumps and old houses. " * 20)


def research(cfg, lm=None, **limits) -> R.Research:
    rcfg = R.dataclasses.replace(cfg.research, questions=2, gaps=1, searches=2, reads=2, **limits)
    return R.Research(rcfg, cfg.search, lm or FakeLm(side=gemma), "m")


START = {"action": "start", "title": "Heat pumps for an old house",
         "request": "Would a heat pump work in our 1930s house?"}


async def finish(r: R.Research) -> list[str]:
    labels = []
    while r.has_work():
        labels.append(await r.step())
    return labels


def test_queue_list_and_cancel(cfg):
    r = research(cfg)
    assert r.handle({"action": "list"}) == "There's no research under way or finished."
    assert r.handle(START).startswith("Queued: research on 'Heat pumps for an old house'.")
    assert "already under way" in r.handle(START)
    assert r.handle({"action": "start", "title": "Llamas", "request": "How long do llamas live?"}).startswith(
        "Queued: research on 'Llamas', after 1 other job")
    assert r.handle({"action": "list"}) == "Research: 'Heat pumps for an old house': queued; 'Llamas': queued."
    assert r.handle({"action": "cancel", "title": "llamas"}) == "Cancelled: Llamas."
    assert r.handle({"action": "frobnicate"}).startswith("The research tool has no action")
    assert len(json.loads((cfg.research.dir / "jobs.json").read_text())) == 1


def test_ids_unique_within_a_second(cfg):
    r = research(cfg)
    now = dt.datetime(2026, 11, 23, 20, 0, 0)
    r.handle({"action": "start", "title": "A", "request": "a"}, now)
    r.handle({"action": "start", "title": "B", "request": "b"}, now)
    assert [j["id"] for j in r.jobs] == ["20261123-200000", "20261123-200000-2"]


def test_a_job_from_start_to_finish(cfg, web):
    r = research(cfg)
    r.handle(START)
    labels = asyncio.run(finish(r))
    assert labels[0].startswith("'Heat pumps for an old house': planned 2 questions")
    assert any("gaps: What grants" in label for label in labels)
    assert r.jobs == [] and json.loads((cfg.research.dir / "jobs.json").read_text()) == []
    report = r.shelf.find("")[0]
    md = (cfg.research.dir / report["file"]).read_text(encoding="utf-8")
    assert md.startswith("# Heat pumps") and "## Sources\n\n1. [" in md and "Researched by Holly" in md
    assert "NOTHING" not in md
    # Announced, then asked about.
    assert r.ready()["title"] == report["title"]
    assert "ask if they'd like a summary" in R.announcement(r.ready())
    assert r.ready()["summary"] not in R.announcement(r.ready())  # given it, he read it out unasked
    r.announced(r.ready(), ok=True)
    assert r.ready() is None
    assert "Old houses need insulating" in r.handle({"action": "summary", "title": "the heat pump one"})
    read = r.handle({"action": "read", "title": "heat pumps"})
    assert "in full:" in read and "[1]" not in read and "## Sources" not in read
    assert r.handle({"action": "summary", "title": "llamas"}).startswith("There's no finished report on 'llamas'")
    assert "finished" in r.handle({"action": "list"})


def test_open(cfg, web, monkeypatch):
    opened = []
    monkeypatch.setattr(R.os, "startfile", opened.append, raising=False)
    r = research(cfg)
    r.handle(START)
    asyncio.run(finish(r))
    assert r.handle({"action": "open", "title": "Heat pumps for an old house"}).startswith("Opened the report")
    assert opened[0].name.endswith("heat-pumps-for-an-old-house.md")


def test_a_cancelled_step_leaves_the_job_as_it_was(cfg, web):
    slow = FakeLm(side=gemma)

    async def never(*args, **kwargs):
        await asyncio.sleep(10)

    slow.aask = never
    r = research(cfg, slow)
    r.handle(START)
    before = json.dumps({**r.jobs[0], "work_s": 0})

    async def cancel_a_step():
        t = asyncio.create_task(r.step())
        await asyncio.sleep(0.05)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

    asyncio.run(cancel_a_step())
    assert json.dumps({**r.jobs[0], "work_s": 0}) == before


def test_a_restart_carries_on(cfg, web):
    r = research(cfg)
    r.handle(START)

    async def part_way():
        for _ in range(4):
            await r.step()

    asyncio.run(part_way())
    stage = r.jobs[0]["stage"]
    again = research(cfg)
    assert again.jobs[0]["stage"] == stage
    asyncio.run(finish(again))
    assert again.shelf.find("heat pumps")


def test_nothing_found_is_given_up_and_announced(cfg, monkeypatch):
    monkeypatch.setitem(R.PROVIDERS, "ddgs", lambda q, c: [])
    monkeypatch.setattr(R, "wiki_search", lambda q, c: [])
    monkeypatch.setattr(R, "REFUSED_TRIES", 1)
    r = research(cfg)
    r.handle({"action": "start", "title": "Nothing", "request": "Something nobody has written about"})
    asyncio.run(finish(r))
    job = r.ready()
    assert job["stage"] == "failed" and "couldn't be finished" in R.announcement(job)


def test_failures_in_a_row_give_up(cfg, web):
    def broken(system, user):
        raise ConnectionError("LM Studio restarting")

    r = research(cfg, FakeLm(side=broken), max_errors=2)
    r.handle(START)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            asyncio.run(r.step())
    assert not r.has_work() and r.ready()["stage"] == "failed"


def test_shelving_failure_is_tried_again(cfg, web, monkeypatch):
    r = research(cfg)
    r.handle(START)

    async def until_keep():
        while r.jobs[0]["stage"] != "keep":
            await r.step()

    asyncio.run(until_keep())
    real = r.shelf.add
    monkeypatch.setattr(r.shelf, "add", lambda job, body="": (_ for _ in ()).throw(OSError("database is locked")))
    with pytest.raises(OSError):
        asyncio.run(r.step())
    assert r.jobs[0]["stage"] == "keep"  # still to keep, not lost as "done"
    monkeypatch.setattr(r.shelf, "add", real)
    asyncio.run(r.step())
    assert not r.jobs and r.ready()


def test_tool_and_steps_take_turns_with_the_queue(cfg):
    r = research(cfg)
    errors = []

    def start(i):
        try:
            r.handle({"action": "start", "title": f"Topic {i}", "request": f"About topic {i}"})
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=start, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(r.jobs) == 20 and len({j["id"] for j in r.jobs}) == 20
    assert len(json.loads((cfg.research.dir / "jobs.json").read_text())) == 20


def test_clear(cfg, web):
    r = research(cfg)
    r.handle(START)
    asyncio.run(finish(r))
    r.handle({"action": "start", "title": "Llamas", "request": "llamas"})
    r.clear()
    assert not r.jobs and not list(cfg.research.dir.glob("*.md")) and r.handle({"action": "list"}).startswith(
        "There's no research")


def test_for_reading():
    assert R.for_reading("# T\n\n## Summary\nA [1, 2]. B [3].\n\n## Sources\n\n1. x") == "# T\n\n## Summary\nA. B."


def test_list_a_day_or_a_week(cfg):
    r = research(cfg)
    now = dt.datetime(2026, 11, 23, 20, 0)  # a Monday
    for i, (title, days) in enumerate([("Dashcams", 1), ("Heat pumps", 5), ("Board games", 12)]):
        when = (now - dt.timedelta(days=days)).isoformat(timespec="seconds")
        r.shelf.add({"id": f"r{i}", "title": title, "request": title, "asked": when, "finished": when,
                     "stage": "done", "file": f"r{i}.md", "summary": "", "announced": True}, title)
    week = r.handle({"action": "list", "title": "last week"}, now)
    assert week.startswith("Reports from last week: 'Dashcams': finished") and "'Heat pumps'" in week
    assert "Board games" not in week
    assert r.handle({"action": "list", "title": "Tuesday"}, now) == "No reports asked for or finished Tuesday."


def test_when_a_report_finished_is_said_as_the_crew_would():
    # Listed as "Friday 27 November 2026", "the report from this morning" wasn't seen to be it.
    now = dt.datetime(2026, 11, 27, 12, 30)
    assert R.when_finished("2026-11-27T07:05:00", now) == "this morning (Friday 27 November 2026)"
    assert R.when_finished("2026-11-26T20:33:00", now) == "yesterday evening (Thursday 26 November 2026)"
    assert R.when_finished("2026-11-24T15:00:00", now) == "Tuesday 24 November 2026"



def test_a_listing_names_an_older_report_they_may_mean(cfg, tmp_path):
    """Asked to sum up "the coffee machine report", 8 days old, he listed his research, saw only
    the last week's, and said there was none (29 November)."""
    import datetime as dt

    r = R.Research(cfg.research, cfg.search, FakeLm(), "m")
    now = dt.datetime(2026, 11, 29, 12, 0)
    for days, title in ((8, "Budget espresso machines"), (3, "Board games for ten-year-olds")):
        when = (now - dt.timedelta(days=days)).isoformat(timespec="seconds")
        r.shelf.add({"id": title, "title": title, "request": title + "?", "stage": "done", "asked": when,
                     "finished": when, "file": "x.md", "summary": "Some findings.", "announced": True}, title)
    plain = r.handle({"action": "list"}, now)
    assert "Board games" in plain and "espresso" not in plain and "1 older report" in plain
    meant = r.handle({"action": "list"}, now, "Holly, can you sum up the coffee machine report?")
    assert "'Budget espresso machines'" in meant and "may be the one they mean" in meant
    assert "older report" not in meant  # the one older report is named


def test_a_summary_with_no_title_is_the_one_the_crew_named(cfg, tmp_path):
    """"Sum up the coffee machine report": he passed no title, got the newest (board games), and gave it
    as the coffee one, 4 runs in 5 (2 December). The crew's words pick it; "the report" alone is the newest."""
    import datetime as dt

    r = R.Research(cfg.research, cfg.search, FakeLm(), "m")
    now = dt.datetime(2026, 11, 29, 12, 0)
    for days, title in ((8, "Budget espresso machines"), (3, "Board games for ten-year-olds")):
        when = (now - dt.timedelta(days=days)).isoformat(timespec="seconds")
        r.shelf.add({"id": title, "title": title, "request": title + "?", "stage": "done", "asked": when,
                     "finished": when, "file": "x.md", "summary": "Some findings.", "announced": True}, title)
    out = r.handle({"action": "summary"}, now, "Holly, can you sum up the coffee machine report?")
    assert "Board games" not in out.split("says:")[0], out
    # "The report" alone: the newest, given (not "no finished report", with the newest in the listing: the
    # sixth review found that, and this line only checked the title was somewhere in what came back).
    newest = r.handle({"action": "summary"}, now, "Holly, sum up the report.")
    assert "says:" in newest and "Board games" in newest.split("says:")[0], newest
    for line in ("Can you sum up the last report?", "What did the latest report say?", "Sum up that report for me.",
                 "Sum up the report quickly.", "Talk me through the report.", "What did the report conclude?"):
        out = r.handle({"action": "summary"}, now, line)
        assert "says:" in out and "Board games" in out.split("says:")[0], (line, out)
    # "Holly" is a word of a title too, not only his name (the seventh review): the holly report, not the newest.
    when = (now - dt.timedelta(days=5)).isoformat(timespec="seconds")
    r.shelf.add({"id": "holly", "title": "Growing holly and ivy", "request": "How do I grow holly?", "stage": "done",
                 "asked": when, "finished": when, "file": "x.md", "summary": "Some findings.", "announced": True}, "holly")
    out = r.handle({"action": "summary"}, now, "Sum up the holly report.")
    assert "Board games" not in out.split("says:")[0], out
