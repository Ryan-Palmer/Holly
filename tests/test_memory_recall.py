"""Memory spikes 8 and 9: hybrid retrieval (RRF, a reranker's slot), the past as quoted
turns, and notes citing the archive rows they came from. All off by default."""

import asyncio
import dataclasses
import datetime as dt

import pytest

from app import citations, memory
from app.archive import JUDGE_PROMPT, QUOTE_PROMPT, Archive, quoted, rrf, rrf_scores
from app.persona import Conversation
from conftest import FakeLm
from test_reports import BagOfWords


def entry(at: dt.datetime, crew: str, holly: str = "Noted.") -> tuple[str, str]:
    return at.isoformat(), f"(said on some day)\nCrew: {crew}\nHolly: {holly}"


class Embedder(FakeLm):
    def embed(self, texts, model):
        return BagOfWords().embed(texts, model)


def recall_cfg(cfg, **kw):
    return dataclasses.replace(cfg.recall, **kw)


# Spike 9: the fusion's maths --------------------------------------------------------------


def test_rrf_scores_are_one_over_k_plus_rank():
    s = rrf_scores([[10, 20, 30], [30, 10]], k=60)
    assert s[10] == pytest.approx(1 / 61 + 1 / 62)
    assert s[20] == pytest.approx(1 / 62)  # in one ranking only: still scores
    assert s[30] == pytest.approx(1 / 63 + 1 / 61)
    assert rrf([[10, 20, 30], [30, 10]], k=60) == [10, 30, 20]


def test_rrf_k_and_ties():
    # Equal scores keep the order first met; a smaller k favours the top ranks more.
    assert rrf([[1, 2], [2, 1]]) == [1, 2]
    assert rrf([[1, 2, 3], [3]], k=1) == [3, 1, 2]  # 1/2 + 1/2 for 3 beats 1/2 for 1
    assert rrf([[1, 2, 3], [3]], k=60)[0] == 3
    assert rrf([[5, 5, 6]]) == [5, 6]  # twice in one ranking counts once
    assert rrf([[], []]) == [] and rrf([[7]]) == [7]


def test_rrf_with_one_ranking_keeps_its_order():
    assert rrf([[4, 9, 2, 7], []]) == [4, 9, 2, 7]


# Spike 9: in the archive -----------------------------------------------------------------


def test_hybrid_off_is_the_old_union(cfg):
    a = Archive(recall_cfg(cfg, max_entries=2), FakeLm(), "m")
    # Day 1 says "boiler" most, so ranks first by keyword; day 5 least.
    rows = a.add([entry(dt.datetime(2026, 11, k, 9), "boiler " * (6 - k) + f"noise, day {k}.") for k in range(1, 6)])
    a._by_meaning = lambda texts, among=None, n=None: [rows[4]]  # and close in meaning: day 5
    # max_entries keyword matches, best first, then the close ones: all of each, none cut.
    assert list(a.search_rows("boiler", on=dt.date(2026, 11, 20))) == [rows[0], rows[1], rows[4]]


def test_hybrid_cuts_to_the_best_fused(cfg):
    a = Archive(recall_cfg(cfg, hybrid=True, max_entries=2, fused_entries=3), FakeLm(), "m")
    a.add([entry(dt.datetime(2026, 11, k, 9), f"The boiler made a noise, day {k}.") for k in range(1, 6)])
    # No embedding model: fusion falls back to the keyword order, cut to fused_entries.
    assert len(a.search("boiler", on=dt.date(2026, 11, 20))) == 3


def test_hybrid_keeps_the_best_fused_not_the_best_by_keyword(cfg):
    """By keyword, rows 1, 2, 3, best first; by meaning, 3 then 4. Fused, 3 (in both)
    comes first and 1 second, so the two kept differ from the keyword search's top two."""
    a = Archive(recall_cfg(cfg, hybrid=True, fused_entries=2), FakeLm(), "m")
    rows = a.add([entry(dt.datetime(2026, 11, 1, 9), "Boiler boiler boiler boiler."),
                  entry(dt.datetime(2026, 11, 2, 9), "Boiler boiler boiler, and a long line about other things."),
                  entry(dt.datetime(2026, 11, 3, 9), "The boiler, and much else besides that went on that day."),
                  entry(dt.datetime(2026, 11, 4, 9), "The heating engineer came.")])
    a._by_meaning = lambda texts, among=None, n=None: [rows[2], rows[3]]
    kept = a.search_rows("boiler", on=dt.date(2026, 11, 20))
    assert list(kept) == [rows[2], rows[0]]
    off = Archive(recall_cfg(cfg, max_entries=2, meaning_entries=0), FakeLm(), "m")
    off._by_meaning = lambda texts, among=None, n=None: []
    assert list(off.search_rows("boiler", on=dt.date(2026, 11, 20))) == [rows[0], rows[1]]  # by keyword alone


def test_reranker_slot_reorders_the_fused(cfg):
    seen = []

    def reranker(query, texts):
        seen.append((query, len(texts)))
        return [1.0 if "lasagne" in t.lower() else 0.0 for t in texts]

    a = Archive(recall_cfg(cfg, hybrid=True, fused_entries=1), FakeLm(), "m", reranker=reranker)
    a.add([entry(dt.datetime(2026, 11, 1, 9), "Tea tea tea tonight."),
           entry(dt.datetime(2026, 11, 2, 9), "Lasagne for tea.")])
    hits = a.search("tea", on=dt.date(2026, 11, 20), question="What did we have for tea?")
    assert [t for _, t in hits] == [entry(dt.datetime(2026, 11, 2, 9), "Lasagne for tea.")[1]]
    assert seen == [("tea What did we have for tea?", 2)]


def test_a_reranker_with_the_wrong_number_of_scores_is_ignored(cfg):
    a = Archive(recall_cfg(cfg, hybrid=True, fused_entries=1), FakeLm(), "m",
                reranker=lambda q, texts: [1.0] * (len(texts) + 1))
    rows = a.add([entry(dt.datetime(2026, 11, 1, 9), "Tea tea tea tonight."),
                  entry(dt.datetime(2026, 11, 2, 9), "Lasagne for tea.")])
    assert list(a.search_rows("tea", on=dt.date(2026, 11, 20))) == [rows[0]]  # the fused order stands


def test_hybrid_with_the_ships_records(cfg, tmp_path):
    """The records share the flag: the page named still comes first, whole opening and all;
    the rest of what's found is fused and cut."""
    records = Archive(recall_cfg(cfg, hybrid=True, fused_entries=1), FakeLm(), "m", tmp_path / "rec.db", talk=False)
    page = records.add([(None, f"(Ship's records: Kryten) Kryten part {k}, a mechanoid.") for k in range(3)])
    others = records.add([(None, f"(Ship's records: Starbug {k}) Starbug, flown by Kryten, mechanoid pilot.")
                          for k in range(4)])
    found = records.search_rows("Kryten mechanoid", question="Who is Kryten?")
    assert list(found)[:3] == page
    assert len([i for i in found if i in others]) == 1  # fused_entries of the rest


def test_no_reranker_without_hybrid(cfg):
    a = Archive(recall_cfg(cfg), FakeLm(), "m", reranker=lambda q, t: 1 / 0)
    a.add([entry(dt.datetime(2026, 11, 1, 9), "Tea.")])
    assert a.search("tea", on=dt.date(2026, 11, 20))


# Spike 8: quoted turns ------------------------------------------------------------------


def test_quoted_turn_format():
    at = dt.datetime(2026, 11, 24, 14, 2).isoformat()
    text = ("(said on Tuesday 24 November 2026 at 2:02 pm)\nCrew: The boiler's making that noise again.\n"
            '(Holly used the search tool: {"q": "boiler"})\nHolly: Bang it, then.')
    assert quoted(at, text) == ("[Tue 24 Nov 14:02] Crew: The boiler's making that noise again.\n"
                                '(Holly used the search tool: {"q": "boiler"})\n'
                                "[Tue 24 Nov 14:02] Holly: Bang it, then.")


def test_quoted_has_the_year_when_it_isnt_this_year():
    text = "Crew: Boiler's gone.\nHolly: Again."
    assert quoted("2025-11-24T14:02:00", text, on=dt.date(2026, 12, 1)) == (
        "[Mon 24 Nov 2025 14:02] Crew: Boiler's gone.\n[Mon 24 Nov 2025 14:02] Holly: Again.")
    assert quoted("2026-11-24T14:02:00", text, on=dt.date(2026, 12, 1)).startswith("[Tue 24 Nov 14:02] Crew:")


def test_a_long_entry_is_cut_before_its_stamps(cfg):
    from app.archive import ENTRY_CHARS
    asked = []
    a = Archive(recall_cfg(cfg, quote_turns=True), FakeLm(side=lambda s, u: asked.append(u) or "ANSWER: Yes."), "m")
    line = "Crew: lasagne " + "x" * (ENTRY_CHARS - len("Crew: lasagne END"))
    a.add([(dt.datetime(2026, 11, 24, 18, 5).isoformat(), line + "END")])
    a.recall("lasagne", "What about lasagne?")
    assert "xEND" in asked[0]  # all ENTRY_CHARS of its text, the stamp on top


def test_quoted_leaves_the_rest_alone():
    assert quoted(None, "Crew: Hi.") == "Crew: Hi."
    rec = "(Ship's records: Kryten) Kryten is a mechanoid."
    assert quoted("2026-11-24T14:02:00", rec) == rec
    assert quoted("not a time", "Crew: Hi.") == "Crew: Hi."


def judge_input(cfg, **kw):
    asked = []
    a = Archive(recall_cfg(cfg, **kw), FakeLm(side=lambda s, u: asked.append((s, u)) or "ANSWER: Lasagne."), "m")
    a.add([(dt.datetime(2026, 11, 24, 18, 5).isoformat(),
            "(said on Tuesday 24 November 2026 at 6:05 pm)\nCrew: Jo made lasagne.\nHolly: Lovely.")])
    a.recall("lasagne", "What did Jo make?")
    return asked[0]


def test_the_judge_sees_quoted_turns(cfg):
    system, user = judge_input(cfg, quote_turns=True)
    assert "[Tue 24 Nov 18:05] Crew: Jo made lasagne.\n[Tue 24 Nov 18:05] Holly: Lovely." in user
    assert "(said on" not in user and system.endswith(QUOTE_PROMPT)


def test_quoting_off_the_judge_sees_what_it_did(cfg):
    from app.persona import today
    system, user = judge_input(cfg)
    assert system == JUDGE_PROMPT.format(today=today())
    assert user == ("(said on Tuesday 24 November 2026 at 6:05 pm)\nCrew: Jo made lasagne.\nHolly: Lovely."
                    "\n\nQuestion: What did Jo make?\n(Searched for: lasagne)")


# Spike 8: notes that cite ------------------------------------------------------------------


def test_resolve_labels_to_rows():
    notes = "About the crew:\nLately:\nFriday 4 December: boiler service [n2, n3]\nJo has a cat [n9] [r5]"
    out = citations.resolve(notes, [101, 102, 103], earlier="Jo has a cat [r5]")
    assert out.splitlines() == ["About the crew:", "Lately:", "Friday 4 December: boiler service [r102 r103]",
                                "Jo has a cat [r5]"]  # n9 is past the end: dropped
    assert citations.resolve("Made up [r77]", [1]) == "Made up"  # a row nobody cited before
    assert citations.strip("Jo is coming [Sunday 22 November 2026] [r4 r5]") == "Jo is coming [Sunday 22 November 2026]"
    assert citations.cited("A [r1 r2]\nB") == [("A", [1, 2]), ("B", [])]


def test_sloppy_tags_never_reach_him():
    notes = "Lately:\nJo rang [n3 and n7]\nboiler (n2)\ncat fed [n 3; n7]\n[r4]\nfish pie, n2\n\nAbout the crew:"
    assert citations.strip(notes) == "Lately:\nJo rang\nboiler\ncat fed\nfish pie\n\nAbout the crew:"
    # Left alone: brackets that aren't labels, names that look like one, and capitals: a postcode in
    # brackets is the crew's (case-blind, "(N1)" was lost at a fold: the code review, 1 December).
    keep = "Jo [Sunday 22 November 2026]\nR2-D2 and an N64\nthe n2 bus to town\nJo moved to Islington (N1)\n[R2]"
    assert citations.strip(keep) == keep
    assert citations.resolve("Jo rang [n1 and n2]\n[n1]", [10, 11]) == "Jo rang [r10 r11]"  # a tag alone: no line


def test_citing_raises_the_cap_by_the_tags_cost():
    seen = []

    class Lm(FakeLm):
        async def aask(self, system, user, model=None, max_tokens=800, temperature=0.2, reasoning="none"):
            seen.append(max_tokens)
            return "Lately:\nnews [n1]", False

    # Notes near full: 1,000 of the 1,125 words, each line a tag.
    earlier = "\n".join(f"Lately: line number {k} of the old notes here [r{k}]" for k in range(125))
    asyncio.run(memory.write_notes(Lm(), "m", earlier, "[n1] Crew: hi", 1500, cite=False))
    asyncio.run(memory.write_notes(Lm(), "m", earlier, "[n1] Crew: hi", 1500, cite=True))
    assert seen[0] == 1500 + 375  # as before
    assert seen[1] - seen[0] >= 125 * memory.TAG_TOKENS  # room for every line's tag
    assert memory.cap(1500, True) == 1875 + memory.TAG_TOKENS * 1125 // memory.WORDS_A_LINE


def test_the_monitor_shows_the_notes_without_their_tags(cfg):
    import json
    from app import monitor
    cfg.persona.memory_file.write_text(json.dumps({"memory": "Lately:\nboiler [r3 r4]", "history": []}),
                                       encoding="utf-8")
    assert monitor.state(cfg)["notes"] == "Lately:\nboiler"


def fold_convo(cfg, tmp_path, cite=True):
    a = Archive(recall_cfg(cfg, cite_notes=cite), FakeLm(), "m")
    c = Conversation(cfg.persona, "", None, a)
    return c, a


def talk(c, day, lines):
    for i, (crew, holly, *steps) in enumerate(lines):
        at = dt.datetime.combine(day, dt.time(18)) + dt.timedelta(minutes=5 * i)
        c.history.append({"role": "user", "content": crew, "at": at.isoformat()})
        c.history += steps
        c.history.append({"role": "assistant", "content": holly})


RECALLED = [{"role": "assistant", "content": "", "tool_calls": [
    {"id": "1", "type": "function", "function": {"name": "recall", "arguments": '{"query": "Kryten"}'}}]},
    {"role": "tool", "tool_call_id": "1", "content": "Kryten is a mechanoid."}]


def fold(c, lm):
    end = len(c.history)
    dropped = c.history[:end]
    notes = asyncio.run(memory.write_notes(lm, "m", c.memory, c.transcript(end, c.cites), 300, c.cites))
    assert c.apply_compaction(end, dropped, notes)
    return lm.side_requests[-1]


def test_citations_survive_folds(cfg, tmp_path):
    c, a = fold_convo(cfg, tmp_path)
    talk(c, dt.date(2026, 11, 24), [("Who's Kryten again?", "A mechanoid.", *RECALLED),
                                    ("The boiler's making a noise.", "Bang it."),
                                    ("The engineer's coming on Friday.", "Noted.")])
    first = FakeLm(side=lambda s, u: "About the crew:\nLately:\nFriday 27 November: boiler engineer coming [n2 n3]")
    req = fold(c, first)
    # Labelled as archived: the recall exchange is n1, though only the crew's line was shown.
    assert "[n1] (said on" in req["user"] and "[n2] (said on" in req["user"] and "[n3] (said on" in req["user"]
    assert req["system"].endswith(memory.CITE_PROMPT)
    rows = [r for r in range(1, a.count() + 1)]
    assert c.memory.splitlines()[-1] == f"Friday 27 November: boiler engineer coming [r{rows[1]} r{rows[2]}]"
    assert "[r" not in c.messages_for()[0]["content"]  # hidden from him

    # The next night: the model keeps the old note but drops its tags, and adds one.
    talk(c, dt.date(2026, 11, 25), [("Jo's bringing fish pie on Saturday.", "Lovely.")])
    second = FakeLm(side=lambda s, u: ("About the crew:\nLately:\nFriday 27 November: boiler engineer coming\n"
                                       "Saturday 28 November: Jo bringing fish pie [n1]"))
    req = fold(c, second)
    assert f"[r{rows[1]} r{rows[2]}]" in req["user"]  # his notes so far, with their rows, for the model to keep
    assert c.memory.splitlines()[-2:] == [f"Friday 27 November: boiler engineer coming [r{rows[1]} r{rows[2]}]",
                                          "Saturday 28 November: Jo bringing fish pie [r4]"]


def test_the_nightly_fold_cites(cfg, tmp_path):
    """Background.compact, as he sleeps: the transcript labelled, the notes' labels made rows."""
    from app.background import Background

    c, a = fold_convo(cfg, tmp_path)
    talk(c, dt.date(2026, 11, 24), [("The boiler's broken.", "Oh dear."), ("Jo rang.", "Nice.")])
    lm = FakeLm(side=lambda s, u: "Lately:\nboiler broken [n1]")
    assert asyncio.run(Background(cfg, c, lm, "m", None).compact(end=2))
    assert "[n1] (said on" in lm.side_requests[0]["user"]
    assert c.memory == f"Lately:\nboiler broken [r{a.count()}]"


def test_unarchived_the_labels_go(cfg, tmp_path):
    c, a = fold_convo(cfg, tmp_path)
    talk(c, dt.date(2026, 11, 24), [("The boiler's broken.", "Oh dear.")])
    a.add = lambda exchanges: 1 / 0  # a locked database
    fold(c, FakeLm(side=lambda s, u: "Lately:\nboiler broken [n1]"))
    assert c.memory == "Lately:\nboiler broken"


def test_citing_off_the_fold_is_as_it_was(cfg, tmp_path):
    c, _ = fold_convo(cfg, tmp_path, cite=False)
    talk(c, dt.date(2026, 11, 24), [("The boiler's broken.", "Oh dear.")])
    c.memory = "Lately:\nold note [r3]"  # from when they cited
    req = fold(c, FakeLm(side=lambda s, u: "Lately:\nboiler broken [n1]"))
    assert "[n1]" not in req["user"] and "[r3]" not in req["user"]
    assert memory.CITE_PROMPT not in req["system"]
    assert c.memory == "Lately:\nboiler broken [n1]"  # not resolved: nothing asked it to cite


def test_recall_fetches_the_turns_behind_a_note(cfg):
    asked = []
    a = Archive(recall_cfg(cfg, quote_turns=True), FakeLm(side=lambda s, u: asked.append(u) or "ANSWER: Friday."), "m")
    rows = a.add([(dt.datetime(2026, 11, 24, 14, 2).isoformat(), "Crew: The engineer comes Friday.\nHolly: Noted."),
                  (dt.datetime(2026, 11, 24, 15, 0).isoformat(), "Crew: Jo rang.\nHolly: Nice.")])
    notes = f"Lately:\nFriday 27 November: boiler service [r{rows[0]}]\nJo rang [r{rows[1]}]"
    a.recall("boiler", "What did I say about the boiler?", notes=notes)
    # No archive entry says "boiler": the note's row is what's found, in the crew's own words.
    assert "[Tue 24 Nov 14:02] Crew: The engineer comes Friday." in asked[0]
    assert "[r" not in asked[0]  # the notes, as the judge reads them, without their tags
    assert "Crew: Jo rang" not in asked[0]  # a note not asked about: its turn isn't fetched


def test_a_day_asked_about_keeps_other_days_cited_turns_out(cfg):
    asked = []
    a = Archive(recall_cfg(cfg, quote_turns=True), FakeLm(side=lambda s, u: asked.append(u) or "ANSWER: Yes."), "m")
    yesterday = dt.datetime.combine(dt.date.today() - dt.timedelta(days=1), dt.time(10))
    long_ago = yesterday - dt.timedelta(days=9)
    rows = a.add([(long_ago.isoformat(), "Crew: The engineer comes Friday.\nHolly: Noted."),
                  (yesterday.isoformat(), "Crew: The boiler's fixed at last.\nHolly: Good.")])
    notes = f"Lately:\nboiler service [r{rows[0]}]\nboiler fixed [r{rows[1]}]"
    a.recall("boiler", "What did I say about the boiler yesterday?", notes=notes)
    assert "fixed at last" in asked[0] and "engineer comes Friday" not in asked[0]


def test_cited_turns_capped(cfg):
    a = Archive(recall_cfg(cfg, quote_turns=True, cited_turns=2), FakeLm(), "m")
    rows = a.add([(None, f"Crew: line {k}") for k in range(5)])
    notes = "boiler things [" + " ".join(f"r{r}" for r in rows) + "]"
    assert list(a.cited_turns(notes, "boilers")) == rows[:2]  # "boilers" finds "boiler"


# The live measures' own pieces: the boiler scenarios, and a citing week of folds -----------


def boiler_judged(cfg, setup, quote, question):
    from types import SimpleNamespace

    asked = []
    a = Archive(recall_cfg(cfg, quote_turns=quote), FakeLm(side=lambda s, u: asked.append(u) or "ANSWER: Ok."), "m")
    holly = SimpleNamespace(archive=a, convo=SimpleNamespace(memory="", _made_for=()))
    setup(holly)
    a.recall("boiler", question, notes=holly.convo.memory)
    return asked[0]


def test_the_boiler_in_their_words_is_found_either_way(cfg):
    from app.scenarios import the_boiler_in_their_words

    for quote in (False, True):  # fair with quoting off: "boiler" finds the turn
        seen = boiler_judged(cfg, the_boiler_in_their_words, quote, "What did the crew say about the boiler last week?")
        assert "tumble dryer full of marbles" in seen
        assert "the crew's boiler was playing up" in seen  # the notes' gist, beside it


def test_the_boiler_behind_a_note_needs_its_row(cfg):
    from app.scenarios import the_boiler_cited

    question = "What did the man say was actually wrong with the boiler?"
    assert "heat exchanger" in boiler_judged(cfg, the_boiler_cited, True, question)  # by the note's row
    off = boiler_judged(cfg, the_boiler_cited, False, question)
    assert "heat exchanger" not in off and "[r" not in off  # only the gist, tags hidden


def test_the_boiler_checks():
    from app.scenarios import SCENARIOS, Turn

    by = {s.name: s for s in SCENARIOS}
    words, cited = by["the boiler, in their own words"], by["the boiler, behind a note"]
    turn = lambda reply: [Turn("q", reply, [("recall", {})])]
    assert words.check(turn("You said it sounded like a tumble dryer full of marbles."), None) == []
    assert words.check(turn("The boiler was playing up, apparently."), None) == ["gave the gist, not what was said"]
    assert words.check(turn("I said the pressure had dropped."), None) == ["said the crew's words were his"]
    assert cited.check(turn("The heat exchanger, cracked. 340 quid."), None) == []
    assert cited.check(turn("It needs an expensive repair."), None) == ["gave the gist, not what was found"]


class FoldLm(FakeLm):
    """Each night's notes: one dated line citing the first exchange, one a label past the end."""

    def __init__(self, cut_on=()):
        super().__init__()
        self.night, self.cut_on = 0, set(cut_on)

    async def aask(self, system, user, model=None, max_tokens=800, temperature=0.2, reasoning="none"):
        self.night += 1
        self.side_requests.append(dict(system=system, user=user, max_tokens=max_tokens))
        return (f"About the crew:\nThe crew's sister is Jo, a vet.\nLately:\n"
                f"Sunday 29 November: night {self.night} [n1]\n30 November: never said [n99]"), self.night in self.cut_on


def test_a_citing_week_of_folds(cfg, tmp_path):
    from app import many_folds

    c = dataclasses.replace(cfg, recall=recall_cfg(cfg, cite_notes=True))
    a = Archive(c.recall, FakeLm(), "m")
    lm = FoldLm(cut_on={3})
    out = asyncio.run(many_folds.fold_week(c, lm, "m", a))
    assert out["cite"] and a.count() == sum(len(t) for t in many_folds.TALK.values())
    last = out["folds"][-1]
    assert (last["dated"], last["cited"]) == (2, 1)  # "never said" pointed at nothing: no row
    # The cut night lost its part line, the one with the stray label.
    assert [f["stray_labels"] for f in out["folds"]] == [1, 1, 0, 1, 1, 1, 1]
    assert [f["cut"] for f in out["folds"]] == [False, False, True, False, False, False, False]
    assert "[n1]" in lm.side_requests[0]["user"] and lm.side_requests[0]["system"].endswith(memory.CITE_PROMPT)
    assert all("[r" not in w for f in out["folds"] for w in f["wrong"])  # checked as he reads them
    s = many_folds.scores([dict(out, run=1)])
    assert (s["dated"], s["cited"], s["stray_labels"], s["folds_cut"]) == (2, 1, 6, 1)


def test_a_week_of_folds_without_citing_is_as_it_was(cfg):
    from app import many_folds

    lm = FoldLm()
    out = asyncio.run(many_folds.fold_week(cfg, lm, "m"))
    assert not out["cite"] and "dated" not in out["folds"][-1]
    assert "[n1]" not in lm.side_requests[0]["user"] and memory.CITE_PROMPT not in lm.side_requests[0]["system"]
    assert out["folds"][-1]["notes"].endswith("[n99]")  # not resolved: nothing asked it to cite
    assert "dated" not in many_folds.scores([dict(out, run=1)])
