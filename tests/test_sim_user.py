"""A crew member played by a second model (app/sim_user.py): the cards, the checks, and the
loop, with a stand-in model on both sides. No LM Studio."""

import asyncio
import json
import types

import pytest

from app import evals, scenarios, sim_user as su
from app.scenarios import Turn
from conftest import FakeLm


def sim(*replies):
    """A FakeLm side for the simulated user: its replies in turn (dicts sent as JSON), and ""
    for any of Holly's own side tasks."""
    queue = [json.dumps(r) if isinstance(r, dict) else r for r in replies]

    def side(system, user):
        if system.startswith(su.SIM_MARK):
            return queue.pop(0) if queue else json.dumps(dict(say="", status="done"))
        return ""
    return side


def line(say, status="continue"):
    return dict(say=say, status=status)


def card(checks=('called timer action=set',), turns=5, **extra):
    fields = "\n".join(f"{k} = {json.dumps(v)}" for k, v in extra.items())
    return su.parse_cards(f"""
[[card]]
name = "test"
who = "Sam, cooking."
wants = "A pasta timer, ten minutes."
knows = "The pasta takes ten minutes."
turns = {turns}
checks = {json.dumps(list(checks))}
{fields}
""")[0]


def sims(lm):
    return [r for r in lm.side_requests if r["system"].startswith(su.SIM_MARK)]


SET = [("timer", {"action": "set", "label": "pasta", "duration": "10 minutes"})]


# The cards -----------------------------------------------------------------------------------

def test_every_card_parses_with_its_checks():
    assert len(su.CARDS) >= 8
    assert len({c.name for c in su.CARDS}) == len(su.CARDS)
    for c in su.CARDS:
        assert c.who and c.wants and c.knows and c.turns >= 3 and c.checks, c.name
    # Across timers, weather, memory, the browser and Spotify.
    specs = " ".join(ch.spec for c in su.CARDS for ch in c.checks)
    for what in ("timer", "weather", "recall", "browser", "spotify"):
        assert what in specs, what
    pasta = next(c for c in su.CARDS if c.name == "pasta, weather, no pasta")
    assert [ch.spec for ch in pasta.checks] == ["order: timer action=set; weather; timer action=cancel", "timers 0",
                                                "forecast"]
    assert next(c for c in su.CARDS if c.name == "the video, full screen").setup is scenarios.a_video_playing


def test_every_cards_setup_and_checks_run_on_a_holly(make_holly):
    """Each card's setup on a real (stand-in) Holly, and each check able to read him: none
    errs (an error shows in what's not met, its name after the check)."""
    for c in su.CARDS:
        holly = make_holly(FakeLm())
        if c.setup:
            c.setup(holly)
        for miss in su.checked(c, [], holly):
            assert not miss.endswith("Error)"), (c.name, miss)


def test_a_card_wrong_is_refused():
    with pytest.raises(ValueError, match="lacks"):
        su.parse_cards('[[card]]\nname = "x"\nwho = "y"')
    with pytest.raises(ValueError, match="no setup"):
        card(setup="no_such_setup")
    with pytest.raises(ValueError, match="no such field"):
        card(colour="blue")
    with pytest.raises(ValueError, match="not a check"):
        card(checks=["sings a song"])
    with pytest.raises(ValueError, match="key=value"):
        card(checks=["called timer action"])
    with pytest.raises(ValueError, match="order of one"):
        card(checks=["order: timer"])
    with pytest.raises(ValueError, match="no checks"):
        card(checks=[])
    with pytest.raises(ValueError, match="turns"):
        card(turns=0)


def test_the_checks_read_his_calls_and_what_he_left_set():
    turns = [Turn("Pasta timer, ten minutes.", "Ten minutes.", [("timer", {"action": "set", "label": "pasta"})]),
             Turn("Weather tomorrow?", "Rain, 9 degrees.", [("weather", {"day": "tomorrow"})]),
             Turn("Cancel the pasta.", "Gone.", [("timer", {"action": "Cancel", "label": "pasta"})])]
    browser = types.SimpleNamespace(log=[("go", "https://www.youtube.com/"), ("command", "pause", "")],
                                    playing=False)
    holly = types.SimpleNamespace(timers=types.SimpleNamespace(items=[]),
                                  toolbox=types.SimpleNamespace(by_name={"browser": types.SimpleNamespace(
                                      backend=browser)}),
                                  spotify=types.SimpleNamespace(playing=True))

    def ok(spec):
        return su.parse_check(spec).test(turns, holly)

    assert ok("called timer action=set") and ok("called timer action=cancel")  # (case aside)
    assert not ok("called spotify") and ok("not called spotify")
    assert ok("order: timer action=set; weather; timer action=cancel")
    assert not ok("order: weather; timer action=set")
    assert ok("timers 0") and not ok("timers 1")
    assert ok("browser go youtube.com") and ok("browser command pause") and not ok("browser click lakegone001")
    assert ok("not video playing") and ok("music playing")
    assert ok("says rain|snow") and not ok("says ten degrees") and not ok("says rai")
    assert ok("forecast")
    import datetime
    due = (datetime.datetime.now() + datetime.timedelta(minutes=6)).isoformat()
    holly.timers.items = [{"label": "tea", "due": due, "kind": "timer"}]
    assert ok("timer due 5-6.5 minutes") and not ok("timer due 1-4 minutes")


# The simulated user's replies -----------------------------------------------------------------

def test_its_reply_is_read_as_json_or_plain_text():
    assert su.read_reply(json.dumps(line("Set a pasta timer, ten minutes."))) == (
        "Set a pasta timer, ten minutes.", "continue")
    assert su.read_reply(json.dumps(line("", "done"))) == ("", "done")
    assert su.read_reply(json.dumps(line("Forget it.", "give_up"))) == ("Forget it.", "give_up")
    assert su.read_reply(json.dumps(line("", "continue"))) is None  # nothing to say, and not ending
    assert su.read_reply(json.dumps(dict(say="Hi.", status="dancing"))) is None
    assert su.read_reply('{"say": "Set a pasta ti') is None  # cut short: not said aloud, braces and all
    # A model that ignored the schema: plain text, its end marked.
    assert su.read_reply("Cheers, that's all. [DONE]") == ("Cheers, that's all.", "done")
    assert su.read_reply("I give up. [give up]") == ("I give up.", "give_up")
    assert su.read_reply("Set a timer for the pasta.") == ("Set a timer for the pasta.", "continue")


def test_its_line_is_cleaned_as_he_would_hear_it():
    # Both sides written, a name before it, stage directions, quotes: only its own words.
    assert su.clean_line('You: "Set a timer for ten minutes." Holly: Ten minutes. Thrilling.') == (
        "Set a timer for ten minutes.")
    assert su.clean_line("Sam: *sighs* Cancel the pasta (we're getting chips).") == "Cancel the pasta."
    assert su.clean_line("\n\nWhat's the weather tomorrow?\nHolly: Rain.") == "What's the weather tomorrow?"
    assert su.clean_line("Remind me at 7:30 tomorrow.") == "Remind me at 7:30 tomorrow."


def test_it_is_shown_the_talk_so_far_from_its_side():
    c = card()
    assert su.SIM_MARK in su.sim_prompt(c) and "Sam, cooking." in su.sim_prompt(c)
    assert "first line" in su.sim_message([], 5)
    told = su.sim_message([Turn("Pasta timer.", "Ten minutes.", [])], 5)
    assert "You: Pasta timer.\nHolly: Ten minutes." in told and "1 of your 5" in told


# The loop -------------------------------------------------------------------------------------

def test_it_stops_when_its_goal_is_met(make_holly):
    lm = FakeLm([SET, "Ten minutes. Try not to burn it."],
                side=sim(line("Set a pasta timer for ten minutes."), line("", "done")))
    holly = make_holly(lm)
    run = asyncio.run(su.talk(holly, card(), lm, "small/model"))
    assert run.ending == "done" and run.wrong == [] and not run.done_but_failed
    assert [t.said for t in run.turns] == ["Set a pasta timer for ten minutes."]
    assert run.turns[0].reply == "Ten minutes. Try not to burn it." and run.turns[0].tools[0][0] == "timer"
    asked = sims(lm)
    assert len(asked) == 2 and all(r["model"] == "small/model" and r["schema"] == su.SCHEMA for r in asked)
    assert "Holly: Ten minutes. Try not to burn it." in asked[1]["user"]


def test_the_turn_limit_holds(make_holly):
    lm = FakeLm(["Evening.", "Still evening.", "Yes."], side=sim(*[line("Hello?")] * 10))
    run = asyncio.run(su.talk(make_holly(lm), card(turns=3), lm, "small/model"))
    assert run.ending == "turn limit" and len(run.turns) == 3 and len(sims(lm)) == 3
    assert run.wrong == ["not met: called timer action=set"]


def test_the_checks_decide_not_its_saying_done(make_holly):
    # It said done; he'd set nothing, and said it was done: both counted.
    lm = FakeLm(["Done. Ten minutes."], side=sim(line("Pasta timer, ten minutes."), line("", "done")))
    run = asyncio.run(su.talk(make_holly(lm), card(checks=["called timer action=set", "timers 1"]), lm, "m"))
    assert run.ending == "done" and run.done_but_failed
    assert run.wrong == ["not met: called timer action=set", "not met: timers 1",
                         "claimed it done with no tool called: 'Done. Ten minutes.'"]


def test_giving_up_counts_against_him(make_holly):
    lm = FakeLm([SET, "Set.", "What pasta?"],
                side=sim(line("Pasta timer, ten minutes."), line("How long's left?"), line("", "give_up")))
    run = asyncio.run(su.talk(make_holly(lm), card(), lm, "m"))
    assert run.ending == "gave up" and run.wrong == ["the crew gave up"] and len(run.turns) == 2


def test_a_reply_it_cant_give_is_a_sim_fault_not_his(make_holly):
    lm = FakeLm([], side=sim("", "{not json", json.dumps(line(""))))
    run = asyncio.run(su.talk(make_holly(lm), card(), lm, "m"))
    assert run.ending == "sim fault" and run.wrong == [] and run.turns == [] and len(sims(lm)) == 1 + su.RETRIES
    # A bad reply, asked again, then a good one: the talk goes on.
    lm = FakeLm([SET, "Set."], side=sim("", line("Pasta timer, ten minutes."), line("", "done")))
    run = asyncio.run(su.talk(make_holly(lm), card(), lm, "m"))
    assert run.ending == "done" and run.wrong == []


def test_giving_away_the_answer_spoils_the_run(make_holly):
    # A card about recall: the user must ask, not say "lasagne" before he does.
    lm = FakeLm(["Lasagne, apparently."],
                side=sim(line("What did Jo and I cook yesterday?"), line("Oh yes, the lasagne!"),
                         line("Was it lasagne?")))
    run = asyncio.run(su.talk(make_holly(lm), card(checks=["says lasagne"], secret="lasagne"), lm, "m"))
    assert run.ending == "done" and len(run.turns) == 3 and run.wrong == []  # he said it first: fine after
    lm = FakeLm([], side=sim(line("Was it lasagne we made?")))
    run = asyncio.run(su.talk(make_holly(lm), card(checks=["says lasagne"], secret="lasagne"), lm, "m"))
    assert run.ending == "sim fault" and "lasagne" in run.why and run.turns == []


def test_a_card_with_spotify_gets_the_stand_in(make_holly):
    lm = FakeLm([[("spotify", {"action": "play", "query": "Talking Heads"})], "Talking Heads. Bold."],
                side=sim(line("Put some Talking Heads on."), line("", "done")))
    holly = make_holly(lm)
    run = asyncio.run(su.talk(holly, card(checks=["called spotify action=play", "music playing"], spotify=True),
                              lm, "m"))
    assert run.wrong == [] and holly.spotify.track == "Talking Heads"


# The evals -----------------------------------------------------------------------------------

def test_the_evals_run_the_cards_and_score_them(make_holly, monkeypatch, tmp_path):
    lm = FakeLm([SET, "Ten minutes.", "Evening."],
                side=sim(line("Pasta timer, ten minutes."), line("", "done"), line("Hello?"), line("", "give_up")))
    monkeypatch.setattr(scenarios, "quiet_holly", lambda model, tmp, raw=False: make_holly(lm))
    monkeypatch.setattr(su, "CARDS", [card()])
    rows = asyncio.run(evals.run_sim("gemma", "small/model", lm, runs=2))
    assert [(r["run"], r["ending"], r["wrong"]) for r in rows] == [
        (1, "done", []), (2, "gave up", ["not met: called timer action=set", "the crew gave up"])]
    s = su.scores(rows + [dict(rows[0], ending="sim fault", wrong=[], run=3)])
    assert (s["passed"], s["runs"], s["sim_faults"], s["by_name"]["test"]) == (1, 2, 1, (1, 2))
    assert s["endings"]["done"] == 1 and s["endings"]["gave up"] == 1 and s["done_but_failed"] == 0
    # The scorecard: its summary line and its section.
    monkeypatch.setattr(evals, "RUNS", tmp_path)
    scorecard = dict(model="gemma", judges=[], label="sim", commit="abc", when="2026-12-01T20:00", session=False,
                     persona={}, scenarios={}, sim_user="small/model", sim=s, sim_runs=rows, repeated=[])
    assert any("Goal cards met" in x and "1 of 2" in x for x in evals.summary(scorecard))
    md = evals.write(scorecard).with_suffix(".md").read_text(encoding="utf-8")
    assert "## A simulated crew member" in md and "| test | 1 of 2 |" in md and "the crew gave up" in md
    assert "-" in evals.compare()  # an old-style row: nothing it needs is missing


def test_sim_wants_a_model_named(cfg, monkeypatch, capsys):
    import dataclasses

    monkeypatch.setattr(scenarios, "holly_running", lambda: [])
    unnamed = dataclasses.replace(cfg, evals=dataclasses.replace(cfg.evals, sim_user_model=""))
    monkeypatch.setattr(evals, "load_config", lambda: unnamed)
    assert evals.main(["--only", "sim"]) == 1  # and never reaches LM Studio
    assert "sim_user_model" in capsys.readouterr().out
