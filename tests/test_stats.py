import json

import pytest

from app import evals, stats
from app.config import ROOT


def test_wilson_hand_checked():
    assert stats.wilson(0, 10)[1] == pytest.approx(0.278, abs=0.001)
    lo, hi = stats.wilson(5, 10)
    assert (lo, hi) == (pytest.approx(0.237, abs=0.001), pytest.approx(0.763, abs=0.001))
    assert stats.wilson(2, 2)[0] == pytest.approx(0.342, abs=0.001)
    assert stats.wilson(0, 0) == (0.0, 1.0)


def test_pass_hat_k():
    assert stats.pass_hat_k(2, 3, 2) == pytest.approx(1 / 3)
    assert stats.pass_hat_k(3, 3, 3) == 1
    assert stats.pass_hat_k(1, 3, 2) == 0
    assert stats.pass_hat_k(1, 1, 2) is None  # too few runs
    assert stats.pass_k({"a": (2, 3), "b": (3, 3), "c": (1, 1)}, 2) == pytest.approx((1 / 3 + 1) / 2)


def test_sign_test():
    assert stats.sign_test(0, 0) == 1
    assert stats.sign_test(5, 0) == pytest.approx(2 / 32)
    assert stats.sign_test(3, 3) == 1


def test_interval_over_scenarios_is_steady_and_inside():
    counts = {"a": (2, 2), "b": (1, 2), "c": (0, 2), "d": (2, 2)}
    lo, hi = stats.over_scenarios(counts)
    assert 0 <= lo <= 0.625 <= hi <= 1
    assert stats.over_scenarios(counts) == (lo, hi)  # seeded


def rows(name, results, extra_from=None):
    return [dict(name=name, run=i + 1, wrong=[] if ok else ["x"], turns=[],
                 **({"extra": True} if extra_from is not None and i >= extra_from else {}))
            for i, ok in enumerate(results)]


def test_extra_runs_stay_out_of_the_headline():
    s = evals.scenario_scores(rows("flaky", [True, False, True, False, False], extra_from=2) + rows("fine", [True, True]))
    assert (s["passed"], s["runs"]) == (3, 4)
    assert s["by_name"]["flaky"] == (1, 2)
    assert s["all_by_name"]["flaky"] == (2, 5)
    assert s["split"] == ["flaky"]
    assert s["pass_k"][2] == pytest.approx(0.5)  # flaky 0, fine 1


def test_paired_by_name_with_warnings():
    before = dict(model="m", web="canned", scenarios=dict(by_name={"a": [1, 2], "b": [2, 2], "gone": [0, 2]}))
    after = dict(model="m2", web="canned", scenarios=dict(by_name={"a": [2, 2], "b": [2, 2], "new": [2, 2]}))
    r = stats.paired(before, after)
    assert [x["name"] for x in r["better"]] == ["a"] and not r["worse"] and r["same"] == 1
    assert r["unpaired"] == ["gone", "new"]
    assert any("model" in w for w in r["warnings"])
    assert "a: 1/2 -> 2/2" in stats.paired_text(before, after)


def test_new_card_round_trips_through_json(tmp_path):
    s = evals.scenario_scores(rows("flaky", [True, False, True], extra_from=2))
    card = json.loads(json.dumps(dict(model="m", judges=[], commit="x", persona={}, scenarios=s, repeated=[],
                                      scenario_runs=[], label="")))
    line = next(x for x in evals.summary(card) if x.startswith("Scenarios"))
    assert "pass^2 0.00" in line and "split: 1 (flaky)" in line
    evals.write(card, tmp_path / "card")
    assert "2 of 3" in (tmp_path / "card.md").read_text(encoding="utf-8")


def test_split_scenarios_get_extra_runs(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from app import scenarios

    plan = {"steady": iter([True] * 9), "flaky": iter([True, False, False, True, True, True])}
    monkeypatch.setattr(scenarios, "SCENARIOS", [SimpleNamespace(name=n, records=False) for n in plan])
    monkeypatch.setattr(scenarios, "quiet_holly", lambda *a, **k: SimpleNamespace(nets={}, records=None))
    monkeypatch.setattr(scenarios, "seed", lambda h: None)

    async def fake_run(holly, sc):
        ok = next(plan[sc.name])
        return [SimpleNamespace(said="", reply="r", tools=[], told=[])], [] if ok else ["no"]

    monkeypatch.setattr(scenarios, "run", fake_run)
    out = asyncio.run(evals.run_scenarios(None, 2, more_if_split=3))
    assert [r["name"] for r in out].count("steady") == 2
    flaky = [r for r in out if r["name"] == "flaky"]
    assert len(flaky) == 5 and [bool(r.get("extra")) for r in flaky] == [False, False, True, True, True]
    # One run alone never tops up: it can't split.
    single = asyncio.run(evals.run_scenarios(None, 1, more_if_split=3))
    assert len(single) == 2


@pytest.mark.parametrize("card", sorted((ROOT / "runs").glob("evals-*.json"))[-3:] or [None])
def test_old_scorecards_still_read(card, tmp_path):
    """Cards saved before the intervals (no new keys) still summarise and write."""
    if card is None:
        pytest.skip("no saved scorecards")
    c = json.loads(card.read_text(encoding="utf-8"))
    evals.summary(c)
    evals.write(c, tmp_path / "card")
