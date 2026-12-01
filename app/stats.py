"""How sure a pass rate is: Wilson intervals, pass^k, and before/after by scenario.

A scenario's runs aren't independent of each other (same lines, same seed memories), so a
rate pooled over scenario x run looks surer than it is. Intervals here are per scenario
(Wilson), and the overall one is resampled over scenarios, not runs.

pass^k (from tau-bench): the chance that all k runs of a scenario pass, estimated without
bias from c passes in n runs as C(c, k) / C(n, k), then averaged over scenarios. A scenario
that passes 2 of 3 has pass^1 0.67 and pass^2 0.33: the crew hears it right twice running a
third of the time."""

from __future__ import annotations

import math
import random

Z95 = 1.96


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """The Wilson score interval for k passes in n runs (0, 1 when nothing ran)."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def pass_hat_k(c: int, n: int, k: int) -> float | None:
    """The chance k runs all pass, from c passes in n runs; None if fewer than k ran."""
    if k < 1 or n < k:
        return None
    return math.comb(c, k) / math.comb(n, k)


def pass_k(counts: dict[str, tuple[int, int]], k: int) -> float | None:
    """pass^k averaged over scenarios with at least k runs."""
    each = [v for c, n in counts.values() if (v := pass_hat_k(c, n, k)) is not None]
    return sum(each) / len(each) if each else None


def over_scenarios(counts: dict[str, tuple[int, int]], resamples: int = 2000, seed: int = 0) -> tuple[float, float]:
    """A 95% interval for the mean pass rate, resampling scenarios (each its own rate)."""
    rates = [c / n for c, n in counts.values() if n]
    if not rates:
        return 0.0, 1.0
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(rates) for _ in rates) / len(rates) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def split(counts: dict[str, tuple[int, int]]) -> list[str]:
    """The scenarios that passed some runs and failed others."""
    return [name for name, (c, n) in counts.items() if 0 < c < n]


def sign_test(better: int, worse: int) -> float:
    """Two-sided exact sign test: the chance of a split this lopsided or more if nothing changed."""
    n = better + worse
    if not n:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def counts_of(card_scenarios: dict) -> dict[str, tuple[int, int]]:
    """A scorecard's per-scenario counts over its planned runs (not a split one's extras, so
    a card with top-ups and one without compare like for like)."""
    return {k: tuple(v) for k, v in (card_scenarios.get("by_name") or {}).items()}


def paired(before: dict, after: dict) -> dict:
    """Two scorecards' scenarios compared by name: which moved, and how likely by chance.

    Paired by scenario, not by run: run 1 before and run 1 after are separate samples."""
    b, a = counts_of(before.get("scenarios") or {}), counts_of(after.get("scenarios") or {})
    rows = []
    for name in [n for n in b if n in a]:
        (cb, nb), (ca, na) = b[name], a[name]
        if nb and na:
            rows.append(dict(name=name, before=(cb, nb), after=(ca, na), change=ca / na - cb / nb))
    better = [r for r in rows if r["change"] > 0]
    worse = [r for r in rows if r["change"] < 0]
    warn = [f"{what} differs: {before.get(key)!r} vs {after.get(key)!r}"
            for what, key in (("model", "model"), ("web", "web"), ("raw", "raw"), ("LM Studio runtime", "runtime"),
                              ("settings changed (--set)", "settings"))
            if (before.get(key) or None) != (after.get(key) or None)
            and (key != "runtime" or (before.get(key) and after.get(key)))]
    only = sorted(set(b) ^ set(a))
    return dict(rows=rows, better=better, worse=worse, same=len(rows) - len(better) - len(worse),
                p=sign_test(len(better), len(worse)), warnings=warn, unpaired=only)


def paired_text(before: dict, after: dict) -> str:
    """paired(), to read."""
    r = paired(before, after)
    out = [f"Before: {before.get('label') or before.get('model')} ({before.get('commit')}, {before.get('when', '')[:16]})",
           f"After:  {after.get('label') or after.get('model')} ({after.get('commit')}, {after.get('when', '')[:16]})"]
    out += [f"WARNING: {w}" for w in r["warnings"]]
    for title, rows in (("Better", r["better"]), ("Worse", r["worse"])):
        out.append(f"{title}: {len(rows)}")
        out += [f"  {x['name']}: {x['before'][0]}/{x['before'][1]} -> {x['after'][0]}/{x['after'][1]}"
                for x in sorted(rows, key=lambda x: -abs(x["change"]))]
    out.append(f"Unchanged: {r['same']}. Sign test over the {len(r['better']) + len(r['worse'])} that moved: "
               f"p = {r['p']:.2f}" + (" (could well be chance)" if r["p"] > 0.05 else ""))
    if r["unpaired"]:
        out.append(f"In one card only, left out: {', '.join(r['unpaired'])}")
    return "\n".join(out)
