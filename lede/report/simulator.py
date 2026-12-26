"""The collapse table and the nine-variant check, from `simulator-runs.json`.

A condition differs from naive retraining in one variant when the 95 percent interval of the paired
difference over seeds leaves out zero. "In all nine" means it does so in the same direction in
every variant. The interval is Student's t over the seeds, which with three is wide, as it should be.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from statistics import mean, stdev
from typing import Any

from lede.sim.collapse import rounds_to_collapse
from lede.sim.conditions import ALPHAS, CENTRE, CONDITIONS, ETAS

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}  # by degrees of freedom
Key = tuple[str, float, float]
Runs = dict[Key, dict[int, list[dict[str, Any]]]]
VARIANTS = tuple((e, a) for e in ETAS for a in ALPHAS)


def group(data: Mapping[str, Any]) -> Runs:
    out: Runs = {}
    for r in data["runs"]:
        out.setdefault((r["condition"], r["eta"], r["alpha"]), {})[r["seed"]] = r["rounds"]
    return out


def interval(values: list[float]) -> dict[str, float]:
    m = mean(values)
    if len(values) < 2:
        return {"point": m, "low": float("nan"), "high": float("nan")}
    half = T95[len(values) - 1] * stdev(values) / len(values) ** 0.5
    return {"point": m, "low": m - half, "high": m + half}


def last(rounds: list[dict[str, Any]]) -> float:
    return float(rounds[-1]["entropy"])


def last_model(rounds: list[dict[str, Any]]) -> float:
    return float(rounds[-1]["model"]["entropy"])


def coverage(rounds: list[dict[str, Any]]) -> float:
    return float(rounds[-1]["coverage"])


def total_clicks(rounds: list[dict[str, Any]]) -> float:
    """Clicks after the first retraining; round zero is the same feed in every condition but the
    ones that change the list."""
    return float(sum(r["clicks"] for r in rounds[1:]))


def over_seeds(
    runs: Runs, key: Key, f: Callable[[list[dict[str, Any]]], float]
) -> dict[str, float] | None:
    seeds = runs.get(key)
    return interval([f(seeds[s]) for s in sorted(seeds)]) if seeds else None


def collapse_rounds(runs: Runs, key: Key, of_model: bool = False) -> list[int | None]:
    return [
        rounds_to_collapse([(r["model"] if of_model else r)["entropy"] for r in rounds])
        for _, rounds in sorted(runs.get(key, {}).items())
    ]


def against_naive(
    runs: Runs, condition: str, f: Callable[[list[dict[str, Any]]], float], eta: float, alpha: float
) -> dict[str, float] | None:
    """Condition minus naive, paired by seed."""
    a, b = runs.get((condition, eta, alpha), {}), runs.get(("naive", eta, alpha), {})
    both = sorted(set(a) & set(b))
    return interval([f(a[s]) - f(b[s]) for s in both]) if len(both) > 1 else None


def signs(runs: Runs, condition: str, f: Callable[[list[dict[str, Any]]], float]) -> list[int]:
    """For each variant: 1 above naive, -1 below, 0 neither or not run."""
    out = []
    for eta, alpha in VARIANTS:
        d = against_naive(runs, condition, f, eta, alpha)
        out.append(0 if d is None else 1 if d["low"] > 0 else -1 if d["high"] < 0 else 0)
    return out


def verdict(s: list[int]) -> str:
    if len(set(s)) == 1 and s[0]:
        return f"{'more' if s[0] > 0 else 'less'} in all nine"
    parts = [(s.count(1), "more"), (s.count(-1), "less"), (s.count(0), "neither")]
    return "no: " + ", ".join(f"{word} in {n}" for n, word in parts if n)


def _rounds(found: list[int | None]) -> str:
    return ", ".join("more than 30" if r is None else str(r) for r in found)


def rows(data: Mapping[str, Any] | None, show: Callable[..., str]) -> list[list[str]]:
    """The README's table at the centre variant. `show` prints a point with its interval."""
    if data is None:
        return [[c.label, *[""] * 8] for c in CONDITIONS]
    runs = group(data)
    out = []
    for c in CONDITIONS:
        key = (c.name, *CENTRE)
        found = collapse_rounds(runs, key)
        clicks = over_seeds(runs, key, total_clicks)
        out.append(
            [
                c.label,
                _rounds(found) if len({*found}) > 1 else _rounds(found[:1]),
                show(over_seeds(runs, key, lambda r: float(r[0]["entropy"])), 2),
                show(over_seeds(runs, key, last), 2),
                show(over_seeds(runs, key, last_model), 2),
                show(over_seeds(runs, key, coverage), 3),
                "" if clicks is None else "{point:,.0f} [{low:,.0f}, {high:,.0f}]".format(**clicks),
                *(
                    "baseline" if c.name == "naive" else verdict(signs(runs, c.name, f))
                    for f in (last, coverage)
                ),
            ]
        )
    return out


HEAD = [
    "Condition",
    "Rounds to collapse",
    "Topic entropy, round 0",
    "Round 30",
    "Round 30, the model's own ten",
    "Share of stories shown, round 30",
    "Clicks, rounds 1 to 30",
    "Topic entropy against naive, nine reader variants",
    "Stories shown against naive, nine variants",
]
