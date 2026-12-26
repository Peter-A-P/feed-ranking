"""The nine-variant rule: a direction counts only when every variant shows it."""

from __future__ import annotations

from typing import Any

import pytest

from lede.report import simulator as rs
from lede.sim.conditions import CONDITIONS


def _run(condition: str, eta: float, alpha: float, seed: int, end: float) -> dict[str, Any]:
    def one(r: int, e: float) -> dict[str, Any]:
        m = {"entropy": e, "coverage": 0.5}
        return {"round": r, "clicks": 100 + seed, "entropy_everyone": e, **m, "model": m}

    steps = [2.0 + (end - 2.0) * r / 30 for r in range(31)]
    rounds = [one(r, e) for r, e in enumerate(steps)]
    return {"condition": condition, "eta": eta, "alpha": alpha, "seed": seed, "rounds": rounds}


def _data(ends: dict[str, float], flip: bool = False) -> dict[str, Any]:
    runs = []
    for i, (eta, alpha) in enumerate(rs.VARIANTS):
        for name, end in ends.items():
            e = 0.2 if flip and i == 8 and name == "both" else end
            runs += [_run(name, eta, alpha, s, e + 0.001 * s * (name == "both")) for s in range(3)]
    return {"runs": runs}


def test_the_interval_is_students_t() -> None:
    i = rs.interval([1.0, 2.0, 3.0])
    assert i["high"] - i["point"] == pytest.approx(4.303 / 3**0.5, rel=1e-3)


def test_a_direction_needs_every_variant() -> None:
    ends = {"naive": 0.5, "both": 1.5}
    assert rs.signs(rs.group(_data(ends)), "both", rs.last) == [1] * 9
    flipped = rs.signs(rs.group(_data(ends, flip=True)), "both", rs.last)
    assert flipped == [1] * 8 + [-1]
    assert rs.verdict(flipped) == "no: more in 8, less in 1"
    assert rs.verdict([1] * 9) == "more in all nine"
    assert rs.verdict([0] * 9).startswith("no")


def test_a_missing_variant_is_not_a_yes() -> None:
    d = _data({"naive": 0.5, "both": 1.5})
    d["runs"] = [r for r in d["runs"] if (r["eta"], r["alpha"]) != rs.VARIANTS[0]]
    assert rs.verdict(rs.signs(rs.group(d), "both", rs.last)).startswith("no")


def test_the_table_reads_collapse_and_clicks() -> None:
    d = _data({c.name: 0.5 if c.name == "naive" else 1.5 for c in CONDITIONS})
    t = rs.rows(d, lambda v, n, sign=False: f"{v['point']:.{n}f}")
    assert t[0][:4] == ["Naive retraining", "21", "2.00", "0.50"]
    assert t[1][1] == "more than 30"
    assert t[0][7].startswith("3,030 [")
    assert t[0][8:] == ["baseline"] * 3
    assert all(len(r) == len(rs.HEAD) for r in t + rs.rows(None, str))


def test_exploration_is_judged_on_the_models_own_ten_as_well() -> None:
    d = _data({"naive": 0.5, "explore": 0.5})
    for r in d["runs"]:
        if r["condition"] == "explore":  # random slots show everything; the model picks as before
            r["rounds"][-1]["coverage"] = 0.95
    runs = rs.group(d)
    assert rs.verdict(rs.signs(runs, "explore", rs.coverage)) == "more in all nine"
    assert rs.signs(runs, "explore", rs.model_coverage) == [0] * 9


def test_the_change_since_round_zero_is_per_condition() -> None:
    runs = rs.group(_data({"naive": 0.5, "both": 2.5}))
    assert rs.since_zero(runs, "naive", lambda r: float(r["entropy"])) == [-1] * 9
    assert rs.since_zero(runs, "both", lambda r: float(r["entropy"])) == [1] * 9
    assert rs.since_zero(runs, "mmr", lambda r: float(r["entropy"])) == [0] * 9


def test_the_grid_has_a_row_a_variant_and_marks_what_differs() -> None:
    d = _data({c.name: 0.5 if c.name == "naive" else 1.5 for c in CONDITIONS})
    t = rs.grid(d, lambda v, n, sign=False: f"{v['point']:.{n}f}")
    head, body = t["sim-entropy"]
    assert len(body) == 9 and all(len(r) == len(head) for r in body)
    assert body[0][2:4] == ["0.50", "**1.50**"]
    assert t["sim-rounds"][1][0][2:4] == ["21", "more than 30"]
