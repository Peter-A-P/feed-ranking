"""Tune the baselines on the tuning day, then score the validation day once.

Each hyperparameter is chosen by mean nDCG@10 on the tuning day, with the window ending at that
day; the validation day is then scored with the window ending at it, and the choice is not
revisited. The record written to `manifests/results/` holds metrics, intervals and the choices,
never a story or a user.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from lede.data.splits import split_mind
from lede.eval.metrics import Interval, Scored, evaluate, paired_delta, per_impression
from lede.models.baselines import (
    HALF_LIVES_H,
    SMOOTHING,
    Candidates,
    Window,
    candidates,
    category_tables,
    history_categories,
    popularity,
    recency,
    score_category,
    score_popularity,
)

RANKERS = ("popularity", "recency", "category")
TUNE_METRIC = "ndcg@10"


@dataclass(frozen=True)
class BaselineRun:
    choices: dict[str, Any]
    tuning: dict[str, dict[str, float]]
    test: dict[str, Scored]
    candidates: Candidates


def _mean(s: Scored, metric: str = TUNE_METRIC) -> float:
    return float(np.nanmean(per_impression(s, [metric]).values[metric]))


def _scores(
    c: Candidates, w: Window, frame: pd.DataFrame, category: pd.Series, h: float, a: float
) -> dict[str, np.ndarray]:
    ctr, share = category_tables(w, category)
    return {
        "popularity": score_popularity(c, popularity(w)),
        "recency": score_popularity(c, recency(w, h)),
        "category": score_category(c, ctr, share, history_categories(frame, category), a),
    }


def run(train: pd.DataFrame, dev: pd.DataFrame, category: pd.Series) -> BaselineRun:
    sp = split_mind(train, dev)
    w_fit = Window.from_behaviours(sp.fit, sp.tune_start)
    c_tune = candidates(sp.tune, category)
    tuning_h = {
        str(h): _mean(c_tune.with_scores(score_popularity(c_tune, recency(w_fit, h))))
        for h in HALF_LIVES_H
    }
    ctr, share = category_tables(w_fit, category)
    hist_tune = history_categories(sp.tune, category)
    tuning_a = {
        str(a): _mean(c_tune.with_scores(score_category(c_tune, ctr, share, hist_tune, a)))
        for a in SMOOTHING
    }
    h = float(max(tuning_h, key=lambda k: tuning_h[k]))
    a = float(max(tuning_a, key=lambda k: tuning_a[k]))
    del w_fit, c_tune, hist_tune, sp  # MIND-large holds both windows only if this is kept

    w_all = Window.from_behaviours(train, dev["time"].min())
    c_test = candidates(dev, category)
    test = {
        k: c_test.with_scores(v) for k, v in _scores(c_test, w_all, dev, category, h, a).items()
    }
    return BaselineRun(
        choices={"recency_half_life_h": h, "category_smoothing": a, "chosen_by": TUNE_METRIC},
        tuning={"recency_half_life_h": tuning_h, "category_smoothing": tuning_a},
        test=test,
        candidates=c_test,
    )


def _interval(i: Interval) -> dict[str, float | int]:
    return {
        "point": i.point,
        "low": i.low,
        "high": i.high,
        "n_impressions": i.n_impressions,
        "n_users": i.n_users,
        "n_boot": i.n_boot,
    }


def summarise(r: BaselineRun, n_boot: int = 1000) -> dict[str, Any]:
    out: dict[str, Any] = {"choices": r.choices, "tuning_day": r.tuning, "rankers": {}}
    for name, s in r.test.items():
        metrics, skipped = evaluate(s, n_boot=n_boot)
        entry: dict[str, Any] = {m: _interval(v) for m, v in metrics.items()}
        entry["skipped_impressions"] = skipped
        entry["tied_candidates_fraction"] = tied_fraction(s)
        if name != "popularity":
            d = paired_delta(r.test["popularity"], s, TUNE_METRIC, n_boot=n_boot)
            entry[f"delta_{TUNE_METRIC}_vs_popularity"] = _interval(d)
        out["rankers"][name] = entry
    return out


def tied_fraction(s: Scored) -> float:
    """Share of candidates whose score equals another candidate's in the same impression."""
    sizes = np.diff(s.offsets)
    imp = np.repeat(np.arange(len(s)), sizes)
    frame = pd.DataFrame({"imp": imp, "score": s.scores})
    dup = frame.duplicated(["imp", "score"], keep=False)
    return float(dup.mean())
