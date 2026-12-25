"""Fits the simulated reader on MIND-large and writes the world the loop runs in.

- **Fitted** on every candidate shown on the training week's days before its last (the splits' `fit`),
  **calibrated** by isotonic regression on the last day, and **checked** on the validation day, which
  neither step sees. The rates by category and subcategory come from the fitting days alone.
- **The world**: each labelled day's stories, the story table, and the histories of the training
  week's readers who have one. It stays in the data directory, as everything from MIND does.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lede.data.splits import split_mind
from lede.eval.metrics import bootstrap_users, per_impression
from lede.models.prepare import Mind, scored
from lede.models.stories import candidate_rows
from lede.sim.loop import World
from lede.sim.reader import F32, I32, ClickModel, Interests, StoryTable, calibration_error, features

PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "max_depth": 6,
    "eta": 0.1,
    "min_child_weight": 100,
    "max_bin": 128,
    "seed": 0,
}
TREES = 200
PRIOR = 100.0  # candidates' worth of the overall rate added to each category's and subcategory's


def rates(code: I32, label: NDArray[np.int8], size: int) -> F32:
    n = np.bincount(code, minlength=size)
    c = np.bincount(code, weights=label.astype(np.float64), minlength=size)
    smoothed = (c + PRIOR * float(label.mean())) / (n + PRIOR)
    return np.array(smoothed, dtype=np.float32)


def story_table(m: Mind, text: F32, fit: pd.DataFrame) -> StoryTable:
    s = m.stories
    story, label = fit["story"].to_numpy(), fit["label"].to_numpy(np.int8)

    def words(x: pd.Series) -> F32:
        n: F32 = np.array([len(v.split()) for v in x], dtype=np.float32)
        return n

    return StoryTable(
        category=s.category,
        subcategory=s.subcategory,
        vectors=text,
        title_words=words(s.title),
        abstract_words=words(s.abstract),
        category_rate=rates(s.category[story], label, int(s.category.max()) + 1),
        subcategory_rate=rates(s.subcategory[story], label, int(s.subcategory.max()) + 1),
    )


def pair_features(rows: pd.DataFrame, histories: I32, t: StoryTable, chunk: int = 20_000) -> F32:
    """The reader's features for every candidate row, by the loop's own code, a block of readers at a
    time."""
    user, story = rows["user"].to_numpy(np.int64), rows["story"].to_numpy(np.int64)
    readers, at = np.unique(user, return_inverse=True)
    order = np.argsort(at, kind="stable")
    edges = np.searchsorted(at[order], np.arange(0, len(readers) + chunk, chunk))
    out = np.empty((len(rows), 10), np.float32)
    for i, (a, b) in enumerate(pairwise(edges)):
        j = order[a:b]
        x = Interests.from_histories(histories[readers[i * chunk : (i + 1) * chunk]], t)
        out[j] = features(x, at[j] - i * chunk, story[j], t)
    return out


def fit_reader(
    m: Mind, text: F32, log: Callable[[str], None] = print
) -> tuple[ClickModel, StoryTable, dict[str, Any]]:
    import xgboost as xgb
    from sklearn.isotonic import IsotonicRegression

    sp = split_mind(m.train, m.dev)
    t0 = time.time()
    fit = candidate_rows(sp.fit, m.stories, m.histories)
    t = story_table(m, text, fit)
    x, y = pair_features(fit, m.histories.rows, t), fit["label"].to_numpy(np.int8)
    del fit
    log(f"reader: {len(y):,} candidates, {int(y.sum()):,} clicks, {time.time() - t0:.0f} s")
    data = xgb.QuantileDMatrix(x, y, max_bin=PARAMS["max_bin"])
    booster = xgb.train(PARAMS, data, TREES)
    n_fit, clicks_fit = len(y), int(y.sum())
    del data, x, y
    tune = candidate_rows(sp.tune, m.stories, m.histories)
    raw = booster.inplace_predict(pair_features(tune, m.histories.rows, t))
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw, tune["label"].to_numpy(np.float64))
    model = ClickModel(
        booster,
        np.asarray(iso.X_thresholds_, np.float64),
        np.asarray(iso.y_thresholds_, np.float64),
    )
    del tune, raw
    log(f"reader: fitted and calibrated, {time.time() - t0:.0f} s")
    test = candidate_rows(m.dev, m.stories, m.histories)
    p, label = model(pair_features(test, m.histories.rows, t)), test["label"].to_numpy(np.int8)
    frame = scored(test, p)
    per = per_impression(frame, ["auc", "ndcg@10"]).values
    record: dict[str, Any] = {
        "fitted_on": {"candidates": n_fit, "clicks": clicks_fit},
        "trees": TREES,
        "importance_gain": booster.get_score(importance_type="total_gain"),
        "validation_day": {
            "candidates": len(label),
            "logged_rate": float(label.mean()),
            "predicted_rate": float(p.mean()),
            **{k: vars(bootstrap_users(per[k], frame.user_ids, 1000)) for k in ("auc", "ndcg@10")},
            "by_category": calibration_error(p, label, t.category[test["story"].to_numpy()]),
            "by_tenth": calibration_error(p, label, _tenths(p)),
        },
        "categories": m.stories.categories.tolist(),
    }
    return model, t, record


def _tenths(p: NDArray[np.float64]) -> I32:
    edges = np.quantile(p, np.linspace(0.1, 0.9, 9))
    return np.asarray(np.searchsorted(edges, p, side="right"), dtype=np.int32)


def pools(b: pd.DataFrame, m: Mind) -> list[NDArray[np.int64]]:
    """The distinct stories shown on each calendar day, in date order."""
    out = []
    for _, day in b.groupby(b["time"].dt.normalize(), sort=True):
        ids = pd.Series(
            sorted({c.rsplit("-", 1)[0] for r in day["impressions"] for c in r.split()})
        )
        out.append(np.unique(m.stories.index(ids)).astype(np.int64))
    return out


def world(m: Mind, t: StoryTable) -> World:
    train = np.unique(m.histories.index(pd.Series(m.train["user_id"].unique())))
    rows = m.histories.rows[train]
    both = pd.concat([m.train[["time", "impressions"]], m.dev[["time", "impressions"]]])
    return World(t, pools(both, m), rows[(rows > 0).any(axis=1)])


def save(w: World, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {f"table_{k}": v for k, v in vars(w.table).items()}
    arrays |= {f"pool_{i}": p for i, p in enumerate(w.pools)}
    np.savez(folder / "world.npz", histories=w.histories, **arrays)


def load(folder: Path) -> World:
    with np.load(folder / "world.npz") as f:
        t = StoryTable(**{k[6:]: f[k] for k in f.files if k.startswith("table_")})
        days = sum(k.startswith("pool_") for k in f.files)
        return World(t, [f[f"pool_{i}"] for i in range(days)], f["histories"])
