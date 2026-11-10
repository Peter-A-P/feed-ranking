"""The two-tower's runs: four configurations chosen between on the tuning day, then the chosen
one trained on the whole training week with three seeds and scored on the validation day once.

- **Tuning.** Each configuration (temperature 0.05 or 0.1, with or without the log-frequency
  correction) is trained with seed 0 on the training week's days before its last, for up to
  five epochs, and the last day's impressions are scored after each epoch. The configuration
  and epoch count with the highest mean nDCG@10 there are chosen. The validation day is not
  read until the choice is made.
- **Final.** The chosen configuration, for the chosen number of epochs, on the whole week, seeds
  0, 1 and 2. Each seed's validation-day scores go to the common format for `lede rank
  external`; seed 0's story vectors and readers go to the retrieval table and, in week 3, to the
  index benchmark. Seed 0 is named in advance as the one the index and the gate use.

The configurations, the seeds and the rule are fixed here before any of them runs.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lede.data.splits import split_mind
from lede.eval import retrieval as rt
from lede.eval.metrics import Interval, bootstrap_users, per_impression
from lede.models import twotower as tt
from lede.models.prepare import Mind, scored, work_dir, write_scores
from lede.models.stories import candidate_rows

CONFIGS = tuple(tt.TowerConfig(temperature=t, logq=q) for q in (True, False) for t in (0.05, 0.1))
SEEDS = (0, 1, 2)
TUNE_METRIC = "ndcg@10"


def _name(cfg: tt.TowerConfig) -> str:
    return f"t{cfg.temperature}-{'logq' if cfg.logq else 'nologq'}"


def _model(m: Mind, text: np.ndarray, cfg: tt.TowerConfig, seed: int) -> Any:
    return tt.build(text, m.stories.category, m.stories.subcategory, m.histories.rows, cfg, seed)


def _score_rows(model: Any, rows: pd.DataFrame, n_stories: int) -> np.ndarray:
    users, inverse = np.unique(rows["user"].to_numpy(np.int32), return_inverse=True)
    u = tt.user_vectors(model, users)
    v = tt.story_vectors(model, n_stories)
    return tt.pair_scores(u, inverse.astype(np.int64), v, rows["story"].to_numpy(np.int64))


def tune(m: Mind, text: np.ndarray, log: Callable[[str], None] = print) -> dict[str, Any]:
    sp = split_mind(m.train, m.dev)
    fit = candidate_rows(sp.fit, m.stories, m.histories, clicks_only=True)
    day = candidate_rows(sp.tune, m.stories, m.histories)
    frame = scored(day)
    users = fit["user"].to_numpy(np.int32)
    pos = fit["story"].to_numpy(np.int32)
    lq = tt.log_q(pos, len(m.stories))
    runs: dict[str, Any] = {}
    for cfg in CONFIGS:
        model = _model(m, text, cfg, seed=0)

        def after(epoch: int, model: Any = model) -> dict[str, float]:
            s = _score_rows(model, day, len(m.stories))
            v = per_impression(replace(frame, scores=s), [TUNE_METRIC]).values[TUNE_METRIC]
            return {f"tuning_day_{TUNE_METRIC}": float(np.nanmean(v))}

        runs[_name(cfg)] = {
            "config": tt.config_record(cfg),
            "epochs": tt.train(model, users, pos, lq, cfg, seed=0, after_epoch=after, log=log),
        }
    best = max(
        ((k, e) for k, r in runs.items() for e in r["epochs"]),
        key=lambda ke: ke[1][f"tuning_day_{TUNE_METRIC}"],
    )
    return {
        "fit_clicks": len(fit),
        "tuning_day_impressions": len(frame),
        "configurations": runs,
        "chosen": {
            "configuration": best[0],
            "epochs": int(best[1]["epoch"]),
            f"tuning_day_{TUNE_METRIC}": best[1][f"tuning_day_{TUNE_METRIC}"],
            "rule": f"highest mean {TUNE_METRIC} on the tuning day over configurations and epochs",
        },
    }


def chosen_config(tuning: dict[str, Any]) -> tt.TowerConfig:
    c = tuning["chosen"]
    cfg = tuning["configurations"][c["configuration"]]["config"]
    return replace(tt.TowerConfig(**cfg), epochs=int(c["epochs"]))


def _interval(i: Interval) -> dict[str, float | int]:
    return {
        "point": i.point,
        "low": i.low,
        "high": i.high,
        "n_impressions": i.n_impressions,
        "n_users": i.n_users,
        "n_boot": i.n_boot,
    }


def retrieval(model: Any, rows: pd.DataFrame, n_stories: int, n_boot: int = 1000) -> dict[str, Any]:
    """Recall at 50, 100 and 200 over the day's pool, exact and through FAISS HNSW."""
    v = tt.story_vectors(model, n_stories)
    pool_ids = np.unique(rows["story"].to_numpy(np.int64))
    pool = v[pool_ids]
    readers, reader_of_row = np.unique(rows["user"].to_numpy(np.int32), return_inverse=True)
    u = tt.user_vectors(model, readers)
    imp_of_row = rows["r"].to_numpy(np.int64)
    first = rows.drop_duplicates("r")
    imp_user = first["user"].to_numpy(np.int64)
    n_imp = len(first)
    click = rows["label"].to_numpy() == 1
    clicks = rt.Clicks(
        impression=np.searchsorted(first["r"].to_numpy(np.int64), imp_of_row[click]),
        reader=reader_of_row[click].astype(np.int64),
        pool_row=np.searchsorted(pool_ids, rows["story"].to_numpy(np.int64)[click]),
        n_impressions=n_imp,
    )
    ranks = rt.exact_ranks(u, pool, clicks)
    kmax = max(rt.KS)
    neigh, params = rt.faiss_hnsw(pool, u, kmax)
    out: dict[str, Any] = {
        "pool_stories": len(pool_ids),
        "readers": len(readers),
        "clicks": len(ranks),
        "index": params,
        "recall": {},
    }
    for k in rt.KS:
        exact = rt.per_impression(ranks < k, clicks)
        approx = rt.per_impression(rt.found_in(neigh, clicks, k), clicks)
        out["recall"][str(k)] = {
            "exact": _interval(bootstrap_users(exact, imp_user, n_boot)),
            "hnsw": _interval(bootstrap_users(approx, imp_user, n_boot)),
            "lost_to_the_index": _interval(bootstrap_users(exact - approx, imp_user, n_boot)),
        }
    return out


def final(
    m: Mind,
    text: np.ndarray,
    tuning: dict[str, Any],
    results: Path,
    seeds: tuple[int, ...] = SEEDS,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    cfg = chosen_config(tuning)
    week = candidate_rows(m.train, m.stories, m.histories, clicks_only=True)
    test = candidate_rows(m.dev, m.stories, m.histories)
    users = week["user"].to_numpy(np.int32)
    pos = week["story"].to_numpy(np.int32)
    lq = tt.log_q(pos, len(m.stories))
    out_dir = work_dir(m.size) / "twotower"
    record: dict[str, Any] = {
        "config": tt.config_record(cfg),
        "week_clicks": len(week),
        "seeds": {},
    }
    for seed in seeds:
        t0 = time.time()
        model = _model(m, text, cfg, seed)
        epochs = tt.train(model, users, pos, lq, cfg, seed=seed, log=log)
        s = _score_rows(model, test, len(m.stories))
        write_scores(out_dir / f"seed{seed}" / "scores.parquet", test, s)
        record["seeds"][str(seed)] = {"epochs": epochs, "seconds": time.time() - t0}
        if seed == seeds[0]:
            np.save(out_dir / "story_vectors.npy", tt.story_vectors(model, len(m.stories)))
            model.save_weights(str(out_dir / "seed0.weights.h5"))
            ret = retrieval(model, test, len(m.stories))
            ret["seed"] = seed
            (results / f"retrieval-mind-{m.size}.json").write_text(
                json.dumps(ret, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
            log(f"retrieval: {json.dumps(ret['recall'])}")
    return record
