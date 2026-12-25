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
from dataclasses import dataclass, replace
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


@dataclass(frozen=True)
class DayPool:
    """A day's stories, its readers and its clicks, as recall over the whole pool needs them."""

    stories: np.ndarray  # story ids, ascending; `clicks.pool_row` points here
    readers: np.ndarray  # user ids, ascending; `clicks.reader` points here
    impression_user: np.ndarray
    clicks: rt.Clicks


def day_pool(rows: pd.DataFrame) -> DayPool:
    pool_ids = np.unique(rows["story"].to_numpy(np.int64))
    readers, reader_of_row = np.unique(rows["user"].to_numpy(np.int32), return_inverse=True)
    first = rows.drop_duplicates("r")
    click = rows["label"].to_numpy() == 1
    clicks = rt.Clicks(
        impression=np.searchsorted(
            first["r"].to_numpy(np.int64), rows["r"].to_numpy(np.int64)[click]
        ),
        reader=reader_of_row[click].astype(np.int64),
        pool_row=np.searchsorted(pool_ids, rows["story"].to_numpy(np.int64)[click]),
        n_impressions=len(first),
    )
    return DayPool(pool_ids, readers, first["user"].to_numpy(np.int64), clicks)


def _recalls(ranks: np.ndarray, day: DayPool, n_boot: int) -> dict[str, Any]:
    return {
        str(k): _interval(
            bootstrap_users(rt.per_impression(ranks < k, day.clicks), day.impression_user, n_boot)
        )
        for k in rt.KS
    }


def popularity_ranks(day: DayPool, clicked: np.ndarray, n_stories: int) -> np.ndarray:
    """Each click's rank when everyone gets the same list, most clicked first. Ties are broken by
    a seeded draw: most of a day's stories have no earlier click, and a tie counted as a hit
    would put all of them in the first k."""
    n = np.bincount(clicked, minlength=n_stories)[day.stories]
    order = np.lexsort((np.random.default_rng(0).random(len(n)), -n))
    rank = np.empty(len(n), dtype=np.int64)
    rank[order] = np.arange(len(n))
    return np.asarray(rank[day.clicks.pool_row])


def tuning_recall(
    m: Mind,
    text: np.ndarray,
    tuning: dict[str, Any],
    n_boot: int = 1000,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Recall over the tuning day's pool for every configuration at its own best epoch, beside
    popularity and chance.

    Added after the validation-day tables were read (2026-12-25), to say whether choosing the
    configuration by nDCG inside an impression cost the retriever recall over the pool. It reads the
    tuning day only and changes no choice.
    """
    sp = split_mind(m.train, m.dev)
    fit = candidate_rows(sp.fit, m.stories, m.histories, clicks_only=True)
    day = day_pool(candidate_rows(sp.tune, m.stories, m.histories))
    users = fit["user"].to_numpy(np.int32)
    pos = fit["story"].to_numpy(np.int32)
    lq = tt.log_q(pos, len(m.stories))
    out: dict[str, Any] = {
        "day": "the training week's last day",
        "pool_stories": len(day.stories),
        "readers": len(day.readers),
        "chance": {str(k): k / len(day.stories) for k in rt.KS},
        "popularity": _recalls(popularity_ranks(day, pos, len(m.stories)), day, n_boot),
        "configurations": {},
    }
    for name, run in tuning["configurations"].items():
        best = max(run["epochs"], key=lambda e: e[f"tuning_day_{TUNE_METRIC}"])
        cfg = replace(tt.TowerConfig(**run["config"]), epochs=int(best["epoch"]))
        model = _model(m, text, cfg, seed=0)
        tt.train(model, users, pos, lq, cfg, seed=0, log=log)
        pool = tt.story_vectors(model, len(m.stories))[day.stories]
        ranks = rt.exact_ranks(tt.user_vectors(model, day.readers), pool, day.clicks)
        out["configurations"][name] = {
            "epochs": cfg.epochs,
            f"tuning_day_{TUNE_METRIC}": best[f"tuning_day_{TUNE_METRIC}"],
            "recall": _recalls(ranks, day, n_boot),
        }
        log(
            f"{name}: { ({k: round(v['point'], 4) for k, v in out['configurations'][name]['recall'].items()}) }"
        )
    return out


def retrieval(model: Any, rows: pd.DataFrame, n_stories: int, n_boot: int = 1000) -> dict[str, Any]:
    """Recall at 50, 100 and 200 over the day's pool, exact and through FAISS HNSW."""
    day = day_pool(rows)
    pool_ids, readers, clicks, imp_user = day.stories, day.readers, day.clicks, day.impression_user
    pool = tt.story_vectors(model, n_stories)[pool_ids]
    u = tt.user_vectors(model, readers)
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


def reader_vectors(m: Mind, text: np.ndarray, tuning: dict[str, Any], n: int = 10_000) -> int:
    """Vectors of a seeded sample of the validation day's readers from seed 0's saved weights, as the
    index benchmark's queries. Refused unless the weights give back the saved story vectors."""
    out_dir = work_dir(m.size) / "twotower"
    model = _model(m, text, chosen_config(tuning), seed=0)
    model.load_weights(str(out_dir / "seed0.weights.h5"))
    saved = np.load(out_dir / "story_vectors.npy")
    if not np.allclose(tt.story_vectors(model, len(m.stories)), saved, atol=1e-3):
        raise ValueError("seed 0's weights do not give the saved story vectors")
    readers = np.unique(candidate_rows(m.dev, m.stories, m.histories)["user"].to_numpy(np.int32))
    pick = np.sort(np.random.default_rng(0).choice(readers, min(n, len(readers)), replace=False))
    np.save(out_dir / "reader_vectors.npy", tt.user_vectors(model, pick))
    return len(pick)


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
