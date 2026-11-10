"""The ranking table on the validation day (PLAN.md section 1): every ranker scored by the one
evaluator on the same candidates, with intervals over users and paired deltas on identical
impressions, plus the side files for the 03 gate.

The baselines are re-scored here with the choices their own run made on the tuning day (read
from `manifests/results/baselines-mind-<size>.json`, not re-chosen). Rankers made elsewhere
arrive in the common score format and are lined up by `external.line_up`, which refuses a file
that misses, repeats or adds a candidate. The two-tower's row is the mean over its three seeds
of each impression's metric, with each seed's own point beside it; its interval is over users,
not seeds. The gate and the index use seed 0, named in advance.

The gate's outcome per impression is whether a clicked story is in the first five: 03's gate
decides on one boolean per item, and nDCG is not one. Its bootstrap is over impressions, not
readers, so its interval is narrower than this table's; the table's paired deltas are the
numbers to read, and the gate's record is the decision on file.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lede.eval.metrics import Interval, Scored, bootstrap_users, check_paired, per_impression
from lede.models.baselines import Window, candidates
from lede.models.external import line_up
from lede.models.run_baselines import _scores, tied_fraction

METRICS = ["auc", "mrr", "ndcg@5", "ndcg@10"]
GATE_SUITE = "click_in_top5"
GATE_DELTA_POINTS = 1.0
GATE_COMPARISONS = (
    ("twotower-vs-popularity", "popularity", "twotower"),
    ("reranker-vs-twotower", "twotower", "reranker"),
)
COMPARISONS = (
    ("popularity", "recency"),
    ("popularity", "category"),
    ("popularity", "nrms"),
    ("popularity", "twotower"),
    ("popularity", "reranker"),
    ("category", "twotower"),
    ("nrms", "twotower"),
    ("twotower", "reranker"),
    ("nrms", "reranker"),
)


def _iv(i: Interval) -> dict[str, float | int]:
    return {
        "point": i.point,
        "low": i.low,
        "high": i.high,
        "n_impressions": i.n_impressions,
        "n_users": i.n_users,
        "n_boot": i.n_boot,
    }


@dataclass(frozen=True)
class Ranker:
    name: str
    runs: list[Scored]  # one per seed; the row is their per-impression mean

    def values(self, metric: str) -> NDArray[np.float64]:
        per = [per_impression(s, [metric]).values[metric] for s in self.runs]
        return np.asarray(np.mean(per, axis=0), dtype=np.float64)


def hit_at(s: Scored, k: int) -> NDArray[np.bool_]:
    """Whether a clicked story is among the first k in the evaluator's order."""
    out = np.zeros(len(s), dtype=bool)
    for i in range(len(s)):
        a, b = s.offsets[i], s.offsets[i + 1]
        order = np.argsort(s.scores[a:b], kind="stable")[::-1][:k]
        out[i] = bool((s.labels[a:b][order] > 0).any())
    return out


def build_rankers(
    train: pd.DataFrame,
    dev: pd.DataFrame,
    category: pd.Series,
    choices: Mapping[str, Any],
    external: Mapping[str, Sequence[Path]],
) -> dict[str, Ranker]:
    c = candidates(dev, category)
    w = Window.from_behaviours(train, dev["time"].min())
    h = float(choices["recency_half_life_h"])
    a = float(choices["category_smoothing"])
    base = _scores(c, w, dev, category, h, a)
    out = {k: Ranker(k, [c.with_scores(v)]) for k, v in base.items()}
    for name, paths in external.items():
        out[name] = Ranker(name, [line_up(c, pd.read_parquet(p)) for p in paths])
    first = out["popularity"].runs[0]
    for r in out.values():
        for s in r.runs:
            check_paired(first, s)
    return out


def table(rankers: Mapping[str, Ranker], n_boot: int = 1000) -> dict[str, Any]:
    users = next(iter(rankers.values())).runs[0].user_ids
    rows: dict[str, Any] = {}
    for name, r in rankers.items():
        entry: dict[str, Any] = {
            m: _iv(bootstrap_users(r.values(m), users, n_boot)) for m in METRICS
        }
        entry["seeds"] = len(r.runs)
        if len(r.runs) > 1:
            entry["per_seed"] = {
                m: [float(np.nanmean(per_impression(s, [m]).values[m])) for s in r.runs]
                for m in METRICS
            }
        entry["tied_candidates_fraction"] = float(np.mean([tied_fraction(s) for s in r.runs]))
        rows[name] = entry
    deltas = {}
    for a, b in COMPARISONS:
        if a in rankers and b in rankers:
            deltas[f"{b} - {a}"] = {
                m: _iv(bootstrap_users(rankers[b].values(m) - rankers[a].values(m), users, n_boot))
                for m in ("auc", "ndcg@10")
            }
    return {"rankers": rows, "paired_deltas": deltas}


def gate_files(rankers: Mapping[str, Ranker], out: Path, run_id: str) -> list[Path]:
    """One spec and two side files per comparison, in the shape 03's adapter reads."""
    written = []
    for name, base, cand in GATE_COMPARISONS:
        if base not in rankers or cand not in rankers:
            continue
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "spec.yaml").write_text(
            f"version: 1\nname: {name}\ndelta_points: {GATE_DELTA_POINTS}\nsuites:\n"
            f"  - key: {GATE_SUITE}\n    source: {{kind: outcomes_file, block: {GATE_SUITE}}}\n",
            encoding="utf-8",
            newline="\n",
        )
        for side, ranker in (("baseline", base), ("candidate", cand)):
            s = rankers[ranker].runs[0]
            hits = hit_at(s, 5)
            outcomes = {str(i): bool(h) for i, h in zip(s.impression_ids, hits, strict=True)}
            body = {
                "label": ranker,
                "source": {"run_id": run_id, "ranker": ranker, "seed": "0"},
                "suites": {
                    GATE_SUITE: {
                        "suite": GATE_SUITE,
                        "outcomes": outcomes,
                        "ungradeable_items": 0,
                        "calls": len(s),
                        "latency_p50_ms": 0.0,
                        "cost_usd": 0.0,
                        "uncosted_calls": 0,
                    }
                },
            }
            p = d / f"{side}.json"
            p.write_text(json.dumps(body) + "\n", encoding="utf-8", newline="\n")
            written.append(p)
    return written
