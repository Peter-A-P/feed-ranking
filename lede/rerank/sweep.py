"""The price of variety (PLAN.md section 2.5): the re-ranker's list re-ordered by MMR at eleven
diversity weights, with nDCG@10, intra-list diversity at 10 and category coverage at 10 at each,
all with intervals from the bootstrap over users, and nDCG@10's paired change from weight 0.
The project reports the frontier and does not pick a point on it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lede.eval.diversity import coverage, intra_list_diversity
from lede.eval.metrics import Interval, Scored, bootstrap_users, per_impression
from lede.rerank.mmr import WEIGHTS, rerank, top_k

K = 10


def _iv(i: Interval) -> dict[str, float | int]:
    return {
        "point": i.point,
        "low": i.low,
        "high": i.high,
        "n_impressions": i.n_impressions,
        "n_users": i.n_users,
        "n_boot": i.n_boot,
    }


def sweep(
    frame: Scored,
    story: NDArray[np.int64],
    vectors: NDArray[np.float32],
    category: NDArray[np.int32],
    weights: tuple[float, ...] = WEIGHTS,
    n_boot: int = 1000,
) -> dict[str, Any]:
    base: NDArray[np.float64] | None = None
    points = []
    for w in weights:
        new = rerank(frame.offsets, frame.scores, story, vectors, w, K)
        nd = per_impression(replace(frame, scores=new), ["ndcg@10"]).values["ndcg@10"]
        tops = top_k(frame.offsets, new, K)
        ild = np.array([intra_list_diversity(vectors[story[t]]) for t in tops])
        cov = np.array([coverage(category[story[t]]) for t in tops])
        if base is None:
            base = nd
        points.append(
            {
                "weight": w,
                "ndcg@10": _iv(bootstrap_users(nd, frame.user_ids, n_boot)),
                "intra_list_diversity@10": _iv(bootstrap_users(ild, frame.user_ids, n_boot)),
                "category_coverage@10": _iv(bootstrap_users(cov, frame.user_ids, n_boot)),
                "ndcg@10_change_from_weight_0": _iv(
                    bootstrap_users(nd - base, frame.user_ids, n_boot)
                ),
            }
        )
    return {
        "k": K,
        "relevance": "the re-ranker's score, min-max scaled within each impression",
        "similarity": "cosine of the frozen sentence vectors",
        "points": points,
    }
