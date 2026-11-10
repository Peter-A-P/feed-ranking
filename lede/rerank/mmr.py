"""Maximal marginal relevance, the diversity re-ranker of the price-of-variety sweep (PLAN.md
section 2.5).

Within each impression, relevance is the ranker's score scaled to [0, 1] (min to max within the
impression, so one weight means the same in every impression; an impression whose scores are
all equal gets relevance 0 throughout). The first `k` places are filled greedily by

    (1 - weight) * relevance(i) - weight * max over chosen j of cosine(i, j)

with the cosine on the frozen sentence vectors; the remaining candidates follow in relevance
order. Weight 0 is the ranker's own order (up to ties); weight 1 picks each next story as far as possible
from those already chosen. The first place always goes to the most relevant story (with nothing
chosen yet there is nothing to be different from). Ties go to the earlier candidate.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

WEIGHTS = tuple(round(0.1 * i, 1) for i in range(11))


def _jit(f: Callable[..., Any]) -> Callable[..., Any]:
    try:
        from numba import njit
    except ImportError:  # the laptop's test environment; the rented machine has numba
        return f
    return njit(cache=False)(f)  # type: ignore[no-any-return]


def _mmr_flat(offsets: I64, scores: F64, story: I64, vectors: F32, weight: float, k: int) -> F64:
    """New scores (higher first) giving each impression's MMR order."""
    out = np.empty(len(scores))
    for i in range(len(offsets) - 1):
        a, b = offsets[i], offsets[i + 1]
        n = b - a
        s = scores[a:b]
        lo, hi = s.min(), s.max()
        rel = (s - lo) / (hi - lo) if hi > lo else np.zeros(n)
        chosen = np.zeros(n, dtype=np.bool_)
        max_sim = np.full(n, -np.inf)
        rank = 0
        for _ in range(min(k, n)):
            best = -1
            best_v = -np.inf
            for j in range(n):
                if chosen[j]:
                    continue
                v = rel[j] if rank == 0 else (1.0 - weight) * rel[j] - weight * max_sim[j]
                if v > best_v:
                    best_v = v
                    best = j
            chosen[best] = True
            out[a + best] = n - rank
            rank += 1
            vb = vectors[story[a + best]]
            for j in range(n):
                if not chosen[j]:
                    c = 0.0
                    vj = vectors[story[a + j]]
                    for d in range(vectors.shape[1]):
                        c += vb[d] * vj[d]
                    if c > max_sim[j]:
                        max_sim[j] = c
        rest = np.flatnonzero(~chosen)
        if len(rest):
            order = rest[np.argsort(-rel[rest], kind="mergesort")]
            for j in order:
                out[a + j] = n - rank
                rank += 1
    return out


mmr_flat = _jit(_mmr_flat)


def rerank(offsets: I64, scores: F64, story: I64, vectors: F32, weight: float, k: int = 10) -> F64:
    if not 0.0 <= weight <= 1.0:
        raise ValueError("the diversity weight is between 0 and 1")
    return np.asarray(
        mmr_flat(
            offsets, scores.astype(np.float64), story.astype(np.int64), vectors, float(weight), k
        )
    )


def top_k(offsets: I64, scores: F64, k: int) -> list[I64]:
    """Each impression's top k candidates (flat indices), best first, ties to the later
    candidate as the evaluator orders them."""
    out = []
    for i in range(len(offsets) - 1):
        a, b = int(offsets[i]), int(offsets[i + 1])
        out.append(a + np.argsort(scores[a:b], kind="stable")[::-1][:k])
    return out
