"""Retrieval recall of the two-tower over the validation day's whole candidate pool (PLAN.md
section 1): every story shown in any impression that day, not only the impression's own list.

For an impression, recall@k is the share of its clicked stories that are among the reader's k
nearest stories in the pool by cosine, and the table reports its mean over impressions with a
click, with intervals from the bootstrap over users. Exact search ranks the whole pool; the
index (FAISS HNSW, `faiss_hnsw`) returns its approximate k nearest, and the recall it loses is
the paired difference.

A reader's vector depends only on their history, which MIND fixes per reader, so neighbours are
found once per reader and shared by their impressions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

KS = (50, 100, 200)


@dataclass(frozen=True)
class Clicks:
    """One row per clicked candidate: its impression (0..n-1), its reader (a row of the
    reader vectors) and its story (a row of the pool)."""

    impression: I64
    reader: I64
    pool_row: I64
    n_impressions: int


def exact_ranks(readers: F32, pool: F32, clicks: Clicks, chunk: int = 4096) -> I64:
    """Each click's 0-based rank in its reader's exact ordering of the pool (the number of pool
    stories scoring strictly higher)."""
    out = np.empty(len(clicks.reader), dtype=np.int64)
    for i in range(0, len(out), chunk):
        s = slice(i, i + chunk)
        sims = readers[clicks.reader[s]] @ pool.T  # (c, pool)
        own = sims[np.arange(sims.shape[0]), clicks.pool_row[s]]
        out[s] = (sims > own[:, None]).sum(axis=1)
    return out


def found_in(neighbours: I64, clicks: Clicks, k: int) -> NDArray[np.bool_]:
    """Whether each click's story is among its reader's first k returned neighbours."""
    top = neighbours[clicks.reader, :k]
    return np.asarray((top == clicks.pool_row[:, None]).any(axis=1))


def per_impression(hit: NDArray[np.bool_], clicks: Clicks) -> F64:
    """Share of each impression's clicks found; NaN for an impression without a click."""
    num = np.bincount(
        clicks.impression, weights=hit.astype(np.float64), minlength=clicks.n_impressions
    )
    den = np.bincount(clicks.impression, minlength=clicks.n_impressions).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def faiss_hnsw(
    pool: F32, readers: F32, k: int, m: int = 32, ef_construction: int = 200, ef_search: int = 256
) -> tuple[I64, dict[str, float | int | str]]:
    """FAISS HNSW over the pool by inner product (cosine on unit vectors): each reader's k
    returned neighbours, and the build and search parameters with their times."""
    import time

    import faiss

    index = faiss.IndexHNSWFlat(pool.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    t0 = time.time()
    index.add(np.ascontiguousarray(pool, dtype=np.float32))
    built = time.time() - t0
    index.hnsw.efSearch = max(ef_search, k)
    t0 = time.time()
    _, idx = index.search(np.ascontiguousarray(readers, dtype=np.float32), k)
    return idx.astype(np.int64), {
        "m": m,
        "ef_construction": ef_construction,
        "ef_search": max(ef_search, k),
        "build_seconds": built,
        "search_seconds": time.time() - t0,
        "faiss": str(faiss.__version__),
    }
