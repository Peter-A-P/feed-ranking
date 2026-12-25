"""The index benchmark (PLAN.md 2.6): build time, memory, recall@10 and time per query, for the
from-scratch HNSW, FAISS's HNSW at the same settings, FAISS's IVF-PQ, and exact search.

One index runs per process, alone on the machine, so its memory is its own and nothing else is
competing for the cores. Queries are sent one at a time on one thread. The from-scratch build
uses one thread; FAISS's HNSW is built on one thread for a like comparison and again on all of
them, which is what a user would do.
"""

from __future__ import annotations

import platform
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lede.index import hnsw
from lede.ops.memory import peak_mb

F32 = NDArray[np.float32]
M = 16
EF_CONSTRUCTION = 100
WIDTHS = (10, 20, 40, 80, 160, 320, 640)
PROBES = (1, 4, 16, 64, 256)
RERANK = 100  # IVF-PQ's short list, scored again on the full vectors
K = 10
KINDS = ("scratch", "faiss-hnsw-1", "faiss-hnsw-all", "faiss-ivfpq", "faiss-flat")


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def load_glove(path: Path) -> tuple[F32, F32, NDArray[np.int32]]:
    """ann-benchmarks' vectors, queries and exact neighbours."""
    import h5py

    with h5py.File(path, "r") as f:
        return f["train"][:], f["test"][:], f["neighbors"][:, :K].astype(np.int32)


def load_mind_stories(folder: Path) -> tuple[F32, F32, NDArray[np.int32]]:
    """The two-tower's story vectors and a sample of its readers, with exact neighbours. Row 0 of the
    story table is the padding row, not a story."""
    x = np.load(folder / "story_vectors.npy")[1:]
    q = np.load(folder / "reader_vectors.npy")
    return x, q, hnsw.exact(x, q, K)


def timed_queries(
    search: Callable[[F32], NDArray[np.integer]], queries: F32, truth: NDArray[np.int32]
) -> dict[str, float]:
    """One query at a time, after 100 to warm the caches."""
    for i in range(min(100, len(queries))):
        search(queries[i : i + 1])
    ms = np.empty(len(queries))
    found = np.empty((len(queries), K), dtype=np.int64)
    for i in range(len(queries)):
        t = time.perf_counter()
        found[i] = search(queries[i : i + 1])[0]
        ms[i] = (time.perf_counter() - t) * 1000
    r = hnsw.recall(found, truth)
    half = 1.96 * r.std(ddof=1) / np.sqrt(len(r))
    return {
        "recall@10": float(r.mean()),
        "recall_lo": float(r.mean() - half),
        "recall_hi": float(r.mean() + half),
        "p50_ms": float(np.quantile(ms, 0.5)),
        "p99_ms": float(np.quantile(ms, 0.99)),
        "queries_per_s": float(1000 / ms.mean()),
    }


def run(kind: str, x: F32, queries: F32, truth: NDArray[np.int32]) -> dict[str, Any]:
    import faiss

    x, q = hnsw.unit(x), hnsw.unit(queries)
    n, dim = x.shape
    before = peak_mb()
    cores = faiss.omp_get_max_threads()
    threads = cores if kind in ("faiss-hnsw-all", "faiss-ivfpq") else 1
    faiss.omp_set_num_threads(threads)
    points: list[dict[str, float]] = []
    params: dict[str, Any] = {}

    if kind == "scratch":
        hnsw.HNSW(m=M, ef_construction=20).build(x[:500]).search(q[:2], K, 10)  # compile first
        t = time.perf_counter()
        mine = hnsw.HNSW(m=M, ef_construction=EF_CONSTRUCTION).build(x)
        build_s = time.perf_counter() - t
        params = {"M": M, "ef_construction": EF_CONSTRUCTION}
        size = mine.index_bytes()
        for ef in WIDTHS:
            points.append({"ef": ef, **timed_queries(partial(mine.search, k=K, ef=ef), q, truth)})
    else:
        ip = faiss.METRIC_INNER_PRODUCT
        t = time.perf_counter()
        if kind.startswith("faiss-hnsw"):
            index = faiss.IndexHNSWFlat(dim, M, ip)
            index.hnsw.efConstruction = EF_CONSTRUCTION
            index.add(x)
            params = {"M": M, "ef_construction": EF_CONSTRUCTION}
        elif kind == "faiss-ivfpq":
            lists = int(4 * np.sqrt(n))
            sub = next(s for s in (dim // 4, dim // 8) if dim % s == 0)
            pq = faiss.IndexIVFPQ(faiss.IndexFlatIP(dim), dim, lists, sub, 8, ip)
            pq.train(x)
            pq.add(x)
            index = faiss.IndexRefineFlat(pq, faiss.swig_ptr(x))
            index.k_factor = RERANK / K
            params = {"lists": lists, "subquantisers": sub, "bits": 8, "rescored": RERANK}
        elif kind == "faiss-flat":
            index = faiss.IndexFlatIP(dim)
            index.add(x)
        else:
            raise ValueError(f"unknown index {kind!r}")
        build_s = time.perf_counter() - t
        size = (
            len(faiss.serialize_index(index)) if n < 200_000 or kind != "faiss-flat" else x.nbytes
        )
        faiss.omp_set_num_threads(1)
        if kind.startswith("faiss-hnsw"):
            for ef in WIDTHS:
                index.hnsw.efSearch = ef
                points.append({"ef": ef} | timed_queries(lambda v: index.search(v, K)[1], q, truth))
        elif kind == "faiss-ivfpq":
            for probes in PROBES:
                pq.nprobe = probes
                points.append(
                    {"probes": probes} | timed_queries(lambda v: index.search(v, K)[1], q, truth)
                )
        else:
            points.append(
                dict(timed_queries(lambda v: index.search(v, K)[1], q[:500], truth[:500]))
            )
    return {
        "index": kind,
        "vectors": n,
        "dimensions": dim,
        "parameters": params,
        "build_seconds": build_s,
        "build_threads": threads,
        "index_mb": size / 2**20,
        "peak_mb_before_build": before,
        "peak_mb": peak_mb(),
        "query_threads": 1,
        "points": points,
        "cpu": cpu_name(),
        "cores": cores,
    }
