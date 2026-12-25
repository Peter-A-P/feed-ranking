"""HNSW from scratch (Malkov and Yashunin, 2018), in NumPy with the inner loops compiled by Numba.

Vectors are scaled to length one and compared by inner product, so the nearest neighbour by angle
is the one with the largest score. The parts, by the paper's algorithm numbers:

- **Levels**: a vector's top layer is floor(-ln(U) / ln(M)), so each layer holds about 1/M of the
  one below. Layer 0 keeps up to 2M links a vector, the others M.
- **Search a layer** (algorithm 2): best-first from the entry points, keeping the `ef` best seen,
  stopping when the nearest unexpanded candidate is worse than the worst of them.
- **Choose links** (algorithm 4): take candidates nearest first, and keep one only if it is nearer
  to the new vector than to every link already kept, which spreads links across directions
  rather than into one cluster. FAISS uses the same rule.
- **Insert** (algorithm 1): descend greedily to the vector's top layer, then in each layer down to
  0 search with `ef_construction`, link both ways, and re-choose a neighbour's links when it
  has more than its limit.

The build is single-threaded, so the graph is the same on every run with the same seed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
I32 = NDArray[np.int32]

try:
    from numba import njit as _njit
except ImportError:  # the laptop and CI: the same code runs uncompiled on the small tests
    _njit = None
COMPILED = _njit is not None


def compiled[F: Callable[..., Any]](f: F) -> F:
    if _njit is None:
        return f
    out: F = _njit(cache=False, fastmath=True, nogil=True)(f)
    return out


@compiled
def _dot(a: F32, b: F32) -> Any:
    s = np.float32(0.0)
    for j in range(a.shape[0]):
        s += a[j] * b[j]
    return s


# Two binary heaps on (score, id) held in plain arrays. `sign` is 1 for a heap whose root is the
# smallest score (the results, whose worst is replaced) and -1 for the largest (the candidates).
@compiled
def _push(hs: F32, hi: I32, n: int, s: float, i: int, sign: int) -> int:
    k = n
    while k > 0:
        p = (k - 1) >> 1
        if sign * hs[p] <= sign * s:
            break
        hs[k], hi[k] = hs[p], hi[p]
        k = p
    hs[k], hi[k] = s, i
    return n + 1


@compiled
def _pop(hs: F32, hi: I32, n: int, sign: int) -> int:
    """Remove the root; the caller has read it."""
    n -= 1
    s, i = hs[n], hi[n]
    k = 0
    while True:
        c = 2 * k + 1
        if c >= n:
            break
        if c + 1 < n and sign * hs[c + 1] < sign * hs[c]:
            c += 1
        if sign * s <= sign * hs[c]:
            break
        hs[k], hi[k] = hs[c], hi[c]
        k = c
    hs[k], hi[k] = s, i
    return n


@compiled
def _search_layer(
    x: F32,
    links: I32,
    counts: I32,
    offset: Any,
    shift: int,
    limit: int,
    q: F32,
    entry: int,
    ef: int,
    seen: I32,
    stamp: int,
    out_s: F32,
    out_i: I32,
    cand_s: F32,
    cand_i: I32,
) -> int:
    """The `ef` best found from `entry`, as a heap in out_s/out_i (worst at the root). A row's links
    in this layer start at offset[row] + shift in `links`, and `counts` says how many there are.
    `shift` picks the layer. It is added a row at a time: adding it to the whole offset array, as this
    first did, cost an array as long as the collection on every search and every insert."""
    seen[entry] = stamp
    s = _dot(q, x[entry])
    n_out = _push(out_s, out_i, 0, s, entry, 1)
    n_cand = _push(cand_s, cand_i, 0, s, entry, -1)
    while n_cand > 0:
        s, node = cand_s[0], cand_i[0]
        if n_out == ef and s < out_s[0]:
            break
        n_cand = _pop(cand_s, cand_i, n_cand, -1)
        start = offset[node] + shift
        for j in range(counts[start // limit]):
            nb = links[start + j]
            if seen[nb] == stamp:
                continue
            seen[nb] = stamp
            t = _dot(q, x[nb])
            if n_out < ef or t > out_s[0]:
                if n_cand < cand_s.shape[0]:
                    n_cand = _push(cand_s, cand_i, n_cand, t, nb, -1)
                if n_out == ef:
                    n_out = _pop(out_s, out_i, n_out, 1)
                n_out = _push(out_s, out_i, n_out, t, nb, 1)
    return n_out


@compiled
def _choose(x: F32, s: F32, i: I32, n: int, m: int, keep: I32) -> int:
    """Algorithm 4 over candidates sorted nearest first; the kept ids go to `keep`."""
    k = 0
    for a in range(n):
        if k == m:
            break
        good = True
        for b in range(k):
            if _dot(x[i[a]], x[keep[b]]) > s[a]:
                good = False
                break
        if good:
            keep[k] = i[a]
            k += 1
    return k


@compiled
def _greedy(
    x: F32, links: I32, counts: I32, offset: Any, shift: int, limit: int, q: F32, entry: int
) -> int:
    best = _dot(q, x[entry])
    moved = True
    while moved:
        moved = False
        start = offset[entry] + shift
        node = entry
        for j in range(counts[start // limit]):
            nb = links[start + j]
            t = _dot(q, x[nb])
            if t > best:
                best, entry, moved = t, nb, True
        if entry == node:
            break
    return entry


@compiled
def _link(
    x: F32,
    links: I32,
    counts: I32,
    offset: Any,
    shift: int,
    limit: int,
    node: int,
    new: int,
    s_new: float,
) -> None:
    """Add `new` to node's links; over the limit, choose again among the old ones and it."""
    start = offset[node] + shift
    row = start // limit
    c = counts[row]
    if c < limit:
        links[start + c] = new
        counts[row] = c + 1
        return
    s = np.empty(c + 1, dtype=np.float32)
    ids = np.empty(c + 1, dtype=np.int32)
    s[0], ids[0] = s_new, new
    for j in range(c):
        ids[j + 1] = links[start + j]
        s[j + 1] = _dot(x[node], x[ids[j + 1]])
    order = np.argsort(-s)
    keep = np.empty(limit, dtype=np.int32)
    n = _choose(x, s[order], ids[order], c + 1, limit, keep)
    for j in range(n):
        links[start + j] = keep[j]
    counts[row] = n


@compiled
def _build(
    x: F32,
    level: I32,
    m: int,
    ef: int,
    links0: I32,
    counts0: I32,
    off0: Any,
    links_up: I32,
    counts_up: I32,
    off_up: Any,
) -> int:
    n = x.shape[0]
    seen = np.zeros(n, dtype=np.int32)
    out_s, out_i = np.empty(ef + 1, dtype=np.float32), np.empty(ef + 1, dtype=np.int32)
    cand_s, cand_i = np.empty(n, dtype=np.float32), np.empty(n, dtype=np.int32)
    keep = np.empty(m, dtype=np.int32)
    entry, top, stamp = 0, level[0], 0
    for v in range(1, n):
        q = x[v]
        e = entry
        for lev in range(top, level[v], -1):
            e = _greedy(x, links_up, counts_up, off_up, (lev - 1) * m, m, q, e)
        for lev in range(min(top, level[v]), -1, -1):
            stamp += 1
            if lev == 0:
                links, counts, off, shift, limit = links0, counts0, off0, 0, 2 * m
            else:
                links, counts, off = links_up, counts_up, off_up
                shift, limit = (lev - 1) * m, m
            k = _search_layer(
                x,
                links,
                counts,
                off,
                shift,
                limit,
                q,
                e,
                ef,
                seen,
                stamp,
                out_s,
                out_i,
                cand_s,
                cand_i,
            )
            order = np.argsort(-out_s[:k])
            s, ids = out_s[:k][order], out_i[:k][order]
            e = ids[0]
            c = _choose(x, s, ids, k, m, keep)
            start = off[v] + shift
            for j in range(c):
                links[start + j] = keep[j]
            counts[start // limit] = c
            for j in range(c):
                _link(x, links, counts, off, shift, limit, keep[j], v, _dot(q, x[keep[j]]))
        if level[v] > top:
            entry, top = v, level[v]
    return entry


@compiled
def _query(
    x: F32,
    top: int,
    entry: int,
    m: int,
    links0: I32,
    counts0: I32,
    off0: Any,
    links_up: I32,
    counts_up: I32,
    off_up: Any,
    queries: F32,
    k: int,
    ef: int,
    seen: I32,
    first_stamp: int,
    cand_s: F32,
    cand_i: I32,
    ids: I32,
) -> None:
    out_s, out_i = np.empty(ef + 1, dtype=np.float32), np.empty(ef + 1, dtype=np.int32)
    for a in range(queries.shape[0]):
        q = queries[a]
        e = entry
        for lev in range(top, 0, -1):
            e = _greedy(x, links_up, counts_up, off_up, (lev - 1) * m, m, q, e)
        n = _search_layer(
            x, links0, counts0, off0, 0, 2 * m, q, e, ef, seen, first_stamp + a,
            out_s, out_i, cand_s, cand_i,
        )  # fmt: skip
        order = np.argsort(-out_s[:n])
        for j in range(min(k, n)):
            ids[a, j] = out_i[order[j]]


def unit(x: NDArray[np.floating]) -> F32:
    norm = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(x / norm, dtype=np.float32)


@dataclass
class HNSW:
    """The graph. Layer 0's links are one flat array of 2M slots a vector; the upper layers' are
    another, with `level[v]` runs of M slots for vector v starting at off_up[v]."""

    m: int = 16
    ef_construction: int = 200
    seed: int = 0

    def build(self, vectors: NDArray[np.floating]) -> HNSW:
        self.x = unit(vectors)
        n = len(self.x)
        u = np.random.default_rng(self.seed).random(n)
        self.level = np.floor(-np.log(1.0 - u) / np.log(self.m)).astype(np.int32)
        self.links0 = np.zeros(n * 2 * self.m, dtype=np.int32)
        self.counts0 = np.zeros(n, dtype=np.int32)
        self.off0 = np.arange(n, dtype=np.int64) * 2 * self.m
        total = int(self.level.sum())
        self.off_up = np.r_[0, np.cumsum(self.level)[:-1]].astype(np.int64) * self.m
        self.links_up = np.zeros(max(total, 1) * self.m, dtype=np.int32)
        self.counts_up = np.zeros(max(total, 1), dtype=np.int32)
        self.entry = int(
            _build(
                self.x, self.level, self.m, self.ef_construction, self.links0, self.counts0,
                self.off0, self.links_up, self.counts_up, self.off_up,
            )
        )  # fmt: skip
        self._seen = np.zeros(n, dtype=np.int32)
        self._stamp = 1
        # The search's scratch, kept between calls so a query's time is not an allocation's.
        self._cand_s, self._cand_i = np.zeros(n, np.float32), np.zeros(n, np.int32)
        return self

    def search(self, queries: NDArray[np.floating], k: int, ef: int) -> I32:
        """The k nearest found for each query, best first; -1 where fewer were found."""
        q = unit(queries)
        ids = np.full((len(q), k), -1, dtype=np.int32)
        _query(
            self.x, int(self.level[self.entry]), self.entry, self.m, self.links0, self.counts0,
            self.off0, self.links_up, self.counts_up, self.off_up, q, k, max(ef, k), self._seen,
            self._stamp, self._cand_s, self._cand_i, ids,
        )  # fmt: skip
        self._stamp += len(q)
        return ids

    def neighbours(self, v: int, level: int = 0) -> I32:
        if level == 0:
            start, c = self.off0[v], self.counts0[v]
            return self.links0[start : start + c]
        start = self.off_up[v] + (level - 1) * self.m
        return self.links_up[start : start + self.counts_up[start // self.m]]

    def index_bytes(self) -> int:
        """Vectors and graph, what a server would hold."""
        parts = (self.x, self.level, self.links0, self.counts0, self.links_up, self.counts_up)
        return int(sum(a.nbytes for a in parts) + self.off_up.nbytes)


def exact(vectors: NDArray[np.floating], queries: NDArray[np.floating], k: int) -> I32:
    """True neighbours by angle, best first."""
    x, q = unit(vectors), unit(queries)
    out = np.empty((len(q), k), dtype=np.int32)
    for s in range(0, len(q), 256):
        sims = q[s : s + 256] @ x.T
        near = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sims, near, axis=1), axis=1, kind="stable")
        out[s : s + 256] = np.take_along_axis(near, order, axis=1)
    return out


def recall(found: NDArray[np.integer], truth: NDArray[np.integer]) -> NDArray[np.float64]:
    """Each query's share of its true neighbours that were found."""
    hit = (found[:, :, None] == truth[:, None, :]).any(axis=1)
    return np.asarray(hit.mean(axis=1), dtype=np.float64)
