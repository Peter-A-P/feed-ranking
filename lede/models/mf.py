"""Matrix factorisation by alternating least squares, in NumPy: click = mean + person + video +
p_u . q_i, fitted on the logged rows only (a video never shown to a person is unknown, not a zero).

Each half-step solves one small ridge regression per person (or video); they are built from
sorted rows with `np.add.reduceat` and solved in one batched call.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

I32 = NDArray[np.int32]
F32 = NDArray[np.float32]
F64 = NDArray[np.float64]


@dataclass(frozen=True)
class Factors:
    mean: float
    user: F64  # (users, rank + 1): the factors, then the person's bias
    item: F64  # (items, rank + 1): the factors, then the video's bias

    def pairs(self, u: I32, i: I32) -> F64:
        dot = np.einsum("ij,ij->i", self.user[u, :-1], self.item[i, :-1])
        return np.asarray(self.mean + dot + self.user[u, -1] + self.item[i, -1])

    def matrix(self, users: I32) -> F32:
        s = self.user[users, :-1] @ self.item[:, :-1].T
        s += self.mean + self.user[users, -1][:, None] + self.item[:, -1][None, :]
        return s.astype(np.float32)


def _solve(
    key: I32, order: NDArray[np.int64], x: F64, y: F64, n: int, reg: float, chunk: int = 1 << 18
) -> F64:
    """Ridge regressions of y on x, one per key value; a key with no rows gets zeros."""
    k = x.shape[1]
    a = np.zeros((n, k, k))
    b = np.zeros((n, k))
    for s in range(0, len(order), chunk):
        idx = order[s : s + chunk]
        kk = key[idx]
        starts = np.flatnonzero(np.r_[True, kk[1:] != kk[:-1]])
        xs = x[idx]
        a[kk[starts]] += np.add.reduceat(xs[:, :, None] * xs[:, None, :], starts, axis=0)
        b[kk[starts]] += np.add.reduceat(xs * y[idx, None], starts, axis=0)
    a += reg * np.eye(k)
    return np.asarray(np.linalg.solve(a, b[:, :, None])[:, :, 0])


def fit(
    u: I32,
    i: I32,
    y: F64,
    n_users: int,
    n_items: int,
    rank: int = 16,
    reg: float = 10.0,
    sweeps: int = 8,
    seed: int = 0,
) -> Factors:
    rng = np.random.default_rng(seed)
    mean = float(y.mean())
    p = np.zeros((n_users, rank + 1))
    q = np.concatenate([rng.normal(0, 0.1, (n_items, rank)), np.zeros((n_items, 1))], axis=1)
    by_u, by_i = np.argsort(u, kind="stable"), np.argsort(i, kind="stable")
    ones = np.ones((len(y), 1))
    for _ in range(sweeps):
        # the person's factors and bias, the video's bias held fixed; then the other way round
        p = _solve(u, by_u, np.hstack([q[i, :-1], ones]), y - mean - q[i, -1], n_users, reg)
        q = _solve(i, by_i, np.hstack([p[u, :-1], ones]), y - mean - p[u, -1], n_items, reg)
    return Factors(mean, p, q)
