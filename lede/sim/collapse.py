"""What is measured each round, and when a feed has collapsed."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

I64 = NDArray[np.int64]


def list_entropy(topics: NDArray[np.int32]) -> NDArray[np.float64]:
    """Entropy, in nats, of the topics in each row's list."""
    s = np.sort(topics, axis=1)
    n, k = s.shape
    out = np.zeros(n)
    # Each place starts or continues a run of one topic; a run's length is read at its last place.
    run = np.ones(n)
    for j in range(1, k + 1):
        end = np.ones(n, dtype=bool) if j == k else s[:, j] != s[:, j - 1]
        p = run / k
        out -= np.where(end, p * np.log(p), 0.0)
        run = np.where(end, 1.0, run + 1)
    return np.abs(out)


def gini(counts: NDArray[np.integer]) -> float:
    """0 when every story gets the same exposure, near 1 when a few get it all."""
    c = np.sort(counts.astype(np.float64))
    n = len(c)
    if c.sum() == 0:
        return 0.0
    return float(2 * np.sum(np.arange(1, n + 1) * c) / (n * c.sum()) - (n + 1) / n)


def exposure(shown: I64, pool: I64) -> dict[str, float]:
    """Share of the day's stories shown to anyone, and how unevenly they were shown."""
    counts = np.bincount(np.searchsorted(pool, shown.reshape(-1)), minlength=len(pool))
    return {"coverage": float((counts > 0).mean()), "gini": gini(counts)}


def rounds_to_collapse(entropy: list[float], share: float = 0.5) -> int | None:
    """The first round whose entropy is under `share` of round zero's; None if none is."""
    for r, e in enumerate(entropy):
        if e < share * entropy[0]:
            return r
    return None
