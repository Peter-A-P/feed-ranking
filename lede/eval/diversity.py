"""Diversity of a ranked list, measured on the frozen sentence vectors (`textenc.py`) so the
measure does not move with the ranker being measured.

- **Intra-list diversity** at k: the mean over pairs in the top k of 1 minus the cosine of their
  vectors (PLAN.md section 2.5). Undefined for a list of fewer than two.
- **Category coverage** at k: the number of distinct categories in the top k.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]


def intra_list_diversity(vectors: F32) -> float:
    """Mean pairwise cosine distance of unit rows; NaN for fewer than two rows."""
    n = len(vectors)
    if n < 2:
        return float("nan")
    sim = vectors @ vectors.T
    upper = sim[np.triu_indices(n, k=1)]
    return float(np.mean(1.0 - upper))


def coverage(categories: NDArray[np.int32]) -> float:
    return float(len(np.unique(categories)))
