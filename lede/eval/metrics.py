"""The one evaluator: AUC, MRR and nDCG@k per impression, as MIND's official scorer defines them,
with intervals from a bootstrap over users and paired deltas that refuse mismatched impressions.

Definitions follow the official `evaluate.py` published with MIND:

- AUC is the area under the ROC curve within one impression; tied scores earn half credit
  (the Mann-Whitney form, which is what `sklearn.metrics.roc_auc_score` computes).
- MRR is the sum of reciprocal ranks of the clicked stories divided by the number of clicks.
- nDCG@k uses gains 2^label - 1 and discounts log2(rank + 1), normalised by the ideal order.
- Each metric is the plain mean over impressions.

Two choices the official script leaves implicit, made explicit here:

- **Impressions without both a click and a non-click are skipped** and counted: AUC is
  undefined for them and the official script cannot score them. The count is reported.
- **Ties in score** are ordered by a stable sort in reverse, so among equal scores the later
  candidate ranks first. The official script uses numpy's default sort, whose order on ties is
  not specified; the week 1 check against it on real scores measures any difference.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]


class MismatchedImpressions(ValueError):
    """Two rankers were scored on different impressions, so a paired delta would be wrong."""


@dataclass(frozen=True)
class Scored:
    """A ranker's scores on a set of impressions, in flat arrays.

    Impression i owns candidates `offsets[i]:offsets[i+1]` of `labels` and `scores`.
    """

    impression_ids: I64
    user_ids: I64
    offsets: I64
    labels: F64
    scores: F64

    def __post_init__(self) -> None:
        n = len(self.impression_ids)
        if len(self.user_ids) != n or len(self.offsets) != n + 1:
            raise ValueError("impression_ids, user_ids and offsets disagree in length")
        if self.offsets[0] != 0 or self.offsets[-1] != len(self.labels):
            raise ValueError("offsets do not cover the candidate arrays")
        if len(self.labels) != len(self.scores):
            raise ValueError("labels and scores differ in length")
        if np.any(np.diff(self.offsets) < 1):
            raise ValueError("an impression has no candidates")

    @classmethod
    def from_lists(
        cls,
        impression_ids: list[int],
        user_ids: list[int],
        labels: list[list[float]],
        scores: list[list[float]],
    ) -> Scored:
        lengths = [len(x) for x in labels]
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        return cls(
            np.asarray(impression_ids, dtype=np.int64),
            np.asarray(user_ids, dtype=np.int64),
            offsets,
            np.asarray([v for x in labels for v in x], dtype=np.float64),
            np.asarray([v for x in scores for v in x], dtype=np.float64),
        )

    def __len__(self) -> int:
        return len(self.impression_ids)


def _order(scores: F64) -> I64:
    return np.argsort(scores, kind="stable")[::-1].astype(np.int64)


def auc(labels: F64, scores: F64) -> float:
    pos = labels > 0
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Midranks give tied scores half credit.
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def mrr(labels: F64, scores: F64) -> float:
    y = labels[_order(scores)]
    total = y.sum()
    if total == 0:
        return float("nan")
    return float((y / np.arange(1, len(y) + 1)).sum() / total)


def _dcg(y_sorted: F64, k: int) -> float:
    y = y_sorted[:k]
    return float(((2.0**y - 1.0) / np.log2(np.arange(len(y)) + 2.0)).sum())


def ndcg(labels: F64, scores: F64, k: int) -> float:
    best = _dcg(np.sort(labels)[::-1], k)
    if best == 0:
        return float("nan")
    return _dcg(labels[_order(scores)], k) / best


METRICS: dict[str, Callable[[F64, F64], float]] = {
    "auc": auc,
    "mrr": mrr,
    "ndcg@5": lambda y, s: ndcg(y, s, 5),
    "ndcg@10": lambda y, s: ndcg(y, s, 10),
}


def metric_fn(name: str) -> Callable[[F64, F64], float]:
    """The named metric; `ndcg@k` for any k."""
    if name in METRICS:
        return METRICS[name]
    if name.startswith("ndcg@"):
        k = int(name.removeprefix("ndcg@"))
        return lambda y, s: ndcg(y, s, k)
    raise KeyError(f"unknown metric {name}")


@dataclass(frozen=True)
class PerImpression:
    """Per-impression values for each metric; scoreable marks impressions that count."""

    values: dict[str, F64]
    scoreable: NDArray[np.bool_]
    user_ids: I64

    @property
    def skipped(self) -> int:
        return int((~self.scoreable).sum())


def per_impression(scored: Scored, metrics: list[str] | None = None) -> PerImpression:
    """Every impression at once, in sorted flat arrays; equal to `per_impression_reference`
    (tests/test_metrics.py checks it on random impressions with ties). The candidate order is
    the reference's: score descending, and among equal scores the later candidate first."""
    names = metrics or list(METRICS)
    n = len(scored)
    sizes = np.diff(scored.offsets)
    imp = np.repeat(np.arange(n, dtype=np.int64), sizes)
    idx = np.arange(len(scored.labels), dtype=np.int64)
    y_all = scored.labels
    s_all = scored.scores
    n_pos = np.bincount(imp, weights=(y_all > 0).astype(np.float64), minlength=n)
    scoreable = (n_pos > 0) & (n_pos < sizes)
    out = {m: np.full(n, np.nan) for m in names}

    # Ranked order: by impression, then score descending, then position descending.
    order = np.lexsort((-idx, -s_all, imp))
    y = y_all[order]
    rank = idx - np.repeat(scored.offsets[:-1], sizes) + 1  # 1-based, valid in sorted layout
    rank_f = rank.astype(np.float64)

    def per(values: F64) -> F64:
        return np.bincount(imp, weights=values, minlength=n)

    for m in names:
        if m == "mrr":
            with np.errstate(invalid="ignore", divide="ignore"):
                v = per(y / rank_f) / per(y)
        elif m.startswith("ndcg@"):
            k = int(m.removeprefix("ndcg@"))
            disc = np.where(rank <= k, 1.0 / np.log2(rank_f + 1.0), 0.0)
            ideal_y = y_all[np.lexsort((-y_all, imp))]
            best = per((2.0**ideal_y - 1.0) * disc)
            with np.errstate(invalid="ignore", divide="ignore"):
                v = per((2.0**y - 1.0) * disc) / best
        elif m == "auc":
            # Midranks of scores ascending within each impression; ties share their mean rank.
            asc = np.lexsort((s_all, imp))
            s_sorted = s_all[asc]
            imp_sorted = imp[asc]
            new_run = np.ones(len(asc), dtype=bool)
            new_run[1:] = (s_sorted[1:] != s_sorted[:-1]) | (imp_sorted[1:] != imp_sorted[:-1])
            run = np.cumsum(new_run) - 1
            run_start = np.flatnonzero(new_run)
            run_len = np.diff(np.append(run_start, len(asc)))
            mid = (rank_f[run_start] + rank_f[run_start + run_len - 1]) / 2.0
            ranks_asc = mid[run]
            pos_sorted = (y_all[asc] > 0).astype(np.float64)
            sum_pos_ranks = np.bincount(imp_sorted, weights=ranks_asc * pos_sorted, minlength=n)
            n_neg = sizes - n_pos
            with np.errstate(invalid="ignore", divide="ignore"):
                v = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        else:
            raise KeyError(f"unknown metric {m}")
        out[m] = np.where(scoreable, v, np.nan)
    return PerImpression(out, scoreable, scored.user_ids)


def per_impression_reference(scored: Scored, metrics: list[str] | None = None) -> PerImpression:
    """One impression at a time through the functions above: slow, and the definition the fast
    path is tested against."""
    names = metrics or list(METRICS)
    n = len(scored)
    out = {m: np.full(n, np.nan) for m in names}
    scoreable = np.zeros(n, dtype=bool)
    for i in range(n):
        a, b = scored.offsets[i], scored.offsets[i + 1]
        y = scored.labels[a:b]
        s = scored.scores[a:b]
        n_pos = int((y > 0).sum())
        if n_pos == 0 or n_pos == len(y):
            continue
        scoreable[i] = True
        for m in names:
            out[m][i] = metric_fn(m)(y, s)
    return PerImpression(out, scoreable, scored.user_ids)


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float
    n_impressions: int
    n_users: int
    n_boot: int

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.low:.4f}, {self.high:.4f}]"


def bootstrap_users(
    values: F64,
    user_ids: I64,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Mean of `values` over impressions, with a percentile interval from resampling users.

    Users are the unit drawn with replacement; every impression of a drawn user comes with it,
    so one user's impressions are never split apart. NaN values (unscoreable impressions) are
    dropped first.
    """
    keep = ~np.isnan(values)
    v = values[keep]
    u = user_ids[keep]
    if len(v) == 0:
        raise ValueError("no scoreable impressions")
    users, inverse = np.unique(u, return_inverse=True)
    sums = np.bincount(inverse, weights=v)
    counts = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(seed)
    n_users = len(users)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.integers(0, n_users, n_users)
        stats[b] = sums[draw].sum() / counts[draw].sum()
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(stats, [alpha, 1.0 - alpha])
    return Interval(float(v.mean()), float(lo), float(hi), len(v), n_users, n_boot)


def evaluate(
    scored: Scored, n_boot: int = 1000, seed: int = 0, metrics: list[str] | None = None
) -> tuple[dict[str, Interval], int]:
    """Every metric with its interval, and the number of impressions skipped."""
    per = per_impression(scored, metrics)
    return (
        {m: bootstrap_users(v, per.user_ids, n_boot, seed=seed) for m, v in per.values.items()},
        per.skipped,
    )


def check_paired(a: Scored, b: Scored) -> None:
    """Refuse unless both rankers scored the same impressions, candidates and labels."""
    if len(a) != len(b) or not np.array_equal(a.impression_ids, b.impression_ids):
        raise MismatchedImpressions("the two score sets hold different impressions")
    if not np.array_equal(a.user_ids, b.user_ids):
        raise MismatchedImpressions("the same impression belongs to different users")
    if not np.array_equal(a.offsets, b.offsets):
        raise MismatchedImpressions("an impression has a different number of candidates")
    if not np.array_equal(a.labels, b.labels):
        raise MismatchedImpressions("the labels differ, so the candidates are not the same")


def paired_delta(
    a: Scored, b: Scored, metric: str = "ndcg@10", n_boot: int = 1000, seed: int = 0
) -> Interval:
    """Mean of (b - a) per impression, with the interval from resampling users."""
    check_paired(a, b)
    va = per_impression(a, [metric]).values[metric]
    vb = per_impression(b, [metric]).values[metric]
    return bootstrap_users(vb - va, a.user_ids, n_boot, seed=seed)
