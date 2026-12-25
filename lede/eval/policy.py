"""What a ranker is worth, written so that logged exposures can estimate it (PLAN.md 2.3).

A ranker orders the whole catalogue of N videos for each person. Two policies are read off that
order, each a proper probability distribution over the catalogue that depends only on a video's
position r (0 is first):

- **top100**: show one of the ranker's first 100 videos, chosen evenly. Its value is the
  click-through at the top.
- **dcg10**: draw 100 videos evenly from the catalogue, let the ranker order them, and pick one of
  its first ten places with probability proportional to nDCG's discount, 1 / log2(place + 1).
  Its value is DCG@10 as a share of a list whose ten places are all clicked.

**Why not nDCG@10 itself.** nDCG divides each list's DCG by that list's own ideal, which is
not a sum over (person, video) pairs, so inverse propensity weighting has no unbiased form of
it; it also moves with the length of the list, and a person's ordinary and random lists differ in
length. dcg10 keeps the discount and the cut at ten, and is a policy value.

The value of a policy gives every person equal weight: V = mean_u sum_a pi(a | u) E[click | u, a].
Rows are weighted by n / (U n_u) for a person with n_u of the n rows, so an active person does
not count for more.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

from lede.eval.ope import Logged

F64 = NDArray[np.float64]
METRICS = ("top100", "dcg10")
TOP = 100
SLATE = 100
CUT = 10


def top_policy(n_items: int, top: int = TOP) -> F64:
    out = np.zeros(n_items)
    out[: min(top, n_items)] = 1.0 / min(top, n_items)
    return out


def _log_choose(n: F64, k: F64) -> F64:
    return np.asarray(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1), dtype=np.float64)


def _hypergeom_pmf(k: int, total: int, good: NDArray[np.int64], drawn: int) -> F64:
    """P(k good among `drawn` from `total`), for each count of good ones. SciPy's own pmf took
    four seconds over the catalogue; the test compares the two."""
    g = good.astype(np.float64)
    ok = (g >= k) & (total - g >= drawn - k)
    g = np.where(ok, g, k)
    m = np.where(ok, total - g, drawn - k)
    kk, rest = np.full_like(g, k), np.full_like(g, drawn - k)
    whole = _log_choose(np.array(float(total)), np.array(float(drawn)))
    return np.where(ok, np.exp(_log_choose(g, kk) + _log_choose(m, rest) - whole), 0.0)


def dcg_policy(n_items: int, slate: int = SLATE, cut: int = CUT) -> F64:
    """pi by catalogue position. The number of slate-mates placed above a video at position r is
    hypergeometric: slate - 1 draws from the n_items - 1 others, of which r rank above it."""
    if slate > n_items:
        raise ValueError(f"a slate of {slate} from {n_items} items")
    discount = 1.0 / np.log2(np.arange(cut) + 2.0)
    r = np.arange(n_items)
    out = np.zeros(n_items)
    for above in range(cut):
        out += discount[above] * _hypergeom_pmf(above, n_items - 1, r, slate - 1)
    return np.asarray(out * slate / n_items / discount.sum(), dtype=np.float64)


def policy(metric: str, n_items: int) -> F64:
    if metric == "top100":
        return top_policy(n_items)
    if metric == "dcg10":
        return dcg_policy(n_items)
    raise ValueError(f"unknown metric {metric!r}")


def positions(scores: NDArray[np.floating]) -> NDArray[np.int16]:
    """Each video's place in each person's order, best first; ties go to the lower column."""
    order = np.argsort(-scores, axis=1, kind="stable")
    out = np.empty(scores.shape, dtype=np.int16)
    np.put_along_axis(out, order, np.arange(scores.shape[1], dtype=np.int16)[None, :], axis=1)
    return out


@dataclass(frozen=True)
class Exposure:
    """How often each group of people was shown each video: p(video | group), smoothed towards the
    whole log's share so that no logged pair has probability zero."""

    share: F64  # (groups, items), rows sum to one
    group: NDArray[np.int32]  # each person's group

    def p(self, user: NDArray[np.int32], item: NDArray[np.int32]) -> F64:
        return np.asarray(self.share[self.group[user], item], dtype=np.float64)


def exposure(
    user: NDArray[np.int32],
    item: NDArray[np.int32],
    n_users: int,
    n_items: int,
    n_groups: int = 5,
    prior_rows: float = 1000.0,
) -> Exposure:
    """Propensities from exposure counts alone, by video and by the person's activity: people are
    cut into equal groups by how many rows they have, and each group's shares are smoothed with
    `prior_rows` rows' worth of the overall shares (themselves smoothed by one row in all)."""
    rows = np.bincount(user, minlength=n_users)
    cuts = np.quantile(rows[rows > 0], np.linspace(0, 1, n_groups + 1)[1:-1])
    group = np.searchsorted(cuts, rows, side="left").astype(np.int32)
    overall = np.bincount(item, minlength=n_items) + 1.0 / n_items
    overall = overall / overall.sum()
    counts = np.zeros((n_groups, n_items))
    np.add.at(counts, (group[user], item), 1.0)
    share = (counts + prior_rows * overall) / (counts.sum(axis=1, keepdims=True) + prior_rows)
    return Exposure(share, group)


def logged(
    user: NDArray[np.int32],
    click: F64,
    p_item: F64,
    pi: F64,
    q_logged: F64 | None = None,
    q_target_by_user: F64 | None = None,
) -> Logged:
    """The rows as `ope.Logged`, with each person given equal weight. `pi` is the target policy's
    probability of the row's video and `p_item` the log's, both given the person."""
    counts = np.bincount(user)
    n_people = int((counts > 0).sum())
    p_user = counts[user] / len(user)
    level = 1.0 / (n_people * p_user)
    q_target = None if q_target_by_user is None else level * q_target_by_user[user]
    return Logged(click, p_user * p_item, pi / n_people, q_logged, q_target)


def per_user_terms(
    d: Logged, user: NDArray[np.int32], people: NDArray[np.int32], clip: float
) -> F64:
    """(people, 6) sums over each person's rows: pi * r, pi, w * r, w, the doubly robust term, and
    rows. Every estimate is a ratio of column sums, so a bootstrap over people is a reweighting."""
    w = np.minimum(d.p_target / d.p_log, clip)
    dr = np.zeros(len(w))
    if d.q_logged is not None and d.q_target is not None:
        dr = d.q_target + w * (d.reward - d.q_logged)
    at = np.searchsorted(people, user)
    cols = (d.p_target * d.reward, d.p_target, w * d.reward, w, dr, np.ones(len(w)))
    return np.stack([np.bincount(at, c, minlength=len(people)) for c in cols], axis=1)


def from_terms(sums: F64) -> dict[str, F64]:
    """The four estimates from column sums, of shape (..., 6)."""
    s = np.moveaxis(sums, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"naive": s[0] / s[1], "ips": s[2] / s[5], "snips": s[2] / s[3], "dr": s[4] / s[5]}


def resample_counts(n_people: int, n_boot: int, seed: int) -> NDArray[np.float32]:
    """How often each person is drawn in each bootstrap replicate."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, n_people), dtype=np.float32)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, n_people, n_people), minlength=n_people)
    return out


def kendall(a: F64, b: F64) -> float:
    """Kendall's tau-a between two orderings of the same rankers."""
    i, j = np.triu_indices(len(a), 1)
    return float(np.mean(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])))
