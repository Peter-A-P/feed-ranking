"""Off-policy estimators: naive, inverse propensity with clipping, self-normalised inverse
propensity, and doubly robust, with the propensity diagnostic printed before any weighted number.

Used on KuaiRand only (never on MIND, whose impressions carry no propensities). Each logged row
is one exposure: the logging policy showed item `a` to context `x` with probability `p0`; the
target ranker would show it with probability `pi`; the reward `r` was observed. The estimand is
the target's expected reward per row, V = E_x[ sum_a pi(a|x) E[r | x, a] ].

The conventions are 01's: clipping is stated and its effect reported (how many weights it
touched, how much weight it removed), and the diagnostic (effective sample size, largest weight,
mean weight, which should sit near one when both policies are proper distributions) comes first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class Logged:
    reward: F64  # r_i
    p_log: F64  # p0(a_i | x_i), the logging policy's probability of the logged item
    p_target: F64  # pi(a_i | x_i), the target ranker's probability of the same item
    q_logged: F64 | None = None  # reward model at the logged item, q(x_i, a_i)
    q_target: F64 | None = None  # reward model averaged over the target, sum_a pi(a|x_i) q(x_i, a)

    def __post_init__(self) -> None:
        n = len(self.reward)
        for name in ("p_log", "p_target", "q_logged", "q_target"):
            v = getattr(self, name)
            if v is not None and len(v) != n:
                raise ValueError(f"{name} has {len(v)} rows, reward has {n}")
        if np.any(self.p_log <= 0):
            raise ValueError("a logged item has zero logging probability; it could not be logged")
        if np.any(self.p_target < 0):
            raise ValueError("negative target probability")


@dataclass(frozen=True)
class Diagnostic:
    n: int
    mean_weight: float
    max_weight: float
    ess: float  # (sum w)^2 / sum w^2
    ess_fraction: float
    clip: float | None
    n_clipped: int
    weight_removed_fraction: float  # share of total raw weight cut off by clipping

    def __str__(self) -> str:
        clip = "none" if self.clip is None else f"{self.clip:g}"
        return (
            f"n={self.n} mean_w={self.mean_weight:.3f} max_w={self.max_weight:.1f} "
            f"ess={self.ess:.0f} ({100 * self.ess_fraction:.1f}%) clip={clip} "
            f"clipped={self.n_clipped} weight_removed={100 * self.weight_removed_fraction:.1f}%"
        )


def weights(d: Logged, clip: float | None = None) -> F64:
    w = d.p_target / d.p_log
    return np.minimum(w, clip) if clip is not None else w


def diagnose(d: Logged, clip: float | None = None) -> Diagnostic:
    raw = weights(d)
    w = weights(d, clip)
    total = float(raw.sum())
    ess = float(w.sum() ** 2 / (w**2).sum()) if (w**2).sum() > 0 else 0.0
    return Diagnostic(
        n=len(w),
        mean_weight=float(raw.mean()),
        max_weight=float(raw.max()),
        ess=ess,
        ess_fraction=ess / len(w),
        clip=clip,
        n_clipped=int((raw > clip).sum()) if clip is not None else 0,
        weight_removed_fraction=float((raw - w).sum() / total) if total > 0 else 0.0,
    )


def naive(d: Logged) -> float:
    """The logged rewards as they are, weighted by how often the target would show each item,
    with no correction for how often the logging policy showed it."""
    return float((d.p_target * d.reward).sum() / d.p_target.sum())


def ips(d: Logged, clip: float | None = None) -> float:
    return float((weights(d, clip) * d.reward).mean())


def snips(d: Logged, clip: float | None = None) -> float:
    w = weights(d, clip)
    return float((w * d.reward).sum() / w.sum())


def dr(d: Logged, clip: float | None = None) -> float:
    if d.q_logged is None or d.q_target is None:
        raise ValueError("doubly robust needs a reward model (q_logged and q_target)")
    w = weights(d, clip)
    return float((d.q_target + w * (d.reward - d.q_logged)).mean())


ESTIMATORS = ("naive", "ips", "snips", "dr")


def estimate_all(d: Logged, clip: float | None = None) -> dict[str, float]:
    out = {"naive": naive(d), "ips": ips(d, clip), "snips": snips(d, clip)}
    if d.q_logged is not None and d.q_target is not None:
        out["dr"] = dr(d, clip)
    return out
