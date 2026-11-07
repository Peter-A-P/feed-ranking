"""The estimators on a synthetic logged bandit whose true value is known exactly: IPS and DR
unbiased within tolerance over many seeds, SNIPS lower in variance, the naive estimate visibly
biased, clipping biased downward and reported."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from lede.eval.ope import Logged, diagnose, dr, estimate_all, ips, naive, snips

N_CTX, N_ACT, N_ROWS, N_SEEDS = 20, 6, 2000, 300


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    out: np.ndarray = e / e.sum(axis=1, keepdims=True)
    return out


@dataclass(frozen=True)
class Bandit:
    mu: np.ndarray  # true click rate by context and item
    p0: np.ndarray  # logging policy, which favours the worse items
    pi: np.ndarray  # target policy, which favours the better ones
    q: np.ndarray  # a deliberately wrong reward model

    @property
    def truth(self) -> float:
        return float((self.pi * self.mu).sum(axis=1).mean())


def _bandit() -> Bandit:
    rng = np.random.default_rng(2026)
    mu = rng.uniform(0.05, 0.6, size=(N_CTX, N_ACT))
    p0 = _softmax(-4 * mu + rng.normal(0, 0.3, mu.shape))
    pi = _softmax(6 * mu)
    q = np.clip(mu + rng.normal(0, 0.1, mu.shape) + 0.05, 0, 1)
    return Bandit(mu, p0, pi, q)


B = _bandit()


def _log(seed: int) -> Logged:
    rng = np.random.default_rng(seed)
    x = rng.integers(0, N_CTX, N_ROWS)
    cum = B.p0[x].cumsum(axis=1)
    a = (rng.random(N_ROWS)[:, None] > cum).sum(axis=1)
    r = (rng.random(N_ROWS) < B.mu[x, a]).astype(np.float64)
    return Logged(
        reward=r,
        p_log=B.p0[x, a],
        p_target=B.pi[x, a],
        q_logged=B.q[x, a],
        q_target=(B.pi[x] * B.q[x]).sum(axis=1),
    )


@pytest.fixture(scope="module")
def runs() -> dict[str, np.ndarray]:
    rows = [estimate_all(_log(s)) | {"ips_clip": ips(_log(s), clip=3.0)} for s in range(N_SEEDS)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def _bias_in_se(values: np.ndarray) -> float:
    return float(abs(values.mean() - B.truth) / (values.std(ddof=1) / np.sqrt(len(values))))


def test_ips_is_unbiased(runs: dict[str, np.ndarray]) -> None:
    assert _bias_in_se(runs["ips"]) < 4


def test_doubly_robust_is_unbiased_with_a_wrong_reward_model(runs: dict[str, np.ndarray]) -> None:
    assert _bias_in_se(runs["dr"]) < 4


def test_snips_has_lower_variance_than_ips(runs: dict[str, np.ndarray]) -> None:
    assert runs["snips"].var() < runs["ips"].var()
    # Its bias is of order 1/n: small against the truth at this size.
    assert abs(runs["snips"].mean() - B.truth) < 0.01


def test_the_naive_estimate_is_biased_toward_what_the_logger_showed(
    runs: dict[str, np.ndarray],
) -> None:
    assert _bias_in_se(runs["naive"]) > 20
    assert runs["naive"].mean() < B.truth


def test_clipping_biases_ips_downward(runs: dict[str, np.ndarray]) -> None:
    assert runs["ips_clip"].mean() < B.truth
    assert runs["ips_clip"].var() < runs["ips"].var()


def test_the_diagnostic_reports_what_clipping_did() -> None:
    d = _log(0)
    raw = diagnose(d)
    clipped = diagnose(d, clip=3.0)
    assert raw.mean_weight == pytest.approx(1.0, abs=0.1)  # both policies are proper
    assert raw.n_clipped == 0 and raw.weight_removed_fraction == 0.0
    assert clipped.n_clipped == int((d.p_target / d.p_log > 3.0).sum()) > 0
    assert 0 < clipped.weight_removed_fraction < 1
    assert clipped.ess > raw.ess


def test_identical_policies_make_every_estimator_the_sample_mean() -> None:
    r = np.array([1.0, 0.0, 1.0, 1.0])
    p = np.array([0.2, 0.5, 0.3, 0.2])
    d = Logged(r, p, p, q_logged=np.zeros(4), q_target=np.zeros(4))
    assert ips(d) == snips(d) == dr(d) == pytest.approx(0.75)
    assert naive(d) == pytest.approx((0.2 + 0.3 + 0.2) / 1.2)


def test_a_logged_row_with_zero_logging_probability_is_refused() -> None:
    with pytest.raises(ValueError):
        Logged(np.ones(2), np.array([0.5, 0.0]), np.array([0.5, 0.5]))


def test_doubly_robust_without_a_reward_model_is_refused() -> None:
    d = Logged(np.ones(2), np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        dr(d)
