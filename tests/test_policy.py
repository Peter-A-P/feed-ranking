"""The two policy values: proper distributions, the slate policy against brute-force simulation,
and the estimators on a logged feed whose true value is known, through the same code the sealed
prediction uses."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import hypergeom

from lede.eval import policy as pol
from lede.eval.ope import dr, ips, naive, snips


@pytest.mark.parametrize("metric", pol.METRICS)
def test_each_policy_is_a_distribution_that_prefers_the_top(metric: str) -> None:
    pi = pol.policy(metric, 7583)
    assert pi.sum() == pytest.approx(1.0, abs=1e-9)
    assert np.all(np.diff(pi) <= 1e-12)


def test_the_slate_policy_is_the_discounted_top_ten_of_a_random_slate() -> None:
    n, slate, cut = 40, 12, 4
    rng = np.random.default_rng(0)
    clicks = rng.random(n)  # each item's click rate, by catalogue position
    disc = 1 / np.log2(np.arange(cut) + 2)
    picked = np.sort(rng.random((40_000, n)).argsort(axis=1)[:, :slate], axis=1)[:, :cut]
    draws = (clicks[picked] * disc).sum(axis=1) / disc.sum()
    exact = float(pol.dcg_policy(n, slate, cut) @ clicks)
    assert abs(np.mean(draws) - exact) < 4 * np.std(draws) / np.sqrt(len(draws))


def test_the_hypergeometric_is_scipys() -> None:
    r = np.arange(0, 60, 7)
    for k in (0, 1, 5):
        assert pol._hypergeom_pmf(k, 59, r, 11) == pytest.approx(hypergeom.pmf(k, 59, r, 11))


def test_positions_rank_best_first_and_break_ties_by_column() -> None:
    assert pol.positions(np.array([[0.1, 0.9, 0.9, 0.5]])).tolist() == [[3, 0, 1, 2]]


def test_exposure_shares_sum_to_one_and_never_give_a_logged_pair_zero() -> None:
    rng = np.random.default_rng(1)
    u, i = rng.integers(0, 50, 900).astype(np.int32), rng.integers(0, 30, 900).astype(np.int32)
    e = pol.exposure(u, i, 50, 31, prior_rows=20)
    assert e.share.sum(axis=1) == pytest.approx(1.0)
    assert e.p(u, i).min() > 0
    assert e.share.min() > 0  # item 30 was never shown


N_U, N_A = 60, 25


def _world() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    mu = rng.uniform(0.05, 0.7, (N_U, N_A))
    p0 = np.exp(-3 * mu + rng.normal(0, 0.4, mu.shape))
    p0 /= p0.sum(axis=1, keepdims=True)
    pi = pol.dcg_policy(N_A, slate=8, cut=3)[pol.positions(mu + rng.normal(0, 0.1, mu.shape))]
    return mu, p0, pi


def test_ips_and_dr_recover_the_value_with_people_unequally_active() -> None:
    mu, p0, pi = _world()
    truth = float((pi * mu).sum(axis=1).mean())
    active = np.random.default_rng(4).integers(3, 90, N_U)
    user = np.repeat(np.arange(N_U, dtype=np.int32), active)
    q = np.clip(mu + 0.08, 0, 1)  # a wrong reward model
    got: dict[str, list[float]] = {"ips": [], "dr": [], "naive": []}
    for s in range(300):
        rng = np.random.default_rng(100 + s)
        a = (rng.random(len(user))[:, None] > p0[user].cumsum(axis=1)).sum(axis=1).clip(max=N_A - 1)
        r = (rng.random(len(user)) < mu[user, a]).astype(np.float64)
        d = pol.logged(user, r, p0[user, a], pi[user, a], q[user, a], (pi * q).sum(axis=1))
        got["ips"].append(ips(d))
        got["dr"].append(dr(d))
        got["naive"].append(naive(d))

    def z(v: list[float]) -> float:
        return float(abs(np.mean(v) - truth) / (np.std(v, ddof=1) / np.sqrt(len(v))))

    assert z(got["ips"]) < 4
    assert z(got["dr"]) < 4
    assert z(got["naive"]) > 10


def test_per_user_terms_give_the_same_estimates_as_the_estimators() -> None:
    mu, p0, pi = _world()
    rng = np.random.default_rng(5)
    user = np.sort(rng.integers(0, N_U, 500)).astype(np.int32) * 2  # gaps in the numbering
    a = rng.integers(0, N_A, 500)
    r = rng.integers(0, 2, 500).astype(np.float64)
    q_by_user = np.zeros(2 * N_U)
    q_by_user[::2] = (pi * mu).sum(axis=1)
    d = pol.logged(user, r, p0[user // 2, a], pi[user // 2, a], mu[user // 2, a], q_by_user)
    people = np.unique(user)
    got = pol.from_terms(pol.per_user_terms(d, user, people, clip=2.0).sum(axis=0))
    want = {"naive": naive(d), "ips": ips(d, 2.0), "snips": snips(d, 2.0), "dr": dr(d, 2.0)}
    assert {k: float(v) for k, v in got.items()} == pytest.approx(want)


def test_kendall_counts_pairs() -> None:
    a = np.array([1.0, 2.0, 3.0])
    assert pol.kendall(a, a) == 1.0
    assert pol.kendall(a, -a) == -1.0
    assert pol.kendall(a, np.array([1.0, 3.0, 2.0])) == pytest.approx(1 / 3)
