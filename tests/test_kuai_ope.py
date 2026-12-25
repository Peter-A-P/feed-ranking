"""The sealed prediction end to end on a made-up feed: the ordinary log favours what people click,
the random log is even, and the true value of each ranker is known."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lede.data.kuairand import Kuai, Rows
from lede.eval import kuai_ope as ko
from lede.eval import policy as pol

N_U, N_I = 400, 150


class Table:
    """A ranker, or a reward model, that is a table."""

    def __init__(self, t: np.ndarray) -> None:
        self.t = t

    def matrix(self, users: np.ndarray) -> np.ndarray:
        out: np.ndarray = self.t[users]
        return out

    def q(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        out: np.ndarray = self.t[u, i]
        return out


def _rows(rng: np.random.Generator, mu: np.ndarray, p: np.ndarray, n: int) -> Rows:
    u = rng.integers(0, N_U, n).astype(np.int32)
    i = rng.choice(N_I, n, p=p).astype(np.int32)
    y = (rng.random(n) < mu[u, i]).astype(np.float64)
    tab = np.where(rng.random(n) < 0.8, 1, 0).astype(np.int32)
    return Rows(u, i, y, np.full(n, 20220425, np.int32), tab)


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, ...]:
    rng = np.random.default_rng(0)
    item = rng.normal(0, 1, N_I)
    mu = 1 / (1 + np.exp(-(item[None, :] + rng.normal(0, 0.5, (N_U, N_I)) - 0.5)))
    p = np.exp(1.2 * item)
    p /= p.sum()
    held = _rows(rng, mu, p, 40_000)
    none = np.zeros((N_U, 0), np.int32)
    k = Kuai(
        np.arange(N_U), np.arange(N_I), none, none, none.astype(np.float32),
        none.astype(np.float32), held, held,
    )  # fmt: skip
    rankers = {
        "good": Table(mu),
        "fair": Table(mu + rng.normal(0, 0.25, mu.shape)),
        "bad": Table(-mu),
    }
    work = tmp_path_factory.mktemp("ope")
    sealed = ko.estimate(k, rankers, Table(np.clip(mu + 0.05, 0, 1)), work, 60, log=lambda _: None)
    sealed = json.loads(json.dumps(sealed))
    random_rows = _rows(rng, mu, np.full(N_I, 1 / N_I), 60_000)
    return k, mu, rankers, work, sealed, random_rows


def test_the_truth_and_the_corrected_estimates_find_the_known_value(made: tuple[Any, ...]) -> None:
    k, mu, rankers, work, sealed, random_rows = made
    out = ko.reveal(k, random_rows, sealed, work)
    for m in pol.METRICS:
        got = out["scopes"]["tab1"]["metrics"][m]
        for name, r in rankers.items():
            value = float((pol.policy(m, N_I)[pol.positions(r.t)] * mu).sum(axis=1).mean())
            assert got["rankers"][name]["truth"]["point"] == pytest.approx(value, abs=0.025)
            assert abs(got["rankers"][name]["error"]["dr"]["point"]) < 0.03
        assert got["estimators"]["dr"]["kendall_tau"]["point"] == 1.0
        assert got["estimators"]["dr"]["picks_the_best_ranker"]


def test_the_random_log_is_described(made: tuple[Any, ...]) -> None:
    k, _, _, work, sealed, random_rows = made
    d = ko.reveal(k, random_rows, sealed, work)["scopes"]["all_tabs"]["random_log"]
    assert d["rows_of_the_same_people"] <= d["rows"] == 60_000
    assert d["chi2_per_df_of_even_exposure"] == pytest.approx(1.0, abs=0.5)


def test_changed_orders_are_refused_at_the_reveal(made: tuple[Any, ...], tmp_path: Path) -> None:
    k, _, _, work, sealed, random_rows = made
    for f in work.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    p = np.load(tmp_path / "positions-good.npy")
    np.save(tmp_path / "positions-good.npy", p[:, ::-1])
    with pytest.raises(ValueError, match="positions-good"):
        ko.reveal(k, random_rows, sealed, tmp_path)


def test_auc_over_rows_gives_ties_half_credit() -> None:
    y = np.array([1.0, 0.0, 1.0, 0.0])
    assert ko.auc(y, np.array([2.0, 1.0, 1.0, 0.0])) == pytest.approx(0.875)


def test_the_explanation_sees_that_the_platform_picked_its_audience(made: tuple[Any, ...]) -> None:
    k, mu, _, work, _, random_rows = made
    # A platform that shows a video mostly to people who like it, on the same videos.
    rng = np.random.default_rng(9)
    u, i = rng.integers(0, N_U, 90_000), rng.integers(0, N_I, 90_000)
    liked = rng.random(len(u)) < mu[u, i]
    u, i = u[liked].astype(np.int32), i[liked].astype(np.int32)
    y = (rng.random(len(u)) < mu[u, i]).astype(np.float64)
    n = len(u)
    held = Rows(u, i, y, np.full(n, 20220425, np.int32), np.ones(n, np.int32))
    chosen = Kuai(
        k.user_ids, k.item_ids, k.user_cat, k.item_cat, k.user_num, k.item_num, held, held
    )
    out = ko.explain(chosen, random_rows, work, names=("good",))
    same = out["same_videos_tab1"]
    gap = same["mean_click_rate_when_the_platform_chose"]
    assert gap > same["mean_click_rate_when_chance_chose"] + 0.02
    t = out["truth_dcg10_tab1_by_exposure_assumption"]["good"]
    assert t["even"] == pytest.approx(t["observed"], abs=0.02)
