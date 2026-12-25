"""KuaiRand's loader and the rankers that run without TensorFlow or XGBoost, on a small made-up
log; the two-tower and the boosted ranker where their packages are installed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lede.data import kuairand as kr
from lede.models import kuai_rates, mf

N_U, N_I = 60, 40


def _log(rng: np.random.Generator, n: int, days: list[int]) -> pd.DataFrame:
    u, i = rng.integers(0, N_U, n), rng.integers(0, N_I, n)
    taste = np.where((u % 2) == (i % 2), 0.8, 0.15)  # half the people like half the videos
    return pd.DataFrame(
        {
            "user_id": u * 3,
            "video_id": i * 2 + 1,
            "date": rng.choice(days, n),
            "is_click": (rng.random(n) < taste).astype(int),
            "is_rand": 0,
            "tab": 1,
        }
    )


def _frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    users = pd.DataFrame({"user_id": np.arange(N_U) * 3})
    for c in kr.USER_CATEGORIES:
        users[c] = rng.choice(["a", "b"], N_U)
    for c in ("follow_user_num", "fans_user_num", "friend_user_num", "register_days"):
        users[c] = rng.integers(0, 100, N_U)
    users["onehot_feat0"] = [np.nan, *([1.0] * (N_U - 1))]
    videos = pd.DataFrame({"video_id": np.arange(N_I) * 2 + 1})
    for c in ("video_type", "upload_type", "music_type"):
        videos[c] = "x"
    videos["tag"] = [f"{i % 2},9" for i in range(N_I)]
    videos["video_duration"] = [np.nan, *([1000.0] * (N_I - 1))]
    train = _log(rng, 8000, [20220418, 20220419, 20220420, 20220421])
    return users.sample(frac=1, random_state=0), videos, train, _log(rng, 500, [20220422, 20220508])


@pytest.fixture(scope="module")
def kuai() -> kr.Kuai:
    return kr.build(*_frames())


def test_rows_point_at_the_right_people_and_videos(kuai: kr.Kuai) -> None:
    train = _frames()[2]
    assert np.array_equal(kuai.user_ids[kuai.train.user], train["user_id"])
    assert np.array_equal(kuai.item_ids[kuai.train.item], train["video_id"])
    assert len(np.unique(kuai.item_cat[:, 3])) == 2  # the first tag only
    assert np.isfinite(kuai.item_num).all() and np.isfinite(kuai.user_num).all()


def test_an_unknown_id_a_random_row_and_an_overlap_are_refused() -> None:
    users, videos, train, held = _frames()
    with pytest.raises(ValueError, match="not in the feature tables"):
        kr.build(users, videos.iloc[1:], train, held)
    with pytest.raises(ValueError, match="randomly exposed"):
        kr.build(users, videos, train.assign(is_rand=[1] + [0] * (len(train) - 1)), held)
    with pytest.raises(ValueError, match="overlap"):
        kr.build(users, videos, held, train)


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    a, b = s[y == 1], s[y == 0]
    return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())


def test_matrix_factorisation_learns_taste_and_agrees_with_its_matrix(kuai: kr.Kuai) -> None:
    r, h = kuai.train, kuai.held_out
    f = mf.fit(r.user, r.item, r.click, N_U, N_I, rank=4, reg=5.0, sweeps=10)
    assert _auc(h.click, f.pairs(h.user, h.item)) > 0.75
    m = f.matrix(np.arange(N_U, dtype=np.int32))
    assert m[h.user, h.item] == pytest.approx(f.pairs(h.user, h.item), abs=1e-5)


def test_als_half_step_is_the_ridge_solution_across_chunks() -> None:
    rng = np.random.default_rng(2)
    key = rng.integers(0, 5, 200).astype(np.int32)
    x, y = rng.normal(size=(200, 3)), rng.normal(size=200)
    order = np.argsort(key, kind="stable")
    got = mf._solve(key, order, x, y, 6, reg=0.7, chunk=17)
    for j in range(5):
        a, b = x[key == j], y[key == j]
        want = np.linalg.solve(a.T @ a + 0.7 * np.eye(3), a.T @ b)
        assert got[j] == pytest.approx(want)
    assert np.all(got[5] == 0)


def test_the_logistic_fit_recovers_known_coefficients() -> None:
    rng = np.random.default_rng(3)
    x = np.c_[np.ones(60_000), rng.normal(size=(60_000, 2))]
    beta = np.array([-0.5, 1.0, -0.7])
    y = (rng.random(60_000) < kuai_rates.sigmoid(x @ beta)).astype(np.float64)
    assert kuai_rates.fit_logistic(x, y) == pytest.approx(beta, abs=0.05)


def test_the_reward_model_is_calibrated_and_its_matrix_matches(kuai: kr.Kuai) -> None:
    q = kuai_rates.reward_model(kuai, kuai.train, fit_days=2)
    h = kuai.held_out
    p = q.q(h.user, h.item)
    assert abs(p.mean() - h.click.mean()) < 0.06
    assert q.matrix(h.user[:9])[np.arange(9), h.item[:9]] == pytest.approx(p[:9])


def test_rates_for_the_last_days_do_not_see_them(kuai: kr.Kuai) -> None:
    late = kuai_rates.last_days(kuai.train, 2)
    assert set(kuai.train.day[late]) == {20220420, 20220421}
    assert kuai_rates.rates(kuai, kuai.train.where(~late)).item_n.sum() == (~late).sum()


def test_the_boosted_ranker_learns_and_its_matrix_matches(kuai: kr.Kuai) -> None:
    pytest.importorskip("xgboost")
    from lede.models import gbdt

    b = gbdt.fit(kuai, kuai.train, rounds=20, seed=0, fit_days=2)
    h = kuai.held_out
    m = b.matrix(np.arange(N_U, dtype=np.int32))
    assert m.shape == (N_U, N_I)
    assert m[h.user, h.item] == pytest.approx(b.pairs(h.user, h.item), abs=1e-5)


def test_the_towers_learn_taste_with_and_without_weights(kuai: kr.Kuai) -> None:
    pytest.importorskip("tensorflow")
    from lede.models import kuai_towers as kt

    cfg = kt.KuaiTowerConfig(dim=8, hidden=16, batch=256, learning_rate=1e-2)
    r, h = kuai.train, kuai.held_out
    for w in (None, kt.training_weights(np.linspace(0.01, 1, len(r)), cfg.weight_cap)):
        model = kt.build(kuai, cfg, seed=0)
        kt.train(model, r, cfg, epochs=12, seed=0, weight=w)
        assert _auc(h.click, kt.vectors(model, kuai).pairs(h.user, h.item)) > 0.7


def test_the_weights_reach_the_loss(kuai: kr.Kuai) -> None:
    """Weight on the clicked rows alone must teach the towers that everything is clicked."""
    pytest.importorskip("tensorflow")
    from lede.models import kuai_towers as kt

    cfg = kt.KuaiTowerConfig(dim=8, hidden=16, batch=256, learning_rate=1e-2)
    r, h = kuai.train, kuai.held_out
    mean = {}
    for name, w in (("even", None), ("clicks", 2.0 * r.click)):
        model = kt.build(kuai, cfg, seed=0)
        kt.train(model, r, cfg, epochs=4, seed=0, weight=w)
        mean[name] = float(kt.vectors(model, kuai).pairs(h.user, h.item).mean())
    assert mean["clicks"] > mean["even"] + 2


def test_training_weights_are_capped_with_mean_one() -> None:
    from lede.models.kuai_towers import training_weights

    w = training_weights(np.array([1e-6, 0.1, 0.2, 0.5] + [0.4] * 96), cap=10)
    assert w.mean() == pytest.approx(1.0)
    assert w[1] > w[2] > w[3]
