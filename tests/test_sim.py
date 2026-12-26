"""The simulated reader and the loop: fixed interests stay fixed, examination does what it says, the
measures agree with hand counts, and conditions differ only in what they are meant to."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lede.sim import collapse, prepare
from lede.sim.conditions import BY_NAME
from lede.sim.loop import World, add_clicks, explore, run, top, vary
from lede.sim.reader import (
    FEATURES,
    ClickModel,
    Interests,
    StoryTable,
    calibration_error,
    clicks,
    examination,
    features,
)

S, DIM, CATS = 401, 8, 6


def _table() -> StoryTable:
    rng = np.random.default_rng(0)
    cat = np.r_[0, rng.integers(1, CATS + 1, S - 1)].astype(np.int32)
    centre = rng.normal(size=(CATS + 1, DIM))
    v = centre[cat] + 0.5 * rng.normal(size=(S, DIM))
    v = (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)
    ones = np.ones(S, np.float32)
    return StoryTable(
        cat, cat * 2, v, ones, ones, np.full(CATS + 1, 0.1, np.float32),
        np.full(2 * CATS + 1, 0.1, np.float32),
    )  # fmt: skip


def _world(readers: int = 60) -> World:
    rng = np.random.default_rng(1)
    h = rng.integers(1, S, (readers, 6)).astype(np.int32)
    h[: readers // 2, :3] = 0
    return World(_table(), [np.arange(1, 200), np.arange(150, S)], h)


class MeanRanker:
    """Ranks by the mean of the history's vectors, and keeps what it was trained on."""

    def __init__(self, t: StoryTable) -> None:
        self.t = t
        self.seen: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def vectors(self, histories: np.ndarray, pool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return Interests.from_histories(histories, self.t).mean, self.t.vectors[pool]

    def train(self, h: np.ndarray, shown: np.ndarray, w: np.ndarray, seed: int) -> float:
        self.seen.append((h.copy(), shown.copy(), w.copy()))
        return 0.0


def _likes_similar(x: np.ndarray) -> np.ndarray:
    return np.clip(0.1 + 0.6 * x[:, FEATURES.index("similarity")], 0, 1).astype(np.float64)


def _run(
    name: str, alpha: float = 0.0, eta: float = 1.0, rounds: int = 4
) -> tuple[list[dict[str, Any]], MeanRanker]:
    w = _world()
    ranker = MeanRanker(w.table)
    return run(w, ranker, _likes_similar, BY_NAME[name], eta, alpha, 0, rounds, 50), ranker


def test_interests_are_the_history_by_hand() -> None:
    t = _table()
    x = Interests.from_histories(np.array([[0, 0, 5], [7, 7, 9], [0, 0, 0]], np.int32), t)
    assert np.allclose(x.mean[1], (2 * t.vectors[7] + t.vectors[9]) / 3)
    assert x.length.tolist() == [1, 3, 0]
    assert x.category[0, t.category[5]] == 1
    assert np.allclose(x.category.sum(axis=1), [1, 1, 0])
    assert not x.mean[2].any()


def test_with_alpha_zero_no_interest_ever_changes() -> None:
    t = _table()
    x = Interests.from_histories(_world().histories, t)
    before = x.mean.copy(), x.category.copy(), x.subcategory.copy()
    x.drift(np.array([0, 0, 3]), np.array([5, 6, 7]), t, 0.0)
    assert all(
        np.array_equal(a, b)
        for a, b in zip(before, (x.mean, x.category, x.subcategory), strict=True)
    )


def test_drift_moves_toward_the_clicked_story_in_order() -> None:
    t = _table()
    x = Interests.from_histories(np.array([[5, 6]], np.int32), t)
    start = x.mean[0].copy()
    x.drift(np.array([0, 0]), np.array([10, 11]), t, 0.2)
    want = 0.8 * (0.8 * start + 0.2 * t.vectors[10]) + 0.2 * t.vectors[11]
    assert np.allclose(x.mean[0], want)
    assert x.category[0].sum() == pytest.approx(1)


def test_features_for_the_fit_are_the_loops_own() -> None:
    import pandas as pd

    w = _world()
    rng = np.random.default_rng(2)
    user, story = rng.integers(0, 60, 300), rng.integers(1, S, 300)
    rows = pd.DataFrame({"user": user, "story": story})
    got = prepare.pair_features(rows, w.histories, w.table, chunk=7)
    want = features(Interests.from_histories(w.histories, w.table), user, story, w.table)
    assert got.shape[1] == len(FEATURES)
    assert np.allclose(got, want)


def test_clicks_fall_with_place_as_examination_says() -> None:
    assert examination(4, 1.0).tolist() == pytest.approx([1, 1 / 2, 1 / 3, 1 / 4])
    t, n = _table(), 40_000
    x = Interests.from_histories(np.ones((n, 1), np.int32), t)
    shown = np.tile(np.arange(1, 11), (n, 1))
    draw = np.random.default_rng(0).random(shown.shape)
    hit = clicks(shown, x, t, lambda f: np.full(len(f), 0.5), 1.0, draw)
    assert np.allclose(hit.mean(axis=0), 0.5 / np.arange(1, 11), atol=0.01)


def test_the_calibration_error_by_hand() -> None:
    p, y = np.array([0.2, 0.4, 0.5]), np.array([0, 1, 1], np.int8)
    c = calibration_error(p, y, np.array([1, 1, 3], np.int32))
    assert c["group"] == [1, 3]
    assert c["mean_absolute_gap"] == pytest.approx((2 * 0.2 + 0.5) / 3)


def test_the_click_model_interpolates_its_calibration() -> None:
    class Raw:
        def inplace_predict(self, x: np.ndarray) -> np.ndarray:
            return x[:, 0]

    m = ClickModel(Raw(), np.array([0.0, 1.0]), np.array([0.0, 0.1]))
    assert m(np.array([[0.5], [2.0]], np.float32)).tolist() == pytest.approx([0.05, 0.1])


def test_entropy_gini_and_collapse_by_hand() -> None:
    e = collapse.list_entropy(np.array([[1, 1, 1, 1], [1, 2, 1, 2], [4, 3, 2, 1]], np.int32))
    assert e.tolist() == pytest.approx([0, np.log(2), np.log(4)])
    assert collapse.gini(np.array([5, 5, 5])) == pytest.approx(0)
    assert collapse.gini(np.array([0, 0, 0, 8])) == pytest.approx(0.75)
    got = collapse.exposure(np.array([[10, 20], [10, 30]]), np.array([10, 20, 30, 40]))
    assert got["coverage"] == 0.75
    assert collapse.rounds_to_collapse([2.0, 1.5, 1.0, 0.99, 1.2]) == 3
    assert collapse.rounds_to_collapse([2.0, 1.5, 1.0]) is None


def test_top_never_returns_a_blocked_story() -> None:
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=(30, 4)).astype(np.float32), rng.normal(size=(50, 4)).astype(np.float32)
    s = u @ v.T
    blocked = (np.repeat(np.arange(30), 2), np.argsort(-s, axis=1)[:, :2].reshape(-1))
    rows, scores = top(u, v, blocked, 5, chunk=7)
    assert np.array_equal(rows, np.argsort(-s, axis=1)[:, 2:7])
    assert np.all(np.diff(scores, axis=1) <= 0)


def test_random_slots_are_new_to_the_reader_and_about_as_many_as_asked() -> None:
    pool = np.arange(100, 400)
    shown = np.tile(np.arange(100, 110), (4000, 1))
    read = np.zeros((4000, 300), bool)
    read[:, 10:150] = True
    out = explore(shown, pool, read, 0.05, np.random.default_rng(0))
    changed = out != shown
    assert changed.mean() == pytest.approx(0.05, abs=0.005)
    # Never one already read; a story moved out of one slot may be drawn for another.
    assert not ((out >= 110) & (out < 250)).any()
    assert all(len(set(r)) == 10 for r in out.tolist())


def test_variety_widens_the_list_and_keeps_the_first_story() -> None:
    w = _world()
    u, v = MeanRanker(w.table).vectors(w.histories, w.pools[0])
    rows, scores = top(u, v, (np.array([], int), np.array([], int)), 60)
    stories = w.pools[0][rows]
    out = vary(stories, scores, w.table.vectors, 0.5, 10)
    assert np.array_equal(out[:, 0], stories[:, 0])
    entropy = [collapse.list_entropy(w.table.category[x]).mean() for x in (stories[:, :10], out)]
    assert entropy[1] > entropy[0]


def test_clicks_join_the_history_newest_last() -> None:
    h = np.array([[0, 1, 2], [3, 4, 5]], np.int32)
    add_clicks(h, np.array([[7, 8, 9], [7, 8, 9]]), np.array([[True, False, True], [False] * 3]))
    assert h.tolist() == [[2, 7, 9], [3, 4, 5]]
    add_clicks(h, np.array([[1, 2, 3, 4], [1, 2, 3, 4]]), np.array([[True] * 4, [False] * 4]))
    assert h.tolist() == [[2, 3, 4], [3, 4, 5]]


def test_a_reader_is_never_shown_what_they_have_read() -> None:
    w = _world()
    records, ranker = _run("explore", rounds=6)
    assert len(records) == 7
    for h, shown, _ in ranker.seen:
        assert not (h[:, None, :] == shown[:, :, None]).any()
    assert all(r["model"]["entropy"] >= 0 for r in records)
    assert len(w.pools) == 2


def test_conditions_share_round_zero_and_weights_are_one_over_examination() -> None:
    (naive, a), (weighted, b) = _run("naive"), _run("weighted")
    assert {k: v for k, v in naive[0].items()} == {k: v for k, v in weighted[0].items()}
    assert set(np.unique(a.seen[0][2])) <= {0.0, 1.0}
    place = np.nonzero(b.seen[0][2])[1]
    assert np.allclose(b.seen[0][2][b.seen[0][2] > 0], place + 1)


def test_the_reference_never_trains_and_starts_from_the_same_feed() -> None:
    (naive, _), (frozen, ranker) = _run("naive"), _run("frozen")
    assert ranker.seen == []
    assert "loss" not in frozen[0]
    assert frozen[0]["entropy"] == naive[0]["entropy"]
    assert frozen[0]["clicks"] == naive[0]["clicks"]


def test_variety_changes_the_feed_and_not_the_rankers_own_first_ten() -> None:
    naive, mmr = _run("naive")[0], _run("mmr")[0]
    assert mmr[0]["model"] == naive[0]["model"]
    assert mmr[0]["entropy"] > naive[0]["entropy"]


def test_the_world_is_read_back_as_written(tmp_path: Path) -> None:
    w = _world()
    prepare.save(w, tmp_path)
    r = prepare.load(tmp_path)
    assert np.array_equal(r.histories, w.histories)
    assert [p.tolist() for p in r.pools] == [p.tolist() for p in w.pools]
    assert np.array_equal(r.table.vectors, w.table.vectors)


def test_retraining_follows_the_reference_loss_and_learns() -> None:
    pytest.importorskip("tensorflow")
    from lede.models.twotower import TowerConfig, build
    from lede.sim.ranker import RetrainConfig, TwoTowerRanker, list_loss_reference

    w = _world()
    t = w.table
    tower = TowerConfig(temperature=0.1, logq=False, dim=16, hidden=16, category_dim=4)
    model = build(t.vectors, t.category, t.subcategory, np.zeros((2, 6), np.int32), tower)
    r = TwoTowerRanker(model, S, tower, RetrainConfig(epochs=30, batch=20))
    shown = np.stack([np.random.default_rng(i).permutation(w.pools[0])[:10] for i in range(60)])
    click = np.zeros((60, 10), np.float32)
    click[:, 3] = 4.0
    click[::2, 0] = 1.0
    u, v = r.vectors(w.histories, np.arange(S))
    want = list_loss_reference(np.einsum("bd,bkd->bk", u, v[shown]) / 0.1, click)
    got = float(r.loss(w.histories, shown.astype(np.int32), click))
    assert got == pytest.approx(want, rel=1e-4)
    r.train(w.histories, shown, click, 0)
    assert float(r.loss(w.histories, shown.astype(np.int32), click)) < want - 0.1


def test_the_grid_is_every_combination_once_and_the_centre_first() -> None:
    from lede.sim.grid import name, plan

    runs = plan()
    assert len(runs) == len({name(*r) for r in runs}) == 6 * 9 * 3
    assert {r[1:3] for r in runs[:18]} == {(1.0, 0.05)}
    assert plan(centre=True) == runs[:18]
    assert {r[2] for r in runs} == {0.0, 0.05, 0.2}
