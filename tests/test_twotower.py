"""The two-tower's loss: the NumPy reference by hand, and the Keras version held to it (the
latter only where TensorFlow is installed, which is the rented Linux machine)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lede.models.twotower import TowerConfig, log_q, sampled_softmax_reference


def test_log_q_is_the_log_share_of_clicks_with_a_floor() -> None:
    lq = log_q(np.array([1, 1, 2, 1], dtype=np.int32), 4)
    np.testing.assert_allclose(np.exp(lq), [0.25, 0.75, 0.25, 0.25])


def test_reference_loss_by_hand() -> None:
    u = np.array([[1, 0], [0, 1]], dtype=np.float32)
    v = np.array([[1, 0], [0, 1]], dtype=np.float32)
    items = np.array([1, 2], dtype=np.int32)
    # logits [[1, 0], [0, 1]] at temperature 1; each row's loss is log(1 + e^-1)
    want = math.log(1 + math.exp(-1))
    assert math.isclose(sampled_softmax_reference(u, v, items, None, 1.0), want, rel_tol=1e-6)
    # the correction subtracts log q of the column's story
    lq = np.log(np.array([0.0, 0.5, 0.25], dtype=np.float32) + 1e-30).astype(np.float32)
    row0 = -math.log(math.exp(1 - lq[1]) / (math.exp(1 - lq[1]) + math.exp(0 - lq[2])))
    row1 = -math.log(math.exp(1 - lq[2]) / (math.exp(0 - lq[1]) + math.exp(1 - lq[2])))
    got = sampled_softmax_reference(u, v, items, lq, 1.0)
    assert math.isclose(got, (row0 + row1) / 2, rel_tol=1e-5)


def test_a_story_twice_in_a_batch_is_not_its_own_negative() -> None:
    u = np.array([[1, 0], [1, 0]], dtype=np.float32)
    v = np.array([[1, 0], [1, 0]], dtype=np.float32)
    items = np.array([3, 3], dtype=np.int32)
    assert sampled_softmax_reference(u, v, items, None, 0.1) == pytest.approx(0.0, abs=1e-6)


def test_the_keras_loss_matches_the_reference() -> None:
    pytest.importorskip("tensorflow")
    from lede.models import twotower as tt

    rng = np.random.default_rng(0)
    n_stories, n_users, length = 30, 12, 5
    text = rng.normal(size=(n_stories, 8)).astype(np.float32)
    text[0] = 0
    cat = rng.integers(1, 4, n_stories).astype(np.int32)
    sub = rng.integers(1, 6, n_stories).astype(np.int32)
    hist = rng.integers(0, n_stories, (n_users, length)).astype(np.int32)
    cfg = TowerConfig(temperature=0.1, dim=8, hidden=16, category_dim=4, batch=6, epochs=2)
    model = tt.build(text, cat, sub, hist, cfg)
    uidx = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    sidx = np.array([3, 7, 7, 9, 11, 2], dtype=np.int32)
    lq = log_q(rng.integers(1, n_stories, 100).astype(np.int32), n_stories)
    got = float(tt.batch_loss(model, uidx, sidx, lq, cfg))
    u = tt.user_vectors(model, uidx)
    v = tt.story_vectors(model, n_stories)[sidx]
    want = sampled_softmax_reference(u, v, sidx, lq, cfg.temperature)
    assert got == pytest.approx(want, rel=1e-4)
    epochs = tt.train(
        model,
        rng.integers(1, n_users, 60).astype(np.int32),
        rng.integers(1, n_stories, 60).astype(np.int32),
        lq,
        cfg,
        seed=0,
    )
    assert len(epochs) == 2 and all(np.isfinite(e["loss"]) for e in epochs)
    np.testing.assert_allclose(
        np.linalg.norm(tt.story_vectors(model, n_stories)[1:], axis=1), 1, rtol=1e-4
    )
