"""The metric arithmetic against hand-computed values on a five-impression fixture, the skipping
of impressions without a click, ties, and the bootstrap's grouping by user."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lede.eval.metrics import (
    MismatchedImpressions,
    Scored,
    bootstrap_users,
    evaluate,
    ndcg,
    paired_delta,
    per_impression,
    per_impression_reference,
)

L3 = math.log2(3)
L5 = math.log2(5)

FIXTURE = Scored.from_lists(
    impression_ids=[1, 2, 3, 4, 5],
    user_ids=[10, 20, 30, 40, 20],
    labels=[[1, 0, 0], [0, 1, 0, 1], [1, 0], [0, 0], [0, 0, 1]],
    scores=[[0.9, 0.5, 0.1], [0.8, 0.6, 0.4, 0.2], [0.5, 0.5], [0.3, 0.1], [0.3, 0.2, 0.1]],
)

# By hand. Impression 2: clicks ranked 2nd and 4th, so AUC is 1 of 4 pairs, MRR (1/2 + 1/4)/2,
# DCG 1/log2(3) + 1/log2(5) over the ideal 1 + 1/log2(3). Impression 3 is a tie: half credit
# for AUC, and the later candidate (the non-click) ranks first. Impression 4 has no click and is
# skipped. Impression 5: the click is last of three.
EXPECTED = {
    "auc": [1.0, 0.25, 0.5, math.nan, 0.0],
    "mrr": [1.0, 0.375, 0.5, math.nan, 1 / 3],
    "ndcg@5": [1.0, (1 / L3 + 1 / L5) / (1 + 1 / L3), 1 / L3, math.nan, 0.5],
    "ndcg@10": [1.0, (1 / L3 + 1 / L5) / (1 + 1 / L3), 1 / L3, math.nan, 0.5],
}


@pytest.mark.parametrize("metric", list(EXPECTED))
def test_each_metric_matches_the_hand_computed_value(metric: str) -> None:
    got = per_impression(FIXTURE).values[metric]
    np.testing.assert_allclose(got, EXPECTED[metric], rtol=0, atol=1e-12)


def test_an_impression_without_a_click_is_skipped_and_counted() -> None:
    per = per_impression(FIXTURE)
    assert per.skipped == 1
    assert list(per.scoreable) == [True, True, True, False, True]


def test_an_impression_where_everything_was_clicked_is_skipped_too() -> None:
    s = Scored.from_lists([1], [1], [[1, 1]], [[0.2, 0.1]])
    assert per_impression(s).skipped == 1


def test_the_mean_is_over_scoreable_impressions() -> None:
    result, skipped = evaluate(FIXTURE, n_boot=50)
    assert skipped == 1
    assert result["auc"].point == pytest.approx((1.0 + 0.25 + 0.5 + 0.0) / 4)
    assert result["auc"].n_impressions == 4
    assert result["auc"].n_users == 3


def test_ndcg_cuts_at_k() -> None:
    y = np.array([0.0, 0.0, 1.0])
    s = np.array([0.3, 0.2, 0.1])
    assert ndcg(y, s, 2) == 0.0
    assert ndcg(y, s, 3) == pytest.approx(0.5)


def test_bootstrap_resamples_users_never_impressions_of_one_user_apart() -> None:
    # User A has 99 impressions worth 1, user B one worth 0. Resampling impressions would put
    # every replicate near 0.99. Resampling users draws {B, B} a quarter of the time, so the
    # interval must reach 0, and {A, A} reaches 1.
    values = np.array([1.0] * 99 + [0.0])
    users = np.array([1] * 99 + [2], dtype=np.int64)
    iv = bootstrap_users(values, users, n_boot=2000, seed=1)
    assert iv.point == pytest.approx(0.99)
    assert iv.low == 0.0
    assert iv.high == 1.0
    assert iv.n_users == 2


def test_bootstrap_is_reproducible_from_its_seed() -> None:
    v = np.random.default_rng(0).random(200)
    u = np.arange(200, dtype=np.int64) % 37
    assert bootstrap_users(v, u, seed=3) == bootstrap_users(v, u, seed=3)


def test_a_paired_delta_of_a_ranker_with_itself_is_zero() -> None:
    d = paired_delta(FIXTURE, FIXTURE, n_boot=50)
    assert (d.point, d.low, d.high) == (0.0, 0.0, 0.0)


def test_a_paired_delta_has_the_right_sign() -> None:
    better = Scored(
        FIXTURE.impression_ids,
        FIXTURE.user_ids,
        FIXTURE.offsets,
        FIXTURE.labels,
        FIXTURE.labels + 0.0,  # scores equal to labels: the ideal order
    )
    assert paired_delta(FIXTURE, better, "ndcg@10", n_boot=50).point > 0


def test_a_paired_delta_refuses_different_impressions() -> None:
    other = Scored.from_lists([1, 2], [10, 20], [[1, 0], [0, 1]], [[0.1, 0.2], [0.3, 0.4]])
    with pytest.raises(MismatchedImpressions):
        paired_delta(FIXTURE, other)


def test_a_paired_delta_refuses_the_same_ids_with_different_candidates() -> None:
    labels = FIXTURE.labels.copy()
    labels[0], labels[1] = labels[1], labels[0]
    other = Scored(
        FIXTURE.impression_ids, FIXTURE.user_ids, FIXTURE.offsets, labels, FIXTURE.scores
    )
    with pytest.raises(MismatchedImpressions):
        paired_delta(FIXTURE, other)


def test_offsets_that_do_not_cover_the_candidates_are_refused() -> None:
    with pytest.raises(ValueError):
        Scored(
            np.array([1], dtype=np.int64),
            np.array([1], dtype=np.int64),
            np.array([0, 3], dtype=np.int64),
            np.array([1.0, 0.0]),
            np.array([0.5, 0.4]),
        )


@pytest.mark.parametrize("seed", range(5))
def test_the_fast_path_equals_the_reference_on_random_impressions_with_ties(seed: int) -> None:
    """Scores drawn from five values, so ties are everywhere; sizes from 1 to 40; labels
    including impressions with no click and with every candidate clicked."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 41, 300)
    labels = [list(rng.random(k) < rng.choice([0.0, 0.1, 0.5, 1.0])) for k in sizes]
    scores = [list(rng.integers(0, 5, k) / 4) for k in sizes]
    s = Scored.from_lists(
        list(range(300)),
        list(rng.integers(0, 50, 300)),
        [[float(v) for v in x] for x in labels],
        scores,
    )
    names = ["auc", "mrr", "ndcg@5", "ndcg@10", "ndcg@3"]
    fast = per_impression(s, names)
    ref = per_impression_reference(s, names)
    assert np.array_equal(fast.scoreable, ref.scoreable)
    for m in names:
        np.testing.assert_allclose(fast.values[m], ref.values[m], rtol=0, atol=1e-12)
