"""MMR, the diversity measures and the variety sweep, on lists small enough to check by hand."""

from __future__ import annotations

import numpy as np

from lede.eval.diversity import coverage, intra_list_diversity
from lede.eval.metrics import Scored
from lede.rerank.mmr import rerank, top_k
from lede.rerank.sweep import sweep

# Stories 1 and 2 point the same way; story 3 is orthogonal to both.
V = np.array([[0, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float32)
OFFSETS = np.array([0, 3], dtype=np.int64)
STORY = np.array([1, 2, 3], dtype=np.int64)
SCORES = np.array([0.9, 0.8, 0.1])


def _order(new: np.ndarray) -> list[int]:
    return [int(i) for i in np.argsort(-new, kind="stable")]


def test_weight_zero_keeps_the_rankers_order() -> None:
    assert _order(rerank(OFFSETS, SCORES, STORY, V, 0.0, k=3)) == [0, 1, 2]


def test_a_diversity_weight_lifts_the_story_unlike_the_first() -> None:
    # second pick: story 2 scores 0.5 * (0.875) - 0.5 * 1 < 0, story 3 scores 0.5 * 0 - 0 = 0
    assert _order(rerank(OFFSETS, SCORES, STORY, V, 0.5, k=3)) == [0, 2, 1]


def test_places_after_k_follow_relevance() -> None:
    assert _order(rerank(OFFSETS, SCORES, STORY, V, 1.0, k=1)) == [0, 1, 2]


def test_intra_list_diversity_and_coverage_by_hand() -> None:
    assert intra_list_diversity(V[[1, 2]]) == 0.0
    assert intra_list_diversity(V[[1, 3]]) == 1.0
    assert np.isclose(intra_list_diversity(V[[1, 2, 3]]), 2 / 3)
    assert np.isnan(intra_list_diversity(V[[1]]))
    assert coverage(np.array([4, 4, 7], dtype=np.int32)) == 2.0


def test_top_k_breaks_ties_toward_the_later_candidate() -> None:
    tops = top_k(np.array([0, 3]), np.array([1.0, 2.0, 2.0]), 2)
    assert list(tops[0]) == [2, 1]


def test_the_sweep_trades_relevance_for_variety() -> None:
    frame = Scored(
        np.array([1], dtype=np.int64),
        np.array([5], dtype=np.int64),
        OFFSETS,
        np.array([1.0, 1.0, 0.0]),
        SCORES,
    )
    out = sweep(
        frame, STORY, V, np.array([0, 1, 1, 2], dtype=np.int32), weights=(0.0, 0.5), n_boot=10
    )
    a, b = out["points"]
    assert a["intra_list_diversity@10"]["point"] == b["intra_list_diversity@10"]["point"]
    assert a["ndcg@10_change_from_weight_0"]["point"] == 0.0
    assert b["ndcg@10"]["point"] < a["ndcg@10"]["point"]
