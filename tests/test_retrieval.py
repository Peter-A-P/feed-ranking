"""Retrieval recall over a pool, exact and through FAISS, on vectors placed by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lede.eval import retrieval as rt
from lede.models.run_twotower import day_pool, popularity_ranks

# Pool of four stories on the unit circle; one reader pointing at story 0.
POOL = np.array([[1, 0], [0.8, 0.6], [0, 1], [-1, 0]], dtype=np.float32)
READERS = np.array([[1, 0], [0, 1]], dtype=np.float32)
CLICKS = rt.Clicks(
    impression=np.array([0, 0, 1, 2], dtype=np.int64),
    reader=np.array([0, 0, 1, 1], dtype=np.int64),
    pool_row=np.array([1, 3, 2, 0], dtype=np.int64),
    n_impressions=4,
)


def test_exact_ranks_count_the_stories_scoring_higher() -> None:
    np.testing.assert_array_equal(rt.exact_ranks(READERS, POOL, CLICKS), [1, 3, 0, 2])


def test_recall_per_impression_is_the_share_of_its_clicks_found() -> None:
    ranks = rt.exact_ranks(READERS, POOL, CLICKS)
    r = rt.per_impression(ranks < 2, CLICKS)
    assert r[0] == 0.5 and r[1] == 1.0 and r[2] == 0.0 and np.isnan(r[3])


def test_found_in_reads_the_returned_neighbours() -> None:
    neigh = np.array([[0, 1, 2, 3], [2, 1, 0, 3]], dtype=np.int64)
    np.testing.assert_array_equal(rt.found_in(neigh, CLICKS, 2), [True, False, True, False])


def test_hnsw_returns_the_exact_neighbours_on_a_small_pool() -> None:
    pytest.importorskip("faiss")
    neigh, params = rt.faiss_hnsw(POOL, READERS, 4)
    np.testing.assert_array_equal(neigh[0], [0, 1, 2, 3])
    assert int(params["ef_search"]) >= 4


def test_a_day_is_read_into_a_pool_and_popularity_ranks_it() -> None:
    rows = pd.DataFrame(
        {
            "r": [3, 3, 3, 8, 8],
            "user": [40, 40, 40, 7, 7],
            "story": [90, 20, 50, 20, 60],
            "label": [0, 1, 1, 0, 1],
        }
    )
    day = day_pool(rows)
    assert day.stories.tolist() == [20, 50, 60, 90]
    assert day.impression_user.tolist() == [40, 7]
    assert day.readers[day.clicks.reader].tolist() == [40, 40, 7]
    assert day.stories[day.clicks.pool_row].tolist() == [20, 50, 60]
    assert day.clicks.impression.tolist() == [0, 0, 1]
    # Clicks before the day: 60 three times, 20 twice, 90 once, 50 never.
    before = np.array([60, 60, 60, 20, 20, 90, 11])
    assert popularity_ranks(day, before, 100).tolist() == [1, 3, 0]


def test_popularity_does_not_count_every_unclicked_story_as_a_hit() -> None:
    n = 1000
    rows = pd.DataFrame({"r": range(n), "user": 1, "story": range(n), "label": 1})
    ranks = popularity_ranks(day_pool(rows), np.array([5]), n)
    assert ranks[5] == 0
    assert sorted(ranks.tolist()) == list(range(n))
