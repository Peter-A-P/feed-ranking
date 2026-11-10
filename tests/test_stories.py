"""The learned rankers' shared tables: stories, histories, candidates and click groups."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lede.models.prepare import scored
from lede.models.stories import build_histories, build_stories, candidate_rows, click_groups

NEWS = pd.DataFrame(
    {
        "news_id": ["N3", "N1", "N2", "N4", "N5"],
        "category": ["news", "sports", "news", "sports", "autos"],
        "subcategory": ["a", "b", "a", "c", "d"],
        "title": ["t3", "t1", "t2", "t4", "t5"],
        "abstract": ["", "x", "", "", ""],
    }
)
B = pd.DataFrame(
    {
        "impression_id": [7, 8, 9],
        "user_id": ["U3", "U12", "U3"],
        "time": pd.to_datetime(["2019-11-15 01:00", "2019-11-15 02:00", "2019-11-15 03:00"]),
        "history": ["N1 N2", "", "N1 N2"],
        "impressions": ["N2-0 N1-1", "N4-0 N5-0 N3-1", "N5-1 N4-1"],
    }
)


def test_stories_are_numbered_from_one_with_padding_at_zero() -> None:
    s = build_stories([NEWS, NEWS.iloc[:2]])
    assert list(s.ids) == ["", "N1", "N2", "N3", "N4", "N5"]
    assert s.category[0] == 0 and s.categories[s.category[1]] == "sports"
    assert list(s.index(["N4", "N1"])) == [4, 1]
    with pytest.raises(KeyError):
        s.index(["N9"])


def test_histories_keep_the_last_clicks_left_padded() -> None:
    s = build_stories([NEWS])
    h = build_histories([B], s, length=3)
    assert list(h.users) == ["", "U12", "U3"]
    np.testing.assert_array_equal(h.rows[2], [0, 1, 2])
    np.testing.assert_array_equal(h.rows[1], [0, 0, 0])
    h2 = build_histories([B], s, length=1)
    np.testing.assert_array_equal(h2.rows[2], [2])


def test_a_history_that_changes_between_files_is_refused() -> None:
    s = build_stories([NEWS])
    later = B.assign(history=["N1 N2 N3", "", "N1 N2 N3"])
    with pytest.raises(ValueError, match="differs"):
        build_histories([B, later], s)


def test_candidate_rows_are_in_file_order_with_readers_and_stories() -> None:
    s = build_stories([NEWS])
    h = build_histories([B], s)
    rows = candidate_rows(B, s, h)
    assert list(rows["impression_id"]) == [7, 7, 8, 8, 8, 9, 9]
    assert list(rows["position"]) == [0, 1, 0, 1, 2, 0, 1]
    assert list(rows["story"]) == [2, 1, 4, 5, 3, 5, 4]
    assert list(rows["user"]) == [2, 2, 1, 1, 1, 2, 2]
    clicks = candidate_rows(B, s, h, clicks_only=True)
    assert list(clicks["story"]) == [1, 3, 5, 4]
    frame = scored(rows)
    np.testing.assert_array_equal(frame.offsets, [0, 2, 5, 7])
    np.testing.assert_array_equal(frame.user_ids, [2, 1, 2])


def test_click_groups_draw_negatives_from_their_own_impression() -> None:
    s = build_stories([NEWS])
    h = build_histories([B], s)
    g = click_groups(candidate_rows(B, s, h), npratio=4, seed=0)
    # impression 9 has two clicks and no unclicked candidate, so it gives no group
    assert list(g.positive) == [1, 3]
    assert set(g.negatives[0]) == {2}
    assert set(g.negatives[1]) <= {4, 5}
    assert g.negatives.shape == (2, 4)
    assert list(g.user) == [2, 1]
