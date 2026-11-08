"""The baselines by hand on a three-impression window: popularity counts clicks, recency halves a
click's weight every half-life, the category prior is the stated formula, the window refuses a
click from the day it is scored on, and candidates keep MIND's order."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lede.models.baselines import (
    Window,
    candidates,
    category_tables,
    history_categories,
    popularity,
    recency,
    score_category,
    score_popularity,
)

CUTOFF = pd.Timestamp("2019-11-14 00:00")
CATEGORY = pd.Series({"N1": "news", "N2": "sports", "N3": "news", "N4": "sports", "N5": "auto"})


def _b(rows: list[tuple[int, str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "impression_id": [r[0] for r in rows],
            "user_id": pd.Series([r[1] for r in rows], dtype="string"),
            "time": pd.to_datetime([r[2] for r in rows]),
            "history": pd.Series([r[3] for r in rows], dtype="string"),
            "impressions": [r[4] for r in rows],
        }
    )


WINDOW = _b(
    [
        (1, "U1", "2019-11-13 12:00", "N1", "N1-1 N2-0 N3-0"),  # 12 h before the cutoff
        (2, "U2", "2019-11-13 00:00", "N2 N4", "N1-1 N2-1"),  # 24 h before
        (3, "U1", "2019-11-12 00:00", "N1", "N3-0 N4-1"),  # 48 h before
    ]
)


def test_popularity_counts_window_clicks() -> None:
    p = popularity(Window.from_behaviours(WINDOW, CUTOFF))
    assert p.to_dict() == {"N1": 2.0, "N2": 1.0, "N4": 1.0}


def test_recency_halves_a_clicks_weight_every_half_life() -> None:
    r = recency(Window.from_behaviours(WINDOW, CUTOFF), half_life_h=12.0)
    assert r["N1"] == pytest.approx(0.5 + 0.25)
    assert r["N2"] == pytest.approx(0.25)
    assert r["N4"] == pytest.approx(0.0625)


def test_the_window_refuses_an_impression_on_the_scored_day() -> None:
    late = _b([(9, "U9", "2019-11-14 00:00", "", "N1-1")])
    with pytest.raises(ValueError, match="at or after its cutoff"):
        Window.from_behaviours(pd.concat([WINDOW, late]), CUTOFF)


def test_the_category_prior_is_the_stated_formula() -> None:
    w = Window.from_behaviours(WINDOW, CUTOFF)
    ctr, share = category_tables(w, CATEGORY)
    # news: shown N1 x2, N3 x2 = 4, clicked 2; sports: shown N2 x2, N4 x1 = 3, clicked 2.
    assert ctr.to_dict() == pytest.approx({"news": 0.5, "sports": 2 / 3})
    assert share.to_dict() == {"news": 0.5, "sports": 0.5}
    day = _b([(1, "U2", "2019-11-14 09:00", "N2 N4", "N3-0 N4-1 N5-0")])
    c = candidates(day, CATEGORY)
    got = score_category(c, ctr, share, history_categories(day, CATEGORY), smoothing=2.0)
    # U2's history: two sports, no news. a = 2.
    news = 0.5 * (0 + 2 * 0.5) / (2 + 2)
    sports = 2 / 3 * (2 + 2 * 0.5) / (2 + 2)
    np.testing.assert_allclose(got, [news, sports, 0.0])


def test_candidates_keep_file_order_and_offsets() -> None:
    day = _b(
        [
            (7, "U3", "2019-11-14 01:00", "", "N2-0 N1-1"),
            (8, "U12", "2019-11-14 02:00", "", "N4-0 N5-0 N3-1"),
        ]
    )
    c = candidates(day, CATEGORY)
    assert list(c.scored_frame.offsets) == [0, 2, 5]
    assert list(c.scored_frame.user_ids) == [3, 12]
    assert list(c.rows["news_id"]) == ["N2", "N1", "N4", "N5", "N3"]
    pop = score_popularity(c, popularity(Window.from_behaviours(WINDOW, CUTOFF)))
    np.testing.assert_allclose(pop, [1.0, 2.0, 1.0, 0.0, 0.0])
