"""Scores from outside the package line up with the file's candidates or are refused."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lede.models.baselines import candidates
from lede.models.external import ScoresRefused, line_up

DAY = pd.DataFrame(
    {
        "impression_id": [7, 8],
        "user_id": ["U3", "U12"],
        "time": pd.to_datetime(["2019-11-15 01:00", "2019-11-15 02:00"]),
        "history": ["", ""],
        "impressions": ["N2-0 N1-1", "N4-0 N5-0 N3-1"],
    }
)
CATEGORY = pd.Series({"N1": "news", "N2": "sports", "N3": "news", "N4": "sports"})


def _scores() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "impression_id": [8, 8, 8, 7, 7],
            "position": [2, 0, 1, 1, 0],
            "score": [0.9, 0.1, 0.2, 0.8, 0.3],
        }
    )


def test_scores_in_any_order_land_on_their_candidates() -> None:
    s = line_up(candidates(DAY, CATEGORY), _scores())
    np.testing.assert_allclose(s.scores, [0.3, 0.8, 0.1, 0.2, 0.9])


def test_a_missing_candidate_is_refused() -> None:
    with pytest.raises(ScoresRefused, match="miss 1"):
        line_up(candidates(DAY, CATEGORY), _scores().iloc[1:])


def test_a_candidate_scored_twice_is_refused() -> None:
    twice = pd.concat([_scores(), _scores().iloc[:1]])
    with pytest.raises(ScoresRefused, match="twice"):
        line_up(candidates(DAY, CATEGORY), twice)


def test_an_extra_impression_is_refused() -> None:
    extra = pd.concat(
        [_scores(), pd.DataFrame({"impression_id": [9], "position": [0], "score": [1.0]})]
    )
    with pytest.raises(ScoresRefused, match="cover 6"):
        line_up(candidates(DAY, CATEGORY), extra)


def test_a_score_that_is_not_finite_is_refused() -> None:
    bad = _scores().assign(score=[0.9, np.nan, 0.2, 0.8, 0.3])
    with pytest.raises(ScoresRefused):
        line_up(candidates(DAY, CATEGORY), bad)
