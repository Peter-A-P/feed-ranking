"""The leakage checks, run by the split step on real data and by the test suite on fixtures.

Two rules from CLAUDE.md, made executable:

1. No click from the held-out period is in any table a model is fitted on: every row of a
   training table is strictly before the held-out period starts.
2. No user history includes a click from or after the impression it is paired with.

MIND's own history column holds clicks from before the logging window only (the dataset paper:
the first four weeks for training samples, the first five for the test week), so it cannot leak
by construction. What can leak is anything this project builds from in-window clicks: a
user's clicks earlier in the training week, popularity counts, the simulator's warm start. Those
carry a click time, and rule 2 is checked on it.
"""

from __future__ import annotations

import pandas as pd


class Leakage(AssertionError):
    pass


def check_before(table: pd.DataFrame, time_col: str, cutoff: pd.Timestamp, name: str) -> None:
    """Rule 1: every row strictly before `cutoff`."""
    if table.empty:
        return
    late = table[table[time_col] >= cutoff]
    if not late.empty:
        raise Leakage(
            f"{name}: {len(late)} rows at or after {cutoff} (latest {late[time_col].max()})"
        )


def check_history_precedes(
    pairs: pd.DataFrame, impression_time: str = "impression_time", click_time: str = "click_time"
) -> None:
    """Rule 2 on (impression, history click) pairs. A missing click time means the click came
    from MIND's pre-window history column and is allowed."""
    timed = pairs[pairs[click_time].notna()]
    bad = timed[timed[click_time] >= timed[impression_time]]
    if not bad.empty:
        first = bad.iloc[0]
        raise Leakage(
            f"{len(bad)} history clicks at or after their impression; first: impression at "
            f"{first[impression_time]} paired with a click at {first[click_time]}"
        )


def history_as_of(clicks: pd.DataFrame, impressions: pd.DataFrame) -> pd.DataFrame:
    """Each impression paired with the same user's in-window clicks strictly before it.

    clicks: user_id, news_id, click_time. impressions: key, user_id, impression_time.
    Returns key, user_id, impression_time, news_id, click_time.
    """
    pairs = impressions.merge(clicks, on="user_id", how="inner")
    return pairs[pairs["click_time"] < pairs["impression_time"]].reset_index(drop=True)
