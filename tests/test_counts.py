"""The counts check: per-file summaries on a hand-made behaviours file, the published figures
compared exactly, and a randomly exposed row among KuaiRand's ordinary logs caught."""

from __future__ import annotations

import pandas as pd

from lede.data.counts import Check, behaviours_summary, kuairand_summary, mind_checks


def _behaviours() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "impression_id": [1, 2, 3],
            "user_id": pd.Series(["U1", "U2", "U1"], dtype="string"),
            "time": pd.to_datetime(["2019-11-14 08:00", "2019-11-14 23:00", "2019-11-15 01:00"]),
            "history": pd.Series(["N1 N2", "", "N3"], dtype="string"),
            "impressions": ["N4-1 N5-0", "N6-0 N7-0", "N8-1"],
        }
    )


def test_a_behaviours_file_is_summarised_by_hand_count() -> None:
    s = behaviours_summary(_behaviours())
    assert s["impressions"] == 3
    assert s["users"] == 2
    assert s["candidates"] == 5
    assert s["clicks"] == 2
    assert s["impressions_without_a_click"] == 1
    assert s["impressions_all_clicked"] == 1
    assert s["empty_histories"] == 1
    assert s["calendar_days"] == 2


def test_published_figures_are_met_exactly_or_not_at_all() -> None:
    assert Check("x", 50_000, 50_000, "s").ok
    assert not Check("x", 49_999, 50_000, "s").ok
    (users,) = mind_checks([_behaviours()], [], small=True)
    assert users.measured == 2 and not users.ok


def test_a_random_row_among_the_ordinary_logs_fails_the_check() -> None:
    log = pd.DataFrame(
        {
            "user_id": [0, 1],
            "video_id": [5, 6],
            "is_click": [1, 0],
            "is_rand": [0, 1],
            "date": [20220408, 20220409],
        }
    )
    summary, checks = kuairand_summary([log])
    assert summary["rows_marked_random"] == 1
    marked = next(c for c in checks if "marked random" in c.name)
    assert not marked.ok
