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
            "history": pd.Series(["N1 N2", "", "N1 N2"], dtype="string"),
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
    news = pd.DataFrame({"news_id": [f"N{i}" for i in range(1, 9)]})
    fixed, missing, users = mind_checks([_behaviours()], [news], small=True, splits=["train"])
    assert fixed.ok and missing.measured == 0 and missing.ok
    assert users.measured == 2 and not users.ok and users.binding


def test_an_id_named_in_an_impression_but_listed_nowhere_fails() -> None:
    news = pd.DataFrame({"news_id": ["N1", "N2", "N3", "N4", "N5", "N6", "N7"]})  # no N8
    missing = mind_checks([_behaviours()], [news], small=False, splits=["train"])[1]
    assert missing.measured == 1 and not missing.ok and missing.binding


def test_the_papers_totals_are_reported_but_not_binding() -> None:
    news = pd.DataFrame({"news_id": [f"N{i}" for i in range(1, 9)]})
    _, _, users, items = mind_checks([_behaviours()], [news], small=False, splits=["train"])
    assert not users.binding and not items.binding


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
    summary, checks = kuairand_summary([log], user_feature_rows=2, video_feature_rows=2)
    assert summary["rows_marked_random"] == 1
    marked = next(c for c in checks if "marked random" in c.name)
    assert not marked.ok


def test_a_history_that_grows_within_the_window_fails_but_the_test_week_is_exempt() -> None:
    news = pd.DataFrame({"news_id": [f"N{i}" for i in range(1, 9)]})
    grown = _behaviours()
    grown.loc[2, "history"] = "N1 N2 N4"  # U1 again, with an in-window click added
    fixed = mind_checks([grown], [news], small=False, splits=["train"])[0]
    assert fixed.measured == 1 and not fixed.ok and fixed.binding
    exempt = mind_checks([_behaviours(), grown], [news], small=False, splits=["train", "test"])[0]
    assert exempt.ok
