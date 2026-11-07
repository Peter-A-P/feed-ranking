"""The leakage test: no click from the validation day in any training table, and no history that
includes a click from or after its impression. On a fixture in MIND's own file format."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from lede.data.leakage import Leakage, check_before, check_history_precedes, history_as_of
from lede.data.mind import explode_history, explode_impressions, read_behaviors
from lede.data.splits import split_mind

TRAIN = """\
1\tU1\t11/09/2019 8:00:00 AM\tN9 N8\tN1-1 N2-0 N3-0
2\tU2\t11/09/2019 9:30:00 PM\t\tN2-1 N4-0
3\tU1\t11/10/2019 10:15:00 AM\tN9 N8\tN4-0 N5-1
4\tU3\t11/11/2019 12:00:01 AM\tN7\tN1-0 N5-1 N6-0
5\tU1\t11/11/2019 11:59:59 PM\tN9 N8\tN6-1 N2-0
"""
DEV = """\
1\tU1\t11/12/2019 7:00:00 AM\tN9 N8\tN3-0 N6-1
2\tU4\t11/12/2019 1:00:00 PM\tN1\tN2-0 N4-1 N5-0
"""
TEST = "1\tU5\t11/13/2019 7:00:00 AM\tN1\tN3 N6\n"


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture
def train(tmp_path: Path) -> pd.DataFrame:
    return read_behaviors(_write(tmp_path, "train.tsv", TRAIN))


@pytest.fixture
def dev(tmp_path: Path) -> pd.DataFrame:
    return read_behaviors(_write(tmp_path, "dev.tsv", DEV))


def test_behaviours_parse_with_time_history_and_labels(train: pd.DataFrame) -> None:
    assert len(train) == 5
    assert train["time"].iloc[1] == pd.Timestamp("2019-11-09 21:30:00")
    assert train["history"].iloc[1] == ""
    cands = explode_impressions(train)
    assert len(cands) == 12
    assert cands[cands["impression_id"] == 1]["label"].tolist() == [1, 0, 0]
    assert explode_history(train)["news_id"].tolist()[:2] == ["N9", "N8"]


def test_the_unlabelled_test_week_gets_label_minus_one(tmp_path: Path) -> None:
    cands = explode_impressions(read_behaviors(_write(tmp_path, "test.tsv", TEST)))
    assert cands["label"].tolist() == [-1, -1]


def test_splits_are_fit_then_tuning_day_then_validation_day(
    train: pd.DataFrame, dev: pd.DataFrame
) -> None:
    s = split_mind(train, dev)
    assert s.tune_start == pd.Timestamp("2019-11-11")
    assert s.fit["impression_id"].tolist() == [1, 2, 3]
    assert s.tune["impression_id"].tolist() == [4, 5]
    assert len(s.test) == 2
    assert s.summary()["tune"]["impressions"] == 2


def test_a_validation_day_click_in_the_training_table_is_caught(
    train: pd.DataFrame, dev: pd.DataFrame
) -> None:
    leaked = pd.concat([train, dev.iloc[[0]]], ignore_index=True)
    with pytest.raises(Leakage, match="validation day"):
        split_mind(leaked, dev)


def test_check_before_counts_rows_on_the_cutoff_as_leaked() -> None:
    t = pd.DataFrame({"time": [pd.Timestamp("2019-11-11 23:59:59"), pd.Timestamp("2019-11-12")]})
    with pytest.raises(Leakage, match="1 rows"):
        check_before(t, "time", pd.Timestamp("2019-11-12"), "x")


def _clicks(train: pd.DataFrame) -> pd.DataFrame:
    c = explode_impressions(train)
    c = c[c["label"] == 1]
    return c.rename(columns={"time": "click_time"})[["user_id", "news_id", "click_time"]]


def _impressions(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={"time": "impression_time"}).assign(key=df["impression_id"])[
        ["key", "user_id", "impression_time"]
    ]


def test_in_window_histories_end_before_their_impression(train: pd.DataFrame) -> None:
    pairs = history_as_of(_clicks(train), _impressions(train))
    check_history_precedes(pairs)
    # U1's third impression sees the two earlier clicks and not its own.
    assert sorted(pairs[pairs["key"] == 5]["news_id"]) == ["N1", "N5"]
    # An impression's own click never appears in its history.
    assert pairs[pairs["key"] == 1].empty


def test_a_history_built_from_every_click_is_caught(train: pd.DataFrame) -> None:
    # The mistake the test exists for: pairing each impression with all of the user's clicks.
    naive = _impressions(train).merge(_clicks(train), on="user_id")
    with pytest.raises(Leakage, match="at or after their impression"):
        check_history_precedes(naive)


def test_mind_pre_window_history_has_no_click_time_and_is_allowed() -> None:
    pairs = pd.DataFrame({"impression_time": [pd.Timestamp("2019-11-09")], "click_time": [pd.NaT]})
    check_history_precedes(pairs)
