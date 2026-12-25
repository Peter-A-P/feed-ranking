"""The feature pipeline on a hand-built MIND fixture: the tables hold what was counted by hand,
agree with the baselines' own definitions, and count nothing at or after the cutoff. The Spark
run, and its parity with DuckDB, needs Java and runs on the rented machine only."""

from __future__ import annotations

import shutil
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from lede.features import duck
from lede.features.parity import compare, digests
from lede.features.sql import TABLES, Params, statements
from lede.features.stage import epoch_seconds, stage
from lede.models.baselines import Window, history_categories, popularity, recency

T0 = pd.Timestamp("2019-11-14 00:00:00")
CUTOFF = T0 + pd.Timedelta(hours=24)

TRAIN = pd.DataFrame(
    {
        "impression_id": [1, 2, 3],
        "user_id": ["U1", "U2", "U1"],
        "time": [T0, T0 + pd.Timedelta(hours=12), T0 + pd.Timedelta(hours=18)],
        "history": ["N1 N2", "", "N1 N2"],
        "impressions": ["N3-1 N4-0", "N3-0 N4-1 N5-1", "N3-1 N5-0"],
    }
)
DEV = pd.DataFrame(
    {
        "impression_id": [1],
        "user_id": ["U2"],
        "time": [CUTOFF + pd.Timedelta(hours=1)],
        "history": [""],
        "impressions": ["N3-1 N4-1"],
    }
)
CATEGORY = pd.Series({"N1": "news", "N2": "sports", "N3": "news", "N4": "sports"})


def _run(tmp: Path, half_life_h: float = 6.0) -> Path:
    inputs = stage({"train": TRAIN, "dev": DEV}, CATEGORY, tmp / "in")
    out = tmp / "duckdb"
    duck.run(inputs, Params(int(epoch_seconds(pd.Series([CUTOFF]))[0]), half_life_h), out)
    return out


def _read(out: Path, name: str) -> pd.DataFrame:
    path = out / f"{name}.parquet"
    src = str(path / "*.parquet") if path.is_dir() else str(path)
    df: pd.DataFrame = duckdb.execute("SELECT * FROM read_parquet(?)", [src]).df()
    return df


def test_candidates_are_every_pair_in_file_order_with_labels(tmp_path: Path) -> None:
    c = _read(_run(tmp_path), "candidates").sort_values(["split", "impression_id", "position"])
    assert len(c) == 9
    first = c[(c["split"] == "train") & (c["impression_id"] == 2)]
    assert list(first["news_id"]) == ["N3", "N4", "N5"]
    assert list(first["position"]) == [0, 1, 2]
    assert list(first["label"]) == [0, 1, 1]


def test_unlabelled_candidates_keep_their_whole_id() -> None:
    sql = dict(statements("duckdb", Params(0, 1.0)))["candidates"]
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE behaviours AS SELECT 'test' AS split, 1::BIGINT AS impression_id, "
        "'U1' AS user_id, 0::BIGINT AS t, '' AS history, 'N12 N345' AS impressions"
    )
    got = con.execute(sql).df().sort_values("position")
    assert list(got["news_id"]) == ["N12", "N345"]
    assert list(got["label"]) == [-1, -1]


def test_history_is_one_row_per_story_oldest_first(tmp_path: Path) -> None:
    h = _read(_run(tmp_path), "user_history").sort_values(["user_id", "position"])
    assert list(zip(h["user_id"], h["position"], h["news_id"], strict=True)) == [
        ("U1", 0, "N1"),
        ("U1", 1, "N2"),
    ]


def test_category_clicks_match_the_baselines_definition(tmp_path: Path) -> None:
    got = _read(_run(tmp_path), "user_category_clicks")
    want = history_categories(pd.concat([TRAIN, DEV]), CATEGORY)
    a = dict(zip(zip(got["user_id"], got["category"], strict=True), got["clicks"], strict=True))
    b = dict(zip(zip(want["user_id"], want["category"], strict=True), want["n"], strict=True))
    assert a == b == {("U1", "news"): 1, ("U1", "sports"): 1}


def test_popularity_counts_nothing_at_or_after_the_cutoff(tmp_path: Path) -> None:
    p = _read(_run(tmp_path), "story_popularity").set_index("news_id")
    # The dev impression clicks N3 and N4 after the cutoff; neither click is counted.
    assert p.loc["N3", "clicks"] == 2 and p.loc["N3", "shown"] == 3
    assert p.loc["N4", "clicks"] == 1 and p.loc["N5", "clicks"] == 1


def test_popularity_matches_the_baselines_definition(tmp_path: Path) -> None:
    p = _read(_run(tmp_path, half_life_h=6.0), "story_popularity").set_index("news_id")
    w = Window.from_behaviours(TRAIN, CUTOFF)
    pd.testing.assert_series_equal(
        p["clicks"].astype(float).loc[p["clicks"] > 0].sort_index(),
        popularity(w).sort_index(),
        check_names=False,
    )
    # N3: clicked 24 h and 6 h before the cutoff, half-life 6 h: 2^-4 + 2^-1.
    assert p.loc["N3", "decayed_clicks"] == pytest.approx(0.0625 + 0.5)
    r = recency(w, 6.0)
    for news_id, v in r.items():
        assert p["decayed_clicks"][str(news_id)] == pytest.approx(v)


def test_a_parameter_the_module_does_not_set_is_refused() -> None:
    with pytest.raises(ValueError, match="parameter"):
        statements("duckdb", Params(0, 1.0), "-- table: x\nSELECT {unknown}\n")


def test_the_digest_ignores_row_order_and_float_noise(tmp_path: Path) -> None:
    out = _run(tmp_path)
    other = tmp_path / "shuffled"
    other.mkdir()
    for name in TABLES:
        df = _read(out, name).sample(frac=1.0, random_state=1)
        if name == "story_popularity":
            df["decayed_clicks"] = df["decayed_clicks"] + 1e-12
        df.to_parquet(other / f"{name}.parquet", index=False)
    assert all(compare(digests(out), digests(other)).values())
    df = _read(out, "story_popularity")
    df["clicks"] = df["clicks"] + (df.index == 0)
    df.to_parquet(other / "story_popularity.parquet", index=False)
    assert not compare(digests(out), digests(other))["story_popularity"]


def test_spark_gives_the_same_tables(tmp_path: Path) -> None:
    pytest.importorskip("pyspark")
    if shutil.which("java") is None:
        pytest.skip("Spark needs Java; it runs on the rented machine")
    from lede.features import spark

    inputs = stage({"train": TRAIN, "dev": DEV}, CATEGORY, tmp_path / "in")
    params = Params(int(epoch_seconds(pd.Series([CUTOFF]))[0]), 6.0)
    duck.run(inputs, params, tmp_path / "duckdb")
    spark.run(inputs, params, tmp_path / "spark", threads=2, driver_memory="1g")
    assert compare(digests(tmp_path / "duckdb"), digests(tmp_path / "spark")) == dict.fromkeys(
        TABLES, True
    )


def test_duckdb_splits_lists_without_joining_rows_back(tmp_path: Path) -> None:
    """Written as a lateral join, the split hashed every impression string: 54 GB on MIND-large."""
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE behaviours AS SELECT 'train' AS split, i AS impression_id, 'U' || i AS user_id, "
        "i AS t, 'N1 N2' AS history, 'N1-1 N2-0' AS impressions FROM range(100) r(i)"
    )
    sql = dict(statements("duckdb", Params(0, 1.0)))
    for name in ("candidates", "user_history"):
        plan = con.execute(f"EXPLAIN {sql[name]}").fetchall()[0][1]
        assert "UNNEST" in plan
        assert "JOIN" not in plan
