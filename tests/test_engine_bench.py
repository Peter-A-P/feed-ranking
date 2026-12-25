"""The engine benchmark's input grows as stated, its process tree is followed, and, where Java is
installed, both engines run through it and give the same tables."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from lede.features import bench
from lede.features.sql import Params
from lede.features.stage import stage

B = pd.DataFrame(
    {
        "impression_id": [1, 2],
        "user_id": ["U1", "U2"],
        "time": [pd.Timestamp("2019-11-14"), pd.Timestamp("2019-11-14 06:00")],
        "history": ["N1 N2", "N2"],
        "impressions": ["N1-1 N2-0", "N2-1"],
    }
)
CATEGORY = pd.Series({"N1": "news", "N2": "sports"})


def test_the_input_grows_by_new_readers_with_the_same_impressions(tmp_path: Path) -> None:
    inputs = stage({"train": B}, CATEGORY, tmp_path / "in")
    grown = bench.grow(inputs, 4, tmp_path / "grown")
    n, users, texts = duckdb.execute(
        "SELECT count(*), count(DISTINCT user_id), count(DISTINCT impressions) "
        "FROM read_parquet(?)",
        [str(grown["behaviours"])],
    ).fetchall()[0]
    assert (n, users, texts) == (8, 8, 2)
    assert bench.grow(inputs, 1, tmp_path / "same") == inputs


def test_a_process_tree_is_followed_to_its_grandchildren() -> None:
    assert bench.descendants(1, {2: 1, 3: 2, 4: 9, 9: 8}) == {1, 2, 3}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="memory is read from /proc")
@pytest.mark.skipif(shutil.which("java") is None, reason="Spark needs Java")
def test_both_engines_run_and_agree(tmp_path: Path) -> None:
    pytest.importorskip("pyspark")
    inputs = stage({"train": B}, CATEGORY, tmp_path / "in")
    out = bench.bench(inputs, Params(1573776000, 24.0), times=2, repeats=1, work=tmp_path)
    assert all(out["same_tables"].values())
    assert out["rows"]["candidates"] == 6
    assert all(r[0]["seconds"] > 0 and r[0]["peak_mb"] > 10 for r in out["runs"].values())
