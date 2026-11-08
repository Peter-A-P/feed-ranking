"""pipeline.sql in DuckDB: each statement becomes a table, then a Parquet file."""

from __future__ import annotations

from pathlib import Path

import duckdb

from lede.features.sql import Params, statements


def literal(path: Path | str) -> str:
    """A path as a SQL string literal (DuckDB cannot take one as a parameter in a view)."""
    return "'" + str(path).replace("'", "''") + "'"


def run(inputs: dict[str, Path], params: Params, out: Path, threads: int | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        if threads:
            con.execute(f"SET threads = {int(threads)}")
        for name, path in inputs.items():
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet({literal(path)})")
        for name, sql in statements("duckdb", params):
            con.execute(f"CREATE TABLE {name} AS {sql}")
            con.execute(f"COPY {name} TO {literal(out / f'{name}.parquet')} (FORMAT parquet)")
    finally:
        con.close()
