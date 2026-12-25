"""pipeline.sql in DuckDB: each statement is streamed to a Parquet file, which later statements read,
as Spark's side does. Row order is not kept, as Spark's is not."""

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
        con.execute("SET preserve_insertion_order = false")
        # Beside the output, not in the directory the program happens to be started from.
        con.execute(f"SET temp_directory = {literal(out.parent / 'duckdb-spill')}")
        if threads:
            con.execute(f"SET threads = {int(threads)}")
        for name, path in inputs.items():
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet({literal(path)})")
        for name, sql in statements("duckdb", params):
            target = literal(out / f"{name}.parquet")
            con.execute(f"COPY ({sql}) TO {target} (FORMAT parquet)")
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet({target})")
    finally:
        con.close()
