"""Whether two engines' outputs are the same tables: per table, the columns, the row count and
an order-free hash of the rows. Both outputs are read and hashed by DuckDB, so the hash is the
same function on both sides. Doubles are rounded to six decimals first: the engines add in
different orders, so a time-decayed sum can differ in its last bits.

The hash is the sum, modulo 2^64, of DuckDB's 64-bit hash of each row's text, so it ignores row
order and still counts a duplicated row twice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

from lede.features.duck import literal
from lede.features.sql import TABLES

DECIMALS = 6


def _source(path: Path) -> str:
    return str(path / "*.parquet") if path.is_dir() else str(path)


def table_digest(path: Path) -> dict[str, Any]:
    con = duckdb.connect()
    try:
        con.execute(f"CREATE VIEW t AS SELECT * FROM read_parquet({literal(_source(path))})")
        cols = con.execute("DESCRIBE t").fetchall()
        parts = []
        for name, kind, *_ in cols:
            q = f'"{name}"'
            if kind in ("DOUBLE", "FLOAT") or kind.startswith("DECIMAL"):
                expr = f"CAST(round(CAST({q} AS DOUBLE), {DECIMALS}) AS VARCHAR)"
            else:
                expr = f"CAST({q} AS VARCHAR)"
            parts.append(f"coalesce({expr}, '<null>')")
        row = " || chr(31) || ".join(parts)
        n, h = con.execute(
            f"SELECT count(*), CAST(coalesce(sum(CAST(hash({row}) AS HUGEINT)), 0) "
            f"% CAST(18446744073709551616 AS HUGEINT) AS VARCHAR) FROM t"
        ).fetchone()
    finally:
        con.close()
    return {"columns": [c[0] for c in cols], "rows": int(n), "hash": str(h)}


def digests(out: Path) -> dict[str, dict[str, Any]]:
    return {name: table_digest(out / f"{name}.parquet") for name in TABLES}


def compare(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]]) -> dict[str, bool]:
    return {name: a[name] == b[name] for name in TABLES}
