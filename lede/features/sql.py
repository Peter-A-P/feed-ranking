"""pipeline.sql, read once and turned into each engine's statements.

The file is a run of SELECT statements, each under a `-- table: name` line. Parameters are
substituted as literals (`{cutoff}`, `{half_life_h}`), and the one directive, `@WORDS(column,
alias)` after a FROM table, becomes the engine's way of splitting a space-separated column into
rows with a 0-based position (`alias.pos`) and the word (`alias.item`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal

Engine = Literal["duckdb", "spark"]
TABLES = ("candidates", "user_history", "user_category_clicks", "story_popularity")

_WORDS = re.compile(r"@WORDS\(\s*([\w.]+)\s*,\s*(\w+)\s*\)")
_TABLE = re.compile(r"^-- table: (\w+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Params:
    cutoff: int  # epoch seconds
    half_life_h: float

    def __post_init__(self) -> None:
        if not self.half_life_h > 0:
            raise ValueError("the half-life must be positive")


def pipeline_text() -> str:
    return files("lede.features").joinpath("pipeline.sql").read_text(encoding="utf-8")


def _words(engine: Engine, m: re.Match[str]) -> str:
    col, alias = m.group(1), m.group(2)
    if engine == "spark":
        return f"LATERAL VIEW posexplode(split({col}, ' ')) {alias} AS pos, item"
    return (
        f"CROSS JOIN LATERAL (SELECT unnest(string_split({col}, ' ')) AS item, "
        f"generate_subscripts(string_split({col}, ' '), 1) - 1 AS pos) {alias}"
    )


def statements(engine: Engine, params: Params, text: str | None = None) -> list[tuple[str, str]]:
    """(table name, SELECT) in file order, ready for `engine`."""
    text = pipeline_text() if text is None else text
    text = text.replace("{cutoff}", str(int(params.cutoff)))
    text = text.replace("{half_life_h}", repr(float(params.half_life_h)))
    if "{" in re.sub(r"--[^\n]*", "", text):
        raise ValueError("pipeline.sql has a parameter this module does not set")
    text = _WORDS.sub(lambda m: _words(engine, m), text)
    parts = _TABLE.split(text)
    out: list[tuple[str, str]] = []
    for name, body in zip(parts[1::2], parts[2::2], strict=True):
        sql = "\n".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("--"))
        out.append((name, sql.strip()))
    return out
