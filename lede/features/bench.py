"""DuckDB against Spark on the one pipeline, at MIND-large and at multiples of it (PLAN.md 2.7).

The input grows by repeating the impressions with shifted reader ids, so there are more readers with
the same habits, over the same stories. Each run is a fresh process, timed from start to exit by its
parent, so Spark's time includes starting its Java machine, as a scheduled job's would. Peak memory is
the largest total held at once by the process and everything it started, sampled five times a
second, or the run's own peak as the kernel kept it if that is larger: a short run's peak can fall
between samples. After the timing, both engines' tables are read back and must be the same.

    python -m lede.features.bench <engine> <staged dir> <out dir> <cutoff> <half-life>
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import duckdb

from lede.features.duck import literal
from lede.features.parity import compare, digests
from lede.features.sql import Params
from lede.ops.memory import peak_mb

ENGINES = ("duckdb", "spark")
PEAK = "own peak MB:"


def grow(inputs: dict[str, Path], times: int, out: Path) -> dict[str, Path]:
    """`times` copies of the impressions, each copy's readers their own people."""
    if times == 1:
        return inputs
    out.mkdir(parents=True, exist_ok=True)
    target = out / "behaviours.parquet"
    con = duckdb.connect()
    try:
        con.execute("SET preserve_insertion_order = false")
        con.execute(
            "COPY (SELECT b.* REPLACE (CASE WHEN k.k = 0 THEN b.user_id "
            "ELSE b.user_id || '_' || k.k END AS user_id) "
            f"FROM read_parquet({literal(inputs['behaviours'])}) b, range({int(times)}) k(k)) "
            f"TO {literal(target)} (FORMAT parquet)"
        )
    finally:
        con.close()
    news = out / "news.parquet"
    shutil.copyfile(inputs["news"], news)
    return {"behaviours": target, "news": news}


def descendants(pid: int, parents: dict[int, int]) -> set[int]:
    found = {pid}
    while True:
        more = {c for c, p in parents.items() if p in found} - found
        if not more:
            return found
        found |= more


def held_mb(pid: int) -> float:
    """Resident memory of a process and all it started, from /proc (Linux)."""
    parents: dict[int, int] = {}
    rss: dict[int, int] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            # The command name may hold spaces and brackets; the fields after it do not.
            fields = (d / "stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        parents[int(d.name)] = int(fields[1])
        rss[int(d.name)] = int(fields[21])
    return sum(rss.get(p, 0) for p in descendants(pid, parents)) * 4096 / 2**20


def timed(command: list[str], log: Path) -> tuple[float, float]:
    """(seconds, peak MB) of a command that must succeed."""
    peak = 0.0
    with log.open("ab") as f:
        t = time.perf_counter()
        p = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT)
        while p.poll() is None:
            peak = max(peak, held_mb(p.pid))
            time.sleep(0.2)
        seconds = time.perf_counter() - t
    if p.returncode != 0:
        raise RuntimeError(f"{command[3]} failed; see {log}")
    own = log.read_text(encoding="utf-8", errors="replace").rsplit(PEAK, 1)
    return seconds, max(peak, float(own[1].split()[0]))


def bench(
    inputs: dict[str, Path], params: Params, times: int, repeats: int, work: Path
) -> dict[str, Any]:
    grown = grow(inputs, times, work / f"in-{times}x")
    runs: dict[str, list[dict[str, float]]] = {e: [] for e in ENGINES}
    tables: dict[str, Any] = {}
    for turn in range(repeats):
        for engine in ENGINES:  # taking turns, so neither has all the early or all the late runs
            out = work / f"out-{engine}"
            shutil.rmtree(out, ignore_errors=True)
            command = [sys.executable, "-m", "lede.features.bench", engine]
            command += [str(grown["behaviours"].parent), str(out)]
            command += [str(params.cutoff), str(params.half_life_h)]
            seconds, peak = timed(command, work / f"bench-{engine}.log")
            runs[engine].append({"seconds": seconds, "peak_mb": peak})
            if turn == repeats - 1:
                tables[engine] = digests(out)
            shutil.rmtree(out, ignore_errors=True)
    if times > 1:
        shutil.rmtree(work / f"in-{times}x")
    return {
        "times_mind_large": times,
        "runs": runs,
        "same_tables": compare(tables["duckdb"], tables["spark"]),
        "rows": {name: d["rows"] for name, d in tables["duckdb"].items()},
    }


def main(argv: list[str]) -> None:
    engine, staged, out, cutoff, half_life = argv
    d = Path(staged)
    inputs = {"behaviours": d / "behaviours.parquet", "news": d / "news.parquet"}
    params = Params(cutoff=int(cutoff), half_life_h=float(half_life))
    if engine == "duckdb":
        from lede.features.duck import run
    elif engine == "spark":
        from lede.features.spark import run
    else:
        raise ValueError(f"unknown engine {engine!r}")
    run(inputs, params, Path(out))
    print(PEAK, peak_mb(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
