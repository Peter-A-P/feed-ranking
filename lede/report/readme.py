"""The README's tables, written from `manifests/results/` and never by hand.

Each table sits between `<!-- table:name -->` and `<!-- /table:name -->`. `fill` rewrites what is
between the markers; `lede report --check`, run by CI, refuses a README that differs from what
the results give. A result that is not in yet leaves its cells empty.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from statistics import median
from typing import Any

from lede.report import simulator

RANKING_ROWS = (
    ("popularity", "Popularity"),
    ("recency", "Recency-weighted popularity"),
    ("category", "Category prior"),
    ("nrms", "NRMS (reference model, rerun here)"),
    ("twotower", "Two-tower retriever"),
    ("reranker", "Two-tower plus cross-encoder"),
)
SEALED_ROWS = (
    ("naive", "Naive (ordinary logs as they are)"),
    ("ips", "Inverse propensity, clipped"),
    ("snips", "Self-normalised inverse propensity"),
    ("dr", "Doubly robust"),
)
VIDEO_RANKERS = (
    ("popularity", "Popularity"),
    ("mf", "Matrix factorisation"),
    ("twotower", "Two-tower"),
    ("twotower_ipw", "Two-tower, propensity-weighted"),
    ("gbdt", "Gradient boosting"),
)
INDEX_ROWS = (
    ("scratch", "HNSW from scratch"),
    ("faiss-hnsw-1", "FAISS HNSW, built on one thread"),
    ("faiss-hnsw-all", "FAISS HNSW, built on all threads"),
    ("faiss-ivfpq", "FAISS IVF-PQ, 100 rescored"),
    ("faiss-flat", "FAISS exact search"),
)
RECALL_TARGET = 0.9


class StaleReadme(RuntimeError):
    pass


def _read(results: Path, name: str) -> Any:
    p = results / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _iv(v: Mapping[str, float] | None, digits: int = 4, sign: bool = False) -> str:
    """A point with its interval, whichever pair of names the interval was saved under."""
    if v is None:
        return ""
    lo, hi = (v["low"], v["high"]) if "low" in v else (v["lo"], v["hi"])
    f = f"{'+' if sign else ''}.{digits}f"
    return f"{v['point']:{f}} [{lo:{f}}, {hi:{f}}]"


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def ranking(results: Path) -> str:
    whole = _read(results, "ranking-mind-large.json")
    if whole is None:  # before week 2's table: the baselines and NRMS from their own runs
        whole = {"rankers": {}, "paired_deltas": {}}
        if (b := _read(results, "baselines-mind-large.json")) is not None:
            whole["rankers"] |= b["rankers"]
        if (n := _read(results, "nrms-mind-large.json")) is not None:
            whole["rankers"]["nrms"] = n
    rows = []
    for key, label in RANKING_ROWS:
        r = whole["rankers"].get(key, {})
        delta = whole["paired_deltas"].get(f"{key} - popularity", {}).get("ndcg@10")
        last = "baseline" if key == "popularity" else _iv(delta, sign=True)
        rows.append([label, *(_iv(r.get(m)) for m in ("auc", "mrr", "ndcg@5", "ndcg@10")), last])
    return _table(
        ["Ranker", "AUC", "MRR", "nDCG@5", "nDCG@10", "Delta nDCG@10 vs popularity"], rows
    )


def _headline(sealed: Mapping[str, Any]) -> Any:
    h = sealed["headline"]
    return sealed["scopes"][h["scope"]]["metrics"][h["metric"]]


def sealed_estimators(results: Path, first_commit: Callable[[str], str]) -> str:
    s = _read(results, "sealed-kuairand.json")
    rows = []
    for key, label in SEALED_ROWS:
        if s is None:
            rows.append([label, "", "", "", ""])
            continue
        e = _headline(s)["estimators"][key]
        rows.append(
            [
                label,
                _iv(e["mean_absolute_error"], 3),
                _iv(e["kendall_tau"], 1, sign=True),
                s["seal"]["commit"][:7],
                first_commit("sealed/estimates.json"),
            ]
        )
    return _table(
        [
            "Estimator",
            "Mean absolute error vs truth",
            "Kendall's tau, estimated vs true ordering",
            "Seal commit",
            "Reveal commit",
        ],
        rows,
    )


def sealed_rankers(results: Path) -> str:
    s = _read(results, "sealed-kuairand.json")
    rows = []
    for key, label in VIDEO_RANKERS:
        r = None if s is None else _headline(s)["rankers"][key]
        cells = [""] * 5
        if r is not None:
            t = r["truth"]
            errors = (r["error"][e]["point"] for e, _ in SEALED_ROWS)
            cells = [_iv(t, 3), *(f"{t['point'] + e:.3f}" for e in errors)]
        rows.append([label, *cells])
    return _table(
        ["Ranker", "Truth", "Naive", "Inverse propensity", "Self-normalised", "Doubly robust"], rows
    )


def index(results: Path, dataset: str = "glove") -> str:
    """Each index at the narrowest search that reaches the recall target."""
    rows = []
    for key, label in INDEX_ROWS:
        d = _read(results, f"index-{dataset}-{key}.json")
        if d is None:
            rows.append([label, *[""] * 6])
            continue
        ok = [p for p in d["points"] if p["recall@10"] >= RECALL_TARGET]
        p = ok[0] if ok else d["points"][-1]
        width = f"ef {p['ef']}" if "ef" in p else f"{p['probes']} lists" if "probes" in p else "all"
        r = {"point": p["recall@10"], "lo": p["recall_lo"], "hi": p["recall_hi"]}
        rows.append(
            [
                label,
                f"{d['build_seconds']:,.{1 if d['build_seconds'] < 100 else 0}f} s ({d['build_threads']})",
                f"{d['index_mb']:,.0f} MB",
                width,
                _iv(r, 3),
                f"{p['p50_ms']:.2f} ms",
                f"{p['p99_ms']:.2f} ms",
            ]
        )
    return _table(
        ["Index", "Build (threads)", "Size", "Search width", "Recall@10", "p50", "p99"], rows
    )


def retrieval(results: Path) -> str:
    d = _read(results, "retrieval-mind-large.json")
    rows = []
    for key, label in (("exact", "Exact search"), ("hnsw", "FAISS HNSW")):
        rows.append(
            [
                label,
                *("" if d is None else _iv(d["recall"][str(k)][key], 3) for k in (50, 100, 200)),
            ]
        )
    chance = ["" if d is None else f"{k / d['pool_stories']:.3f}" for k in (50, 100, 200)]
    rows.append(["Chance", *chance])
    return _table(["Search", "Recall@50", "Recall@100", "Recall@200"], rows)


def variety(results: Path) -> str:
    d = _read(results, "variety-mind-large.json")
    rows = []
    for w in range(11):
        cells = [""] * 3
        if d is not None:
            p = d["points"][w]
            cells = [
                _iv(p["ndcg@10"]),
                _iv(p["intra_list_diversity@10"], 3),
                _iv(p["category_coverage@10"], 2),
            ]
        rows.append([f"{w / 10:.1f}", *cells])
    return _table(["Variety weight", "nDCG@10", "List diversity", "Categories in the ten"], rows)


def engines(results: Path) -> str:
    """The median run and the range of the runs: three are too few for an interval."""
    rows = []
    for times in (1, 4, 16):
        d = _read(results, f"engines-mind-large-{times}x.json")
        for key, label in (("duckdb", "DuckDB"), ("spark", "Spark, local mode")):
            if d is None:
                rows.append([f"{times}x", "", label, "", "", ""])
                continue
            sec = sorted(r["seconds"] for r in d["runs"][key])
            mem = max(r["peak_mb"] for r in d["runs"][key]) / 1024
            wall = f"{median(sec):,.1f} s" + (
                f" ({sec[0]:,.1f} to {sec[-1]:,.1f})" if len(sec) > 1 else ""
            )
            shown = f"{d['rows']['candidates'] / 1e6:,.0f} million"
            rows.append([f"{times}x", shown, label, wall, f"{mem:,.1f} GB", str(len(sec))])
    return _table(
        ["MIND-large", "Candidate rows", "Engine", "Median time (range)", "Peak memory", "Runs"],
        rows,
    )


def collapse(results: Path) -> str:
    return _table(simulator.HEAD, simulator.rows(_read(results, "simulator-runs.json"), _iv))


def simulator_grid(results: Path) -> dict[str, str]:
    d = _read(results, "simulator-runs.json")
    return {} if d is None else {n: _table(*t) for n, t in simulator.grid(d, _iv).items()}


def first_commit(repo: Path) -> Callable[[str], str]:
    """The short hash of the commit that added a file, or empty where history is missing."""

    def look(path: str) -> str:
        r = subprocess.run(
            ["git", "-C", str(repo), "log", "--diff-filter=A", "--format=%H", "--", path],
            capture_output=True,
            text=True,
            check=False,
        )
        return r.stdout.split()[-1][:7] if r.stdout.split() else ""

    return look


def summary(repo: Path) -> str:
    """The opening's three findings, from the same values as the site's first screen."""
    from lede.site.data import values  # it imports this module's row labels

    v = values(repo)
    return _table(
        ["What happened", "Result", "Why it matters"],
        [
            [
                "Clicks went up",
                f"+{v['clicks_up']}, fourth week against first ({v['clicks_up_ci']})",
                "A click report would call this a success",
            ],
            [
                "Most stories vanished",
                f"{v['share_end']} still shown to anyone, from {v['share_start']} ({v['share_end_ci']})",
                f"The other {v['unseen']} are paid for and never seen",
            ],
            [
                "The usual test picked the wrong version",
                f"It scored {v['wrong_cost']} lower on clicks than the best ({v['wrong_cost_range']})",
                f"{v['wrong_estimates']} standard tests chose the same wrong version",
            ],
        ],
    )


def tables(repo: Path) -> dict[str, str]:
    r = repo / "manifests" / "results"
    return {
        "summary": summary(repo),
        "ranking": ranking(r),
        "retrieval": retrieval(r),
        "variety": variety(r),
        "sealed-estimators": sealed_estimators(r, first_commit(repo)),
        "sealed-rankers": sealed_rankers(r),
        "index": index(r),
        "index-mind": index(r, "mind"),
        "engines": engines(r),
        "collapse": collapse(r),
    }


def fill(text: str, made: Mapping[str, str]) -> str:
    for name, body in made.items():
        a, b = f"<!-- table:{name} -->", f"<!-- /table:{name} -->"
        if text.count(a) != 1 or text.count(b) != 1 or text.index(a) > text.index(b):
            raise ValueError(f"the page needs one {a} ... {b}")
        head, rest = text.split(a)
        text = f"{head}{a}\n{body}\n{b}{rest.split(b)[1]}"
    return text


def report(repo: Path, check: bool = False) -> bool:
    """Fill the README and the simulator's page; True if either changed. With `check`, refuse
    instead of writing."""
    grid = simulator_grid(repo / "manifests" / "results")
    changed = False
    for name, made in (("README.md", tables(repo)), ("docs/simulator.md", grid)):
        path = repo / name
        old = path.read_text(encoding="utf-8")
        new = fill(old, made)
        if check and new != old:
            raise StaleReadme(f"{name} differs from manifests/results; run `lede report`")
        if new != old:
            path.write_text(new, encoding="utf-8", newline="\n")
        changed |= new != old
    return changed
