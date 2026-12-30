"""The site's numbers: strings for the pages' tokens and series for the charts.

Both come from `manifests/results/`, the files the README's tables come from, so the page and the
README cannot disagree. Nothing here holds MIND's text: only counts, shares and scores leave it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean, median
from typing import Any

from lede.report import simulator as sim
from lede.report.readme import INDEX_ROWS, RANKING_ROWS, VIDEO_RANKERS
from lede.sim.conditions import CENTRE, CONDITIONS

ESTIMATORS = (
    ("naive", "No correction"),
    ("dr", "Doubly robust"),
    ("snips", "Self-normalised"),
    ("ips", "Inverse propensity"),
)
FIXES = {
    "naive": "Learns from its clicks",
    "weighted": "Allows for place on the page",
    "explore": "Slips in random stories",
    "both": "Place and random stories",
    "mmr": "Mixes up each list",
    "frozen": "Never learns again",
}
WORDS = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
Point = dict[str, float]


def _load(results: Path, name: str) -> Any:
    return json.loads((results / name).read_text(encoding="utf-8"))


def _iv(v: dict[str, float], digits: int = 4) -> Point:
    lo, hi = (v["low"], v["high"]) if "low" in v else (v["lo"], v["hi"])
    return {"p": round(v["point"], digits), "lo": round(lo, digits), "hi": round(hi, digits)}


def _simulator(runs: sim.Runs) -> dict[str, Any]:
    """Every feed in every reader variant, round by round: the share of the day's stories in the
    model's own ten and the topic entropy of each reader's list there."""
    feeds: dict[str, Any] = {}
    for c in CONDITIONS:
        for eta, alpha in sim.VARIANTS:
            seeds = list(runs[(c.name, eta, alpha)].values())
            series: dict[str, Any] = {}
            for name in ("coverage", "entropy"):
                points = [
                    _iv(sim.interval([float(s[r]["model"][name]) for s in seeds]), 3)
                    for r in range(len(seeds[0]))
                ]
                series[name] = [[p["p"], max(0.0, p["lo"]), p["hi"]] for p in points]
            feeds[f"{c.name}|{eta:g}|{alpha:g}"] = series
    return {
        "fixes": [[c.name, FIXES[c.name]] for c in CONDITIONS],
        "variants": [[f"{e:g}", f"{a:g}"] for e, a in sim.VARIANTS],
        "feeds": feeds,
    }


def _sealed(sealed: Any) -> dict[str, Any]:
    h = sealed["headline"]
    rankers = sealed["scopes"][h["scope"]]["metrics"][h["metric"]]["rankers"]
    rows: list[dict[str, Any]] = []
    for key, label in VIDEO_RANKERS:
        r = rankers[key]
        truth = r["truth"]["point"]
        estimates = {
            e: _iv({k: truth + r["error"][e][k] for k in ("point", "lo", "hi")}, 3)
            for e, _ in ESTIMATORS
        }
        rows.append(
            {"key": key, "label": label, "truth": _iv(r["truth"], 3), "estimates": estimates}
        )
    rows.sort(key=lambda r: -r["truth"]["p"])
    return {"estimators": [list(e) for e in ESTIMATORS], "rows": rows}


def _engines(results: Path) -> list[dict[str, Any]]:
    rows = []
    for times in (1, 4, 16):
        d = _load(results, f"engines-mind-large-{times}x.json")
        for key, label in (("duckdb", "DuckDB"), ("spark", "Spark")):
            sec = [r["seconds"] for r in d["runs"][key]]
            rows.append(
                {
                    "size": f"{times}x",
                    "rows": d["rows"]["candidates"],
                    "engine": label,
                    "runs": len(sec),
                    "seconds": {"p": median(sec), "lo": min(sec), "hi": max(sec)},
                    "gb": round(max(r["peak_mb"] for r in d["runs"][key]) / 1024, 1),
                }
            )
    return rows


def data(results: Path) -> dict[str, Any]:
    ranking = _load(results, "ranking-mind-large.json")["rankers"]
    index = {k: _load(results, f"index-glove-{k}.json")["points"] for k, _ in INDEX_ROWS}
    return {
        "simulator": _simulator(sim.group(_load(results, "simulator-runs.json"))),
        "sealed": _sealed(_load(results, "sealed-kuairand.json")),
        "ranking": [
            {"key": k, "label": label, **_iv(ranking[k]["ndcg@10"], 6)} for k, label in RANKING_ROWS
        ],
        "variety": [
            {
                "weight": p["weight"],
                "ndcg": _iv(p["ndcg@10"]),
                "diversity": _iv(p["intra_list_diversity@10"], 3),
                "categories": _iv(p["category_coverage@10"], 2),
            }
            for p in _load(results, "variety-mind-large.json")["points"]
        ],
        "index": [
            {
                "key": k,
                "label": label,
                "points": [
                    {
                        "ms": round(p["p50_ms"], 4),
                        "recall": round(p["recall@10"], 4),
                        "lo": round(p["recall_lo"], 4),
                        "hi": round(p["recall_hi"], 4),
                    }
                    for p in index[k]
                ],
            }
            for k, label in INDEX_ROWS
            if k in ("scratch", "faiss-hnsw-1", "faiss-ivfpq")
        ],
        "engines": _engines(results),
    }


def _gate(ledger: Path, spec: str) -> Any:
    """The last record of a comparison: the ledger is append-only."""
    records = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines() if x]
    return [r for r in records if r["spec_name"] == spec][-1]["suites"][0]


def _span(lo: float, hi: float, unit: str, digits: int = 1) -> str:
    return f"95% interval {lo:.{digits}f} to {hi:.{digits}f}{unit}"


def _weeks(rounds: list[dict[str, Any]]) -> float:
    """Clicks in the fourth week over the first: rounds 21 to 27 replay the news of rounds 0 to 6."""
    return float(sum(r["clicks"] for r in rounds[21:28]) / sum(r["clicks"] for r in rounds[:7]) - 1)


def _count(root: Path, pattern: str) -> int:
    texts = [p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.py"))]
    return sum(len(re.findall(pattern, t, re.M)) for t in texts)


def values(repo: Path) -> dict[str, str]:
    results = repo / "manifests" / "results"
    runs = sim.group(_load(results, "simulator-runs.json"))
    centre = ("naive", *CENTRE)
    start = mean(float(s[0]["model"]["coverage"]) for s in runs[centre].values())
    end = sim.interval([sim.model_coverage(s) for s in runs[centre].values()])
    per = [mean(sim.model_coverage(s) for s in runs[("naive", *v)].values()) for v in sim.VARIANTS]
    lost = [
        1
        - mean(sim.total_clicks(s) for s in runs[("frozen", *v)].values())
        / mean(sim.total_clicks(s) for s in runs[("naive", *v)].values())
        for v in sim.VARIANTS
    ]
    frozen = sim.interval([sim.model_coverage(s) for s in runs[("frozen", *CENTRE)].values()])

    up = sim.interval([_weeks(s) for s in runs[centre].values()])
    ups = [mean(_weeks(s) for s in runs[("naive", *v)].values()) for v in sim.VARIANTS]

    sealed = _load(results, "sealed-kuairand.json")
    h = sealed["headline"]
    scope = sealed["scopes"][h["scope"]]["metrics"][h["metric"]]
    names = [k for k, _ in VIDEO_RANKERS]
    truth = {k: scope["rankers"][k]["truth"]["point"] for k in names}
    best = max(names, key=truth.__getitem__)
    last = [
        e
        for e, _ in ESTIMATORS
        if min(names, key=lambda k, e=e: truth[k] + scope["rankers"][k]["error"][e]["point"])  # type: ignore[misc]
        == best
    ]
    # What the wrong tests recommend: they must agree on one ranker for the page to name it.
    picked = set()
    for e in last:
        scores = {k: truth[k] + scope["rankers"][k]["error"][e]["point"] for k in names}
        picked.add(max(names, key=scores.__getitem__))
    if picked != {"gbdt"}:
        raise ValueError(f"the page says the wrong tests pick gradient boosting, not {picked}")
    good, bad = scope["rankers"][best]["truth"], scope["rankers"]["gbdt"]["truth"]
    naive, dr = scope["estimators"]["naive"], scope["estimators"]["dr"]

    ranking = _load(results, "ranking-mind-large.json")
    behind = ranking["paired_deltas"]["reranker - nrms"]["ndcg@10"]
    gate = _gate(repo / "gate" / "ledger.jsonl", "reranker-vs-twotower")
    fitted = _load(results, "simulator-reader.json")
    reader = fitted["validation_day"]["auc"]
    audience = _load(results, "sealed-kuairand-explained.json")["same_videos_tab1"]
    shown = [mean(sim.coverage(s) for s in runs[("explore", *v)].values()) for v in sim.VARIANTS]
    collapsed = [v for v in sim.VARIANTS if None not in sim.collapse_rounds(runs, ("naive", *v))]
    tuning = {
        k: max(e["tuning_day_ndcg@10"] for e in c["epochs"])
        for k, c in _load(results, "twotower-tuning-mind-large.json")["configurations"].items()
    }
    variety = _load(results, "variety-mind-large.json")["points"]
    scratch = _load(results, "index-glove-scratch.json")
    faiss = _load(results, "index-glove-faiss-hnsw-1.json")
    gaps = [
        abs(a["recall@10"] - b["recall@10"])
        for a, b in zip(scratch["points"], faiss["points"], strict=True)
    ]
    eng = {(r["size"], r["engine"]): r for r in _engines(results)}
    ratios = [
        eng[(s, "Spark")]["seconds"]["p"] / eng[(s, "DuckDB")]["seconds"]["p"]
        for s in ("1x", "4x", "16x")
    ]
    recall = _load(results, "retrieval-mind-large.json")

    def pct(x: float, digits: int = 0) -> str:
        return f"{100 * x:.{digits}f}%"

    return {
        "share_start": pct(start),
        "share_end": pct(end["point"]),
        "clicks_up": pct(up["point"]),
        "clicks_up_ci": _span(100 * up["low"], 100 * up["high"], "%", 0),
        "clicks_up_low": f"{100 * min(ups):.0f}",
        "clicks_up_high": pct(max(ups)),
        "seen_100": f"{100 * end['point']:.0f}",
        "unseen_100": f"{100 * (1 - end['point']):.0f}",
        "wrong_cost": pct(1 - bad["point"] / good["point"]),
        "wrong_cost_range": f"{100 * (1 - bad['hi'] / good['lo']):.0f} to "
        f"{100 * (1 - bad['lo'] / good['hi']):.0f}% at the far ends of the two 95% intervals",
        "gate_per_1000": f"{1000 * gate['difference']:.0f}",
        "variety_cost": pct(1 - variety[5]["ndcg@10"]["point"] / variety[0]["ndcg@10"]["point"]),
        "unseen": pct(1 - end["point"]),
        "share_end_ci": _span(100 * end["low"], 100 * end["high"], "%", 0),
        "share_low": pct(min(per)),
        "share_high": pct(max(per)),
        "frozen_share": pct(frozen["point"]),
        "clicks_low": f"{100 * min(lost):.0f}",
        "clicks_high": pct(max(lost)),
        "sim_runs": str(sum(len(s) for s in runs.values())),
        "reader_auc": f"{reader['point']:.3f} (95% interval {reader['low']:.3f} to {reader['high']:.3f})",
        "reader_views": f"{fitted['fitted_on']['candidates'] / 1e6:.0f} million",
        "explore_shown": pct(min(shown)),
        "explore_wider": WORDS[sim.signs(runs, "explore", sim.model_coverage).count(1)],
        "mmr_wider": WORDS[sim.signs(runs, "mmr", sim.last).count(1)],
        "collapsed": WORDS[len(collapsed)],
        "audience_platform": pct(audience["mean_click_rate_when_the_platform_chose"]),
        "audience_chance": pct(audience["mean_click_rate_when_chance_chose"]),
        "wrong_estimates": f"{len(last)} of {len(ESTIMATORS)}",
        "best_truth": f"{truth[best]:.3f}",
        "naive_miss": f"{naive['mean_absolute_error']['point']:.2f}",
        "dr_miss": f"{dr['mean_absolute_error']['point']:.2f}",
        "dr_miss_ci": _span(
            dr["mean_absolute_error"]["lo"], dr["mean_absolute_error"]["hi"], "", 2
        ),
        "seal_commit": sealed["seal"]["commit"][:7],
        "gate_new": pct(gate["candidate_accuracy"], 1),
        "gate_old": pct(gate["baseline_accuracy"], 1),
        "gate_gain": f"+{100 * gate['difference']:.1f} points",
        "gate_ci": _span(100 * gate["lo"], 100 * gate["hi"], " points"),
        "impressions": f"{gate['paired_items']:,}",
        "stack_score": f"{ranking['rankers']['reranker']['ndcg@10']['point']:.3f}",
        "nrms_score": f"{ranking['rankers']['nrms']['ndcg@10']['point']:.3f}",
        "nrms_gap": f"{-behind['point']:.3f} (95% interval {-behind['high']:.3f} to {-behind['low']:.3f})",
        "logq_with": f"{max(v for k, v in tuning.items() if k.endswith('-logq')):.3f}",
        "logq_without": f"{max(v for k, v in tuning.items() if not k.endswith('-logq')):.3f}",
        "recall_200": pct(recall["recall"]["200"]["exact"]["point"], 1),
        "recall_chance": pct(200 / recall["pool_stories"], 1),
        "pool": f"{recall['pool_stories']:,}",
        "variety_first": f"{variety[0]['ndcg@10']['point']:.3f}",
        "variety_mid": f"{variety[5]['ndcg@10']['point']:.3f}",
        "variety_last": f"{variety[10]['ndcg@10']['point']:.3f}",
        "cats_first": f"{variety[0]['category_coverage@10']['point']:.1f}",
        "cats_mid": f"{variety[5]['category_coverage@10']['point']:.1f}",
        "cats_last": f"{variety[10]['category_coverage@10']['point']:.1f}",
        "vectors": f"{scratch['vectors'] / 1e6:.2f} million",
        "index_gap": f"{100 * max(gaps):.1f}",
        "spark_ratio": f"{min(ratios):.1f} to {max(ratios):.1f}",
        "engine_rows": f"{eng[('16x', 'DuckDB')]['rows'] / 1e9:.2f} billion",
        "duck_16": f"{eng[('16x', 'DuckDB')]['seconds']['p']:.0f}",
        "spark_16": f"{eng[('16x', 'Spark')]['seconds']['p']:.0f}",
        "cpu": scratch["cpu"].replace("(R)", ""),
        "tests": str(_count(repo / "tests", r"^def test_")),
        "code_lines": f"{_count(repo / 'lede', r'^\s*\S.*$'):,}",
    }
