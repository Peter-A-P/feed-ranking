"""The evaluator against MIND's official scorer.

The official `evaluate.py` (github.com/msnews/MIND, last changed in commit 57536bb on
2020-07-11) reads a truth file of `impid [labels]` and a prediction file of `impid [ranks]`,
scores each candidate as 1/rank and averages AUC, MRR, nDCG@5 and nDCG@10 over impressions.
The repository carries no licence file, so the script is not copied here: it is downloaded at
that commit and refused unless its SHA-256 matches the one recorded on 2026-11-08.

Its `scoring` function is called directly, at full precision. The comparison feeds both scorers
the same strict order: this evaluator's order (score
descending, the later candidate first among ties) written as ranks. Agreement is required to
the fourth decimal on every metric. A ranker's own scores can hold ties, which the official
script cannot see once they are ranks; the difference that makes is reported beside the parity
result, not hidden in it.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

from lede.eval.metrics import METRICS, Scored, evaluate

OFFICIAL_URL = (
    "https://raw.githubusercontent.com/msnews/MIND/"
    "57536bbdbc9b421060e46d74cd191eacc32b7fb0/evaluate.py"
)
OFFICIAL_SHA256 = "c6195008ed19ba7e68145069cffbdbcc0582ff0e983e2a5966095274043cc2ca"
TOLERANCE = 1e-9  # full precision on both sides; the plan asks for the fourth decimal


class ParityFailed(AssertionError):
    pass


def official_script(dest: Path) -> Path:
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(OFFICIAL_URL, timeout=60) as r:
            dest.write_bytes(r.read())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != OFFICIAL_SHA256:
        raise ParityFailed(f"{dest} has SHA-256 {digest}, not the recorded {OFFICIAL_SHA256}")
    return dest


def ranks(s: Scored) -> np.ndarray:
    """1-based rank of every candidate within its impression, in this evaluator's order."""
    out = np.empty(len(s.scores), dtype=np.int64)
    for i in range(len(s)):
        a, b = int(s.offsets[i]), int(s.offsets[i + 1])
        order = np.argsort(s.scores[a:b], kind="stable")[::-1]
        r = np.empty(b - a, dtype=np.int64)
        r[order] = np.arange(1, b - a + 1)
        out[a:b] = r
    return out


def as_rank_scores(s: Scored) -> Scored:
    """The same order with no ties: 1/rank, which is what the official script scores."""
    return Scored(s.impression_ids, s.user_ids, s.offsets, s.labels, 1.0 / ranks(s))


def write_official_inputs(s: Scored, root: Path) -> None:
    """`root/ref/truth.txt` and `root/res/prediction.txt`, one impression per line, JSON lists
    without spaces (the official parser splits each line on whitespace)."""
    (root / "ref").mkdir(parents=True, exist_ok=True)
    (root / "res").mkdir(parents=True, exist_ok=True)
    r = ranks(s)
    with (
        (root / "ref" / "truth.txt").open("w", newline="\n") as truth,
        (root / "res" / "prediction.txt").open("w", newline="\n") as pred,
    ):
        for i in range(len(s)):
            a, b = int(s.offsets[i]), int(s.offsets[i + 1])
            imp = int(s.impression_ids[i])
            labels = [int(v) for v in s.labels[a:b]]
            truth.write(f"{imp} {json.dumps(labels, separators=(',', ':'))}\n")
            pred.write(f"{imp} {json.dumps(r[a:b].tolist(), separators=(',', ':'))}\n")


_CALL = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("mind_official", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
with open(sys.argv[2]) as truth, open(sys.argv[3]) as pred:
    auc, mrr, n5, n10 = mod.scoring(truth, pred)
print(json.dumps({"auc": float(auc), "mrr": float(mrr), "ndcg@5": float(n5), "ndcg@10": float(n10)}))
"""


def run_official(script: Path, root: Path) -> dict[str, float]:
    """The official `scoring` function on the two files, at full precision: its command line
    prints four decimals, which would hide any difference below 5e-5. Run in a subprocess, so
    nothing of it is imported into this package."""
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            _CALL,
            str(script),
            str(root / "ref" / "truth.txt"),
            str(root / "res" / "prediction.txt"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    scores: dict[str, float] = json.loads(done.stdout)
    return scores


def compare(s: Scored, script: Path, root: Path, n_boot: int = 200) -> dict[str, object]:
    """Both scorers on the same strict order; raises unless they agree on every metric."""
    write_official_inputs(s, root)
    official = run_official(script, root)
    strict, skipped = evaluate(as_rank_scores(s), n_boot=n_boot)
    own, _ = evaluate(s, n_boot=n_boot)
    ours = {m: strict[m].point for m in METRICS}
    diffs = {m: abs(ours[m] - official[m]) for m in METRICS}
    result: dict[str, object] = {
        "official_script": OFFICIAL_URL,
        "official_sha256": OFFICIAL_SHA256,
        "impressions": len(s),
        "skipped_by_this_evaluator": skipped,
        "official": official,
        "this_evaluator_same_order": ours,
        "absolute_difference": diffs,
        "tolerance": TOLERANCE,
        "agree": all(d <= TOLERANCE for d in diffs.values()),
        "this_evaluator_on_the_rankers_own_scores_with_ties": {m: own[m].point for m in METRICS},
    }
    if not result["agree"]:
        raise ParityFailed(json.dumps(result, indent=2))
    return result
