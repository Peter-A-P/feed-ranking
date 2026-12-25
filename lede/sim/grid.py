"""The grid: five conditions by nine reader variants by three seeds, one process a run.

A finished run is one file, written whole, and is never repeated, so a machine taken back by its owner
costs only the runs it was in the middle of. The centre variant goes first.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from lede.paths import data_dir
from lede.sim.conditions import ALPHAS, BY_NAME, CENTRE, CONDITIONS, ETAS

SEEDS = (0, 1, 2)


def name(condition: str, eta: float, alpha: float, seed: int) -> str:
    return f"{condition}-eta{eta}-alpha{alpha}-seed{seed}"


def plan(centre: bool = False) -> list[tuple[str, float, float, int]]:
    """Every run, the centre variant first and then seed by seed, so what is done early is even."""
    others = [(e, a) for e in ETAS for a in ALPHAS if (e, a) != CENTRE]
    out = [(c.name, *CENTRE, s) for s in SEEDS for c in CONDITIONS]
    if not centre:
        out += [(c.name, e, a, s) for s in SEEDS for e, a in others for c in CONDITIONS]
    return out


def run_one(
    folder: Path, condition: str, eta: float, alpha: float, seed: int, rounds: int, readers: int,
    threads: int,
) -> Path:  # fmt: skip
    path = folder / f"{name(condition, eta, alpha, seed)}.json"
    if path.exists():
        return path
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from lede.models.run_twotower import chosen_config
    from lede.sim import loop, prepare
    from lede.sim.ranker import TwoTowerRanker
    from lede.sim.reader import ClickModel

    base = data_dir() / "work" / "mind-large"
    tuning = Path(__file__).parents[2] / "manifests/results/twotower-tuning-mind-large.json"
    tower = chosen_config(json.loads(tuning.read_text(encoding="utf-8")))
    w = prepare.load(base / "sim")
    t = w.table
    ranker = TwoTowerRanker.load(
        t.vectors, t.category, t.subcategory, w.histories.shape[1], base / "twotower", tower
    )
    t0 = time.time()
    records = loop.run(
        w, ranker, ClickModel.load(base / "sim", threads), BY_NAME[condition], eta, alpha, seed,
        rounds, readers,
    )  # fmt: skip
    out = {
        "condition": condition,
        "eta": eta,
        "alpha": alpha,
        "seed": seed,
        "readers": readers,
        "retraining": asdict(ranker.cfg),
        "seconds": time.time() - t0,
        "rounds": records,
    }
    folder.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(out), encoding="utf-8")
    part.replace(path)
    return path


def run_grid(
    folder: Path, jobs: int, threads: int, centre: bool, log: Callable[[str], None] = print
) -> int:
    """Runs what is missing, `jobs` at a time; the number that failed."""
    todo = [r for r in plan(centre) if not (folder / f"{name(*r)}.json").exists()]
    log(f"{len(todo)} runs to do, {len(plan(centre)) - len(todo)} on file")
    env = os.environ | dict.fromkeys(
        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"), str(threads)
    )
    folder.mkdir(parents=True, exist_ok=True)

    def one(r: tuple[str, float, float, int]) -> bool:
        condition, eta, alpha, seed = r
        command = [sys.executable, "-m", "lede.cli", "sim", "run", condition]
        command += ["--eta", str(eta), "--alpha", str(alpha), "--seed", str(seed)]
        command += ["--threads", str(threads), "--out", str(folder)]
        with (folder / f"{name(*r)}.log").open("wb") as f:
            ok = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        log(f"{'ok' if ok == 0 else 'FAIL'} {name(*r)} {time.strftime('%H:%M:%S')}")
        return ok == 0

    with ThreadPoolExecutor(jobs) as pool:
        return sum(not ok for ok in pool.map(one, todo))


def collect(folder: Path) -> dict[str, Any]:
    runs = []
    for r in plan():
        path = folder / f"{name(*r)}.json"
        if path.exists():
            runs.append(json.loads(path.read_text(encoding="utf-8")))
    return {"planned": len(plan()), "runs": runs}
