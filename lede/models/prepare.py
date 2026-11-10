"""Loading MIND once for the learned rankers, and where their working files go.

Working files (story vectors, scores, checkpoints) live under `<data dir>/work/mind-<size>/`,
outside the repository: scores and vectors are derived from MIND and are not redistributed.
What is committed is the summary each step writes to `manifests/results/`.
"""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lede.data.mind import read_behaviors, read_news
from lede.eval.metrics import Scored
from lede.models.stories import Histories, Stories, build_histories, build_stories
from lede.paths import data_dir


@dataclass(frozen=True)
class Mind:
    size: str
    train: pd.DataFrame
    dev: pd.DataFrame
    stories: Stories
    histories: Histories


def load_mind(size: str, root: Path | None = None) -> Mind:
    base = (root or data_dir()) / "mind"
    train = read_behaviors(base / f"{size}-train" / "behaviors.tsv")
    dev = read_behaviors(base / f"{size}-dev" / "behaviors.tsv")
    stories = build_stories(read_news(base / f"{size}-{s}" / "news.tsv") for s in ("train", "dev"))
    return Mind(size, train, dev, stories, build_histories([train, dev], stories))


def work_dir(size: str) -> Path:
    out = data_dir() / "work" / f"mind-{size}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_text_vectors(size: str, stories: Stories, vectors: NDArray[np.float32]) -> None:
    d = work_dir(size)
    np.save(d / "text_vectors.npy", vectors)
    pd.DataFrame({"news_id": stories.ids.to_numpy()}).to_parquet(d / "text_vectors_ids.parquet")


def load_text_vectors(size: str, stories: Stories) -> NDArray[np.float32]:
    """The sentence vectors, refused unless they were built for this exact story table."""
    d = work_dir(size)
    ids = pd.read_parquet(d / "text_vectors_ids.parquet")["news_id"].astype(str)
    if not np.array_equal(ids.to_numpy(), stories.ids.to_numpy()):
        raise ValueError("the text vectors were built for a different story table")
    out: NDArray[np.float32] = np.load(d / "text_vectors.npy")
    return out


def scored(rows: pd.DataFrame, scores: NDArray[np.float64] | None = None) -> Scored:
    """A Scored frame from candidate rows (stories.candidate_rows), readers numbered by their
    history row."""
    first = rows.drop_duplicates("r")
    sizes = rows.groupby("r", sort=False).size().to_numpy()
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    return Scored(
        first["impression_id"].to_numpy(np.int64),
        first["user"].to_numpy(np.int64),
        offsets,
        rows["label"].to_numpy(np.float64),
        np.zeros(len(rows)) if scores is None else scores.astype(np.float64),
    )


def write_scores(path: Path, rows: pd.DataFrame, scores: NDArray[np.float64]) -> None:
    """The common format `lede rank external` reads: impression_id, position, score."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "impression_id": rows["impression_id"].to_numpy(np.int64),
            "position": rows["position"].to_numpy(np.int64),
            "score": scores.astype(np.float64),
        }
    ).to_parquet(path)


def environment(packages: tuple[str, ...]) -> dict[str, str]:
    """Versions and the machine, written beside every run that reports a time."""
    out = {"python": platform.python_version(), "machine": platform.machine()}
    for p in packages:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "absent"
    try:
        out["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        out["gpu"] = "none"
    try:
        cpu = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        names = [
            ln.split(":", 1)[1].strip() for ln in cpu.splitlines() if ln.startswith("model name")
        ]
        out["cpu"] = f"{names[0]} x {len(names)}" if names else out["machine"]
    except OSError:
        out["cpu"] = out["machine"]
    return out
