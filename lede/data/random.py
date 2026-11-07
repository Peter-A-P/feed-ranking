"""The only path to KuaiRand's randomly exposed log. It checks the seal before it opens the file.

The fetch extracts that log into its own directory (`kuairand/random/`), which no other loader
reads; this module is the one place that names it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from lede.eval.sealed import Seal, check_sealed

RANDOM_LOG = "log_random_4_22_to_5_08_pure.csv"


def random_log_path(data: Path) -> Path:
    return data / "kuairand" / "random" / RANDOM_LOG


def load_random_exposure(data: Path, repo: Path) -> tuple[pd.DataFrame, Seal]:
    """The random-exposure log and the seal it was opened under. Raises SealBroken first."""
    seal = check_sealed(repo)
    path = random_log_path(data)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `lede data fetch kuairand`")
    return pd.read_csv(path), seal
