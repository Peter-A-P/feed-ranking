"""MIND's splits. The headline is the labelled validation day (MIND's dev file); every choice
before it is made on a tuning slice carved from the last day of the training week, with models
fitted on the days before it. The test week is unlabelled and is not used.

    fit   = training file, before its last calendar day
    tune  = training file, its last calendar day
    test  = dev file (the validation day), the headline

The split runs the leakage checks on what it produces and refuses to return otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from lede.data.leakage import Leakage, check_before


@dataclass(frozen=True)
class MindSplits:
    fit: pd.DataFrame
    tune: pd.DataFrame
    test: pd.DataFrame
    tune_start: pd.Timestamp
    test_start: pd.Timestamp

    def summary(self) -> dict[str, dict[str, object]]:
        """Counts and time ranges only, safe to commit to manifests/."""
        return {
            name: {
                "impressions": len(df),
                "users": int(df["user_id"].nunique()),
                "first": str(df["time"].min()),
                "last": str(df["time"].max()),
            }
            for name, df in (("fit", self.fit), ("tune", self.tune), ("test", self.test))
        }


def split_mind(train: pd.DataFrame, dev: pd.DataFrame) -> MindSplits:
    if train.empty or dev.empty:
        raise ValueError("both the training and the dev behaviours are needed")
    tune_start = train["time"].max().normalize()
    test_start = dev["time"].min()
    fit = train[train["time"] < tune_start]
    tune = train[train["time"] >= tune_start]
    if fit.empty:
        raise ValueError("the training file spans one day; nothing is left to fit on")
    check_before(fit, "time", tune_start, "fit against the tuning day")
    check_before(train, "time", test_start, "the training week against the validation day")
    if not (fit["time"].max() < tune["time"].min() <= tune["time"].max() < test_start):
        raise Leakage("fit, tune and test are not in time order")
    return MindSplits(fit, tune, dev, tune_start, test_start)
