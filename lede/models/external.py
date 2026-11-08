"""Scores made outside this package (the NRMS reference run, in its own environment), lined up
with the validation day's candidates so the one evaluator scores them.

The common format is a table of impression_id, position (0-based, in the file's order) and score,
one row per candidate. It is refused unless it covers exactly the candidates of the file, each
once: a ranker that dropped or reordered an impression would otherwise be scored on a different
set from the others.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lede.eval.metrics import Scored
from lede.models.baselines import Candidates


class ScoresRefused(ValueError):
    pass


def line_up(c: Candidates, scores: pd.DataFrame) -> Scored:
    need = {"impression_id", "position", "score"}
    if not need <= set(scores.columns):
        raise ScoresRefused(f"the scores need columns {sorted(need)}")
    frame = c.scored_frame
    sizes = np.diff(frame.offsets)
    want = pd.DataFrame(
        {
            "impression_id": np.repeat(frame.impression_ids, sizes),
            "position": np.concatenate([np.arange(n) for n in sizes]) if len(sizes) else [],
        }
    )
    got = scores[["impression_id", "position", "score"]]
    if got.duplicated(["impression_id", "position"]).any():
        raise ScoresRefused("a candidate is scored twice")
    merged = want.merge(got, on=["impression_id", "position"], how="left", validate="1:1")
    if len(got) != len(want) or merged["score"].isna().any():
        missing = int(merged["score"].isna().sum())
        raise ScoresRefused(
            f"the scores cover {len(got)} candidates and miss {missing} of the file's {len(want)}"
        )
    if not np.isfinite(merged["score"].to_numpy(np.float64)).all():
        raise ScoresRefused("a score is not finite")
    return c.with_scores(merged["score"].to_numpy(np.float64))
