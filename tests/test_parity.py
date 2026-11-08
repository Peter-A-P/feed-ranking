"""The files handed to MIND's official scorer: ranks in this evaluator's order (ties broken the
same way), one impression per line with no spaces inside the lists, and the rank scores giving
the same metrics as the scores when there are no ties. The official script itself runs on the
rented machine (it needs scikit-learn), by `lede eval parity`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lede.eval.metrics import Scored, per_impression
from lede.eval.parity import (
    OFFICIAL_SHA256,
    ParityFailed,
    as_rank_scores,
    official_script,
    ranks,
    write_official_inputs,
)

S = Scored.from_lists(
    impression_ids=[11, 12],
    user_ids=[1, 2],
    labels=[[1, 0, 0], [0, 1, 0, 1]],
    scores=[[0.2, 0.9, 0.5], [0.3, 0.3, 0.1, 0.7]],
)


def test_ranks_follow_this_evaluators_order_with_ties_later_first() -> None:
    # Impression 12: 0.7 first, then the tie at 0.3 with the later candidate ahead.
    assert list(ranks(S)) == [3, 1, 2, 3, 2, 4, 1]


def test_the_files_are_one_line_per_impression_without_spaces_in_lists(tmp_path: Path) -> None:
    write_official_inputs(S, tmp_path)
    truth = (tmp_path / "ref" / "truth.txt").read_text().splitlines()
    pred = (tmp_path / "res" / "prediction.txt").read_text().splitlines()
    assert truth == ["11 [1,0,0]", "12 [0,1,0,1]"]
    assert pred == ["11 [3,1,2]", "12 [3,2,4,1]"]


def test_rank_scores_keep_the_metrics_when_nothing_ties() -> None:
    untied = Scored.from_lists([1], [1], [[0, 1, 0, 1]], [[0.4, 0.8, 0.1, 0.3]])
    a = per_impression(untied).values
    b = per_impression(as_rank_scores(untied)).values
    for m in a:
        np.testing.assert_allclose(a[m], b[m])


def test_a_script_that_is_not_the_recorded_one_is_refused(tmp_path: Path) -> None:
    fake = tmp_path / "evaluate.py"
    fake.write_text("print('not the official scorer')\n")
    with pytest.raises(ParityFailed, match=OFFICIAL_SHA256):
        official_script(fake)
