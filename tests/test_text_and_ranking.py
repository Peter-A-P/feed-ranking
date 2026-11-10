"""The cross-encoder's pair building, the gate's outcome, and the gate side file's shape."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lede.eval.metrics import Scored
from lede.models.textenc import Ragged, pair_batch
from lede.report.ranking import GATE_SUITE, Ranker, gate_files, hit_at


def _ragged(rows: list[list[int]]) -> Ragged:
    lengths = [len(r) for r in rows]
    return Ragged(
        np.array([x for r in rows for x in r], dtype=np.int32),
        np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
    )


def test_pairs_keep_the_second_text_and_cut_the_first() -> None:
    hist = _ragged([[10, 11, 12, 13, 14]])
    cand = _ragged([[20, 21], [22]])
    ids, types, mask = pair_batch(hist, np.array([0, 0]), cand, np.array([0, 1]), 101, 102, 0, 7)
    np.testing.assert_array_equal(ids[0], [101, 10, 11, 102, 20, 21, 102])
    np.testing.assert_array_equal(types[0], [0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(ids[1], [101, 10, 11, 12, 102, 22, 102])
    np.testing.assert_array_equal(mask[1], [1] * 7)


def _scored(scores: list[float]) -> Scored:
    return Scored(
        np.array([4, 9], dtype=np.int64),
        np.array([1, 2], dtype=np.int64),
        np.array([0, 6, 8], dtype=np.int64),
        np.array([0, 0, 0, 0, 0, 1, 1, 0], dtype=np.float64),
        np.array(scores, dtype=np.float64),
    )


def test_hit_at_five_reads_the_evaluators_order() -> None:
    s = _scored([6, 5, 4, 3, 2, 1, 0, 1])
    # the first impression's click is sixth; the second has two candidates, so any click is in
    np.testing.assert_array_equal(hit_at(s, 5), [False, True])
    s2 = _scored([6, 5, 4, 3, 1, 2, 1, 0])
    np.testing.assert_array_equal(hit_at(s2, 5), [True, True])


def test_gate_side_files_have_the_adapters_shape(tmp_path: Path) -> None:
    rankers = {
        "popularity": Ranker("popularity", [_scored([6, 5, 4, 3, 2, 1, 0, 1])]),
        "twotower": Ranker("twotower", [_scored([6, 5, 4, 3, 1, 2, 1, 0])]),
    }
    written = gate_files(rankers, tmp_path, "test")
    assert {p.name for p in written} == {"baseline.json", "candidate.json"}
    side = json.loads((tmp_path / "twotower-vs-popularity" / "candidate.json").read_text())
    assert set(side) == {"label", "source", "suites"}
    suite = side["suites"][GATE_SUITE]
    assert suite["suite"] == GATE_SUITE and suite["outcomes"] == {"4": True, "9": True}
    assert all(isinstance(v, str) for v in side["source"].values())
    assert "outcomes_file" in (tmp_path / "twotower-vs-popularity" / "spec.yaml").read_text()
