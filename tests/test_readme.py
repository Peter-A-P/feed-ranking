"""The README's tables come from the result files: filled between markers, empty where a result is
missing, and refused when they differ."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lede.report import readme


def _iv(p: float) -> dict[str, float]:
    return {"point": p, "low": p - 0.01, "high": p + 0.01}


def test_a_missing_result_leaves_its_cells_empty(tmp_path: Path) -> None:
    row = {m: _iv(0.5) for m in ("auc", "mrr", "ndcg@5", "ndcg@10")}
    (tmp_path / "baselines-mind-large.json").write_text(
        json.dumps({"rankers": {"popularity": row}}), encoding="utf-8"
    )
    lines = readme.ranking(tmp_path).splitlines()
    assert lines[2].startswith("| Popularity | 0.5000 [0.4900, 0.5100] |")
    assert lines[2].endswith("| baseline |")
    assert lines[6] == "| Two-tower retriever |  |  |  |  |  |"


def test_the_index_row_is_the_narrowest_search_at_the_target(tmp_path: Path) -> None:
    def p(ef: int, r: float) -> dict[str, float]:
        extra = {"recall_lo": r, "recall_hi": r, "p50_ms": ef / 100, "p99_ms": 1.0}
        return {"ef": ef, "recall@10": r, **extra}

    d = {"build_seconds": 9, "build_threads": 1, "index_mb": 5}
    d["points"] = [p(10, 0.6), p(40, 0.91), p(80, 0.97)]  # type: ignore[assignment]
    (tmp_path / "index-glove-scratch.json").write_text(json.dumps(d), encoding="utf-8")
    assert "| ef 40 | 0.910 [0.910, 0.910] | 0.40 ms |" in readme.index(tmp_path)


def test_fill_replaces_only_what_is_between_the_markers() -> None:
    text = "a\n<!-- table:x -->\nold\n<!-- /table:x -->\nb\n"
    assert readme.fill(text, {"x": "new"}) == text.replace("old", "new")
    with pytest.raises(ValueError, match="table:y"):
        readme.fill(text, {"y": "new"})


def test_this_repositorys_readme_matches_its_results() -> None:
    """The commit columns need the history, which a shallow checkout (CI's) does not have, so
    they are compared by the full check in the workflow; here the numbers are."""
    repo = Path(__file__).resolve().parent.parent
    text = (repo / "README.md").read_text(encoding="utf-8")
    r = repo / "manifests" / "results"
    for body in (
        readme.ranking(r),
        readme.retrieval(r),
        readme.variety(r),
        readme.index(r),
        readme.sealed_rankers(r),
    ):
        assert body in text
