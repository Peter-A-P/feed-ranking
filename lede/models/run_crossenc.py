"""The re-ranker's run: fine-tune on the training week, score every validation-day candidate.

Its hyperparameters are fixed in `crossenc.py` before it runs; nothing is chosen on the
validation day, and it is scored there once.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from lede.models import crossenc as ce
from lede.models.prepare import Mind, work_dir, write_scores
from lede.models.stories import candidate_rows, click_groups


def run(
    m: Mind, cfg: ce.CrossConfig | None = None, log: Callable[[str], None] = print
) -> dict[str, Any]:
    cfg = cfg or ce.CrossConfig()
    t0 = time.time()
    enc = ce.encode(m.stories, m.histories, cfg.recent)
    log(
        f"cross-encoder: tokenised {len(enc.candidates):,} stories and {len(enc.histories):,} histories in {time.time() - t0:.0f} s"
    )
    week = candidate_rows(m.train, m.stories, m.histories)
    groups = click_groups(week, cfg.npratio, cfg.seed)
    del week
    model, record = ce.train(enc, groups, cfg, log=log)
    model.save_pretrained(work_dir(m.size) / "crossenc" / "model")  # type: ignore[attr-defined]
    test = candidate_rows(m.dev, m.stories, m.histories)
    t1 = time.time()
    s = ce.score(
        model, enc, test["story"].to_numpy(np.int64), test["user"].to_numpy(np.int64), cfg, log=log
    )
    record["scoring_seconds"] = time.time() - t1
    record["pairs_scored"] = len(test)
    write_scores(work_dir(m.size) / "crossenc" / "scores.parquet", test, s)
    return record
