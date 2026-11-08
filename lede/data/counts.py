"""Counts of every dataset as fetched, checked against what its authors published.

`lede data counts` writes the measured counts to `manifests/counts.json` (committed: counts are
not a portion of any dataset) and fails if a binding check fails. Only the ordinary KuaiRand
logs and its feature tables are opened; the random-exposure log is counted after the reveal, by
the sealed loader.

Binding checks (the fetch is wrong if one fails):

- MIND-small: msnews.github.io, "release a small version of the MIND dataset by randomly
  sampling 50,000 users". Each of its two behaviour files has 50,000 users.
- MIND, both sizes: every news id in a history or an impression is listed in a news file.
- MIND, both sizes: each user has one history across all their impressions in the training and
  validation files. Checked 2026-11-08 (0 of 711,222 training users have two; all 216,778 users
  in both files have the same one): a history that never grows cannot hold a click from the
  logging window, so MIND's own history column cannot leak.
- KuaiRand-Pure, from its README (github.com/chongminggao/KuaiRand): 1,436,609 interactions and
  7,551 items under the ordinary policies, and 27,285 users (the user feature table).
- KuaiRand's ordinary logs hold no row with `is_rand` set.

Reported, not binding: the MIND paper's totals (Wu et al., ACL 2020, Table 1: 1,000,000 users,
161,013 news). Found 2026-11-08: the released MIND-large files hold 876,956 users and 130,379
news, every referenced id is listed, and the archives match their published sizes, so the
paper's table describes the collection the release was sampled from, not the release. The
per-file counts have no published source and are recorded from the first fetch, so any later
fetch that differs shows in the diff.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from lede.data.mind import explode_impressions


@dataclass(frozen=True)
class Check:
    name: str
    measured: int
    published: int
    source: str
    binding: bool = True

    @property
    def ok(self) -> bool:
        return self.measured == self.published


MIND_PAPER = "Wu et al., MIND, ACL 2020, Table 1"
MIND_SMALL = "msnews.github.io: a small version sampling 50,000 users"
KUAIRAND_README = "github.com/chongminggao/KuaiRand README, KuaiRand-Pure row"


def behaviours_summary(b: pd.DataFrame) -> dict[str, Any]:
    """Per-file counts of one behaviors.tsv. Labels of -1 (the test week) count as unlabelled."""
    cands = explode_impressions(b)
    labelled = cands[cands["label"] >= 0]
    per_imp = labelled.groupby("impression_id")["label"].agg(["sum", "count"])
    days = b["time"].dt.normalize()
    return {
        "impressions": len(b),
        "users": int(b["user_id"].nunique()),
        "candidates": len(cands),
        "labelled_candidates": len(labelled),
        "clicks": int(labelled["label"].sum()),
        "impressions_without_a_click": int((per_imp["sum"] == 0).sum()),
        "impressions_all_clicked": int((per_imp["sum"] == per_imp["count"]).sum()),
        "empty_histories": int((b["history"].str.len() == 0).sum()),
        "first_time": str(b["time"].min()),
        "last_time": str(b["time"].max()),
        "calendar_days": int(days.nunique()),
    }


def referenced_news(b: pd.DataFrame) -> set[str]:
    """Every news id a behaviours file names, in a history or among the candidates."""
    ids: set[str] = set()
    for h in b["history"].astype(str):
        ids.update(h.split())
    for imp in b["impressions"].astype(str):
        ids.update(c.rsplit("-", 1)[0] for c in imp.split())
    return ids


def mind_checks(
    behaviours: Sequence[pd.DataFrame],
    news: Sequence[pd.DataFrame],
    small: bool,
    splits: Sequence[str],
) -> list[Check]:
    size = "small" if small else "large"
    listed: set[str] = set()
    for n in news:
        listed.update(n["news_id"].astype(str))
    referenced: set[str] = set()
    for b in behaviours:
        referenced |= referenced_news(b)
    # The test week's histories cover five weeks, not four (the paper), so the test file is left
    # out of the fixed-history check.
    histories = pd.concat(
        [b[["user_id", "history"]] for s, b in zip(splits, behaviours, strict=True) if s != "test"],
        ignore_index=True,
    )
    changing = int((histories.groupby("user_id")["history"].nunique() > 1).sum())
    checks = [
        Check(
            f"mind-{size} users whose history changes, training and validation files",
            changing,
            0,
            "a fixed pre-window history (the paper, section 3; docs/data.md)",
        ),
        Check(
            f"mind-{size} news ids referenced but not listed",
            len(referenced - listed),
            0,
            "a news file must list every id the behaviours name",
        ),
    ]
    if small:
        checks += [
            Check(f"mind-small-{s} users", int(b["user_id"].nunique()), 50_000, MIND_SMALL)
            for s, b in zip(splits, behaviours, strict=True)
        ]
        return checks
    users: set[str] = set()
    for b in behaviours:
        users.update(b["user_id"].astype(str))
    return [
        *checks,
        Check("mind-large users, all files", len(users), 1_000_000, MIND_PAPER, binding=False),
        Check("mind-large news, all files", len(listed), 161_013, MIND_PAPER, binding=False),
    ]


def kuairand_summary(
    logs: Sequence[pd.DataFrame], user_feature_rows: int, video_feature_rows: int
) -> tuple[dict[str, Any], list[Check]]:
    """The ordinary logs only. `is_rand` must be 0 on every row: a randomly exposed row among
    them would let the estimators see the truth before the seal."""
    allrows = pd.concat(list(logs), ignore_index=True)
    randomised = int(allrows["is_rand"].sum())
    users = int(allrows["user_id"].nunique())
    videos = int(allrows["video_id"].nunique())
    summary: dict[str, Any] = {
        "rows": len(allrows),
        "rows_per_file": [len(f) for f in logs],
        "users_in_ordinary_logs": users,
        "videos_in_ordinary_logs": videos,
        "clicks": int(allrows["is_click"].sum()),
        "rows_marked_random": randomised,
        "first_date": int(allrows["date"].min()),
        "last_date": int(allrows["date"].max()),
        "user_feature_rows": user_feature_rows,
        "video_feature_rows": video_feature_rows,
    }
    checks = [
        Check("kuairand ordinary-log interactions", len(allrows), 1_436_609, KUAIRAND_README),
        Check("kuairand ordinary-log items", videos, 7_551, KUAIRAND_README),
        Check("kuairand users (user feature table)", user_feature_rows, 27_285, KUAIRAND_README),
        Check("kuairand ordinary-log rows marked random", randomised, 0, "the seal (PLAN.md 2.3)"),
    ]
    return summary, checks
