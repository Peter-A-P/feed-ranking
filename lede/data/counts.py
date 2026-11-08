"""Counts of every dataset as fetched, checked against what its authors published.

`lede data counts` writes the measured counts to `manifests/counts.json` (committed: counts are
not a portion of any dataset) and fails if a published figure is not met. Only the ordinary
KuaiRand logs and its feature tables are opened; the random-exposure log is counted after the
reveal, by the sealed loader.

What each figure is checked against:

- MIND, from the paper (Wu et al., ACL 2020, Table 1): 1,000,000 users and 161,013 news across
  the released files. Users are the union of the user ids in the three MIND-large behaviour
  files; news is the union of the three news files. msnews.github.io: "release a small version of
  the MIND dataset by randomly sampling 50,000 users", so its two files' users are 50,000.
- KuaiRand-Pure, from its README (github.com/chongminggao/KuaiRand): 27,285 users, 7,551 items
  and 1,436,609 interactions under the ordinary policies.

The per-file MIND counts (impressions, candidates, clicks, days) have no published source to
check against; they are recorded here from the first fetch, so any later fetch that differs is
visible in the diff.
"""

from __future__ import annotations

from collections.abc import Iterable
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


def mind_checks(
    behaviours: Iterable[pd.DataFrame], news: Iterable[pd.DataFrame], small: bool
) -> list[Check]:
    users: set[str] = set()
    for b in behaviours:
        users.update(b["user_id"].astype(str))
    if small:
        return [Check("mind-small users, train and dev", len(users), 50_000, MIND_SMALL)]
    ids: set[str] = set()
    for n in news:
        ids.update(n["news_id"].astype(str))
    return [
        Check("mind-large users, train, dev and test", len(users), 1_000_000, MIND_PAPER),
        Check("mind-large news, train, dev and test", len(ids), 161_013, MIND_PAPER),
    ]


def kuairand_summary(logs: Iterable[pd.DataFrame]) -> tuple[dict[str, Any], list[Check]]:
    """The ordinary logs only. `is_rand` must be 0 on every row: a randomly exposed row among
    them would let the estimators see the truth before the seal."""
    frames = list(logs)
    allrows = pd.concat(frames, ignore_index=True)
    randomised = int(allrows["is_rand"].sum())
    users = int(allrows["user_id"].nunique())
    videos = int(allrows["video_id"].nunique())
    summary: dict[str, Any] = {
        "rows": len(allrows),
        "rows_per_file": [len(f) for f in frames],
        "users": users,
        "videos": videos,
        "clicks": int(allrows["is_click"].sum()),
        "rows_marked_random": randomised,
        "first_date": int(allrows["date"].min()),
        "last_date": int(allrows["date"].max()),
    }
    checks = [
        Check("kuairand ordinary-log interactions", len(allrows), 1_436_609, KUAIRAND_README),
        Check("kuairand ordinary-log users", users, 27_285, KUAIRAND_README),
        Check("kuairand ordinary-log items", videos, 7_551, KUAIRAND_README),
        Check("kuairand ordinary-log rows marked random", randomised, 0, "the seal (PLAN.md 2.3)"),
    ]
    return summary, checks
