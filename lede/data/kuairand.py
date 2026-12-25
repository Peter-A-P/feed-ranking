"""KuaiRand-Pure's ordinary logs and feature tables, as integer-coded arrays.

Only the two `log_standard` files are read here. The randomly exposed log has one loader,
`lede/data/random.py`, which checks the seal first.

- **Training window**: 9 to 21 April 2022 (the first file). **Held-out window**: 22 April to 8
  May, the weeks in which the random exposures were also made.
- **`video_features_statistic_pure.csv` is not used.** Its counts are platform totals over the
  whole month, so they include the held-out weeks and the randomly exposed views themselves.
- **Tab**: which screen of the app showed the video. Click rates run from about 2 to 99 percent by
  tab, so the main comparison is tab 1 (the largest) and the rankers train on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

I32 = NDArray[np.int32]
F64 = NDArray[np.float64]

TRAIN_LOG = "log_standard_4_08_to_4_21_pure.csv"
HELD_OUT_LOG = "log_standard_4_22_to_5_08_pure.csv"
FIRST_HELD_OUT_DAY = 20220422
MAIN_TAB = 1
USER_CATEGORIES = (
    "user_active_degree",
    "follow_user_num_range",
    "fans_user_num_range",
    "friend_user_num_range",
    "register_days_range",
)
ITEM_CATEGORIES = ("video_type", "upload_type", "music_type", "tag")


@dataclass(frozen=True)
class Rows:
    """Logged exposures: one row per video shown to a person."""

    user: I32  # row of Kuai.user_ids
    item: I32  # row of Kuai.item_ids
    click: F64
    day: I32
    tab: I32

    def __len__(self) -> int:
        return len(self.user)

    def where(self, keep: NDArray[np.bool_]) -> Rows:
        return Rows(*(getattr(self, f)[keep] for f in ("user", "item", "click", "day", "tab")))


@dataclass(frozen=True)
class Kuai:
    user_ids: NDArray[np.int64]
    item_ids: NDArray[np.int64]  # the whole catalogue, 7,583 videos
    user_cat: I32  # (users, len(USER_CATEGORIES)), codes from 0
    item_cat: I32  # (items, len(ITEM_CATEGORIES)), codes from 0
    user_num: NDArray[np.float32]
    item_num: NDArray[np.float32]
    train: Rows
    held_out: Rows


def rows(log: pd.DataFrame, user_ids: NDArray[np.int64], item_ids: NDArray[np.int64]) -> Rows:
    """The log's rows with people and videos as positions; an id missing from the feature tables is
    refused, because it would be scored as somebody else."""
    u = np.searchsorted(user_ids, log["user_id"].to_numpy(np.int64))
    i = np.searchsorted(item_ids, log["video_id"].to_numpy(np.int64))
    u, i = np.minimum(u, len(user_ids) - 1), np.minimum(i, len(item_ids) - 1)
    if np.any(user_ids[u] != log["user_id"]) or np.any(item_ids[i] != log["video_id"]):
        raise ValueError("a logged user or video is not in the feature tables")
    return Rows(
        u.astype(np.int32),
        i.astype(np.int32),
        log["is_click"].to_numpy(np.float64),
        log["date"].to_numpy(np.int32),
        log["tab"].to_numpy(np.int32),
    )


def _codes(frame: pd.DataFrame, columns: tuple[str, ...]) -> I32:
    out = [pd.factorize(frame[c].astype(str), sort=True)[0] for c in columns]
    return np.stack(out, axis=1).astype(np.int32)


def build(
    users: pd.DataFrame, videos: pd.DataFrame, train: pd.DataFrame, held: pd.DataFrame
) -> Kuai:
    if train["date"].max() >= FIRST_HELD_OUT_DAY or held["date"].min() < FIRST_HELD_OUT_DAY:
        raise ValueError("the training log and the held-out log overlap in time")
    for log in (train, held):
        if log["is_rand"].any():
            raise ValueError("a randomly exposed row is in an ordinary log")
    users = users.sort_values("user_id")
    videos = videos.sort_values("video_id").copy()
    videos["tag"] = videos["tag"].astype(str).str.split(",").str[0]  # the first of several tags
    uid = users["user_id"].to_numpy(np.int64)
    iid = videos["video_id"].to_numpy(np.int64)
    counts = users[["follow_user_num", "fans_user_num", "friend_user_num", "register_days"]]
    user_num = np.log1p(counts.clip(lower=0).to_numpy(np.float32))
    onehot = users[[c for c in users if str(c).startswith("onehot_feat")]].to_numpy(np.float32)
    duration = videos["video_duration"].fillna(videos["video_duration"].median())
    return Kuai(
        user_ids=uid,
        item_ids=iid,
        user_cat=_codes(users, USER_CATEGORIES),
        item_cat=_codes(videos, ITEM_CATEGORIES),
        user_num=np.concatenate([user_num, np.nan_to_num(onehot, nan=-1.0)], axis=1),
        item_num=np.log1p(duration.to_numpy(np.float32))[:, None],
        train=rows(train, uid, iid),
        held_out=rows(held, uid, iid),
    )


def load(data: Path) -> Kuai:
    d = data / "kuairand" / "pure"
    return build(
        pd.read_csv(d / "user_features_pure.csv"),
        pd.read_csv(d / "video_features_basic_pure.csv"),
        pd.read_csv(d / TRAIN_LOG),
        pd.read_csv(d / HELD_OUT_LOG),
    )
