"""What the learned rankers share: the story table, the readers' histories, and the training
examples, built from MIND's files without expanding the training week into Python strings.

- **Stories** are the union of the training and validation files' news, numbered from 1 (0 is
  padding). Categories and subcategories are numbered the same way, 0 meaning unknown.
- **Histories** are MIND's history column, which is fixed per reader across the files and holds
  clicks from before the logging window (checked in week 1: 0 of 711,222 change), so no history
  can include a click from or after an impression it is paired with. The last `length` clicks
  are kept, oldest first, left-padded with 0.
- **Clicks** are the labelled candidates with label 1, each with its reader and time; **click
  groups** add negatives drawn from the same impression, as NRMS trains.

Titles and abstracts stay in memory on the machine that runs the model; nothing here writes
text to disk.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

I32 = NDArray[np.int32]

HISTORY_LENGTH = 50


@dataclass(frozen=True)
class Stories:
    ids: pd.Index  # news id at position i is story i; position 0 is padding ("")
    category: I32
    subcategory: I32
    categories: pd.Index  # category name at position i; position 0 is unknown ("")
    subcategories: pd.Index
    title: pd.Series  # indexed like ids
    abstract: pd.Series

    def __len__(self) -> int:
        return len(self.ids)

    def index(self, news_ids: pd.Series | Iterable[str]) -> I32:
        """Story numbers for news ids; an id not in the table is refused."""
        got = self.ids.get_indexer(pd.Index(list(news_ids)))
        if (got < 1).any():
            raise KeyError(f"{int((got < 1).sum())} news ids are not in the story table")
        return got.astype(np.int32)


def _codes(values: pd.Series) -> tuple[I32, pd.Index]:
    names = pd.Index(["", *sorted(set(values.astype(str)) - {""})])
    return names.get_indexer(pd.Index(values.astype(str))).astype(np.int32), names


def build_stories(news: Iterable[pd.DataFrame]) -> Stories:
    frame = pd.concat(list(news), ignore_index=True).drop_duplicates("news_id", keep="first")
    frame = frame.sort_values("news_id", kind="stable").reset_index(drop=True)
    pad = pd.DataFrame(
        {c: [""] for c in ("news_id", "category", "subcategory", "title", "abstract")}
    )
    frame = pd.concat([pad, frame[pad.columns]], ignore_index=True)
    cat, cats = _codes(frame["category"])
    sub, subs = _codes(frame["subcategory"])
    cat[0] = 0
    sub[0] = 0
    ids = pd.Index(frame["news_id"].astype(str))
    return Stories(
        ids=ids,
        category=cat,
        subcategory=sub,
        categories=cats,
        subcategories=subs,
        title=pd.Series(frame["title"].astype(str).to_numpy(), index=ids),
        abstract=pd.Series(frame["abstract"].astype(str).to_numpy(), index=ids),
    )


@dataclass(frozen=True)
class Histories:
    users: pd.Index  # user id at position i owns row i; row 0 is the empty history
    rows: I32  # (n_users, length), story numbers, oldest first, left-padded with 0

    def index(self, user_ids: pd.Series) -> I32:
        got = self.users.get_indexer(pd.Index(user_ids.astype(str)))
        if (got < 1).any():
            raise KeyError(f"{int((got < 1).sum())} readers have no history row")
        return got.astype(np.int32)


def build_histories(
    behaviours: Iterable[pd.DataFrame], stories: Stories, length: int = HISTORY_LENGTH
) -> Histories:
    """One row per reader from the history column of every file given. A reader whose history
    differs between files is refused: the column is fixed per reader in MIND, and a change
    would mean a history that could hold later clicks."""
    first = pd.concat([b[["user_id", "history"]] for b in behaviours], ignore_index=True)
    first = first.drop_duplicates()
    if first["user_id"].duplicated().any():
        raise ValueError("a reader's history differs between files")
    first = first.sort_values("user_id", kind="stable").reset_index(drop=True)
    rows = np.zeros((len(first) + 1, length), dtype=np.int32)
    lookup = {k: i for i, k in enumerate(stories.ids)}
    for i, h in enumerate(first["history"].astype(str), start=1):
        ids = [lookup.get(n, 0) for n in h.split()[-length:]]
        if ids:
            rows[i, length - len(ids) :] = ids
    return Histories(pd.Index(["", *list(first["user_id"].astype(str))]), rows)


def candidate_rows(
    b: pd.DataFrame, stories: Stories, histories: Histories, clicks_only: bool = False
) -> pd.DataFrame:
    """Every candidate of `b` in file order (or only the clicked ones): r (the row of b),
    impression_id, user (the reader's history row), position, story, label, time (seconds),
    expanded in DuckDB so the week's 83 million candidates never become Python strings."""
    con = duckdb.connect()
    try:
        con.register(
            "b",
            pd.DataFrame(
                {
                    "r": np.arange(len(b), dtype=np.int64),
                    "impression_id": b["impression_id"].to_numpy(np.int64),
                    "user_id": b["user_id"].astype(str).to_numpy(),
                    "t": b["time"].astype("int64").to_numpy() // 10**9,
                    "impressions": b["impressions"].astype(str).to_numpy(),
                }
            ),
        )
        con.register(
            "s", pd.DataFrame({"news_id": stories.ids.to_numpy(), "story": np.arange(len(stories))})
        )
        con.register(
            "h",
            pd.DataFrame(
                {"user_id": histories.users.to_numpy(), "user": np.arange(len(histories.users))}
            ),
        )
        where = "WHERE x.label = 1" if clicks_only else ""
        rows: pd.DataFrame = con.execute(
            f"""
            SELECT x.r, x.impression_id, coalesce(h.user, -1)::INTEGER AS user,
                   (x.pos - 1)::INTEGER AS position, coalesce(s.story, -1)::INTEGER AS story,
                   x.label, x.t AS time
            FROM (
                SELECT u.r, u.impression_id, u.user_id, u.t, u.pos,
                       split_part(u.c, '-', 1) AS news_id,
                       coalesce(TRY_CAST(split_part(u.c, '-', 2) AS TINYINT), -1) AS label
                FROM (
                    SELECT r, impression_id, user_id, t, unnest(string_split(impressions, ' ')) AS c,
                           generate_subscripts(string_split(impressions, ' '), 1) AS pos
                    FROM b
                ) u
            ) x
            LEFT JOIN s ON x.news_id = s.news_id
            LEFT JOIN h ON x.user_id = h.user_id
            {where}
            ORDER BY x.r, x.pos
            """
        ).df()
    finally:
        con.close()
    if (rows["story"] < 1).any():
        raise KeyError("a candidate is not in the story table")
    if (rows["user"] < 1).any():
        raise KeyError("a reader has no history row")
    return rows


@dataclass(frozen=True)
class ClickGroups:
    """One row per click: its reader's history row, the clicked story, and `npratio` stories
    shown in the same impression and not clicked (drawn with replacement when the impression
    has fewer)."""

    user: I32
    positive: I32
    negatives: I32  # (n, npratio)
    time: NDArray[np.int64]

    def __len__(self) -> int:
        return len(self.positive)

    def take(self, idx: NDArray[np.int64]) -> ClickGroups:
        return ClickGroups(self.user[idx], self.positive[idx], self.negatives[idx], self.time[idx])


def click_groups(rows: pd.DataFrame, npratio: int, seed: int) -> ClickGroups:
    """Clicks with negatives from their own impression. An impression with no unclicked
    candidate gives no group (there is nothing to contrast the click with)."""
    r = rows["r"].to_numpy(np.int64)
    label = rows["label"].to_numpy()
    if (label < 0).any():
        raise ValueError("unlabelled candidates cannot be training examples")
    order = np.lexsort((label, r))  # within an impression, negatives first
    r_s, label_s = r[order], label[order]
    story_s = rows["story"].to_numpy(np.int32)[order]
    n_imp = int(r.max()) + 1 if len(r) else 0
    neg_count = np.bincount(r_s[label_s == 0], minlength=n_imp)
    start = np.searchsorted(r_s, np.arange(n_imp), side="left")
    click = np.flatnonzero(label_s == 1)
    click = click[neg_count[r_s[click]] > 0]
    imp = r_s[click]
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, neg_count[imp][:, None], size=(len(click), npratio))
    negatives = story_s[start[imp][:, None] + draw]
    return ClickGroups(
        user=rows["user"].to_numpy(np.int32)[order[click]],
        positive=story_s[click],
        negatives=negatives.astype(np.int32),
        time=rows["time"].to_numpy(np.int64)[order[click]],
    )
