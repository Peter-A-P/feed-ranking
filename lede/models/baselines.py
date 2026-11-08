"""The three baselines of the ranking table, each fitted only on clicks before a cutoff.

- **Popularity**: a story's clicks in the logged window before the cutoff.
- **Recency-weighted popularity**: each of those clicks weighted by 2^(-age / half-life), age
  measured at the cutoff. The half-life is chosen on the tuning day.
- **Category prior**: the category's click-through rate in the window, times the reader's
  smoothed share of that category in their MIND history,
  `ctr(c) * (n_user(c) + a * share(c)) / (n_user + a)`, where `share(c)` is the category's
  share of window clicks. The smoothing `a` is chosen on the tuning day.

The window is MIND's training file: for the tuning day, its days before that day; for the
validation day, all of it. No click from the day being scored is used (the leakage rule), so a
story first published that day has popularity zero and ties with every other new story; the
evaluator gives ties half credit in AUC and orders them by a fixed rule, and the README says so.
MIND's history column carries no times, so only the category prior uses it.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from lede.eval.metrics import Scored

HALF_LIVES_H = (3.0, 6.0, 12.0, 24.0, 48.0, 96.0)
SMOOTHING = (1.0, 3.0, 10.0, 30.0, 100.0)


_WORDS = "unnest(string_split(impressions, ' ')) AS t(c)"


def window_tables(b: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """(clicks: news_id, time, one row per click; shown: news_id -> times shown), counted in
    DuckDB. MIND-large's training week has about 83 million candidates, so they are never
    expanded into Python strings: on 2026-11-08 the pandas version of this step used 61 GB and
    swapped until the idle guard powered the machine off."""
    con = duckdb.connect()
    try:
        con.register("b", b[["time", "impressions"]])
        clicks: pd.DataFrame = con.execute(
            f"SELECT split_part(c, '-', 1) AS news_id, time FROM b, {_WORDS} "
            "WHERE split_part(c, '-', 2) = '1'"
        ).df()
        shown: pd.DataFrame = con.execute(
            f"SELECT split_part(c, '-', 1) AS news_id, count(*) AS n FROM b, {_WORDS} GROUP BY 1"
        ).df()
    finally:
        con.close()
    return clicks, shown.set_index("news_id")["n"]


@dataclass(frozen=True)
class Window:
    """What the baselines know at the cutoff."""

    clicks: pd.DataFrame  # news_id, time: one row per click before the cutoff
    shown: pd.Series  # news_id -> times shown before the cutoff
    cutoff: pd.Timestamp

    @classmethod
    def from_behaviours(cls, b: pd.DataFrame, cutoff: pd.Timestamp) -> Window:
        if (b["time"] >= cutoff).any():
            raise ValueError("the window holds an impression at or after its cutoff")
        clicks, shown = window_tables(b)
        return cls(clicks=clicks, shown=shown, cutoff=cutoff)


def popularity(window: Window) -> pd.Series:
    return window.clicks.groupby("news_id").size().astype(np.float64)


def recency(window: Window, half_life_h: float) -> pd.Series:
    age_h = (window.cutoff - window.clicks["time"]).dt.total_seconds() / 3600.0
    w = np.exp2(-age_h.to_numpy() / half_life_h)
    return pd.Series(w, index=window.clicks["news_id"].to_numpy()).groupby(level=0).sum()


def category_tables(window: Window, category: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(ctr by category, share of window clicks by category). `category` maps news_id."""
    clicks_c = window.clicks["news_id"].map(category).value_counts()
    shown_c = window.shown.groupby(category.reindex(window.shown.index)).sum()
    ctr = (clicks_c / shown_c).fillna(0.0)
    share = clicks_c / clicks_c.sum()
    return ctr, share


@dataclass(frozen=True)
class Candidates:
    """The impressions being scored, in file order, with what the baselines need per row."""

    rows: pd.DataFrame  # impression_id, user_id, news_id, label, category
    scored_frame: Scored  # labels and offsets; scores are filled per ranker

    def with_scores(self, scores: np.ndarray) -> Scored:
        s = self.scored_frame
        return Scored(s.impression_ids, s.user_ids, s.offsets, s.labels, scores.astype(np.float64))


def user_number(user_ids: pd.Series) -> np.ndarray:
    """MIND's "U123" as 123."""
    return user_ids.astype(str).str.slice(1).astype(np.int64).to_numpy()


def candidates(b: pd.DataFrame, category: pd.Series) -> Candidates:
    """Every candidate in file order (impressions as given, then position in the list), with
    its category, expanded in DuckDB rather than through pandas' explode (see window_tables)."""
    con = duckdb.connect()
    try:
        con.register(
            "b",
            pd.DataFrame(
                {
                    "r": np.arange(len(b)),
                    "impression_id": b["impression_id"].to_numpy(np.int64),
                    "user_id": b["user_id"].astype(str).to_numpy(),
                    "impressions": b["impressions"].astype(str).to_numpy(),
                }
            ),
        )
        con.register(
            "cat",
            pd.DataFrame({"news_id": category.index.astype(str), "category": category.astype(str)}),
        )
        rows: pd.DataFrame = con.execute(
            """
            SELECT x.impression_id, x.user_id, x.news_id, x.label,
                   coalesce(cat.category, '') AS category
            FROM (
                SELECT b.r, b.impression_id, b.user_id, u.pos,
                       split_part(u.c, '-', 1) AS news_id,
                       coalesce(TRY_CAST(split_part(u.c, '-', 2) AS TINYINT), -1) AS label
                FROM b CROSS JOIN LATERAL (
                    SELECT unnest(string_split(b.impressions, ' ')) AS c,
                           generate_subscripts(string_split(b.impressions, ' '), 1) AS pos
                ) u
            ) x
            LEFT JOIN (SELECT DISTINCT ON (news_id) news_id, category FROM cat) cat
              ON x.news_id = cat.news_id
            ORDER BY x.r, x.pos
            """
        ).df()
    finally:
        con.close()
    if (rows["label"] < 0).any():
        raise ValueError("unlabelled candidates cannot be scored")
    sizes = rows.groupby("impression_id", sort=False).size()
    first = rows.drop_duplicates("impression_id")
    offsets = np.concatenate([[0], np.cumsum(sizes.to_numpy())]).astype(np.int64)
    frame = Scored(
        first["impression_id"].to_numpy(np.int64),
        user_number(first["user_id"]),
        offsets,
        rows["label"].to_numpy(np.float64),
        np.zeros(len(rows)),
    )
    return Candidates(rows, frame)


def history_categories(b: pd.DataFrame, category: pd.Series) -> pd.DataFrame:
    """user_id, category, n: the reader's MIND history clicks per category (fixed per user)."""
    h = b.drop_duplicates("user_id")[["user_id", "history"]]
    h = h.assign(news_id=h["history"].str.split(" ")).explode("news_id")
    h = h[h["news_id"].notna() & (h["news_id"] != "")]
    h["category"] = h["news_id"].map(category)
    return h.groupby(["user_id", "category"]).size().rename("n").reset_index()


def score_popularity(c: Candidates, table: pd.Series) -> np.ndarray:
    return c.rows["news_id"].map(table).fillna(0.0).to_numpy(np.float64)


def score_category(
    c: Candidates,
    ctr: pd.Series,
    share: pd.Series,
    hist: pd.DataFrame,
    smoothing: float,
) -> np.ndarray:
    n_user = hist.groupby("user_id")["n"].sum()
    rows = c.rows[["user_id", "category"]].merge(hist, on=["user_id", "category"], how="left")
    n_uc = rows["n"].fillna(0.0).to_numpy()
    n_u = c.rows["user_id"].map(n_user).fillna(0.0).to_numpy()
    sh = c.rows["category"].map(share).fillna(0.0).to_numpy()
    ct = c.rows["category"].map(ctr).fillna(0.0).to_numpy()
    return np.asarray(ct * (n_uc + smoothing * sh) / (n_u + smoothing), dtype=np.float64)
