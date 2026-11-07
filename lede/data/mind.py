"""MIND's two files, parsed. Text never leaves this module's callers' machines: the site and the
README carry categories and counts only (MIND's licence forbids distributing the dataset).

behaviors.tsv: impression id, user id, time ("MM/DD/YYYY HH:MM:SS AM/PM"), history (space-
separated news ids, clicked before the logging window, oldest first), impressions ("N1-1 N2-0";
no labels in the test week). Impression ids restart at 1 in every file, so a split is keyed by
(split, impression id), never by impression id alone.

news.tsv: news id, category, subcategory, title, abstract, url, title entities, abstract
entities. The format note says seven columns and lists eight; the files have eight.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

BEHAVIOR_COLUMNS = ["impression_id", "user_id", "time", "history", "impressions"]
NEWS_COLUMNS = [
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities",
]
TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def read_behaviors(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=BEHAVIOR_COLUMNS,
        dtype={"impression_id": "int64", "user_id": "string", "history": "string"},
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
    )
    df["time"] = pd.to_datetime(df["time"], format=TIME_FORMAT)
    return df


def read_news(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=NEWS_COLUMNS,
        dtype="string",
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
    )


def explode_impressions(behaviors: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate: impression_id, user_id, time, position in file, news_id, label.

    `position` is the order in the file, which MIND shuffled; it is kept only so a candidate
    list can be rebuilt exactly, never as a display position. Label is -1 where the file has
    none (the test week).
    """
    rows = behaviors[["impression_id", "user_id", "time", "impressions"]].copy()
    rows["candidate"] = rows["impressions"].str.split(" ")
    rows = rows.drop(columns="impressions").explode("candidate", ignore_index=False)
    rows["position"] = rows.groupby(level=0).cumcount()
    parts = rows["candidate"].str.rsplit("-", n=1, expand=True)
    rows["news_id"] = parts[0]
    rows["label"] = (
        pd.to_numeric(parts[1], errors="coerce").fillna(-1).astype("int8")
        if parts.shape[1] > 1
        else -1
    )
    return rows.drop(columns="candidate").reset_index(drop=True)


def explode_history(behaviors: pd.DataFrame) -> pd.DataFrame:
    """One row per history click: user_id, impression_id, rank (0 is oldest), news_id."""
    h = behaviors[["impression_id", "user_id", "history"]].copy()
    h = h[h["history"].str.len() > 0]
    h["news_id"] = h["history"].str.split(" ")
    h = h.drop(columns="history").explode("news_id")
    h["rank"] = h.groupby(level=0).cumcount()
    return h.reset_index(drop=True)
