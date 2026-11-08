"""The pipeline's inputs, written once as Parquet so both engines read the same bytes.

behaviours: split, impression_id, user_id, t (epoch seconds; MIND's times carry no zone and are
read as given), history, impressions. news: news_id, category. Text columns of news.tsv stay
behind: the pipeline needs categories only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def epoch_seconds(times: pd.Series) -> pd.Series:
    return times.astype("datetime64[s]").astype("int64")


def stage(behaviours: dict[str, pd.DataFrame], category: pd.Series, out: Path) -> dict[str, Path]:
    """`behaviours` maps a split name to a frame as lede.data.mind.read_behaviors returns it;
    `category` maps news_id to category."""
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, b in behaviours.items():
        frames.append(
            pd.DataFrame(
                {
                    "split": name,
                    "impression_id": b["impression_id"].astype("int64"),
                    "user_id": b["user_id"].astype(str),
                    "t": epoch_seconds(b["time"]),
                    "history": b["history"].fillna("").astype(str),
                    "impressions": b["impressions"].astype(str),
                }
            )
        )
    paths = {"behaviours": out / "behaviours.parquet", "news": out / "news.parquet"}
    pd.concat(frames, ignore_index=True).to_parquet(paths["behaviours"], index=False)
    news = pd.DataFrame({"news_id": category.index.astype(str), "category": category.astype(str)})
    news.drop_duplicates("news_id").to_parquet(paths["news"], index=False)
    return paths
