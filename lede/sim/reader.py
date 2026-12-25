"""The simulated reader (PLAN.md section 2.4): a gradient-boosted click model over hand features,
calibrated, with examination that falls with rank and interests that may drift.

It is not the ranker's family: trees over ten features, none of them a ranker's score or vector.

- **Interest** is what the reader's history says: the mean sentence vector of the stories in it, and
  the share of it in each category and subcategory. After a round, for each story clicked in the order
  shown, interest = (1 - alpha) * interest + alpha * the story's own. Alpha 0 never changes it.
- **Attraction** is the calibrated chance of a click on a story that is looked at. MIND does not say
  where a story was shown, so the logged rate is an average over places; attraction is matched to it.
- **Examination** at place r is r ** -eta, so a click happens with chance r ** -eta * attraction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
I32 = NDArray[np.int32]
I64 = NDArray[np.int64]

FEATURES = (
    "similarity",  # cosine of the story and the reader's mean vector
    "focus",  # length of that mean vector: 1 when every story read is the same
    "category_share",
    "subcategory_share",
    "history_length",
    "category_rate",
    "subcategory_rate",
    "title_words",
    "abstract_words",
    "largest_category_share",
)


@dataclass(frozen=True)
class StoryTable:
    """What the reader and the measures know of each story; row 0 is padding."""

    category: I32
    subcategory: I32
    vectors: F32  # frozen sentence vectors, unit length
    title_words: F32
    abstract_words: F32
    category_rate: F32  # logged click rate of each category on the fitting days
    subcategory_rate: F32

    def __len__(self) -> int:
        return len(self.category)


@dataclass
class Interests:
    mean: F32  # (readers, dim)
    category: F32  # (readers, categories)
    subcategory: F32
    length: F32  # stories in the history it was made from; not changed by drift

    @classmethod
    def from_histories(cls, rows: I32, t: StoryTable) -> Interests:
        n = len(rows)
        present = rows > 0
        length = present.sum(axis=1).astype(np.float32)
        who, _ = np.nonzero(present)
        story = rows[present]
        div = np.maximum(length, 1)[:, None].astype(np.float32)
        mean = np.zeros((n, t.vectors.shape[1]), np.float32)
        # Rows are in reader order, so each reader's stories are a run.
        if len(story):
            starts = np.flatnonzero(np.r_[True, who[1:] != who[:-1]])
            mean[who[starts]] = np.add.reduceat(t.vectors[story], starts, axis=0)

        def share(codes: I32) -> F32:
            k = int(codes.max()) + 1
            flat = np.bincount(who * k + codes[story], minlength=n * k)
            return np.asarray(flat.reshape(n, k) / div, dtype=np.float32)

        return cls(
            np.asarray(mean / div, dtype=np.float32),
            share(t.category),
            share(t.subcategory),
            length,
        )

    def drift(self, reader: I64, story: I64, t: StoryTable, alpha: float) -> None:
        """Move each reader toward each story they clicked, in the order given."""
        if alpha == 0.0:
            return
        for r, s in zip(reader, story, strict=True):
            self.mean[r] = (1 - alpha) * self.mean[r] + alpha * t.vectors[s]
            for table, code in (
                (self.category, t.category[s]),
                (self.subcategory, t.subcategory[s]),
            ):
                table[r] *= 1 - alpha
                table[r, code] += alpha


def features(x: Interests, reader: I64, story: I64, t: StoryTable) -> F32:
    focus = np.linalg.norm(x.mean[reader], axis=1)
    dot = np.einsum("ij,ij->i", x.mean[reader], t.vectors[story])
    cat, sub = t.category[story], t.subcategory[story]
    return np.stack(
        [
            dot / np.maximum(focus, 1e-6),
            focus,
            x.category[reader, cat],
            x.subcategory[reader, sub],
            x.length[reader],
            t.category_rate[cat],
            t.subcategory_rate[sub],
            t.title_words[story],
            t.abstract_words[story],
            x.category.max(axis=1)[reader],
        ],
        axis=1,
    ).astype(np.float32)


class Attraction(Protocol):
    def __call__(self, x: F32) -> F64: ...


@dataclass(frozen=True)
class ClickModel:
    """The trees and their isotonic calibration, as points to interpolate between."""

    booster: Any
    raw: F64
    calibrated: F64

    def __call__(self, x: F32) -> F64:
        return np.asarray(
            np.interp(self.booster.inplace_predict(x), self.raw, self.calibrated), dtype=np.float64
        )

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(folder / "reader.ubj")
        points = {"raw": self.raw.tolist(), "calibrated": self.calibrated.tolist()}
        (folder / "calibration.json").write_text(json.dumps(points), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, threads: int) -> ClickModel:
        import xgboost as xgb

        b = xgb.Booster({"nthread": threads})
        b.load_model(folder / "reader.ubj")
        p = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
        return cls(b, np.array(p["raw"]), np.array(p["calibrated"]))


def examination(places: int, eta: float) -> F64:
    return np.asarray(np.arange(1, places + 1, dtype=np.float64) ** -eta)


def clicks(
    shown: I64, x: Interests, t: StoryTable, attraction: Attraction, eta: float, draw: F64
) -> NDArray[np.bool_]:
    """Which shown stories are clicked: `shown` is (readers, places), `draw` uniform in [0, 1)."""
    n, k = shown.shape
    reader = np.repeat(np.arange(n), k)
    p = attraction(features(x, reader, shown.reshape(-1), t)).reshape(n, k)
    return np.asarray(draw < examination(k, eta)[None, :] * p)


def calibration_error(p: F64, y: NDArray[np.int8], group: I32) -> dict[str, Any]:
    """Mean predicted chance against the logged click rate in each group, and their mean gap
    weighted by the group's size."""
    n = np.bincount(group)
    keep = n > 0
    pred = np.bincount(group, weights=p)[keep] / n[keep]
    rate = np.bincount(group, weights=y.astype(np.float64))[keep] / n[keep]
    return {
        "group": np.flatnonzero(keep).tolist(),
        "n": n[keep].tolist(),
        "predicted": pred.tolist(),
        "logged": rate.tolist(),
        "mean_absolute_gap": float(np.average(np.abs(pred - rate), weights=n[keep])),
    }
