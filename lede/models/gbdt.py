"""KuaiRand's gradient-boosted ranker: XGBoost on person and video features and smoothed rates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lede.data.kuairand import Kuai, Rows
from lede.models.kuai_rates import TAG, Rates, last_days, rates

F32 = NDArray[np.float32]
PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "max_depth": 6,
    "eta": 0.1,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}


@dataclass(frozen=True)
class Features:
    user: F32  # (users, person features)
    item: F32  # (items, video features)

    def pairs(self, u: NDArray[np.int32], i: NDArray[np.int32]) -> F32:
        return np.concatenate([self.user[u], self.item[i]], axis=1)

    def matrix(self, users: NDArray[np.int32]) -> F32:
        """Every video for each of `users`, one person's catalogue after another."""
        n = len(self.item)
        return np.concatenate(
            [np.repeat(self.user[users], n, axis=0), np.tile(self.item, (len(users), 1))], axis=1
        )


def features(k: Kuai, r: Rates) -> Features:
    user: list[NDArray[Any]] = [
        k.user_cat,
        k.user_num,
        r.user[:, None],
        np.log1p(r.user_n)[:, None],
    ]
    tag_rate = r.tag[k.item_cat[:, TAG]][:, None]
    item: list[NDArray[Any]] = [
        k.item_cat,
        k.item_num,
        r.item[:, None],
        np.log1p(r.item_n)[:, None],
        tag_rate,
    ]
    return Features(
        np.concatenate(user, axis=1).astype(np.float32),
        np.concatenate(item, axis=1).astype(np.float32),
    )


@dataclass(frozen=True)
class Boosted:
    booster: Any
    features: Features

    def pairs(self, u: NDArray[np.int32], i: NDArray[np.int32]) -> NDArray[np.float64]:
        return np.asarray(self.booster.inplace_predict(self.features.pairs(u, i)), dtype=np.float64)

    def matrix(self, users: NDArray[np.int32]) -> F32:
        s = self.booster.inplace_predict(self.features.matrix(users))
        return np.asarray(s, dtype=np.float32).reshape(len(users), -1)


def fit(k: Kuai, r: Rows, rounds: int, seed: int, fit_days: int = 4) -> Boosted:
    """Trees on the window's last days with rates counted before them; rates recounted on the whole
    window for scoring (`kuai_rates.py` says why)."""
    import xgboost as xgb

    late = last_days(r, fit_days)
    f, y = features(k, rates(k, r.where(~late))), r.where(late)
    booster = xgb.train(
        PARAMS | {"seed": seed}, xgb.DMatrix(f.pairs(y.user, y.item), y.click), rounds
    )
    return Boosted(booster, features(k, rates(k, r)))
