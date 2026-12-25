"""Smoothed click rates by video, person and tag, and the reward model built on them.

The rates feed the gradient-boosted ranker and the doubly robust estimator's reward model. Both
learn how to use a rate from rows the rate was not counted on: rates are counted on the training
window's earlier days, the model is fitted on its last days, and the rates are then recounted
on the whole window for scoring. Counted on the same rows, a video shown once and clicked once
would teach the model that a rate of one is certain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from lede.data.kuairand import Kuai, Rows

F64 = NDArray[np.float64]
PRIOR = 20.0  # rows' worth of the overall click rate added to every count
TAG = 3  # the column of Kuai.item_cat


def logit(p: F64) -> F64:
    return np.asarray(np.log(p / (1 - p)), dtype=np.float64)


def sigmoid(z: F64) -> F64:
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=np.float64)


@dataclass(frozen=True)
class Rates:
    item: F64
    user: F64
    tag: F64
    item_n: F64
    user_n: F64


def _rate(key: NDArray[np.int32], click: F64, n: int, prior: float) -> tuple[F64, F64]:
    shown = np.bincount(key, minlength=n).astype(np.float64)
    clicked = np.bincount(key, click, minlength=n)
    return (clicked + prior * click.mean()) / (shown + prior), shown


def rates(k: Kuai, r: Rows, prior: float = PRIOR) -> Rates:
    item, item_n = _rate(r.item, r.click, len(k.item_ids), prior)
    user, user_n = _rate(r.user, r.click, len(k.user_ids), prior)
    tags = k.item_cat[:, TAG]
    tag, _ = _rate(tags[r.item], r.click, int(tags.max()) + 1, prior)
    return Rates(item, user, tag, item_n, user_n)


def last_days(r: Rows, days: int) -> NDArray[np.bool_]:
    """The rows of the window's last `days` days."""
    return np.asarray(np.isin(r.day, np.unique(r.day)[-days:]))


def fit_logistic(x: F64, y: F64, ridge: float = 1.0, steps: int = 25) -> F64:
    """Newton's method for a logistic regression whose first column is the intercept."""
    beta = np.zeros(x.shape[1])
    penalty = np.full(x.shape[1], ridge)
    penalty[0] = 0.0
    for _ in range(steps):
        p = sigmoid(x @ beta)
        h = (x * (p * (1 - p))[:, None]).T @ x + np.diag(penalty + 1e-9)
        step = np.linalg.solve(h, x.T @ (y - p) - penalty * beta)
        beta = beta + step
        if np.abs(step).max() < 1e-9:
            break
    return beta


@dataclass(frozen=True)
class RewardModel:
    """q(u, a) = sigmoid(person term + video term): additive on the logit scale, so it belongs to
    none of the five rankers' families and favours none of them."""

    user_term: F64
    item_term: F64
    beta: F64

    def q(self, user: NDArray[np.int32], item: NDArray[np.int32]) -> F64:
        return sigmoid(self.user_term[user] + self.item_term[item])

    def matrix(self, users: NDArray[np.int32]) -> F64:
        return sigmoid(self.user_term[users][:, None] + self.item_term[None, :])


def reward_model(k: Kuai, r: Rows, fit_days: int = 4) -> RewardModel:
    tags = k.item_cat[:, TAG]
    late = last_days(r, fit_days)
    early, fit = rates(k, r.where(~late)), r.where(late)
    x = np.stack(
        [
            np.ones(len(fit)),
            logit(early.user)[fit.user],
            logit(early.item)[fit.item],
            logit(early.tag)[tags[fit.item]],
        ],
        axis=1,
    )
    beta = fit_logistic(x, fit.click)
    full = rates(k, r)
    return RewardModel(
        user_term=beta[0] + beta[1] * logit(full.user),
        item_term=beta[2] * logit(full.item) + beta[3] * logit(full.tag)[tags],
        beta=beta,
    )
