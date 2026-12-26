"""The five ways of running the feed (PLAN.md section 2.4), as data, and the feed that never
retrains, which they are read against."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Condition:
    name: str
    label: str
    weighted: bool = False  # training clicks weighted by one over the chance the place was seen
    explore: float = 0.0  # chance that a slot is filled by a random story of the day
    retrain: bool = True
    variety: float = 0.0  # MMR weight over the ranker's first 100, at serving only


# Fixed before any run. The MMR weight is the middle of section 2.5's sweep.
CONDITIONS = (
    Condition("naive", "Naive retraining"),
    Condition("weighted", "Propensity-weighted retraining", weighted=True),
    Condition("explore", "Five percent exploration", explore=0.05),
    Condition("both", "Weighted and exploration", weighted=True, explore=0.05),
    Condition("mmr", "Diversity re-ranker at serving only", variety=0.5),
    # Added after a four-round trial and before the grid: tells retraining from the day's news.
    Condition("frozen", "Never retrained (reference)", retrain=False),
)
BY_NAME = {c.name: c for c in CONDITIONS}
ETAS = (0.5, 1.0, 1.5)
ALPHAS = (0.0, 0.05, 0.2)
CENTRE = (1.0, 0.05)
