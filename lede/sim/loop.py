"""The feedback loop: show, click, retrain, thirty times (PLAN.md section 2.4).

Round zero's ranker is the two-tower trained on the log. Each round it orders the day's real pool for
each reader, leaving out what they have already read; the feed shows ten; the simulated reader
clicks; the clicks join the reader's history, which the ranker reads; and the ranker goes on training
from where it was, on that round's lists alone. MIND's labelled days are taken in date order and
start again after the last, because there are seven of them and thirty rounds.

The five conditions of one seed and variant share their readers, their clicking draws and their
first feed's ranker, so differences between them are the conditions'.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from lede.rerank.mmr import mmr_flat
from lede.sim import collapse
from lede.sim.conditions import Condition
from lede.sim.reader import (
    F32,
    F64,
    I32,
    I64,
    Attraction,
    Interests,
    StoryTable,
    clicks,
    examination,
)

PLACES = 10
VARIETY_POOL = 100
ROUNDS = 30
READERS = 50_000


@dataclass(frozen=True)
class World:
    table: StoryTable
    pools: list[I64]  # each day's stories, ascending
    histories: I32  # every reader who can be sampled; oldest first, left-padded with 0


class Ranker(Protocol):
    def vectors(self, histories: I32, pool: I64) -> tuple[F32, F32]:
        """Reader and story vectors whose product is the score."""
        ...

    def train(self, histories: I32, shown: I64, clicked: F32, seed: int) -> float:
        """Go on training on lists shown; `clicked` holds each place's weight, 0 for no click."""
        ...


def top(u: F32, v: F32, blocked: tuple[I64, I64], k: int, chunk: int = 2048) -> tuple[I64, F32]:
    """Each reader's best k pool rows and their scores, never a blocked (reader, pool row) pair."""
    who, what = blocked
    order = np.argsort(who, kind="stable")
    who, what = who[order], what[order]
    rows = np.empty((len(u), k), np.int64)
    best = np.empty((len(u), k), np.float32)
    for a in range(0, len(u), chunk):
        s = u[a : a + chunk] @ v.T
        lo, hi = np.searchsorted(who, [a, a + len(s)])
        s[who[lo:hi] - a, what[lo:hi]] = -np.inf
        part = np.argpartition(-s, k - 1, axis=1)[:, :k]
        val = np.take_along_axis(s, part, axis=1)
        o = np.argsort(-val, axis=1, kind="stable")
        rows[a : a + len(s)] = np.take_along_axis(part, o, axis=1)
        best[a : a + len(s)] = np.take_along_axis(val, o, axis=1)
    return rows, best


def vary(stories: I64, scores: F32, vectors: F32, weight: float, k: int) -> I64:
    """The first k of each row after maximal marginal relevance over the whole row."""
    n, m = stories.shape
    offsets = np.arange(n + 1, dtype=np.int64) * m
    new = np.asarray(
        mmr_flat(offsets, scores.reshape(-1).astype(np.float64), stories.reshape(-1), vectors,
                 float(weight), k)
    ).reshape(n, m)  # fmt: skip
    first = np.argsort(-new, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(stories, first, axis=1)


def explore(
    shown: I64, pool: I64, read: NDArray[np.bool_], chance: float, rng: np.random.Generator
) -> I64:
    """Each slot is given to a random story of the day with `chance`, never one already in the list
    or already read. `read` is (readers, pool rows)."""
    out = shown.copy()
    who, place = np.nonzero(rng.random(shown.shape) < chance)
    for r, p in zip(who, place, strict=True):
        while True:
            j = int(rng.integers(len(pool)))
            if not read[r, j] and pool[j] not in out[r]:
                out[r, p] = pool[j]
                break
    return out


def add_clicks(histories: I32, shown: I64, clicked: NDArray[np.bool_]) -> None:
    """Clicked stories join the end of the history in the order shown; the oldest fall off."""
    for r in np.flatnonzero(clicked.any(axis=1)):
        new = shown[r][clicked[r]]
        histories[r] = np.r_[histories[r], new][-histories.shape[1] :]


def measure(shown: I64, pool: I64, t: StoryTable) -> dict[str, float]:
    return {
        "entropy": float(collapse.list_entropy(t.category[shown]).mean()),
        "entropy_subcategory": float(collapse.list_entropy(t.subcategory[shown]).mean()),
        # Topics over everyone's lists together: a feed can widen each list and still narrow this.
        "entropy_everyone": float(collapse.list_entropy(t.category[shown].reshape(1, -1))[0]),
        **collapse.exposure(shown, pool),
    }


def run(
    world: World,
    ranker: Ranker,
    attraction: Attraction,
    condition: Condition,
    eta: float,
    alpha: float,
    seed: int,
    rounds: int = ROUNDS,
    readers: int = READERS,
) -> list[dict[str, Any]]:
    """One record a round, round zero (the feed before any retraining) first."""
    pick = np.random.default_rng([seed, 0])
    who = np.sort(pick.choice(len(world.histories), min(readers, len(world.histories)), False))
    t = world.table
    histories = world.histories[who].copy()
    interests = Interests.from_histories(histories, t)
    # Everything a reader has read, before or during the run, as (reader, story) pairs.
    read_r, slot = np.nonzero(histories > 0)
    read_s = histories[read_r, slot].astype(np.int64)
    read_r = read_r.astype(np.int64)
    seen_odds = examination(PLACES, eta)
    out: list[dict[str, Any]] = []
    for r in range(rounds + 1):
        pool = world.pools[r % len(world.pools)]
        at = np.minimum(np.searchsorted(pool, read_s), len(pool) - 1)
        inside = pool[at] == read_s
        blocked = (read_r[inside], at[inside])
        u, v = ranker.vectors(histories, pool)
        depth = VARIETY_POOL if condition.variety else PLACES
        rows, scores = top(u, v, blocked, depth)
        own = pool[rows[:, :PLACES]]  # the ranker's own ten, before any fix at serving
        shown = own
        if condition.variety:
            shown = vary(pool[rows], scores, t.vectors, condition.variety, PLACES)
        if condition.explore:
            read = np.zeros((len(who), len(pool)), dtype=bool)
            read[blocked] = True
            rng = np.random.default_rng([seed, 1, r])
            shown = explore(shown, pool, read, condition.explore, rng)
        draw: F64 = np.random.default_rng([seed, 2, r]).random(shown.shape)
        hit = clicks(shown, interests, t, attraction, eta, draw)
        record: dict[str, Any] = {"round": r, "clicks": int(hit.sum()), **measure(shown, pool, t)}
        record["model"] = measure(own, pool, t)
        chance = pool[np.random.default_rng([seed, 3, r]).integers(len(pool), size=(5000, PLACES))]
        record["random_entropy"] = float(collapse.list_entropy(t.category[chance]).mean())
        record["clicks_by_place"] = hit.sum(axis=0).tolist()
        if r < rounds:
            if condition.retrain:
                with_click = np.flatnonzero(hit.any(axis=1))
                weight = 1 / seen_odds if condition.weighted else np.ones(PLACES)
                record["loss"] = ranker.train(
                    histories[with_click],
                    shown[with_click],
                    (hit[with_click] * weight).astype(np.float32),
                    seed * 1000 + r,
                )
            a, b = np.nonzero(hit)
            interests.drift(a, shown[a, b], t, alpha)
            add_clicks(histories, shown, hit)
            read_r, read_s = np.r_[read_r, a], np.r_[read_s, shown[a, b]]
        out.append(record)
    return out
