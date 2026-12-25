"""The two-tower as the feed's ranker: read out for the round's readers and stories, and trained on
from where it was on the lists it showed.

The loss is a softmax over the ten stories shown, with the clicked ones as targets: the ranker learns
from what its own feed showed and from nothing else. A click's weight is 1, or one over the chance
its place was looked at (the listwise form of Joachims et al. 2017, as in Ai et al. 2018). Weights are
divided by their batch's sum, so weighting changes which clicks count and not how far a step goes.
Adam keeps its state from round to round.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lede.models import twotower as tt
from lede.sim.reader import F32, I32, I64


@dataclass(frozen=True)
class RetrainConfig:
    """Fixed before any run and not tuned: the two-tower's own optimiser and rate."""

    epochs: int = 3
    batch: int = 512
    learning_rate: float = 1e-3


def list_loss_reference(scores: F32, weights: F32) -> float:
    """The loss in NumPy, for the test: scores are cosine over temperature."""
    s = scores - scores.max(axis=1, keepdims=True)
    logp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    return float(-(weights * logp).sum() / weights.sum())


class TwoTowerRanker:
    def __init__(
        self, model: Any, stories: int, tower: tt.TowerConfig, cfg: RetrainConfig | None = None
    ) -> None:
        import keras
        import tensorflow as tf

        self.tf, self.model, self.n = tf, model, stories
        self.cfg = cfg or RetrainConfig()
        self.opt = keras.optimizers.Adam(self.cfg.learning_rate)
        self.opt.build(model.trainable_variables)
        inv_t = 1.0 / tower.temperature

        def loss(h: Any, shown: Any, w: Any) -> Any:
            k = shown.shape[1]
            flat = tf.reshape(tf.concat([h, shown], axis=1), [-1])
            ids, back = tf.unique(flat)  # each story goes through its tower once a batch
            x = tf.reshape(
                tf.gather(model.story(ids), back), [tf.shape(h)[0], h.shape[1] + k, tower.dim]
            )
            u = model.pool(x[:, : h.shape[1]], h)
            v = tt.unit(x[:, h.shape[1] :])
            logp = tf.nn.log_softmax(tf.einsum("bd,bkd->bk", u, v) * inv_t, axis=1)
            return -tf.reduce_sum(w * logp) / tf.reduce_sum(w)

        self.loss = loss

        @tf.function(reduce_retracing=True)  # type: ignore[untyped-decorator]
        def step(h: Any, shown: Any, w: Any) -> Any:
            with tf.GradientTape() as tape:
                value = loss(h, shown, w)
            grads = tape.gradient(value, model.trainable_variables)
            self.opt.apply_gradients(zip(grads, model.trainable_variables, strict=True))
            return value

        @tf.function(reduce_retracing=True)  # type: ignore[untyped-decorator]
        def pool(raw: Any, h: Any) -> Any:
            return model.pool(tf.gather(raw, h), h)

        self.step, self.pool = step, pool

    @classmethod
    def load(
        cls, text: F32, category: I32, subcategory: I32, length: int, folder: Path,
        tower: tt.TowerConfig,
    ) -> TwoTowerRanker:  # fmt: skip
        """Round zero's ranker: seed 0 of the two-tower as trained on the log."""
        model = tt.build(text, category, subcategory, np.zeros((2, length), np.int32), tower, 0)
        model.load_weights(str(folder / "seed0.weights.h5"))
        return cls(model, len(text), tower)

    def vectors(self, histories: I32, pool: I64) -> tuple[F32, F32]:
        tf = self.tf
        raw = tf.concat(
            [
                self.model.story(tf.range(i, min(i + 16384, self.n)))
                for i in range(0, self.n, 16384)
            ],
            axis=0,
        )
        u = [
            self.pool(raw, tf.constant(histories[i : i + 4096])).numpy()
            for i in range(0, len(histories), 4096)
        ]
        return np.concatenate(u), tt.unit(tf.gather(raw, pool)).numpy()

    def train(self, histories: I32, shown: I64, clicked: F32, seed: int) -> float:
        tf, b = self.tf, self.cfg.batch
        n = len(histories)
        rng = np.random.default_rng(seed)
        losses = []
        for _ in range(self.cfg.epochs):
            order = rng.permutation(n)
            for i in range(0, max(n - b, 0) + 1, b):  # whole batches, or all if fewer than one
                j = order[i : i + b]
                losses.append(
                    float(
                        self.step(
                            tf.constant(histories[j], tf.int32),
                            tf.constant(shown[j].astype(np.int32)),
                            tf.constant(clicked[j]),
                        )
                    )
                )
        return float(np.mean(losses))
