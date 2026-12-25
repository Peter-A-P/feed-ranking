"""KuaiRand's two-tower in Keras 3: a person tower and a video tower whose dot product, plus a bias
from each, is the logit of a click. Trained on the logged rows, clicked or not, by cross-entropy;
the second version weights each row by the inverse of its exposure propensity.

Unlike MIND's retriever (`twotower.py`), whose stories are new every day, the videos here are
a fixed catalogue of 7,583, so the towers carry id embeddings; and the log records what was
shown and not clicked, so nothing has to be sampled as a negative.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lede.data.kuairand import Kuai, Rows

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]


@dataclass(frozen=True)
class KuaiTowerConfig:
    dim: int = 32
    category_dim: int = 8
    hidden: int = 64
    batch: int = 4096
    learning_rate: float = 1e-3
    l2: float = 1e-5
    weight_cap: float = 10.0  # inverse-propensity weights are capped at this many times their mean


def training_weights(propensity: F64, cap: float) -> F64:
    """Inverse propensities, capped at `cap` times their mean and rescaled to a mean of one."""
    w = 1.0 / propensity
    w = np.minimum(w, cap * w.mean())
    return np.asarray(w / w.mean(), dtype=np.float64)


def build(k: Kuai, cfg: KuaiTowerConfig, seed: int) -> Any:
    import keras
    from keras import layers, ops

    keras.utils.set_random_seed(seed)

    def standard(x: F32) -> F32:
        return ((x - x.mean(axis=0)) / (x.std(axis=0) + 1e-6)).astype(np.float32)

    class Tower(layers.Layer):  # type: ignore[misc]
        def __init__(self, n: int, cat: NDArray[np.int32], num: F32, name: str) -> None:
            super().__init__(name=name)
            self.cat_table = ops.convert_to_tensor(cat)
            self.num_table = ops.convert_to_tensor(standard(num))
            reg = keras.regularizers.L2(cfg.l2)
            self.ids = layers.Embedding(n, cfg.dim, embeddings_regularizer=reg)
            self.cats = [
                layers.Embedding(int(c.max()) + 1, cfg.category_dim, embeddings_regularizer=reg)
                for c in cat.T
            ]
            self.h = layers.Dense(cfg.hidden, activation="relu")
            self.o = layers.Dense(cfg.dim + 1)  # the vector, then the bias

        def call(self, idx: Any) -> Any:
            c = ops.take(self.cat_table, idx, axis=0)
            parts = [self.ids(idx), ops.take(self.num_table, idx, axis=0)]
            parts += [e(c[:, j]) for j, e in enumerate(self.cats)]
            return self.o(self.h(ops.concatenate(parts, axis=-1)))

    class Towers(keras.Model):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.person = Tower(len(k.user_ids), k.user_cat, k.user_num, "person")
            self.video = Tower(len(k.item_ids), k.item_cat, k.item_num, "video")

        def call(self, inputs: Any) -> Any:
            u, v = self.person(inputs[0]), self.video(inputs[1])
            # One column, not a flat vector: Keras averages a loss over its last axis before it
            # applies sample weights, so on a flat output the weights did nothing (2026-12-25).
            dot = ops.sum(u[:, :-1] * v[:, :-1], axis=-1, keepdims=True)
            return dot + u[:, -1:] + v[:, -1:]

    model = Towers()
    model((np.zeros(2, dtype=np.int32), np.zeros(2, dtype=np.int32)))
    model.compile(
        optimizer=keras.optimizers.Adam(cfg.learning_rate),
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
    )
    return model


def train(
    model: Any,
    r: Rows,
    cfg: KuaiTowerConfig,
    epochs: int,
    seed: int,
    weight: F64 | None = None,
    after_epoch: Callable[[int], None] | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        o = rng.permutation(len(r))
        w = None if weight is None else weight[o].astype(np.float32)
        y = r.click[o, None].astype(np.float32)
        model.fit(
            (r.user[o], r.item[o]),
            y,
            sample_weight=w,
            batch_size=cfg.batch,
            shuffle=False,
            verbose=0,
        )
        if after_epoch is not None:
            after_epoch(epoch)


@dataclass(frozen=True)
class TowerVectors:
    user: F32  # (users, dim + 1), the bias last
    item: F32

    def pairs(self, u: NDArray[np.int32], i: NDArray[np.int32]) -> F64:
        dot = np.einsum("ij,ij->i", self.user[u, :-1], self.item[i, :-1])
        return np.asarray(dot + self.user[u, -1] + self.item[i, -1], dtype=np.float64)

    def matrix(self, users: NDArray[np.int32]) -> F32:
        s = self.user[users, :-1] @ self.item[:, :-1].T
        return np.asarray(s + self.item[:, -1][None, :], dtype=np.float32)


def vectors(model: Any, k: Kuai) -> TowerVectors:
    def run(tower: Any, n: int) -> F32:
        idx = np.arange(n, dtype=np.int32)
        parts = [np.asarray(tower(idx[s : s + 8192])) for s in range(0, n, 8192)]
        return np.concatenate(parts).astype(np.float32)

    return TowerVectors(run(model.person, len(k.user_ids)), run(model.video, len(k.item_ids)))
