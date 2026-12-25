"""The two-tower retriever in plain Keras 3 on the TensorFlow backend (PLAN.md section 2.2).

- **Story tower**: the story's frozen sentence vector (`textenc.py`, not trained here), a learned
  category and subcategory embedding, two dense layers, normalised to the unit sphere. No story
  id embedding: many of the validation day's candidates first appear that day, and a tower that knew
  stories by id would have nothing for them.
- **User tower**: the story tower applied to the reader's last 50 history clicks, pooled by
  additive attention over the clicks present, with one learned slot that is always present (so
  a reader with no history still gets a vector), then a dense layer, normalised.
- **Loss**: in-batch sampled softmax. For a batch of (reader, clicked story) pairs, every other
  story in the batch is a negative; logits are cosine over a temperature, minus the log of each
  story's share of training clicks (the log-frequency correction, Yi et al. 2019), because a
  popular story is in many batches and would otherwise be pushed down as a negative more often
  than it is a positive. A story that appears twice in a batch is not its own negative.

`sampled_softmax_reference` is the same loss in NumPy, which the test holds the Keras version
to.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]


@dataclass(frozen=True)
class TowerConfig:
    temperature: float = 0.05
    logq: bool = True
    dim: int = 128
    hidden: int = 256
    category_dim: int = 32
    batch: int = 2048
    epochs: int = 5
    learning_rate: float = 1e-3


def log_q(positives: NDArray[np.int32], n_stories: int) -> F32:
    """log of each story's share of training clicks; a story never clicked gets the smallest
    observed share (it is sampled into a batch as rarely as anything)."""
    counts = np.bincount(positives, minlength=n_stories).astype(np.float64)
    floor = counts[counts > 0].min() if (counts > 0).any() else 1.0
    q = np.maximum(counts, floor) / counts.sum()
    return np.log(q).astype(np.float32)


def sampled_softmax_reference(
    u: F32, v: F32, items: NDArray[np.int32], logq: F32 | None, temperature: float
) -> float:
    """Mean in-batch softmax cross-entropy, NumPy, for the test."""
    logits = (u @ v.T) / temperature
    if logq is not None:
        logits = logits - logq[items][None, :]
    same = (items[:, None] == items[None, :]) & ~np.eye(len(items), dtype=bool)
    logits = np.where(same, -1e9, logits)
    logits = logits - logits.max(axis=1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return float(-np.mean(np.diag(logp)))


def build(
    text: F32,
    category: NDArray[np.int32],
    subcategory: NDArray[np.int32],
    histories: NDArray[np.int32],
    cfg: TowerConfig,
    seed: int = 0,
) -> Any:
    """The model, with the story table and the history table held as constants, its weights
    drawn from `seed` and built by one eager call so training's compiled step creates no
    variables."""
    import keras
    from keras import layers, ops

    keras.utils.set_random_seed(seed)

    class TwoTower(keras.Model):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.text = ops.convert_to_tensor(text)  # frozen: a constant, not a weight
            self.cat_ids = ops.convert_to_tensor(category)
            self.sub_ids = ops.convert_to_tensor(subcategory)
            self.hist = ops.convert_to_tensor(histories)
            self.cat = layers.Embedding(int(category.max()) + 1, cfg.category_dim, name="category")
            self.sub = layers.Embedding(
                int(subcategory.max()) + 1, cfg.category_dim, name="subcategory"
            )
            self.s1 = layers.Dense(cfg.hidden, activation="relu", name="story_hidden")
            self.s2 = layers.Dense(cfg.dim, name="story_out")
            self.att_h = layers.Dense(cfg.dim, activation="tanh", name="attention_hidden")
            self.att_o = layers.Dense(1, use_bias=False, name="attention_out")
            self.slot = self.add_weight(
                shape=(1, 1, cfg.dim), initializer="zeros", name="always_slot"
            )
            self.u1 = layers.Dense(cfg.dim, name="user_out")

        def story(self, idx: Any) -> Any:
            x = ops.concatenate(
                [
                    ops.take(self.text, idx, axis=0),
                    self.cat(ops.take(self.cat_ids, idx, axis=0)),
                    self.sub(ops.take(self.sub_ids, idx, axis=0)),
                ],
                axis=-1,
            )
            return self.s2(self.s1(x))

        def user(self, uidx: Any) -> Any:
            h = ops.take(self.hist, uidx, axis=0)  # (B, L)
            return self.pool(self.story(h), h)

        def pool(self, x: Any, h: Any) -> Any:
            """A reader's vector from their history's story vectors (B, L, dim), unnormalised."""
            slot = ops.broadcast_to(self.slot, (ops.shape(x)[0], 1, cfg.dim))
            x = ops.concatenate([slot, x], axis=1)
            present = ops.concatenate([ops.ones((ops.shape(h)[0], 1), dtype="bool"), h > 0], axis=1)
            a = ops.squeeze(self.att_o(self.att_h(x)), -1)
            a = ops.where(present, a, ops.full_like(a, -1e9))
            w = ops.softmax(a, axis=1)
            pooled = ops.sum(x * ops.expand_dims(w, -1), axis=1)
            return unit(self.u1(pooled))

        def call(self, inputs: Any) -> Any:
            uidx, sidx = inputs
            return self.user(uidx), unit(self.story(sidx))

    model = TwoTower()
    model((np.ones(2, dtype=np.int32), np.ones(2, dtype=np.int32)))
    return model


def unit(x: Any) -> Any:
    """Rows scaled to length one."""
    from keras import ops

    return x / ops.sqrt(ops.maximum(ops.sum(x * x, axis=-1, keepdims=True), 1e-12))


def batch_loss(model: Any, uidx: Any, sidx: Any, logq: Any, cfg: TowerConfig) -> Any:
    from keras import ops

    u, v = model((uidx, sidx))
    logits = ops.matmul(u, ops.transpose(v)) / cfg.temperature
    if cfg.logq:
        logits = logits - ops.expand_dims(ops.take(logq, sidx, axis=0), 0)
    n = ops.shape(sidx)[0]
    same = ops.logical_and(
        ops.equal(ops.expand_dims(sidx, 1), ops.expand_dims(sidx, 0)),
        ops.logical_not(ops.cast(ops.eye(n), "bool")),
    )
    logits = ops.where(same, ops.full_like(logits, -1e9), logits)
    labels = ops.arange(n)
    return ops.mean(ops.sparse_categorical_crossentropy(labels, logits, from_logits=True))


def train(
    model: Any,
    users: NDArray[np.int32],
    stories: NDArray[np.int32],
    logq: F32,
    cfg: TowerConfig,
    seed: int,
    after_epoch: Callable[[int], dict[str, float]] | None = None,
    log: Callable[[str], None] = print,
) -> list[dict[str, float]]:
    """Adam on shuffled (reader, clicked story) pairs; `after_epoch(epoch)` may score something
    and its result is kept in the epoch's record."""
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(seed)  # the batch order is drawn from `rng` below
    opt = keras.optimizers.Adam(cfg.learning_rate)
    opt.build(model.trainable_variables)
    lq = tf.constant(logq)

    @tf.function(reduce_retracing=True)  # type: ignore[untyped-decorator]
    def step(u: Any, s: Any) -> Any:
        with tf.GradientTape() as tape:
            loss = batch_loss(model, u, s, lq, cfg)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables, strict=True))
        return loss

    rng = np.random.default_rng(seed)
    history: list[dict[str, float]] = []
    n = len(users)
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        order = rng.permutation(n)
        losses = []
        for i in range(0, n - cfg.batch + 1, cfg.batch):  # whole batches only: the loss is in-batch
            b = order[i : i + cfg.batch]
            losses.append(float(step(tf.constant(users[b]), tf.constant(stories[b]))))
        rec: dict[str, float] = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "seconds": time.time() - t0,
        }
        if after_epoch is not None:
            rec.update(after_epoch(epoch))
        log(f"two-tower epoch {epoch}: {rec}")
        history.append(rec)
    return history


def story_vectors(model: Any, n_stories: int, batch: int = 65536) -> F32:
    out = []
    for i in range(0, n_stories, batch):
        idx = np.arange(i, min(i + batch, n_stories), dtype=np.int32)
        out.append(np.asarray(unit(model.story(idx))))
    return np.concatenate(out).astype(np.float32)


def user_vectors(model: Any, users: NDArray[np.int32], batch: int = 8192) -> F32:
    out = [np.asarray(model.user(users[i : i + batch])) for i in range(0, len(users), batch)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 0), np.float32)


def pair_scores(
    u: F32,
    user_rows: NDArray[np.int64],
    v: F32,
    story_rows: NDArray[np.int64],
    chunk: int = 1 << 21,
) -> NDArray[np.float64]:
    """Cosine of reader `user_rows[i]` (a row of u) with story `story_rows[i]`, chunked."""
    out = np.empty(len(user_rows), dtype=np.float64)
    for i in range(0, len(user_rows), chunk):
        s = slice(i, i + chunk)
        out[s] = np.einsum("ij,ij->i", u[user_rows[s]], v[story_rows[s]])
    return out


def config_record(cfg: TowerConfig) -> dict[str, object]:
    return asdict(cfg)
