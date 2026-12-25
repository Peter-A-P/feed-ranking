"""The re-ranker: a cross-encoder over the candidate and the reader's recent history, fine-tuned
on the training week (PLAN.md section 2.2).

Input per pair, in the order the model was trained on (query, then passage): `[CLS] history
[SEP] candidate [SEP]`, where the history is the titles of the reader's last `RECENT` history
clicks, newest first, joined by " ; ", and the candidate is "category, subcategory: title". The
history is cut to fit 128 word pieces; the candidate is kept whole.

Training follows NRMS's recipe so the two are comparable: each click of the training week with
`NPRATIO` unclicked stories from its own impression, a softmax over the five, cross-entropy on
the click. A seeded sample of `TRAIN_GROUPS` clicks, one pass, AdamW at 2e-5 with a linear
schedule and 5 percent warm-up, bf16 autocast. These are fixed in advance, not tuned: the only
thing this model is chosen on is that it is the plan's re-ranker.

Every candidate of the validation day is scored (about 14 million pairs). Within an impression
the candidate list is the impression's own, so the re-ranker re-orders all of it; finding
candidates in the whole day's pool is the two-tower's job, measured by the retrieval table.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lede.models.stories import ClickGroups, Histories, Stories
from lede.models.textenc import CROSS_MODEL, CROSS_REVISION, Ragged, device, pair_batch, tokenize

RECENT = 5
NPRATIO = 4
TRAIN_GROUPS = 1_000_000
MAX_LENGTH = 128
CANDIDATE_TOKENS = 48


@dataclass(frozen=True)
class CrossConfig:
    recent: int = RECENT
    npratio: int = NPRATIO
    train_groups: int = TRAIN_GROUPS
    batch_groups: int = 64
    learning_rate: float = 2e-5
    warmup: float = 0.05
    max_length: int = MAX_LENGTH
    score_batch: int = 2048
    seed: int = 0


def candidate_texts(stories: Stories) -> list[str]:
    cat = stories.categories[stories.category]
    sub = stories.subcategories[stories.subcategory]
    out = [f"{c}, {s}: {t}" for c, s, t in zip(cat, sub, stories.title, strict=True)]
    out[0] = ""
    return out


def history_texts(histories: Histories, stories: Stories, recent: int = RECENT) -> list[str]:
    titles = stories.title.to_numpy()
    out = []
    for row in histories.rows:
        ids = row[row > 0][-recent:][::-1]
        out.append(" ; ".join(titles[ids]))
    return out


@dataclass(frozen=True)
class Encoded:
    candidates: Ragged  # one row per story
    histories: Ragged  # one row per reader


def encode(stories: Stories, histories: Histories, recent: int = RECENT) -> Encoded:
    return Encoded(
        tokenize(candidate_texts(stories), CANDIDATE_TOKENS),
        tokenize(history_texts(histories, stories, recent), MAX_LENGTH),
    )


def _special() -> tuple[int, int, int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CROSS_MODEL, revision=CROSS_REVISION)
    return int(tok.cls_token_id), int(tok.sep_token_id), int(tok.pad_token_id)


def _batches(
    enc: Encoded,
    story: NDArray[np.int64],
    user: NDArray[np.int64],
    size: int,
    max_length: int,
) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]]:
    """Pairs in order, built by a pool of loader workers so the GPU is not left waiting."""
    import torch

    cls, sep, pad = _special()
    starts = list(range(0, len(story), size))

    class _Pairs(torch.utils.data.Dataset):  # type: ignore[misc]
        def __len__(self) -> int:
            return len(starts)

        def __getitem__(self, i: int) -> tuple[NDArray[np.int64], ...]:
            s = slice(starts[i], starts[i] + size)
            return pair_batch(
                enc.histories, user[s], enc.candidates, story[s], cls, sep, pad, max_length
            )

    loader = torch.utils.data.DataLoader(
        _Pairs(), batch_size=None, num_workers=6, prefetch_factor=4
    )
    yield from loader


def train(
    enc: Encoded,
    groups: ClickGroups,
    cfg: CrossConfig,
    log: Callable[[str], None] = print,
) -> tuple[object, dict[str, object]]:
    """Fine-tune on a seeded sample of click groups; returns the model and the run record."""
    import torch
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    n = min(cfg.train_groups, len(groups))
    pick = rng.permutation(len(groups))[:n]
    g = groups.take(pick)
    k = 1 + cfg.npratio
    story = np.concatenate([g.positive[:, None], g.negatives], axis=1).reshape(-1).astype(np.int64)
    user = np.repeat(g.user.astype(np.int64), k)
    model = AutoModelForSequenceClassification.from_pretrained(CROSS_MODEL, revision=CROSS_REVISION)
    model = model.to(device()).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    steps = (n + cfg.batch_groups - 1) // cfg.batch_groups
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup * steps), steps)
    t0 = time.time()
    losses: list[float] = []
    for step, (ids, types, mask) in enumerate(
        _batches(enc, story, user, cfg.batch_groups * k, cfg.max_length)
    ):
        batch = {
            "input_ids": torch.as_tensor(ids, device=device()),
            "token_type_ids": torch.as_tensor(types, device=device()),
            "attention_mask": torch.as_tensor(mask, device=device()),
        }
        with torch.autocast(device_type=device(), dtype=torch.bfloat16):
            logits = model(**batch).logits.view(-1, k).float()
        loss = torch.nn.functional.cross_entropy(
            logits, torch.zeros(len(logits), dtype=torch.long, device=device())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss))
        if (step + 1) % 1000 == 0:
            rate = (step + 1) / (time.time() - t0)
            log(
                f"cross-encoder step {step + 1}/{steps} loss {np.mean(losses[-1000:]):.4f} ({rate:.1f} steps/s)"
            )
    record: dict[str, object] = {
        "model": CROSS_MODEL,
        "revision": CROSS_REVISION,
        "config": asdict(cfg),
        "groups_available": len(groups),
        "groups_used": n,
        "steps": steps,
        "loss_first_1000": float(np.mean(losses[:1000])),
        "loss_last_1000": float(np.mean(losses[-1000:])),
        "seconds": time.time() - t0,
    }
    return model.eval(), record


def full_precision_logits(model: Any, batch: dict[str, Any]) -> Any:
    """The encoder in bf16, the last layer in 32 bits. bf16 keeps about three significant digits:
    with the last layer in it, the 14 million scores of 2026-12-25 took 3,439 values and 24
    percent of candidates tied with another in their impression."""
    import torch

    with torch.autocast(device_type=device(), dtype=torch.bfloat16):
        pooled = model.bert(**batch).pooler_output
    with torch.autocast(device_type=device(), enabled=False):
        return model.classifier(model.dropout(pooled.float())).view(-1)


def score(
    model: object,
    enc: Encoded,
    story: NDArray[np.int64],
    user: NDArray[np.int64],
    cfg: CrossConfig,
    log: Callable[[str], None] = print,
) -> NDArray[np.float64]:
    """The model's logit for each (story, reader) pair, in the order given."""
    import torch

    out = np.empty(len(story), dtype=np.float64)
    t0 = time.time()
    done = 0
    with torch.inference_mode():
        for ids, types, mask in _batches(enc, story, user, cfg.score_batch, cfg.max_length):
            batch = {
                "input_ids": torch.as_tensor(ids, device=device()),
                "token_type_ids": torch.as_tensor(types, device=device()),
                "attention_mask": torch.as_tensor(mask, device=device()),
            }
            logits = full_precision_logits(model, batch)
            out[done : done + len(logits)] = logits.cpu().numpy()
            done += len(logits)
            if done // cfg.score_batch % 500 == 0:
                log(
                    f"cross-encoder scored {done:,}/{len(story):,} ({done / (time.time() - t0):,.0f} pairs/s)"
                )
    return out
