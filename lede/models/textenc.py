"""The two pretrained text models, in PyTorch (the `text` extra), each pinned to a commit.

- **The frozen sentence encoder**, `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0): one
  384-dimensional vector per story from its title and abstract, mean-pooled over tokens and
  normalised, as the model card computes it. The two-tower's story tower takes it as an input,
  the diversity sweep measures distance with it (it does not change with the ranker), and week
  4's simulated reader uses it.
- **The cross-encoder**, `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0), a six-layer MiniLM
  trained to score query and passage pairs, fine-tuned here as the re-ranker (`crossenc.py`).

Neither is retrained beyond what `crossenc.py` does; text is read in memory on the rented
machine and nothing derived from it but vectors and scores is written.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from lede.models.stories import Stories

SENTENCE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SENTENCE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CROSS_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
TEXT_DIM = 384


def story_texts(stories: Stories) -> list[str]:
    """Title and abstract, the padding row empty."""
    out = [
        f"{t}. {a}".strip() if a else t
        for t, a in zip(stories.title, stories.abstract, strict=True)
    ]
    out[0] = ""
    return out


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def embed_texts(
    texts: Sequence[str], batch: int = 512, max_length: int = 128
) -> NDArray[np.float32]:
    """Mean-pooled, L2-normalised sentence vectors; an empty text gets the zero vector."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SENTENCE_MODEL, revision=SENTENCE_REVISION)
    model = (
        AutoModel.from_pretrained(SENTENCE_MODEL, revision=SENTENCE_REVISION).to(device()).eval()
    )
    out = np.zeros((len(texts), TEXT_DIM), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            chunk = list(texts[i : i + batch])
            enc = tok(
                chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            enc = {k: v.to(device()) for k, v in enc.items()}
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vec = torch.nn.functional.normalize(mean, dim=-1)
            out[i : i + len(chunk)] = vec.float().cpu().numpy()
    empty = np.array([not t for t in texts])
    out[empty] = 0.0
    return out


@dataclass(frozen=True)
class Ragged:
    """Token ids for many texts, flat, with offsets: text i is `ids[offsets[i]:offsets[i+1]]`."""

    ids: NDArray[np.int32]
    offsets: NDArray[np.int64]

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def row(self, i: int) -> NDArray[np.int32]:
        return self.ids[self.offsets[i] : self.offsets[i + 1]]


def tokenize(texts: Sequence[str], max_tokens: int, chunk: int = 50_000) -> Ragged:
    """The cross-encoder's word pieces for each text, without special tokens, cut to max_tokens."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CROSS_MODEL, revision=CROSS_REVISION)
    pieces: list[NDArray[np.int32]] = []
    for i in range(0, len(texts), chunk):
        enc = tok(
            list(texts[i : i + chunk]),
            add_special_tokens=False,
            truncation=True,
            max_length=max_tokens,
        )
        pieces.extend(np.asarray(x, dtype=np.int32) for x in enc["input_ids"])
    lengths = np.array([len(p) for p in pieces], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    ids = np.concatenate(pieces).astype(np.int32) if pieces else np.zeros(0, np.int32)
    return Ragged(ids, offsets)


def pair_batch(
    first: Ragged,
    first_rows: NDArray[np.int64],
    second: Ragged,
    second_rows: NDArray[np.int64],
    cls: int,
    sep: int,
    pad: int,
    max_length: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """BERT pairs `[CLS] first [SEP] second [SEP]`, padded to the longest in the batch:
    (input_ids, token_type_ids, attention_mask). The second text is kept whole (up to
    `max_length - 3`) and the first is cut from its end to fit, so a long history gives way to
    the candidate rather than the other way round."""
    seqs: list[tuple[NDArray[np.int32], NDArray[np.int32]]] = []
    for a_i, b_i in zip(first_rows, second_rows, strict=True):
        b = second.row(int(b_i))[: max_length - 3]
        a = first.row(int(a_i))[: max(0, max_length - 3 - len(b))]
        seqs.append((a, b))
    width = max(len(a) + len(b) + 3 for a, b in seqs)
    ids = np.full((len(seqs), width), pad, dtype=np.int64)
    types = np.zeros((len(seqs), width), dtype=np.int64)
    mask = np.zeros((len(seqs), width), dtype=np.int64)
    for j, (a, b) in enumerate(seqs):
        row = np.concatenate([[cls], a, [sep], b, [sep]])
        ids[j, : len(row)] = row
        types[j, len(a) + 2 : len(row)] = 1
        mask[j, : len(row)] = 1
    return ids, types, mask
