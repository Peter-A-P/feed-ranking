"""NRMS, the reference model, rerun from Microsoft's recommenders 1.2.1 as the anchor.

It runs in its own environment (nrms/requirements.txt: Python 3.11, TensorFlow 2.15, which is
Keras 2), because recommenders requires TensorFlow below 2.16 and this project's own code is on
Keras 3 (docs/models.md). So it imports nothing from `lede`; it writes its scores in the common
format, and `lede rank external` scores them with the one evaluator.

What it does, in recommenders' own way wherever recommenders has one:

1. The utilities recommenders used to ship prebuilt with MIND (word_dict.pkl, embedding.npy,
   uid2index.pkl) went with the Azure blob, so they are built here exactly as recommenders'
   `mind_utils` notebook builds them: the words of the training file's titles, tokenised by
   recommenders' own tokeniser and numbered in first-seen order from 1; GloVe 6B 300-d vectors
   for those words, zero for the rest; the training file's users numbered in first-seen order.
2. The model with the hyperparameters of recommenders' `nrms_MIND` quick start (5 epochs, batch
   32, seed 42, the rest from its printed configuration). No hyperparameter is chosen here.
3. Training for the fixed epochs on the training file. Unlike recommenders' `fit`, the
   validation day is not scored after each epoch: nothing here looks at it before the end.
4. The validation day scored once (recommenders' fast scoring: news and user vectors, then dot
   products), written as impression_id, position, score in file order, with recommenders' own
   metrics on the same scores beside them.
"""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HPARAMS: dict[str, Any] = {
    "title_size": 30,
    "his_size": 50,
    "data_format": "news",
    "npratio": 4,
    "word_emb_dim": 300,
    "dropout": 0.2,
    "attention_hidden_dim": 200,
    "head_num": 20,
    "head_dim": 20,
    "model_type": "nrms",
    "learning_rate": 0.0001,
    "loss": "cross_entropy_loss",
    "optimizer": "adam",
    "epochs": 5,
    "batch_size": 32,
    "support_quick_scoring": True,
    "metrics": ["group_auc", "mean_mrr", "ndcg@5;10"],
    "show_step": 100000,
}
SEED = 42


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def build_utils(train: Path, glove: Path, out: Path) -> dict[str, int]:
    from recommenders.models.newsrec.newsrec_utils import word_tokenize

    out.mkdir(parents=True, exist_ok=True)
    words: Counter[str] = Counter()
    with (train / "news.tsv").open(encoding="utf-8") as f:
        for line in f:
            words.update(word_tokenize(line.rstrip("\n").split("\t")[3]))
    word_dict = {w: i + 1 for i, w in enumerate(words)}
    emb = np.zeros((len(word_dict) + 1, HPARAMS["word_emb_dim"]))
    found = 0
    with glove.open("rb") as f:
        for raw in f:
            parts = raw.split()
            w = parts[0].decode()
            if w in word_dict:
                emb[word_dict[w]] = np.array([float(x) for x in parts[1:]])
                found += 1
    uid2index: dict[str, int] = {}
    with (train / "behaviors.tsv").open(encoding="utf-8") as f:
        for line in f:
            uid = line.rstrip("\n").split("\t")[1]
            uid2index.setdefault(uid, len(uid2index) + 1)
    with (out / "word_dict.pkl").open("wb") as f:
        pickle.dump(word_dict, f)
    with (out / "uid2index.pkl").open("wb") as f:
        pickle.dump(uid2index, f)
    np.save(out / "embedding.npy", emb)
    return {"words": len(word_dict), "words_in_glove": found, "users": len(uid2index)}


def environment() -> dict[str, Any]:
    import tensorflow as tf

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False
    ).stdout
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "gpu": gpu,
        "packages": [ln for ln in freeze.splitlines() if ln and not ln.startswith("#")],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True, help="MIND-large training folder")
    ap.add_argument("--dev", type=Path, required=True, help="MIND-large dev folder")
    ap.add_argument("--glove", type=Path, required=True, help="glove.6B.300d.txt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=HPARAMS["epochs"])
    ap.add_argument("--step-limit", type=int, default=None, help="for a smoke run only")
    a = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    a.out.mkdir(parents=True, exist_ok=True)
    utils = a.out / "utils"
    log("building the word dictionary, embedding and user index")
    counts = build_utils(a.train, a.glove, utils)
    log(f"utilities: {counts}")

    from recommenders.models.deeprec.deeprec_utils import cal_metric
    from recommenders.models.newsrec.io.mind_iterator import MINDIterator
    from recommenders.models.newsrec.models.nrms import NRMSModel
    from recommenders.models.newsrec.newsrec_utils import prepare_hparams

    hp = dict(HPARAMS, epochs=a.epochs)
    hparams = prepare_hparams(
        None,
        wordEmb_file=str(utils / "embedding.npy"),
        wordDict_file=str(utils / "word_dict.pkl"),
        userDict_file=str(utils / "uid2index.pkl"),
        **hp,
    )
    model = NRMSModel(hparams, MINDIterator, seed=SEED)
    train_news, train_beh = str(a.train / "news.tsv"), str(a.train / "behaviors.tsv")
    epochs = []
    for epoch in range(1, a.epochs + 1):
        start, loss, steps = time.time(), 0.0, 0
        for batch in model.train_iterator.load_data_from_file(train_news, train_beh):
            if a.step_limit is not None and steps >= a.step_limit:
                break
            loss += float(model.train(batch))
            steps += 1
            if steps % 5000 == 0:
                rate = steps / (time.time() - start)
                log(f"epoch {epoch} step {steps} loss {loss / steps:.4f} ({rate:.0f} steps/s)")
        model.model.save_weights(str(a.out / f"weights-epoch{epoch}"))
        epochs.append(
            {
                "epoch": epoch,
                "steps": steps,
                "loss": loss / max(steps, 1),
                "seconds": time.time() - start,
            }
        )
        log(f"epoch {epoch} done: {epochs[-1]}")

    log("scoring the validation day")
    dev_news, dev_beh = str(a.dev / "news.tsv"), str(a.dev / "behaviors.tsv")
    imprs, labels, preds = model.run_fast_eval(dev_news, dev_beh)
    ids = []
    with (a.dev / "behaviors.tsv").open(encoding="utf-8") as f:
        for line in f:
            ids.append(int(line.split("\t", 1)[0]))
    import pandas as pd

    sizes = [len(p) for p in preds]
    pd.DataFrame(
        {
            "impression_id": np.repeat([ids[i] for i in imprs], sizes).astype(np.int64),
            "position": np.concatenate([np.arange(n) for n in sizes]).astype(np.int64),
            "score": np.concatenate(preds).astype(np.float64),
        }
    ).to_parquet(a.out / "scores.parquet", index=False)
    own = cal_metric(labels, preds, HPARAMS["metrics"])
    record = {
        "model": "NRMS, recommenders 1.2.1",
        "hparams": hp,
        "seed": SEED,
        "utilities": counts,
        "epochs": epochs,
        "recommenders_own_metrics_on_the_validation_day": {k: float(v) for k, v in own.items()},
        "impressions_scored": len(preds),
        "environment": environment(),
    }
    (a.out / "nrms-run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    log(f"done: {record['recommenders_own_metrics_on_the_validation_day']}")


if __name__ == "__main__":
    main()
