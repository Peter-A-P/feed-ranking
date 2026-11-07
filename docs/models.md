# Models and versions

Versions are the ones `uv.lock` resolved on 2026-11-07; every timing and score in the README is
reported with the versions it ran on. Why each range is pinned is in `pyproject.toml`.

| Library | Resolved | Where it runs |
|---|---|---|
| Python | 3.12.14 | everywhere |
| numpy | 2.5.4 | everywhere |
| pandas | 2.3.3 | everywhere |
| pyarrow | 26.0.1 | everywhere |
| duckdb | 1.5.6 | everywhere |
| tensorflow | 2.21.0 | rented Linux machines only (extra `tf`) |
| keras | 3.15.1 | rented Linux machines only (extra `tf`) |
| faiss-cpu | 1.15.1 | rented machine (extra `index`) |
| numba | 0.68.1 | rented machine (extra `index`) |
| h5py | 3.14.0 | rented machine (extra `index`); below 3.15 because TensorFlow 2.21 requires it |
| pyspark | 4.3.0 | rented machine only (extra `spark`) |
| xgboost | 3.4.1 | rented machine (extra `gbdt`) |
| scikit-learn | 1.9.1 | rented machine (extra `gbdt`) |

**Python 3.12.** TensorFlow 2.21 ships wheels for 3.10 to 3.13, so 3.13 would resolve today.
3.12 is kept because TensorFlow's own GCS filesystem plugin stops at 3.12 on Linux, and because
it is the newest version every other part of the stack has been exercised on for a year or
more. Checked against PyPI on 2026-11-07.

## The two-tower: plain Keras 3

TensorFlow Recommenders is not used (PLAN.md section 2.2: its layers are Keras 2). Keras
Recommenders (`keras-rs`) is at 0.4.0 (2026-01-12, requires Python 3.11 or later). Whether its
retrieval layer is used, or the forty-line sampled softmax with log-frequency correction is
written here, is decided in week 2 and recorded in this section with the reason.

## NRMS, the reference: its own environment

**Found 2026-11-07.** Microsoft's `recommenders` package, which holds the NRMS reference code,
is at 1.2.1 (2024-12-24) and requires `tensorflow<2.16`, which is Keras 2. It cannot share an
environment with this project's TensorFlow 2.21 and Keras 3. So the NRMS reference run uses its
own pinned environment on the rented GPU (recommenders 1.2.1 with the TensorFlow it requires,
on the newest Python it supports), recorded here when it runs, and writes its scores to the same
format every other ranker writes, so the one evaluator scores it. Porting NRMS to Keras 3 was
rejected: the point of the anchor is that it is not this project's code.
