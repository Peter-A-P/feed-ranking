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

## The evaluator against MIND's official scorer

Every ranker in this project is scored by one evaluator (`lede/eval/metrics.py`). `lede eval
parity --size small` checks it against MIND's own `evaluate.py`, fetched at commit `57536bb`
and refused unless its SHA-256 is `c6195008...043cc2ca` (it carries no licence file, so it is
fetched each time, not copied into this repository). Both are handed the same strict order:
each ranker's scores turned into ranks, ties broken later-candidate-first as this evaluator
breaks them, and the official `scoring()` is called directly so its result is read at full
precision, not from its four-decimal printout.

**Run 2026-11-08** on MIND-small's validation file, 73,152 impressions, none skipped, for the
three baselines (popularity, recency, category): the largest absolute difference in AUC, MRR,
nDCG@5 and nDCG@10 is **0.0** for all three, against a tolerance of 1e-9. The result, with
both sets of metrics, is `manifests/results/parity-mind-small.json`.

On a ranker's own scores, where candidates tie, this evaluator gives tied candidates the mean
rank in AUC (midrank) and so differs from a strict order in the fourth decimal (0.0002 to 0.0004
here); MRR and nDCG use the strict order and are unchanged. The share of tied candidates is
reported beside every baseline.

## The baselines

Defined in `lede/models/baselines.py`: popularity (clicks in the training week), recency-weighted
popularity (each click weighted 2^(-age / half-life)), and the category prior (the category's
click-through rate times the reader's smoothed share of it in their history). Each one's single
hyperparameter is chosen by nDCG@10 on the tuning day (the training week's last day, fitted on
the days before it), then the validation day is scored once with the whole training week as the
window. Run 2026-11-08 by `lede rank baselines`; results with 1,000-draw bootstrap intervals over
users in `manifests/results/baselines-mind-large.json` and `-small.json`.

On MIND-large's validation day (376,471 impressions, 255,990 users, none skipped):

| Ranker | AUC | MRR | nDCG@10 | nDCG@10 against popularity |
|---|---|---|---|---|
| Popularity | 0.5385 [0.5377, 0.5393] | 0.2338 [0.2329, 0.2347] | 0.3079 [0.3068, 0.3089] | |
| Recency, half-life 3 h | 0.5493 [0.5484, 0.5501] | 0.2423 [0.2414, 0.2432] | 0.3198 [0.3187, 0.3208] | +0.0119 |
| Category prior, a = 1 | 0.6010 [0.6000, 0.6021] | 0.2724 [0.2714, 0.2735] | 0.3549 [0.3538, 0.3561] | +0.0471 |

The README's tables are filled from the JSON by the report command; this table is a record of
the run.

**Both choices sit at the edge of their grid.** The shortest half-life (3 hours) and the
smallest smoothing (1) won on the tuning day, and the tuning-day score was still rising toward
that edge (nDCG@10 0.2895 at 3 h against 0.2891 at 6 h; 0.3110 at a = 1 against 0.3079 at
3). The grids were fixed before the run, and they are not widened now: the validation-day
numbers have been seen, and choosing again after seeing them would tune on the headline split.
A shorter half-life or less smoothing might do slightly better; the rankers in week 2 are
compared against these baselines as they stand.

**Ties.** Most candidates tie with another in their impression: 55 percent under popularity
(stories new on the validation day all have zero clicks), 33 percent under recency, and 92
percent under the category prior (every story in one category gets the same score for one
reader). Tied candidates get the mean rank in AUC and a fixed order in MRR and nDCG, as
described under the evaluator above, and the fraction is in each result file.

**Memory.** The first MIND-large run expanded every candidate into pandas strings. It used 61 GB
and swapped until the idle guard powered the machine off. The window counts and the candidate
lists are now built in DuckDB, and the run peaks at 55 GB on the m6i.4xlarge, most of it
MIND-large's behaviours file read into pandas. Week 2 moves the rest onto the feature pipeline's
tables.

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

**The run** (`nrms/run_nrms.py`, `deploy/runpod/nrms-queue.sh`). recommenders 1.2.1 with
TensorFlow 2.15.1 on Python 3.11 (`nrms/requirements.txt`; recommenders installed without its
dependencies, which are for its other models). The utilities recommenders used to ship with MIND
(word dictionary, embedding matrix, user index) went with the Azure blob, so they are built as
its own `mind_utils` notebook builds them: training-file title words through its tokeniser,
GloVe 6B 300-d vectors (fetched from Stanford's Hugging Face mirror, SHA-256 recorded), training
users. The hyperparameters are its `nrms_MIND` quick start's: 5 epochs, batch 32, seed 42, title
length 30, history 50, four negatives per click, 20 heads of 20 dimensions, learning rate 1e-4.
None is chosen here. Unlike recommenders' `fit`, the validation day is not scored after each
epoch; it is scored once at the end, and `lede rank external` scores the same predictions with
this project's evaluator, beside recommenders' own metrics on them.

**What it should land near.** The MIND paper (Wu et al., ACL 2020, Table 3) reports NRMS on
MIND-large's **test** set, mean of ten runs: AUC 67.76, MRR 33.05, nDCG@5 35.94, nDCG@10 41.63.
Those labels are not public, so this run is on the validation day, one seed; it should land
within about a point of those, and the paper's own validation numbers are not published.

**Where it landed** (run 2026-11-08 to 09, `manifests/results/nrms-mind-large.json`). On
MIND-large's validation day, 376,471 impressions, 255,990 users, none skipped, 1,000-draw
bootstrap intervals over users:

| Metric | This run (validation day, one seed) | Paper (test set, mean of 10) | Difference |
|---|---|---|---|
| AUC | 68.21 [68.11, 68.30] | 67.76 | +0.45 |
| MRR | 33.27 [33.17, 33.38] | 33.05 | +0.22 |
| nDCG@5 | 36.72 [36.61, 36.84] | 35.94 | +0.78 |
| nDCG@10 | 43.25 [43.15, 43.36] | 41.63 | +1.62 |

recommenders' own scorer, run on the same predictions inside its environment, gives 0.6821,
0.3327, 0.3672 and 0.4325: the same as this project's evaluator to its four decimals, so the
evaluator is not where any difference comes from. Three of the four metrics are within a point
of the paper; nDCG@10 is 1.6 points above it. The run is on a different day from the paper's
and is one seed, and the interval above is over users only, not over seeds, so it does not say
how far a second seed would move. What it does show is that the model is trained and scored
correctly: it is above the paper rather than below, the loss fell every epoch (1.261, 1.201,
1.183, 1.172, 1.163), and 0.005 percent of candidates tie. NRMS is the anchor in week 2's
ranking table as it stands; it is not rerun or tuned.

**How long it takes** (2026-11-08 to 09, RTX A5000, RunPod Secure Cloud, US$0.27 an hour;
TensorFlow 2.15.1, Python 3.11.10, the full package list in the run record). The plan budgeted
about 2 GPU hours; the run took 10.9. MIND-large's training file gives 105,740 batches of 32 an
epoch, and recommenders' training ran at 14 batches a second, so each epoch took 2.1 hours
(7,523 to 7,606 seconds) and scoring the validation day 14 minutes. The pod's watchdog cap was
13 hours. About US$2.9 in all. A first attempt on a community-cloud RTX 3090 (US$0.22 an hour,
20 batches a second) was lost when the pod stopped answering SSH for twenty minutes and the
launcher, as it was then written, deleted it; the launcher now asks RunPod's API and waits for a
pod that is still running (`deploy/runpod/pod-run.sh`). The smoke run on MIND-small (one epoch
cut at 500 batches) went through the whole path first, and recommenders' own AUC on its scores,
0.5507, matched this project's evaluator's.
