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
| torch | 2.15.0 | rented GPU (extra `text`); resolved 2026-11-09 |
| transformers | 5.22.2 | rented GPU (extra `text`); resolved 2026-11-09 |
| tokenizers | 0.23.3 | rented GPU (extra `text`); resolved 2026-11-09 |
| xgboost | 3.4.1 | rented machine (extra `gbdt`) |
| scikit-learn | 1.9.1 | rented machine (extra `gbdt`) |

**Two environments on the GPU.** TensorFlow (extra `tf`, with its `and-cuda` wheels) and
PyTorch (extra `text`) each pin their own CUDA libraries, and on 2026-11-09 they asked for
different majors (CUDA 12 for TensorFlow 2.21, CUDA 13 for torch 2.15). `pyproject.toml` declares
the two extras as conflicting, so `uv.lock` resolves each on its own, and the rented GPU builds
one environment for each (`deploy/runpod/pod-setup.sh`). Nothing passes between them but files:
the sentence vectors and the scores.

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

## The pretrained text models

Both from the Hugging Face hub, each fetched at a pinned commit (`lede/models/textenc.py`), both
Apache-2.0 by their model cards (read 2026-11-09):

| Model | Commit | Used for |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243` | One frozen 384-d vector per story (title and abstract, mean-pooled, normalised): an input to the two-tower's story tower, the distance in the diversity sweep, and in week 4 the simulated reader's similarity |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `233902d2` | The re-ranker's starting point, fine-tuned on the training week |

The diversity measure uses the frozen vectors rather than any ranker's own embedding, so a
ranker cannot look more varied by changing the space it is measured in.

## The two-tower: plain Keras 3

TensorFlow Recommenders is not used (PLAN.md section 2.2: its layers are Keras 2). **Keras
Recommenders (`keras-rs`) is not used either** (decided 2026-11-09): at 0.4.0 it is pre-1.0,
and what it would supply here is one loss, which with the log-frequency correction and the
duplicate mask is about forty lines (`lede/models/twotower.py`) and is held by a test to a
NumPy reference written beside it. A dependency for one layer that may change its interface
before 1.0 costs more than the forty lines.

**The model.** The story tower takes the frozen sentence vector and learned category and
subcategory embeddings through two dense layers to 128 dimensions on the unit sphere; there is
no story id embedding, because many of the validation day's candidates first appear that day. The
user tower runs the story tower over the reader's last 50 history clicks and pools them by
additive attention, with one learned slot that is always present so a reader with no history
still has a vector. The loss is the in-batch sampled softmax: every other clicked story in a
batch of 2,048 is a negative, logits are cosine over a temperature minus the log of the story's
share of training clicks (Yi et al., RecSys 2019), and a story that appears twice in a batch is
not its own negative. Adam at 1e-3.

**What is chosen, and where** (`lede/models/run_twotower.py`). Four configurations, temperature
0.05 or 0.1 with or without the log-frequency correction, each trained with seed 0 on the
training week's days before its last, for up to five epochs, with the last day scored after
each epoch. The configuration and epoch count with the highest mean nDCG@10 on that day are
chosen, and only then is the validation day read: the chosen configuration is trained on the
whole week with seeds 0, 1 and 2 and each is scored there once. If the run without the
correction wins on the tuning day, it is used and this section says so; the plan's design is
the correction, and the tuning day is allowed to overrule it. Seed 0 is named in advance as the
one the retrieval table, the index benchmark and the gate use. The two-tower uses only MIND's
history column for the reader, as NRMS does, so the two are compared on the same information.

**What the tuning day chose** (2026-12-25, RTX A6000, `twotower-tuning-mind-large.json`). The plan's
correction lost, so the two-tower runs without it. Best epoch of each on the tuning day:

| Configuration | Best epoch | nDCG@10 |
|---|---|---|
| Temperature 0.05, corrected | 1 | 0.3172 |
| Temperature 0.1, corrected | 1 | 0.3123 |
| Temperature 0.05, not corrected | 4 | 0.3766 |
| **Temperature 0.1, not corrected** | **4** | **0.3801** |

These are means over one day with one seed, used to choose, so they carry no interval. The gap is
large, and both corrected runs got worse after their first epoch. MIND-small chose the same
configuration.

**The choice was made on ranking, not on retrieval.** nDCG inside an impression asks which of the
stories already on the page was clicked. Recall over the pool asks which of the whole day's stories was,
and there popularity matters more. Without the correction a popular story is pushed down as a frequent
negative, so the choice may have cost recall. `lede train twotower --stage recall` compares all four on the
tuning day's pool, beside popularity and chance. It was added after the validation-day recall was
read, and it changes no choice.

**It cost nothing: the chosen configuration also has the best recall** (2026-12-26, one seed, 9,107 stories,
`twotower-tuning-recall-mind-large.json`). So the low recall on the validation day is not the price of this choice.

| Configuration | Recall@50 | Recall@100 | Recall@200 |
|---|---|---|---|
| Temperature 0.05, corrected | 0.031 [0.030, 0.031] | 0.056 [0.055, 0.056] | 0.098 [0.097, 0.098] |
| Temperature 0.1, corrected | 0.034 [0.033, 0.034] | 0.061 [0.061, 0.062] | 0.104 [0.104, 0.105] |
| Temperature 0.05, not corrected | 0.057 [0.056, 0.057] | 0.091 [0.090, 0.091] | 0.140 [0.139, 0.141] |
| **Temperature 0.1, not corrected (chosen)** | 0.060 [0.060, 0.061] | 0.095 [0.094, 0.096] | 0.146 [0.145, 0.147] |
| Popularity | 0.012 [0.011, 0.012] | 0.023 [0.022, 0.023] | 0.053 [0.052, 0.054] |
| Chance | 0.005 | 0.011 | 0.022 |

## The re-ranker: a fine-tuned cross-encoder

`lede/models/crossenc.py`. Each pair is `[CLS] history [SEP] candidate [SEP]` in the order the
model was trained on (query, then passage): the titles of the reader's last five history clicks,
newest first, then "category, subcategory: title" for the candidate, cut to 128 word pieces from
the history's end. It is trained as NRMS is: each click of the training week with four unclicked
stories from its own impression, a softmax over the five. One pass over a seeded sample of one
million clicks, AdamW at 2e-5, linear schedule with 5 percent warm-up, bf16. All of these are
fixed before the run; nothing is chosen on the tuning day or the validation day, and it is
scored on every validation-day candidate once.

Within an impression the candidates are the impression's own, so the re-ranker re-orders all of
them; finding candidates in the whole day's pool is the two-tower's job and has its own table
(retrieval recall, below). The ranking table's "two-tower plus re-ranker" row is the re-ranker's
order over the impression.

**The re-ranker's scores were rounded, found 2026-12-25.** The first MIND-large run scored with the
model's last layer in bf16, which keeps about three significant digits. Its 14,085,557 scores took 3,439
different values, and 24 percent of candidates tied with another in their impression (77 percent on
MIND-small). A tie is broken by a fixed order that knows nothing of the story, so the run's ranking
and variety tables were not published. The encoder still runs in bf16; the last layer now runs in 32 bits
when scoring, and a test fails if scores collapse again. Training is unchanged, nothing was chosen on
the first run's numbers, and the rerun uses the same seed. The model is now saved.

**The rerun** (same day, RTX 3090, `crossenc-run-mind-large.json`): 8,603,967 different scores and 0.003
percent of candidates tied. nDCG@10 is 0.4093, against 0.4081 rounded, so the rounding cost about a tenth
of a point on MIND-large. It scored 14,085,557 pairs at about 12,000 a second.

**Against NRMS the stack loses**: nDCG@10 is 0.0232 [0.0224, 0.0241] lower for the re-ranker and 0.0433
[0.0424, 0.0442] lower for the two-tower, paired over the same impressions (`ranking-mind-large.json`). NRMS reads
the reader's last fifty clicks through a model trained on it; the re-ranker reads five titles and saw one
million clicks in one pass. Neither was tuned further to close the gap, which would have been tuning on
the validation day.

## Retrieval recall and the index

`lede/eval/retrieval.py`. The pool is every story shown in any impression on the validation day.
For each impression, recall@k is the share of its clicks among the reader's k nearest pool
stories by cosine, from the two-tower's seed 0. Exact search ranks the whole pool; FAISS
`IndexHNSWFlat` (M 32, efConstruction 200, efSearch 256, inner product on unit vectors) returns
its approximate 200, and the recall it loses is the paired difference, with intervals over users.

**Run 2026-12-25** (`retrieval-mind-large.json`): 6,997 stories, 255,990 readers, 574,845 clicks.
Exact recall is 0.040, 0.070 and 0.117 at 50, 100 and 200, against 0.007, 0.014 and 0.029 for a random
draw. The index's recall differs from exact search's by at most 0.0002 at any depth. So the index is not
the weak part; the two-tower is.

## The price of variety

`lede/rerank/mmr.py`, `lede/rerank/sweep.py`. The re-ranker's list re-ordered by maximal
marginal relevance at weights 0, 0.1, ..., 1: relevance is the re-ranker's score min-max scaled
within the impression, similarity is the cosine of the frozen sentence vectors, the first place
always goes to the most relevant story, and the first ten places are filled greedily. At each
weight: nDCG@10, intra-list diversity at 10 (mean pairwise cosine distance), category coverage
at 10, and nDCG@10's paired change from weight 0, all with intervals over users. The frontier is
reported; no point on it is chosen.

**What it costs** (2026-12-25, `variety-mind-large.json`). See the README's table. Variety is cheap at first
and dear at the end: the paired loss of nDCG@10 is 0.0032 [0.0030, 0.0035] at weight 0.3 and 0.0822 [0.0815, 0.0829] at weight 1. The
list is varied to begin with, 5.2 categories in the first ten, so there is little room above it.

## The gate's comparisons

`lede rank table` writes, beside the ranking table, a spec and two side files per comparison
in the shape 03's adapter reads (two-tower against popularity, re-ranker against two-tower),
with delta 1 point, fixed before either side ran. The gate decides on one boolean per item, so
each impression's outcome is whether a clicked story is in the first five. Its bootstrap is over
impressions, not readers, so its interval is narrower than the table's; the table's paired
deltas over users are the numbers to read, and the gate's record is the decision on file.

**Two-tower against popularity: pass** (2026-12-25, `gate/ledger.jsonl`, record `ca21513c`). A clicked
story is in the first five for 53.5 percent of impressions against 42.8, a difference of +10.7 points
[+10.5, +10.9] over 376,471 impressions, seed 0.

**Re-ranker against two-tower: pass** (2026-12-26, record `92dc7a54`). 57.1 percent against 53.5, a difference
of +3.6 points [+3.5, +3.8] over the same impressions.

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
