# Which Story First

In a simulation, a news feed that learned from its own clicks got 55% more of them within a month,
while 86% of its stories stopped reaching anyone. On real data from a video app, the usual test
before a launch picked a version that scored 23% lower on clicks than the best one. This project
measures both problems, tries the usual fixes, and shows what would have caught them.

**See it happen:** https://feed.peterparker.ca

<!-- table:summary -->
| What happened | Result | Why it matters |
| --- | --- | --- |
| Clicks went up | +55%, fourth week against first (95% interval 42 to 67%) | A click report would call this a success |
| Most stories vanished | 14% still shown to anyone, from 99% (95% interval 11 to 16%) | The other 86% are paid for and never seen |
| The usual test picked the wrong version | It scored 23% lower on clicks than the best (20 to 26% at the far ends of the two 95% intervals) | 3 of 4 standard tests chose the same wrong version |
<!-- /table:summary -->

The first two rows come from a simulation of 50,000 readers and the third from real clicks.

**What to do about it.** Beside clicks, report the share of what you publish that at least one
person was shown. Show a small share of items at random, and choose between new versions on those
views only.

**What it does not show.** No real readers were watched. The simulated feed learns only from each
round's clicks, so one that keeps months of history may lose fewer stories.

**For engineers.** The project builds a standard ranking system (a two-tower retriever, an index and
a cross-encoder re-ranker) on 2.6 million labelled news impressions. It then measures what a normal
offline score hides: what thirty rounds of retraining on its own clicks do to a feed, and how far
four offline estimates land from a randomised truth they were sealed before. A published 2019 model,
NRMS, still ranks better than this system.

## Result

All three questions have answers, the feedback loop's from a simulator. `lede report` fills every
table from `manifests/results/`, and a cell with no result is empty.

**Does an offline estimate pick the right ranker? On this data, no.** Five rankers were trained on
KuaiRand's ordinary logs and each one's worth was estimated four ways. The estimates were
committed as a hash, and only then were the randomly shown videos read. On those, plain
popularity is the best of the five. Three of the four estimates put the rankers closer to
backwards than to right, and they put the click rate about 0.4 too high.

<!-- table:sealed-estimators -->
| Estimator | Mean absolute error vs truth | Kendall's tau, estimated vs true ordering | Seal commit | Reveal commit |
| --- | --- | --- | --- | --- |
| Naive (ordinary logs as they are) | 0.429 [0.424, 0.435] | -0.6 [-0.8, -0.6] | 18ca2fb | 6f0f3eb |
| Inverse propensity, clipped | 0.208 [0.196, 0.219] | +0.4 [+0.4, +0.6] | 18ca2fb | 6f0f3eb |
| Self-normalised inverse propensity | 0.437 [0.428, 0.447] | -0.4 [-0.4, -0.4] | 18ca2fb | 6f0f3eb |
| Doubly robust | 0.400 [0.390, 0.409] | -0.4 [-0.4, -0.2] | 18ca2fb | 6f0f3eb |
<!-- /table:sealed-estimators -->

<!-- table:sealed-rankers -->
| Ranker | Truth | Naive | Inverse propensity | Self-normalised | Doubly robust |
| --- | --- | --- | --- | --- | --- |
| Popularity | 0.260 [0.256, 0.265] | 0.547 | 0.489 | 0.580 | 0.566 |
| Matrix factorisation | 0.216 [0.212, 0.220] | 0.663 | 0.435 | 0.678 | 0.635 |
| Two-tower | 0.208 [0.204, 0.212] | 0.669 | 0.359 | 0.647 | 0.616 |
| Two-tower, propensity-weighted | 0.191 [0.187, 0.195] | 0.669 | 0.367 | 0.666 | 0.620 |
| Gradient boosting | 0.201 [0.197, 0.205] | 0.676 | 0.467 | 0.692 | 0.637 |
<!-- /table:sealed-rankers -->

The value is the discount-weighted click rate of a ranker's first ten out of a hundred videos
drawn at random, on the app's main tab; intervals are from resampling people. Inverse
propensity looks better than the rest for a poor reason: its weights add up to well under one,
which pulls every estimate down towards a truth that is lower still. [docs/ope.md](docs/ope.md)
has the reason all four fail, the other metric and the other tabs.

**Does the stack beat simple baselines?** MIND-large, the labelled validation day; 95%
bootstrap intervals over users, paired deltas on identical impressions.

<!-- table:ranking -->
| Ranker | AUC | MRR | nDCG@5 | nDCG@10 | Delta nDCG@10 vs popularity |
| --- | --- | --- | --- | --- | --- |
| Popularity | 0.5385 [0.5377, 0.5393] | 0.2338 [0.2329, 0.2347] | 0.2455 [0.2443, 0.2465] | 0.3079 [0.3068, 0.3089] | baseline |
| Recency-weighted popularity | 0.5493 [0.5484, 0.5501] | 0.2423 [0.2414, 0.2432] | 0.2568 [0.2557, 0.2579] | 0.3198 [0.3187, 0.3208] | +0.0119 [+0.0114, +0.0124] |
| Category prior | 0.6010 [0.6000, 0.6021] | 0.2724 [0.2714, 0.2735] | 0.2929 [0.2917, 0.2941] | 0.3549 [0.3538, 0.3561] | +0.0471 [+0.0460, +0.0481] |
| NRMS (reference model, rerun here) | 0.6821 [0.6811, 0.6830] | 0.3327 [0.3317, 0.3338] | 0.3672 [0.3661, 0.3684] | 0.4325 [0.4315, 0.4336] | +0.1247 [+0.1236, +0.1257] |
| Two-tower retriever | 0.6305 [0.6296, 0.6314] | 0.3008 [0.2999, 0.3017] | 0.3255 [0.3245, 0.3266] | 0.3892 [0.3882, 0.3903] | +0.0814 [+0.0803, +0.0824] |
| Two-tower plus cross-encoder | 0.6589 [0.6580, 0.6599] | 0.3129 [0.3119, 0.3140] | 0.3459 [0.3447, 0.3471] | 0.4093 [0.4082, 0.4105] | +0.1014 [+0.1004, +0.1025] |
<!-- /table:ranking -->

It does, and it loses to the reference. The two stages together beat the best simple baseline and
the two-tower alone (+0.0201 [+0.0191, +0.0210] nDCG@10), but NRMS, a news model published in
2019, is ahead of them by 0.0232 [0.0224, 0.0241].

**Does the first stage find the clicked story at all? Seldom.** The share of a reader's clicks found
among the stories nearest to them, out of all 6,997 shown on the validation day. It is four to six
times chance, and the approximate index loses almost nothing against exact search.

<!-- table:retrieval -->
| Search | Recall@50 | Recall@100 | Recall@200 |
| --- | --- | --- | --- |
| Exact search | 0.040 [0.040, 0.041] | 0.070 [0.069, 0.071] | 0.117 [0.116, 0.118] |
| FAISS HNSW | 0.040 [0.040, 0.041] | 0.070 [0.069, 0.071] | 0.117 [0.116, 0.118] |
| Chance | 0.007 | 0.014 | 0.029 |
<!-- /table:retrieval -->

**What does a hand-written index give up?** GloVe-100, 1,183,514 vectors, each index at the
narrowest search that finds nine in ten of the true ten nearest. One query at a time on one
thread of an AWS m6i.4xlarge (Intel Xeon Platinum 8375C).

<!-- table:index -->
| Index | Build (threads) | Size | Search width | Recall@10 | p50 | p99 |
| --- | --- | --- | --- | --- | --- | --- |
| HNSW from scratch | 246 s (1) | 619 MB | ef 640 | 0.922 [0.920, 0.925] | 1.15 ms | 1.45 ms |
| FAISS HNSW, built on one thread | 266 s (1) | 614 MB | ef 640 | 0.916 [0.913, 0.919] | 1.32 ms | 1.67 ms |
| FAISS HNSW, built on all threads | 29.4 s (16) | 614 MB | ef 640 | 0.916 [0.913, 0.919] | 1.29 ms | 1.64 ms |
| FAISS IVF-PQ, 100 rescored | 70.2 s (16) | 491 MB | 256 lists | 0.936 [0.934, 0.938] | 1.32 ms | 1.58 ms |
| FAISS exact search | 0.2 s (1) | 451 MB | all | 1.000 [1.000, 1.000] | 36.01 ms | 40.12 ms |
<!-- /table:index -->

The same five on this project's own stories: the two-tower's vectors for 104,151 news stories,
searched by 10,000 of the validation day's readers. Exact search is fast enough here not to need
an index.

<!-- table:index-mind -->
| Index | Build (threads) | Size | Search width | Recall@10 | p50 | p99 |
| --- | --- | --- | --- | --- | --- | --- |
| HNSW from scratch | 9.9 s (1) | 66 MB | ef 160 | 0.942 [0.939, 0.945] | 0.20 ms | 0.29 ms |
| FAISS HNSW, built on one thread | 11.2 s (1) | 65 MB | ef 160 | 0.944 [0.941, 0.947] | 0.20 ms | 0.30 ms |
| FAISS HNSW, built on all threads | 1.1 s (16) | 65 MB | ef 160 | 0.944 [0.941, 0.947] | 0.19 ms | 0.29 ms |
| FAISS IVF-PQ, 100 rescored | 4.4 s (16) | 56 MB | 64 lists | 0.969 [0.967, 0.970] | 0.14 ms | 0.17 ms |
| FAISS exact search | 0.0 s (1) | 51 MB | all | 0.999 [0.998, 1.000] | 2.83 ms | 3.27 ms |
<!-- /table:index-mind -->

**Does a feed that learns from its own clicks close in? Yes, but not the way the plan expected.** This is a
simulation fitted to MIND's clicks, not real readers. After thirty rounds of retraining, the model's own
picks covered far fewer of the day's stories, 14 percent against 99 at the start in the central case,
and all readers' lists together covered fewer topics. That held under all nine sets of reader
assumptions, and with every fix tried. The plan expected each reader's own list to shrink to a few
topics; under naive retraining that happened in one of the nine.

- **Five percent random stories** put over nine in ten of the day's stories in front of someone, in all nine.
  The random slots do that alone: the model's own picks were clearly broader in none of them, and
  narrower in two.
- **Never retraining** kept most stories in view but earned 34 to 47 percent fewer clicks, and each
  reader's own list then shrank to under half its topic entropy, in all nine.
- **No fix** clearly made each reader's list more varied, or the model's own picks broader, in all nine.

The table is the central case, with intervals over three seeds; collapse is the first round in which mean
topic entropy per reader is under half its starting value. The simulated reader tells a clicked story
from an unclicked one with an AUC of 0.652 [0.651, 0.653], and its click rate by category is off by 0.7
points on average, on a rate of 4.1 percent. Every variant and exception is in
[docs/simulator.md](docs/simulator.md).

<!-- table:collapse -->
| Condition | Rounds to collapse | Topic entropy, round 0 | Round 30 | Round 30, the model's own ten | Share of stories shown, round 30 | Share in the model's own ten | Clicks, rounds 1 to 30 | Topic entropy against naive, nine reader variants | Stories shown against naive, nine variants | Stories in the model's own ten against naive, nine variants |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Naive retraining | more than 30 | 0.56 [0.55, 0.57] | 0.94 [0.62, 1.26] | 0.94 [0.62, 1.26] | 0.136 [0.110, 0.161] | 0.136 [0.110, 0.161] | 641,019 [634,004, 648,035] | baseline | baseline | baseline |
| Propensity-weighted retraining | more than 30 | 0.56 [0.55, 0.57] | 0.77 [0.75, 0.79] | 0.77 [0.75, 0.79] | 0.176 [0.140, 0.211] | 0.176 [0.140, 0.211] | 664,927 [653,510, 676,345] | no: less in 2, neither in 7 | no: more in 4, less in 1, neither in 4 | no: more in 4, less in 1, neither in 4 |
| Five percent exploration | more than 30 | 0.66 [0.65, 0.66] | 1.07 [0.99, 1.16] | 1.02 [0.93, 1.11] | 0.935 [0.930, 0.939] | 0.155 [0.091, 0.220] | 617,337 [611,276, 623,397] | no: more in 1, neither in 8 | more in all nine | no: less in 2, neither in 7 |
| Weighted and exploration | more than 30 | 0.66 [0.65, 0.66] | 0.65 [0.45, 0.84] | 0.56 [0.35, 0.77] | 0.933 [0.922, 0.944] | 0.131 [0.048, 0.215] | 656,252 [644,772, 667,732] | no: less in 2, neither in 7 | more in all nine | no: more in 2, less in 2, neither in 5 |
| Diversity re-ranker at serving only | more than 30 | 0.70 [0.69, 0.71] | 1.29 [1.14, 1.44] | 1.14 [1.08, 1.20] | 0.117 [0.074, 0.161] | 0.103 [0.060, 0.146] | 579,148 [559,758, 598,538] | no: more in 5, neither in 4 | no: less in 2, neither in 7 | no: less in 2, neither in 7 |
| Never retrained (reference) | 17 | 0.56 [0.55, 0.57] | 0.21 [0.21, 0.21] | 0.21 [0.21, 0.21] | 0.908 [0.902, 0.913] | 0.908 [0.902, 0.913] | 380,843 [378,489, 383,198] | no: less in 8, neither in 1 | more in all nine | more in all nine |
<!-- /table:collapse -->

**What does variety cost?** The re-ranker's list re-ordered with a growing weight on being
different from the stories above it. List diversity is the mean distance between the first ten
stories' sentence vectors.

<!-- table:variety -->
| Variety weight | nDCG@10 | List diversity | Categories in the ten |
| --- | --- | --- | --- |
| 0.0 | 0.4093 [0.4082, 0.4105] | 0.912 [0.912, 0.912] | 5.21 [5.20, 5.22] |
| 0.1 | 0.4087 [0.4077, 0.4099] | 0.915 [0.915, 0.916] | 5.27 [5.26, 5.28] |
| 0.2 | 0.4077 [0.4066, 0.4089] | 0.919 [0.919, 0.920] | 5.34 [5.33, 5.34] |
| 0.3 | 0.4061 [0.4050, 0.4072] | 0.924 [0.924, 0.924] | 5.42 [5.41, 5.43] |
| 0.4 | 0.4032 [0.4021, 0.4044] | 0.930 [0.930, 0.930] | 5.52 [5.51, 5.52] |
| 0.5 | 0.3990 [0.3979, 0.4001] | 0.936 [0.936, 0.936] | 5.63 [5.62, 5.63] |
| 0.6 | 0.3929 [0.3918, 0.3940] | 0.943 [0.943, 0.943] | 5.76 [5.75, 5.77] |
| 0.7 | 0.3839 [0.3827, 0.3850] | 0.950 [0.950, 0.951] | 5.92 [5.91, 5.92] |
| 0.8 | 0.3694 [0.3682, 0.3705] | 0.960 [0.959, 0.960] | 6.10 [6.09, 6.10] |
| 0.9 | 0.3485 [0.3473, 0.3495] | 0.969 [0.968, 0.969] | 6.25 [6.24, 6.26] |
| 1.0 | 0.3271 [0.3259, 0.3282] | 0.972 [0.972, 0.973] | 6.25 [6.24, 6.25] |
<!-- /table:variety -->

**Does this much data need Spark?** One SQL pipeline (reader histories, clicks by category, story
popularity) on both engines, on one AWS m6i.4xlarge (16 vCPUs, 64 GB), timed from process start to
exit. The larger sizes repeat MIND-large with new readers.

<!-- table:engines -->
| MIND-large | Candidate rows | Engine | Median time (range) | Peak memory | Runs |
| --- | --- | --- | --- | --- | --- |
| 1x | 98 million | DuckDB | 17.2 s (16.9 to 17.4) | 1.3 GB | 3 |
| 1x | 98 million | Spark, local mode | 57.8 s (57.3 to 58.7) | 8.7 GB | 3 |
| 4x | 390 million | DuckDB | 22.1 s (22.1 to 22.3) | 4.8 GB | 3 |
| 4x | 390 million | Spark, local mode | 83.7 s (83.3 to 84.7) | 19.6 GB | 3 |
| 16x | 1,561 million | DuckDB | 77.2 s | 12.6 GB | 1 |
| 16x | 1,561 million | Spark, local mode | 262.4 s | 34.1 GB | 1 |
<!-- /table:engines -->

## What this does not do

It does not watch real readers. The feedback-loop result comes from a simulator fitted to
logged clicks, and its reader is a model, so the table above is published with the reader's own
accuracy and with eight other assumptions about how readers behave beside the central one. It
does not run a live feed or an A/B test: the randomised truth was collected by the KuaiRand
authors, on short videos rather than news. It does not redistribute any data: MIND's licence
forbids it, so the repository ships loaders and numbers. It calls no language model. And it
does not claim the standard stack is the answer: the plan names in advance the results that
would say the re-ranker, the correction or the cluster was not worth it.

## How it works

A two-tower retriever written in Keras 3 finds candidates through an index, a cross-encoder
re-orders the short list, and one evaluator scores every ranker on the same impressions with
intervals over users. A second loop retrains a ranker on the clicks its own feed earns in a
calibrated reader simulator, under five conditions and nine reader assumptions, and measures how
the feed's variety changes. A third path estimates rankers offline, seals the estimates in a
commit, and only then lets the randomly exposed logs be read. The design is in
[PLAN.md](PLAN.md); the figures are in [docs/architecture.md](docs/architecture.md), and what was tried and
rejected in [docs/rejected.md](docs/rejected.md).

## Part of a portfolio

One of the projects on [peterparker.ca](https://peterparker.ca), each of which ends in a
measured result a stranger can reproduce from its repository with one command. This one carries
the off-policy conventions of
[Spend It Where It Changes the Outcome](https://github.com/Peter-A-P/intervention-targeting-engine)
and runs its paired comparisons through
[AI Release Gate](https://github.com/Peter-A-P/ai-release-gate).

## How this was built

The design, the methodology and the judgement calls are Peter Parker's. AI coding assistants
were used for implementation. Every number in this repository is reproducible with one command,
and the plan was written before the first line of code so that the result could not be shaped
to fit.
