# Which Story First

A news feed that learns from its own clicks narrows what each reader sees, round after round,
and the usual offline score cannot tell you which ranker will do better live. This project
measures both: how many retraining rounds it takes for a feed to collapse onto a few topics,
and what stops it; how wrong an offline estimate of a ranker is when it is sealed before the
randomised truth is opened; and what relevance a reader gives up for each step of variety.

Every feed, from a news app to a government notice board, makes the same decision for each
reader: which story first. The standard way to build one is a retriever that finds candidates,
an index that makes the search fast, and a re-ranker that orders the short list, judged by an
offline score on logged clicks. This project builds that stack on 15 million logged news
impressions and measures it, then measures the two things the offline score hides: a model
trained on the clicks its own feed produced, which can teach itself to show less and less; and
an offline estimate that rewards whatever the old system already did. The off-policy check is
made on a second dataset where some items were shown at random, so the truth exists, and the
estimates are committed before that truth is read.

## Result

Nothing is measured yet. The plan was written before the first line of code
([PLAN.md](PLAN.md)); these are the tables the build fills, by `lede report`.

**Does the stack beat simple baselines?** MIND-large, the labelled validation day; 95%
bootstrap intervals over users, paired deltas on identical impressions.

| Ranker | AUC | MRR | nDCG@5 | nDCG@10 | Delta nDCG@10 vs popularity |
|---|---|---|---|---|---|
| Popularity | | | | | baseline |
| Recency-weighted popularity | | | | | |
| Category prior | | | | | |
| NRMS (reference model, rerun here) | | | | | |
| Two-tower retriever | | | | | |
| Two-tower plus cross-encoder | | | | | |

**Does an offline estimate pick the right ranker?** KuaiRand. Five rankers trained on the
ordinary logs, their nDCG@10 estimated four ways and committed as a hash before the
randomly exposed logs were read; then the truth on those logs.

| Estimator | Mean absolute error vs truth | Kendall's tau, estimated vs true ordering | Seal commit | Reveal commit |
|---|---|---|---|---|
| Naive (ordinary logs as they are) | | | | |
| Inverse propensity, clipped | | | | |
| Self-normalised inverse propensity | | | | |
| Doubly robust | | | | |

**How fast does a self-trained feed narrow?** A simulator fitted to MIND: rounds until mean
per-reader topic entropy falls below half its starting value, thirty rounds at most, intervals
over seeds; the headline holds only if it holds under all nine reader assumptions.

| Condition | Rounds to collapse | Topic entropy at round 30 | Catalogue coverage at round 30 | Simulated clicks over 30 rounds | Holds in all nine reader variants |
|---|---|---|---|---|---|
| Naive retraining | | | | | |
| Propensity-weighted retraining | | | | | |
| Five percent exploration | | | | | |
| Weighted and exploration | | | | | |
| Diversity re-ranker at serving only | | | | | |

**The price of variety, retrieval recall, the index at a million vectors and DuckDB against
Spark** follow in the same shape, each with its interval and the machine it was measured on.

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
the feed's variety falls. A third path estimates rankers offline, seals the estimates in a
commit, and only then lets the randomly exposed logs be read. The design is in
[PLAN.md](PLAN.md); the figures are in [docs/architecture.md](docs/architecture.md).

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
