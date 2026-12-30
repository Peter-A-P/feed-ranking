# Plan: Which Story First (working title)

**Written:** 2026-11-07. **Status:** approved 2026-11-07; weeks 1 to 4 measured by 2026-12-26, the rejected approach written and the site drafted the same day; published with `v0.1.0` on 2026-12-29. **Build:** four weeks of
evenings and weekends plus one of slack, starting when this plan is approved, alongside the
serving project; the weeks in section 6 are relative, not
dated. **Package:** `lede`. **Repository:** `feed-ranking`.
**Fed by:** 01 (the off-policy machinery: inverse propensity weighting, the doubly robust
estimator, the propensity diagnostic, and the habit of checking an estimate against a
randomised truth), 03 (the gate runs the paired comparisons between rankers with intervals
from 02), 14 (a live ranking problem with hand-labelled relevance, used only as an optional
demonstration). **Feeds:** the bandit project (a feed simulator it can use as an environment),
the serving project (a two-tower retriever and an index to put behind an autoscaler), 14 (a
re-ranker it could trial as a challenger).

This is the portfolio's first project that ranks a list for a person. It builds the standard
stack (a two-tower retriever, an approximate-nearest-neighbour index, a cross-encoder
re-ranker), then asks the two questions most recommender work skips: whether an offline
estimate of a ranker, made before the truth is seen, picks the right ranker, and what happens
to a reader's feed when the model keeps learning from the clicks its own feed produced.

---

## 1. What this produces

A news feed that learns from its own clicks narrows what each reader sees, round after round,
and the usual offline score cannot tell you which ranker will do better live. This project
measures both: how many retraining rounds it takes for a feed to collapse onto a few topics,
and what stops it; how wrong an offline estimate of a ranker is when it is sealed before the
randomised truth is opened; and what relevance a reader gives up for each step of variety. Built
on a standard two-tower and re-ranker stack over 15 million logged impressions, with the index
and the data pipeline measured as well.

The numbers a stranger can check:

| Number | What it shows |
|---|---|
| AUC, MRR, nDCG@5 and nDCG@10 per ranker on the MIND-large validation day (popularity, recency-weighted popularity, a category prior, the NRMS reference model, the two-tower retriever, the two-tower plus cross-encoder re-ranker), 95% bootstrap intervals over users, paired deltas on identical impressions | Whether the stack earns its place over simple baselines, on the benchmark everyone else reports, with a reference model rerun here as the sanity anchor |
| Retrieval recall@50, @100 and @200 of the two-tower over the day's whole candidate pool, exact search against the index, with the recall the index loses | Whether the first stage finds the clicked story at all, and what approximate search costs in recall |
| The sealed prediction: for each ranker trained on KuaiRand's ordinary logs, its offline metric estimated four ways (naive, inverse propensity, self-normalised, doubly robust) and committed as a hash before the randomised-exposure logs are read; then the true metric on the randomised logs. Absolute error per estimator with intervals, and Kendall's tau between each estimator's ordering of the rankers and the true ordering | Whether offline evaluation on biased logs picks the right ranker, and which correction earns its keep, against ground truth nobody could tune to |
| Rounds to collapse: in a reader simulator fitted to MIND, the number of retraining rounds until the mean per-reader topic entropy of the feed falls below half its starting value, under five conditions (naive retraining, propensity-weighted retraining, five percent exploration, both, a diversity re-ranker at serving only), with intervals over seeds, and the clicks each condition earns | How fast a self-trained feed narrows, which fix slows it, and what each fix costs in clicks |
| The same table under nine reader assumptions (three position-bias strengths by three rates at which readers' own interests drift toward what they click, including zero) | Whether the collapse comes from the ranker or from the simulated reader: a claim is in the headline only if it holds under all nine |
| The price of variety: nDCG@10 against intra-list diversity and category coverage along a sweep of the re-ranker's diversity weight, with intervals | What relevance each step of variety costs, as a frontier a product owner can pick a point on |
| Index build time, memory, recall@10 and single-query p50 and p99 at 1.18 million vectors (the public GloVe-100 benchmark set) and at MIND's 161,013 story embeddings, for HNSW written from scratch, FAISS HNSW, FAISS IVF-PQ and exact search, on one named machine | What a million-item lookup costs, and whether the from-scratch index is correct, measured against the libraries everyone uses |
| The feature pipeline in DuckDB against PySpark (and BigQuery as a third column if time allows): wall time and peak memory at one, four and sixteen times MIND-large, with an output-parity check | Whether this data needs a cluster, as a measured table rather than a résumé line |

## 2. Design decisions

### 2.1 Two datasets, each carrying the claim it can carry

Checked on 2026-11-07 (section 3 records what was checked and what was not):

- **MIND (Microsoft News Dataset), large version.** About 15.8 million impressions from 1
  million users over 161,013 stories, six weeks of October and November 2019 (figures from the
  dataset paper, confirmed against the files in week 1). It carries the ranking table, the
  retrieval and index numbers, the price of variety and the reader simulator. **Two things it
  cannot carry, both confirmed in its own documentation**: the stories in an impression are
  shuffled, so the file holds no display position; and the sixth week, the test set, is
  unlabelled (labels were scored only through the 2020 competition). There are no logging
  propensities. So no off-policy estimate is computed on MIND at all, and the headline split is
  the labelled validation day, with a validation slice carved from the end of the training week
  for every choice made before it.
- **KuaiRand (Kuaishou, CIKM 2022), the Pure version.** 27,285 users and 7,583 short videos
  with about 1.4 million ordinary logged interactions and about 1.2 million interactions with
  videos **inserted into the feed at random** (figures from the paper, confirmed in week 1). The
  random insertions are the ground truth an off-policy estimate is checked against: a ranker's
  metric on randomly exposed items is unbiased by the logging policy. It carries the sealed
  prediction and nothing else.

The off-policy claim moved from MIND to KuaiRand because of the check above; the original idea
of "off-policy estimates on MIND, corrected for position bias" cannot be done honestly on a
file that holds neither positions nor propensities.

### 2.2 The stack is standard on purpose

Retrieval is a two-tower model (a user tower over the click history, a story tower over title,
abstract and category) trained with an in-batch sampled softmax and a log-frequency correction,
in **Keras 3 on the TensorFlow backend**. (Changed 2026-12-25: the tuning day chose the loss without
the correction, nDCG@10 0.380 against 0.317 for the best corrected run, by the rule fixed before
any run; `docs/models.md` has all four configurations.) Candidates come from an index over the story tower's
embeddings. Re-ranking is a cross-encoder (a small pretrained text encoder over the user's
recent history titles and the candidate) fine-tuned on the training week. The NRMS reference
model from Microsoft's recommenders repository is rerun here as the anchor: if it does not land
near its published validation numbers, the evaluator is wrong, and nothing else is reported
until it does. (Found 2026-11-07: `recommenders` 1.2.1 requires TensorFlow below 2.16, which is
Keras 2, so the NRMS run uses its own pinned environment and writes scores in the common format
for the one evaluator; see `docs/models.md`.) Nothing here is a new architecture; the point is the measurement around it.

TensorFlow Recommenders is not used. Its layers are written for Keras 2 and run under Keras 3
only through the legacy shim (`TF_USE_LEGACY_KERAS=1`), which forum reports say still fails in
its retrieval module. The two-tower is written in plain Keras 3 layers (the sampled softmax with
its correction is about forty lines); Keras Recommenders (`keras-rs`) is used only if its
retrieval layer is stable at the pinned version, and the choice is recorded in
`docs/models.md`. TensorFlow has had no native Windows GPU support since 2.10, so every
TensorFlow run is on Linux (WSL2 or a rented machine); the laptop writes code and runs unit
tests on CPU.

### 2.3 The sealed prediction is sealed in code, not in a promise

The sequence is enforced, as 09 sealed its regime schedule:

1. Train five rankers on KuaiRand's ordinary logs only (popularity, a matrix factorisation, the
   two-tower, the two-tower trained with inverse propensity weights, a gradient-boosted ranker
   on user and item features).
2. For each, estimate its metric (a discounted top-ten click rate, `dcg10`, and click-through at
   the top, `top100`; changed 2026-12-25, see below) from the ordinary logs:
   naive (the held-out ordinary logs as they are), inverse propensity (propensities estimated
   from exposure frequency by item and user activity, clipped, with the clipping reported),
   self-normalised inverse propensity, and doubly robust (a reward model fitted on the ordinary
   logs). 01's propensity diagnostic is run first and printed.
3. Write the twenty estimates to `sealed/estimates.json` and commit its SHA-256 in
   `sealed/SEALED` with the git commit time as the public timestamp.
4. Only then does the random-exposure loader run: `lede data random` refuses unless
   `sealed/SEALED` exists in the committed history and the file it names hashes to the
   committed value. The truth is computed, the estimates file is committed in full, and the
   error table is written.

**The metric is not nDCG@10 (changed 2026-12-25, before any estimate was made).** nDCG divides
each list's DCG by that list's own ideal, which is not a sum over person and video pairs, so
inverse propensity weighting has no unbiased form of it, and it moves with the length of the list,
which differs between a person's ordinary and random rows. `dcg10` keeps nDCG's discount and its
cut at ten as the value of a policy: draw 100 videos evenly from the catalogue, let the ranker
order them, take the discount-weighted click rate of its first ten. `top100` is the click rate of
a video drawn from the ranker's first 100 of 7,583. Every person counts equally. The headline is
`dcg10` on tab 1 of the app, the largest, because click rates run from 2 to 99 percent by tab; the
same estimates over all tabs are sealed beside it. Weights are clipped at the square root of the
number of rows. `lede/eval/policy.py` has the definitions.

A reader can check the order from the history. The loader cannot stop a person from opening the
file by hand; the commit order is the evidence, and the README says exactly that.

### 2.4 The feedback loop, and the honesty problem it carries

The simulator is the most interesting part of this project and the most open to the objection
"the simulator produced the collapse". It is designed against that objection:

- **The simulated reader is a different model from the ranker.** A gradient-boosted click
  model over hand features and similarity from a frozen sentence encoder, fitted on the
  training week's days before its last and calibrated on the last (isotonic) so its click
  probabilities match the logged rates. (Changed 2026-12-25, before the first fit, from "fitted on
  all of MIND's training clicks": calibrating on the clicks it was fitted to would flatter it.) Its held-out AUC on the validation day and its calibration error by category are
  published, so a reader can see how good a stand-in it is.
- **Examination falls with rank** by a position-based model, examination at rank r equal to
  r to the power minus eta, with eta at 0.5, 1 and 1.5.
- **Readers' interests may drift toward what they click**, at a rate alpha of 0, 0.05 or 0.2.
  Alpha of zero is the case that matters: readers who never change. If the feed collapses with
  fixed readers, the ranker's learning caused it, not simulated human habit.
- **The loop:** each round, the ranker shows each of 50,000 sampled readers the top ten from
  that day's real candidate stories; the simulated reader clicks; the ranker is retrained on
  the clicks it collected (warm-started from round zero, which is trained on the logged data).
  Thirty rounds, three seeds. Settled 2026-12-25, before the first run: each round trains on from the
  last on that round's lists alone; the seven labelled days are taken in order and start again; a
  story a reader has read is not offered to them again; the seeds draw the readers, the clicks, the
  random slots and the training order, and share one round-zero model. Added after a four-round trial
  and before the grid: a sixth feed that never retrains, as the reference that separates retraining from
  the day's news.
- **Five conditions:** naive retraining; retraining weighted by the known examination
  propensities; five percent of slots filled at random; both; and a diversity re-ranker (MMR)
  applied at serving only, with the model trained naively underneath. The last is there to test
  whether a serving-time fix hides the narrowing in the shown list while the model's own
  preferences keep narrowing (measured on the model's top ten before the re-ranker).
- **Measured each round:** mean per-reader topic entropy of the shown list over MIND's
  categories and subcategories, catalogue coverage, the Gini coefficient of exposure across
  stories, and the simulated clicks. Collapse is the round at which mean entropy falls below
  half its round-zero value; a condition that never gets there in thirty rounds is reported as
  more than thirty, not extrapolated.
- **The rule for the headline:** a statement about which condition collapses faster goes in the
  README only if it holds in all nine reader variants; the full grid is in
  `docs/simulator.md`, and any variant where it fails is named under the table.
- **What came back (2026-12-26).** The opening sentence of section 1 was wrong for this simulator: a
  reader's own list did not narrow under retraining in most variants. The narrowing is across readers, in the
  share of the day's stories the model chooses, in all nine and under every condition. The model's own share is
  therefore reported beside the share shown, which random slots fill by themselves. The definition of
  collapse is as it was.

### 2.5 The price of variety is a frontier, not a setting

The re-ranker's output is re-ordered by maximal marginal relevance with a diversity weight
swept from zero to one in eleven steps. At each step: nDCG@10 on the validation day, intra-list
diversity (mean pairwise cosine distance of the story embeddings in the list) and category
coverage, all with intervals. The frontier is the deliverable; the project does not pick a
point on it.

### 2.6 The index is measured on a public set and on its own data

A million items is the scale an index question is asked at, and MIND has 161,013. Rather than
inflate MIND with synthetic vectors, the million-item number uses GloVe-100 from the public
ann-benchmarks suite (1,183,514 vectors, 10,000 queries with exact neighbours supplied), so a
stranger can set the result beside the published ann-benchmarks plots; MIND's story embeddings
are the in-domain point (104,151 of them: the two labelled files' stories; the 161,013 above also counts
the unlabelled test week's, which nothing here loads, corrected 2026-12-25). HNSW is written from scratch (NumPy with Numba for the inner loops,
about 300 lines) and checked against FAISS's HNSW at the same parameters. The expectation is
written in advance: the from-scratch build is several times slower and the recall at matched
parameters is within a point. Every timing is from one named rented machine, never the
laptop, with the CPU model, core count and library versions printed in the table.

### 2.7 Spark is measured, not assumed

The feature pipeline (user histories, click counts by category, time-decayed popularity per
story, the training pairs) is written once as SQL and run in DuckDB and in PySpark local mode on
the same rented machine, at one, four and sixteen times MIND-large (the impressions replicated
with shifted user identifiers). Wall time, peak memory and a parity check that the outputs hash
to the same value. The expected result is written in advance: DuckDB wins at every size on one
machine. If so, the README says the data never needed a cluster and names the size at which it
would. BigQuery is a third column if time allows (within its free tier of 1 TiB of query and
10 GiB of storage a month, with `maximum_bytes_billed` set on every query). Spark never runs on
the laptop: it needs Java and Hadoop shims on Windows, and the repository lives under OneDrive.

### 2.8 The demo shows the loop, and models nothing live

feed.peterparker.ca is a static site on Azure Static Web Apps, the 01, 08, 16 and 17
pattern: the collapse curves per condition, with a slider through the rounds showing one
synthetic reader's feed narrowing or not; the price-of-variety frontier; the sealed-against-true
chart. (Changed 2026-12-26: the slider shows the share of the day's stories the model still picks, as
squares, and not one reader's feed. The runs kept each round's averages and no single reader's list, and
the narrowing they found is across readers. Changed again 2026-12-29: the page is written for
readers with no background in ranking. It opens with the loop as a story, adds a made-up worked example and a
"which would you launch?" question on the sealed estimates, and folds the estimators, the index and the
reader settings under the technical notes, because the first version could be followed only by specialists. The first screen leads with the consequence for
a business and what to do about it, and each result says what it means in practice.) Nothing is modelled in the browser. MIND's licence does not allow redistribution, so the
site shows story categories and counts from the simulator, never MIND's titles or text.

### 2.9 Out of scope, on purpose

- New recommender architectures, large language models as rankers, generative retrieval.
- Any language-model call. No model vendor is in the plan.
- A production feed, accounts or real readers. The 14 demonstration (section 5) is offline on
  14's own labels and labelled as a demonstration.
- Online A/B testing. The randomised truth is KuaiRand's, collected by its authors.
- Fairness to content providers beyond the exposure Gini, which is reported but not optimised.
- Airflow. A retrain DAG has nothing to schedule in a benchmark; it is deferred to the day
  the ranker runs daily behind 14 (section 12).

## 3. Data

| Source | Size | What it gives | Access and terms |
|---|---|---|---|
| MIND-large (Wu et al., ACL 2020; Microsoft; linked from msnews.github.io to a gated Hugging Face repository, `yjw1029/MIND`, since the Azure Open Datasets blob container `mind201910small` refuses public access, found 2026-11-07) | About 15.8 million impressions, 1 million users, 161,013 stories with title, abstract, category, subcategory and entities; train is the fifth week, validation its last day, test the sixth week | The ranking table, retrieval, the index's in-domain point, the price of variety, the reader simulator | Microsoft Research License Terms: free for non-commercial research, accepted before download; no redistribution; article bodies are not included. Checked 2026-11-07: the Azure Open Datasets page still lists the container, but every file in it answers 409 ("Public access is not permitted on this storage account"); the download is the Hugging Face repository msnews.github.io now links, gated behind accepting the terms and a Hugging Face token. **The impression order is shuffled (no display position) and the test week is unlabelled**, both from the dataset's own documentation, checked 2026-11-07. Terms quoted in `docs/data.md` before the first fetch; numbers and code published, never the data |
| MIND-small | 50,000 users, the same structure | Development and unit-scale runs only; no headline number | As above |
| KuaiRand-Pure (Gao et al., CIKM 2022; Zenodo record 10439422, GitHub `chongminggao/KuaiRand`) | 27,285 users, 7,583 videos, about 1.4 million ordinary interactions and about 1.2 million randomly exposed ones; 184 MB of logs | The sealed prediction against randomised truth | Licence stated twice and differently, both checked 2026-11-07: the GitHub repository says CC BY-SA 4.0, the Zenodo record CC BY 4.0. Both permit research use and published results with attribution; ShareAlike binds only redistributed derivatives, and nothing here redistributes the data. Quoted in `docs/data.md`; the stricter one is followed |
| GloVe-100-angular from ann-benchmarks | 1,183,514 vectors of 100 dimensions, 10,000 queries with exact neighbours | The million-item index benchmark, comparable with the published plots | GloVe is released under the Open Data Commons Public Domain Dedication and License (confirmed 2026-11-07 and quoted in `docs/data.md`; ann-benchmarks builds the set from the GloVe Twitter vectors and serves it over plain http, so its SHA-256 is recorded on first fetch) |
| Open Bandit Dataset (ZOZO, 2020) | About 26 million rounds, 80 items, three positions, uniform-random and Thompson-sampling policies | **Fallback only**, if KuaiRand fails a check in week 1: it holds positions and a uniform-random policy, so the sealed prediction can run on it | CC BY 4.0 (the paper's statement, checked 2026-11-07). It is the bandit project's main dataset, so using it here is coordinated rather than duplicated |

**Rejected on 2026-11-07:** Yahoo! R6 and R3 (Webscope), because Webscope is limited to
faculty and university researchers who sign its data-sharing agreement, which Peter is not;
Baidu-ULTR, because no licence was found on any of its pages, it is search rather than a feed,
and at 1.2 billion sessions it is out of scale for this project; Coat, too small (290 users) for
an estimator comparison with useful intervals.

Nothing raw is committed; loaders verify recorded checksums and write `data/` with a manifest.
The data directory is configurable and defaults outside OneDrive on Windows. MIND is fetched on
the rented machine, not through the laptop's network, which inspects TLS. The licence
acceptance for MIND is a step the reader takes (on the Hugging Face dataset page, with a token in
`HF_TOKEN`), and the README says so in one line.

## 4. Methods and architecture

See `docs/architecture.md` for the figures. The package:

```
lede/
  data/        fetch.py (MIND, KuaiRand, GloVe-100, OBD fallback; checksums), mind.py, kuairand.py,
               glove.py, manifest.py, splits.py (MIND: train week with a carved validation slice, the
               validation day as test; KuaiRand: ordinary logs split by time, random exposure held
               apart), leakage.py (the build-time test), random.py (the sealed loader)
  features/    pipeline.sql (one definition), duck.py, spark.py, bq.py, parity.py (outputs hash equal)
  models/      baselines.py (popularity, recency, category prior), twotower.py (Keras 3, TensorFlow
               backend; sampled softmax with log-frequency correction), crossenc.py (the re-ranker),
               nrms.py (the reference run), mf.py and gbdt.py (KuaiRand rankers), export.py
  index/       hnsw.py (from scratch, NumPy and Numba), faiss_.py (HNSW, IVF-PQ, flat), bench.py
               (build time, memory, recall@10, p50 and p99 per query, machine printed)
  eval/        metrics.py (AUC, MRR, nDCG@k, recall@k; bootstrap over users; paired deltas that
               refuse mismatched impressions), diversity.py (intra-list diversity, coverage, Gini,
               entropy), ope.py (naive, IPS with clipping, SNIPS, DR; 01's propensity diagnostic),
               sealed.py (hash, commit check, the error table, Kendall's tau)
  sim/         reader.py (the calibrated click model, examination by rank, interest drift),
               loop.py (rounds, retraining, checkpoint per round), conditions.py (the five),
               collapse.py (rounds to collapse, the sensitivity grid)
  rerank/      mmr.py (the diversity sweep)
  gate/        eval specs and outcome files for the 03 gate
  report/      tables, the collapse curves, the frontier, the sealed chart, the site's JSON
  site/        the static explorer, built by lede site
  cli.py       lede data fetch | split | features <engine> | train <model> | score | eval | index bench |
               ope estimate | ope seal | data random | ope reveal | sim run | sim grid | rerank sweep |
               gate | report | site
tests/         see below
docs/          architecture.md, data.md (licences quoted, counts), models.md (versions, the Keras choice),
               simulator.md (the reader, the grid, every variant), index.md, engines.md, rejected.md
```

### Tests that matter

- **Leakage:** no click from the validation day in any training table or user history; every
  user history ends before the impression it is paired with. Written in week 1 before the first
  model.
- **The sealed loader refuses** without a committed `SEALED` file, and refuses when the
  estimates file's hash does not match it.
- **Metric arithmetic** against hand-computed AUC, MRR and nDCG on a five-impression fixture,
  including ties and impressions with no click (which MIND's official scorer skips; the
  evaluator matches it and the test says so).
- **The off-policy estimators** on a synthetic logged bandit with known propensities and a known
  true value: IPS and DR unbiased within tolerance over many seeds; SNIPS biased but lower
  variance, as theory says.
- **The simulator's reader** reproduces the logged click rate by category within its stated
  calibration error, and with alpha zero a reader's interest vector never changes.
- **The from-scratch HNSW** returns the exact neighbours on a 2,000-vector set at a high search
  width, and its recall rises with the search width.
- **Engine parity:** DuckDB and Spark outputs hash equal on MIND-small.
- **Bootstrap grouping** resamples users, never impressions of one user apart.

## 5. Interfaces with the rest of the portfolio

| Project | What crosses the line |
|---|---|
| 01 | The off-policy conventions: IPS with stated clipping, the doubly robust estimator, the propensity diagnostic printed before any weighted number, and checking an estimate against randomised truth (01 did it with designed experiments; this does it with random exposure) |
| 03 | The gate's `outcomes_file` adapter: one spec per comparison (two-tower against popularity, re-ranker against two-tower), paired on identical impressions with a stated delta, the ledger record in this repository |
| 02 | Interval and paired-delta conventions, through 03 |
| 14 | Optional, a demonstration only: the cross-encoder scores 14's hand-labelled week of candidate stories per audience, and its precision at K is set beside 14's own ranker on the same labels. Audiences are not readers and there are no clicks, so it is labelled a pipeline demonstration, not a result, and it is not in the definition of done |
| The bandit project | The feed simulator (`lede.sim`) as an environment with known examination propensities; if KuaiRand fails its check, the Open Bandit Dataset loader is shared rather than written twice |
| The serving project | The two-tower's story and user towers exported, and the index with its build parameters, as a second kind of model to serve |
| 04 | Not in the plan. No model vendor is called |

## 6. Week by week

Relative weeks of evenings and weekends, in order; the build starts when the plan is approved.

| Week | Built | Done when |
|---|---|---|
| 1 | Licences quoted in `docs/data.md` (MIND accepted, KuaiRand's two statements, GloVe's); a rented CPU machine with a watchdog that stops it when idle; loaders with checksums for MIND-large and small, KuaiRand-Pure and GloVe-100, counts checked against the papers; splits and **the leakage test, before the first model**; the evaluator matched against MIND's official scorer on MIND-small; baselines; the feature pipeline in DuckDB; NRMS reference run started | Baselines with intervals on the MIND-large validation day; the evaluator agrees with the official scorer to the fourth decimal |
| 2 | The two-tower in Keras 3 on a rented GPU, three seeds; retrieval recall exact and through FAISS; the cross-encoder re-ranker; NRMS lands near its published numbers or the evaluator is fixed; the 03 gate's paired comparisons; the diversity sweep | The ranking table, the retrieval table and the price-of-variety frontier in the README with intervals |
| 3 | KuaiRand rankers; the four estimators with the propensity diagnostic; **the seal committed**; then the random-exposure truth, the error table and Kendall's tau; the index benchmark: from-scratch HNSW checked against FAISS on 2,000 vectors, then MIND's embeddings and GloVe-100 at 1.18 million on one named machine | The sealed table and the index table filled; the seal visibly earlier than the reveal in the history |
| 4 | The reader model fitted and calibrated, its AUC and calibration error published; the loop on a rented CPU machine, five conditions, three seeds, the centre variant first, then the nine-variant grid; the collapse table and curves; Spark and DuckDB at one, four and sixteen times, with parity | The collapse table with intervals and the sensitivity grid; the engines table |
| 5 (slack and ship) | `docs/rejected.md`; `docs/simulator.md`; the static site; README tables from `lede report`; `v0.1.0`; repository public; the status flip logged on peterparker.ca | Every number in section 1 in the README with its interval; the site live |

First to drop if behind: the BigQuery column, then the 14 demonstration, then the sixteen-times
engine point, then the from-scratch HNSW at 1.18 million (it stays at MIND's 161,013), then
the third seed on the eight off-centre reader variants. None is in the definition of done. Not
droppable: the ranking table with NRMS as anchor, the sealed prediction against randomised
truth, the collapse table with all nine reader variants at two seeds or more, the price of
variety, the index table at 1.18 million with FAISS, and DuckDB against Spark at one times.

## 7. Cost

Prices as of 2026-11-07, from what 15, 16 and 17 recorded: RunPod RTX 3090 and 4090 class at
US$0.27 to 0.50 an hour (17, 2026-10-31); AWS m6a.8xlarge spot at about US$0.50 an hour (15,
2026-10-17), so the m6a.4xlarge this needs at about US$0.25 (read again 2026-11-07 in
ca-central-1: m8i-flex.4xlarge US$0.26 to 0.30, m6a.4xlarge US$0.29 to 0.35, so about US$2 more
over the 40 CPU hours, inside the reserve; `deploy/aws/provision.sh` launches m8i-flex.4xlarge
under a US$0.36 cap, after the m6a pool was interrupted twice in an hour on 2026-11-08, and
every timing names the type); BigQuery free to 1 TiB of query and
10 GiB of storage a month, US$6.25 a TiB after (checked 2026-11-07). No model vendor is called.
The site is on the Azure Static Web Apps free tier. CA$ at 1.35.

| Item | Basis | US$ | CA$ |
|---|---|---:|---:|
| Two-tower training | Four configurations by three seeds on MIND-large, about 35 minutes a run on the 24 GB class: about 7 GPU hours | 3 | 4 |
| NRMS reference run | One run, about 2 GPU hours (measured 2026-11-09: 10.9, on a Secure Cloud RTX A5000 at US$0.27 an hour, so about US$2.9, after a first attempt on a community RTX 3090 was lost; the extra US$2 comes out of the GPU development line) | 1 | 1 |
| Cross-encoder | Fine-tune on the training week and score every validation candidate (about 14 million pairs): about 6 GPU hours | 2 | 3 |
| Embeddings and KuaiRand rankers | About 2 GPU hours | 1 | 1 |
| GPU development and reruns | About 5 hours | 2 | 3 |
| The reader simulator | Five conditions, nine variants, three seeds, thirty rounds on 50,000 readers: about 4,000 small retrains at about 20 seconds on 16 vCPUs, about 25 hours of m6a.4xlarge spot | 6 | 8 |
| Index and engine benchmarks, KuaiRand estimators, data preparation | About 15 hours of the same machine | 4 | 5 |
| Machines left idle (16 lost about US$15 this way) | The watchdog from day one; a reserve of | 4 | 5 |
| Storage: MIND-large, checkpoints, embeddings, a month | EBS and S3 | 3 | 4 |
| Reruns when an interruption or a bug costs a run | Reserve | 3 | 4 |
| BigQuery | Inside the free tier, `maximum_bytes_billed` on every query | 0 | 0 |
| Demo site | Azure Static Web Apps free tier | 0 | 0 |
| **Total** | | **29** | **39** |

Estimated **CA$39**, expected range **CA$20 to 60**. The range is wide on purpose: rented
compute and idle time are where estimates like this one usually run over. A hard stop at CA$60:
if the run-rate says it will be passed, the BigQuery column, then the sixteen-times engine
point, then the third seed on the off-centre variants go, in that order. Actual spend is
recorded next to this estimate when the bills arrive, never by editing the estimate.

## 8. Handover and reuse

`lede` v0.1.0 at the end of week 5. The evaluator, the off-policy estimators with the sealed
loader, the diversity metrics and the from-scratch index are dataset-agnostic: a new feed is a
loader and a manifest. `lede.sim` is the part the bandit project imports, as an environment with
known examination propensities and a seeded reader. The serving project takes the exported
towers and the index. `docs/simulator.md` is the part a reader interested in feedback loops
takes away, with the collapse figure.

## 9. Risks

| Risk | Handling |
|---|---|
| **The simulator, not the ranker, produced the collapse** (the main honesty risk) | The reader is a different model family from the ranker, fitted and calibrated on real clicks, with its AUC and calibration error published; nine reader variants including readers who never change; a claim enters the headline only if it holds in all nine; the full grid and every exception in `docs/simulator.md`; the README states in its first line on the subject that this is a simulation fitted to logs, not an observation of readers |
| MIND has no positions, no propensities and an unlabelled test week (confirmed 2026-11-07) | No off-policy number is computed on MIND; the headline split is the labelled validation day with a carved validation slice for every earlier choice; stated in the README beside the ranking table |
| KuaiRand's licence is stated twice, differently | Both permit research use and published results; the stricter (CC BY-SA 4.0) is followed; nothing is redistributed; if a week-1 read of the files' own terms says otherwise, the sealed prediction moves to the Open Bandit Dataset, coordinated with the bandit project |
| MIND's download moves or closes | **It moved** (found 2026-11-07): the Azure container refuses public access and msnews.github.io links a gated Hugging Face repository instead, which the fetch uses with the reader's token. The fetch is still the first thing done in week 1; if the Hugging Face files fail their size check or close too, the contact address on msnews.github.io is written to and MIND-small carries a reduced table, said so |
| TensorFlow Recommenders does not work with Keras 3 | Not used; plain Keras 3 layers, `keras-rs` only if stable at the pin; recorded in `docs/models.md` |
| TensorFlow GPU on Windows | Not attempted; every TensorFlow run is on Linux |
| Spark on Windows and under OneDrive | Spark runs only on the rented Linux machine; the data directory defaults outside OneDrive; the laptop runs unit tests on CPU only, one repository at a time with `uv run --no-sync` |
| The laptop's network inspects TLS | Every fetch runs on the rented machine |
| The from-scratch HNSW is wrong in a way recall does not show | The exact-neighbour test at high search width, recall against FAISS at matched parameters, and the build checked on a set small enough to verify the graph by hand |
| Spot interruptions in the thirty-round loop | A checkpoint after every round; a run resumes from its last round; timings are never taken from a resumed benchmark run |
| Idle machines | A watchdog that stops an idle machine after thirty minutes, written before the first rental |
| The cross-encoder's gain is inside the noise | Published either way through the gate; that is candidate 3 in section 10 |
| Employer boundary | Public news and video logs, far from any public programme; no internal design, data or code |

## 10. Candidates for the rejected approach

1. **Offline evaluation on the ordinary logs picks the right ranker.** Expected: the naive
   estimate orders the five rankers differently from the randomised truth (a Kendall's tau
   well below one), because the ordinary logs reward the rankers that resemble the policy that
   collected them; the doubly robust estimate orders them closer to the truth, at wider
   intervals. If the naive ordering is right, the README says the correction did not pay on
   this data, which is itself worth knowing.
2. **A diversity re-ranker at serving time fixes the feedback loop.** Expected: the shown list
   stays varied while the model's own top ten narrows as fast as under naive retraining, so the
   day the re-ranker's weight is turned down the feed is already collapsed; exploration is what
   keeps the model's preferences open. The clearest figure the project can produce.
   **Result (2026-12-26): neither part was borne out.** The model's own ten under the re-ranker were less varied than
   naive retraining's in none of the nine variants, and exploration made the model's own choice of
   stories clearly broader in none, and narrower in two.
3. **A cross-encoder re-ranker is worth its cost over a well-tuned two-tower.** Expected: one or
   two points of nDCG@10, with an interval that may cross zero, at tens of times the scoring
   latency; reported with the latency beside it.
4. **Fifteen million impressions need Spark.** Expected: DuckDB is faster and uses less memory
   at every size measured on one machine; the size at which Spark would win is extrapolated and
   labelled as such.

Whichever produces the clearest evidence becomes `docs/rejected.md`.

## 11. Definition of done

- [ ] MIND-large, KuaiRand-Pure and GloVe-100 fetched by loaders with checksums, counts checked against their papers, licences quoted in `docs/data.md`
- [ ] The leakage test on every build; the evaluator agreeing with MIND's official scorer
- [ ] The ranking table on the MIND-large validation day: baselines, NRMS as anchor, the two-tower, the re-ranker, with intervals over users and paired deltas through the 03 gate
- [ ] Retrieval recall at 50, 100 and 200, exact and through the index
- [ ] The sealed prediction: four estimators on five rankers, the seal committed before the random-exposure loader ran, the error table and Kendall's tau with intervals
- [ ] The collapse table under five conditions with intervals over seeds, the clicks each earns, the sensitivity grid over nine reader variants, the reader's AUC and calibration error
- [ ] The price-of-variety frontier with intervals
- [ ] The index table at 1.18 million vectors and at MIND's stories, from-scratch HNSW against FAISS and exact, on one named machine
- [ ] DuckDB against PySpark at one and four times at least, with the parity check
- [x] feed.peterparker.ca live with the collapse explorer, the frontier and the sealed chart
- [x] One rejected approach documented with evidence (`docs/rejected.md`)
- [x] Repository public, `v0.1.0` tagged, the status flip logged on peterparker.ca

## 12. Deferred

| Deferred | Kept so the door stays open |
|---|---|
| A live online test on 14's digest with randomised story order | The evaluator takes any impressions file; 14's traffic is too small for a result, so it waits for a reader base |
| Airflow, as the daily retrain DAG behind 14 | The pipeline is one SQL definition and one CLI; a DAG is a wrapper over `lede` commands |
| KuaiRand-1K and 27K | The loader takes a tier name |
| Learning-to-rank with unbiased click models (Baidu-ULTR) | Revisited only if its licence is found; the estimators module takes positions when a dataset has them |
| A language-model ranker or re-ranker | Would route through 04; the evaluator does not care what scored |
| Product quantisation written from scratch | The index module has the interface; FAISS's IVF-PQ is the measured stand-in |
| A write-up: "the feed that teaches itself" | The collapse figure, the sensitivity grid and the sealed chart are its three figures |

## 13. Name

**Working title: Which Story First.** It states the decision a feed makes for every reader, in
plain words, and needs the one-liner for the magnitude. The name is chosen with the naming test
before the card goes on peterparker.ca, as 16 and 17 were; candidates to weigh then include a
form that names the finding (the feed that narrows itself) once the collapse result is in, since
a name should not promise a result the plan has not measured. Repository `feed-ranking`,
package `lede` (the opening of a news story, and what a feed decides), demo
`feed.peterparker.ca`.
