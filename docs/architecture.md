# Architecture

The figures behind [PLAN.md](../PLAN.md), drawn before the first line of code so the design
cannot be shaped to fit the result. Three views: the system, the sealed prediction, and the
feedback loop. The results they led to are in the [README](../README.md).

## The system

![MIND's news impressions and KuaiRand's video logs are fetched with their licences quoted and split with a leakage test; one SQL feature pipeline runs in DuckDB and Spark with a parity check; the two-tower retriever, the index and the cross-encoder re-ranker are trained on a rented GPU and scored by one evaluator with intervals over users; the reader simulator and the sealed off-policy check run on a rented CPU machine; the gate, the report and the static site follow.](architecture/system.svg)

Two public logs come in, never committed: MIND's news impressions and KuaiRand's ordinary and
randomly exposed video logs (`docs/data.md`). The fetch step keeps loaders, checksums and the
licences quoted, splits the logs, and runs the leakage test on every build (`lede.data`). One
feature pipeline, written once as SQL, runs in DuckDB and in Spark, and the two outputs must
hash equal (`lede.features`); the feature tables land in `data/features` with a manifest. The
ranking stack (a two-tower retriever in Keras 3, a FAISS index, a cross-encoder re-ranker, and
the NRMS reference model as the anchor) trains on a rented spot GPU (`lede.models`,
`lede.index`). One evaluator scores every ranker on the same impressions: AUC, MRR, nDCG,
recall and the diversity measures, bootstrapped over users with paired deltas (`lede.eval`).
A ranker also goes into the reader simulator, which runs its rounds on a rented CPU machine
(`lede.sim`), and the rankers' scores go into the sealed off-policy check (`lede.eval.sealed`).
The 03 gate takes the paired outcomes and returns verdicts; the report writes the tables, the
collapse curves, the frontier and the static site at feed.peterparker.ca (`lede.report`,
`lede.site`).

## The sealed prediction

![Five rankers are trained on KuaiRand's ordinary logs; each one's metric is estimated four ways from those logs alone and the estimates file is hashed and committed; the random-exposure loader refuses until that commit exists and the file matches its hash; then the true metric on randomly exposed items is computed and compared, giving each estimator's error and how well it orders the rankers.](architecture/sealed-prediction.svg)

The order is enforced in code. Five rankers (popularity, matrix factorisation, the two-tower,
the two-tower trained with propensity weights, and gradient boosting on user and item features)
train on KuaiRand's ordinary logs, which the platform's own policy chose (`lede.models`). Each
ranker's metric is estimated four ways from those logs alone, naive, clipped inverse
propensity, self-normalised inverse propensity and doubly robust, with the propensity
diagnostic printed first (`lede.eval.ope`). The twenty estimates are written to
`sealed/estimates.json`, hashed, and the hash committed in `sealed/SEALED` (`lede ope seal`).
The loader for the randomly exposed logs refuses unless that commit exists and the file still
matches its hash (`lede.data.random`). Only then is each ranker's true metric computed on the
randomly exposed items, and the error table written: absolute error per estimator and Kendall's
tau between each estimator's ordering of the rankers and the true ordering (`lede ope reveal`).

## The feedback loop

![Each round the ranker shows each of 50,000 sampled readers ten of that day's real stories; the simulated reader, a calibrated click model of a different family from the ranker, examines by rank and clicks; the clicks go back into training under one of five conditions; the feed's topic entropy, coverage and exposure are measured every round, and the whole loop is repeated under nine reader assumptions.](architecture/feedback-loop.svg)

Each round the ranker, trained at round zero on the logged data (`lede.sim.loop`), scores that
day's real MIND candidate stories, taken in date order. The feed shows each sampled reader ten
of them, with a diversity re-ranker or random slots where the condition calls for them
(`lede.sim.conditions`). The simulated reader is a gradient-boosted click model of a different
family from the ranker, calibrated to the logged click rates; it examines a story at rank r with
probability r to the power minus eta, and its interests drift toward what it clicks at rate
alpha (`lede.sim.reader`). The clicks it produced, with their known examination odds, go back
into training in one of five ways: naive, propensity-weighted, five percent exploration, both,
or a diversity re-ranker at serving only. A sixth feed is never retrained, for reference. Every round the feed's topic entropy, catalogue
coverage, exposure Gini and clicks are measured (`lede.sim.collapse`), and the loop is run under
nine reader variants, eta at 0.5, 1 and 1.5 by alpha at 0, 0.05 and 0.2; a statement enters the
README only if all nine agree.
