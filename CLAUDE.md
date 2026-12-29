# Working notes for Claude Code

This repository is Which Story First (working title), package `lede`: a standard news-feed
ranking stack (two-tower retriever, an index, a cross-encoder re-ranker) built on MIND and
measured, then three measurements the offline score hides: off-policy estimates of rankers
sealed before KuaiRand's randomly exposed logs are read, what thirty rounds of
retraining on its own clicks do to a feed in a calibrated reader simulator and what stops it, and the price
of variety in relevance; plus an index benchmark at a million vectors and DuckDB against Spark.
The plan is in [PLAN.md](PLAN.md); the diagrams in [docs/architecture.md](docs/architecture.md).
Status: approved and started 2026-11-07. Weeks 1 to 4 are measured (2026-12-26): every table in the
README is filled, `docs/rejected.md` is written and the site is drafted (`site/`, built into `site/out/` by
`lede site build`). Published 2026-12-29 with `v0.1.0`; the site deploys from `main` ([docs/deploy.md](docs/deploy.md)).

Run tests on the laptop with `uv run --no-sync pytest` (after one `uv sync`); a PyPI query from
the laptop needs `truststore` because the network inspects TLS.

## Read first

- [README.md](README.md): what this is and, once there are any, the result tables.
- [PLAN.md](PLAN.md): the design. Do not deviate from it silently; if something in it turns
  out wrong, change the plan in the same commit as the code and say why in the commit
  message.
- `docs/data.md`, `docs/models.md`, `docs/simulator.md`, `docs/index.md` and
  `docs/engines.md` once they exist: the licences as quoted, the model and library versions,
  the reader simulator and every variant, how the index and engine benchmarks were run.

## Engineering standard

- Python 3.12 (TensorFlow's supported range decides it; record the pin's reason). Typed
  throughout; `mypy --strict` and `ruff` clean in CI.
- Tests that fail meaningfully: the leakage test, the sealed loader's refusal, the metric
  arithmetic against hand-computed fixtures, the estimators on a synthetic bandit with a known
  value, the reader's calibration and its fixed-interest case, the from-scratch HNSW against
  exact neighbours, engine parity, bootstrap grouping by user.
- `pyproject.toml` with pinned major versions and a comment saying why for each pin.
- Docs ship in the same commit as the change.
- Never commit credentials, a cloud key, or anything from `.env`.

## Rules specific to this repository

- **No off-policy number is computed on MIND.** Its impressions are shuffled and carry no
  propensities. Off-policy estimates are KuaiRand's (or the Open Bandit Dataset's if KuaiRand
  fails its check).
- **The seal comes first.** The random-exposure loader refuses unless `sealed/SEALED` is in the
  committed history and the estimates file hashes to it. Never work around it, never read the
  random-exposure file by another path before the reveal.
- **The headline split is MIND's validation day**; every choice before it is made on the slice
  carved from the end of the training week. No user history may include a click from or after
  the impression it is paired with; the leakage test runs on every build.
- **A simulator claim is in the README only if it holds in all nine reader variants.** The
  grid and every exception go in `docs/simulator.md`.
- **The simulated reader is never the ranker's model family**, and its AUC and calibration
  error are published beside any simulator number.
- **Nothing raw is committed and nothing from MIND is redistributed**: no titles or text on the
  site, only categories and counts. Licences are quoted in `docs/data.md` before the first fetch.
- **Nothing timed is reported from the laptop.** Every timing names its machine, CPU and
  library versions.
- **TensorFlow and Spark run on Linux only.** The laptop runs unit tests on CPU, one repository
  at a time, with `uv run --no-sync`; the data directory sits outside OneDrive.
- **Every reported number carries a confidence interval**, and every price carries its date.
- **No model vendor is called.**
- **Plain punctuation** in everything written here: no em-dashes or other typographic dashes,
  straight quotes only.

## What goes in the README

The README opens with the one-liner, the results tables and the honest limitation, before any
installation instructions. The report command fills the tables; do not hand-edit them. Record
one approach that was tried and rejected, with the evidence, once the work has produced it.
