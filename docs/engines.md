# The feature pipeline and its two engines

## The pipeline

`lede/features/pipeline.sql` is the one definition. DuckDB (`lede/features/duck.py`) and
Spark SQL in local mode (`lede/features/spark.py`) both run that file, after
`lede/features/stage.py` has written the inputs once as Parquet, so the two engines read the
same bytes.

| Table | One row per | Columns |
|---|---|---|
| `candidates` | candidate in an impression (the training pairs) | split, impression_id, user_id, t, position, news_id, label (-1 where the file has none) |
| `user_history` | story in a user's MIND history | user_id, position (oldest first), news_id |
| `user_category_clicks` | user and category | user_id, category, clicks (from the history) |
| `story_popularity` | story shown before the cutoff | news_id, shown, clicks, decayed_clicks (each click weighted 2^(-age / half-life), age at the cutoff) |

The cutoff is the validation day's first impression. Nothing at or after it feeds
`story_popularity` (the leakage rule), and the tests check this on a hand-built fixture where
the validation day clicks stories the training week also shows. The same tests check that the
pipeline's counts equal the baselines' own definitions (`lede/models/baselines.py`), so the
SQL and the Python agree on what popularity, recency and the history's categories mean.

**One construct differs between the engines.** They split a space-separated column into rows
with a position in different ways: DuckDB uses `unnest` with `generate_subscripts`, and Spark
uses `LATERAL VIEW posexplode`. In the SQL it is written once, as `@WORDS(column, alias)`, and
`lede/features/sql.py` expands it for each engine. Everything else is SQL that both engines
read the same way. Times are staged as epoch seconds, so no date function is needed, and the
float literals are written as doubles (`2.0E0`) because Spark reads `2.0` as a decimal.

## Parity

`lede features parity --size small` runs both engines and requires the same tables. For each
table it checks the columns, the row count and a hash of the rows that ignores their order.
DuckDB reads and hashes both outputs, so the same function runs on each side. Doubles are
rounded to six decimals before hashing, because the engines add in different orders. The
result goes to `manifests/results/features-parity-mind-small.json`.

**Run 2026-11-08** on MIND-small (train and dev files, cutoff at the validation day's first
impression, half-life 24 hours), DuckDB 1.5.6 against PySpark 4.3.0 in local mode on the
m6i.4xlarge: all four tables are the same (8,584,442 candidates, 2,037,630 history rows, 564,799
user and category rows, 20,288 stories). The Spark unit test on the hand-built fixture passes on
the same machine (it is skipped on the laptop, which has no Java).

## MIND-large in DuckDB

`lede features run --engine duckdb --size large`, 2026-11-08: 97,592,931 candidates, 13,742,917
history rows, 4,229,994 user and category rows and 27,046 stories shown before the cutoff. The
row counts and digests are in `manifests/results/features-mind-large-duckdb.json`; the tables
themselves stay on the machine (nothing from MIND is committed).

## The benchmark

Wall time and peak memory at one, four and sixteen times MIND-large (PLAN.md section 2.7) are
measured in week 4, on the rented machine, and recorded here with the machine, CPU and library
versions.
