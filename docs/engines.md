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
with a position in different ways: DuckDB uses `unnest` with `generate_subscripts` in the SELECT
list, and Spark uses `LATERAL VIEW posexplode`. In the SQL it is written once, as `@WORDS(source,
column)`, and `lede/features/sql.py` expands it for each engine. Everything else is SQL that both
engines read the same way. Times are staged as epoch seconds, so no date function is needed, and the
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

`lede features bench --times N` runs each engine as a fresh process, taking turns, alone on the
machine, timed from start to exit, so Spark's time includes starting Java. Peak memory is the most the
process and everything it started held at once. The larger inputs repeat MIND-large's impressions with
new reader ids. Both engines stream each statement to Parquet, neither keeps row order, and after the
timing the tables are read back and must match. Spark has a 48 GB driver and otherwise its defaults;
DuckDB has its defaults.

### The first result was wrong about DuckDB

The first run (2026-12-25, `engines-mind-large-1x-lateral-join.json`, three runs each) had Spark three
times faster, against the plan's expectation: 63 s and at most 7.8 GB, to DuckDB's 180 s and 53 GB. At
four times the data DuckDB ran out of memory and disk. The tables matched, so nothing was wrong but
the cost. Timing the causes one at a time, at MIND-large's own size, one run each:

| DuckDB run as | Time | Peak memory |
|---|---|---|
| Tables in memory, row order kept, words split by a lateral join (the first run) | 136 s | 57.4 GB |
| Streamed to Parquet, order kept, lateral join | 151 s | 51.4 GB |
| Streamed, order not kept, lateral join | 88 s | 51.0 GB |
| **Streamed, order not kept, words split in the SELECT list** | **17 s** | **1.3 GB** |

These are timings inside the process. DuckDB turned the lateral join into a real one: it hashed each
impression's whole string and joined every word back to its row. Spark has no such step, because
`LATERAL VIEW` is its own way of doing this. Written in DuckDB's own way there is no join, and a test
now reads the plan to keep it so.

This was changed after seeing a result that went against the plan, so it is fair to ask whether Spark was
given the same care. Its SQL already used its own form and its side already streamed; no setting
of it was tuned. **The lesson is the one a team would meet**: SQL that both engines accept is not SQL
that both run well. Here the choice of phrase changed DuckDB's time about tenfold, and the choice of engine
about three and a half times.

### The result

Run 2026-12-25 after that change, on one m6i.4xlarge (Intel Xeon Platinum 8375C, 16 vCPUs, 64 GB),
DuckDB 1.5.6 and PySpark 4.3.0. All four tables matched at every size. The README has the table.

- **The plan expected DuckDB to win at every size on one machine, and it did**: 3.4 times faster at
  MIND-large's own size, 3.8 at four times and 3.4 at sixteen, where the pipeline writes 1.6 billion
  candidate rows in 77 s.
- **DuckDB also held less memory at every size**: 12.6 GB against 34.1 at sixteen times.
- **No size where Spark would win was found.** The ratio does not close between one and sixteen times,
  so any crossing point would be a guess, and none is given.
- Sixteen times was run once for each engine and the smaller sizes three times. Spark ran in local mode on
  one machine, which is not what it is built for; this says nothing of how it does on many.
