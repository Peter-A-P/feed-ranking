-- The feature pipeline, written once and run by DuckDB (duck.py) and by Spark SQL (spark.py).
--
-- Inputs, staged identically for both engines by lede.features.stage:
--   behaviours(split, impression_id, user_id, t, history, impressions)  t in epoch seconds
--   news(news_id, category)
-- Parameters, substituted as literals before either engine sees the text:
--   {cutoff}       epoch seconds; nothing at or after it feeds a story's counts (the leakage rule)
--   {half_life_h}  hours, for the time-decayed popularity
--
-- Only functions both engines read the same way are used. The one construct they spell
-- differently, splitting a space-separated column into rows with a 0-based position, is
-- written as the directive @WORDS(source, column) in place of a FROM table. lede.features.sql
-- expands it into each engine's own form; it yields the source's columns with pos and item.
--
-- Each statement is one output table, named by the "-- table:" line above it; later statements
-- read earlier ones by that name.

-- table: candidates
-- The training pairs: every candidate of every impression, its position in the file (MIND
-- shuffled it, so it rebuilds a list exactly and is never a display position) and its label
-- (-1 where the file has none).
SELECT b.split, b.impression_id, b.user_id, b.t, b.pos AS position,
       CASE WHEN substr(b.item, length(b.item) - 1, 1) = '-'
            THEN substr(b.item, 1, length(b.item) - 2) ELSE b.item END AS news_id,
       CASE WHEN substr(b.item, length(b.item) - 1, 1) = '-'
            THEN CAST(substr(b.item, length(b.item), 1) AS INT) ELSE -1 END AS label
FROM @WORDS(behaviours, impressions) b
WHERE b.item <> ''

-- table: user_history
-- MIND's history column, one row per story, oldest first. It is fixed per user across the
-- files (docs/data.md), so one row per user is read.
SELECT h.user_id, h.pos AS position, h.item AS news_id
FROM @WORDS((SELECT user_id, min(history) AS history FROM behaviours GROUP BY user_id),
            history) h
WHERE h.item <> ''

-- table: user_category_clicks
-- History clicks per user and category; a story missing from news.tsv counts as ''.
SELECT u.user_id, coalesce(n.category, '') AS category, count(*) AS clicks
FROM user_history u LEFT JOIN news n ON u.news_id = n.news_id
GROUP BY u.user_id, coalesce(n.category, '')

-- table: story_popularity
-- Per story, from labelled candidates before the cutoff: times shown, clicks, and clicks
-- weighted by 2^(-age / half-life) with age measured at the cutoff.
SELECT news_id, count(*) AS shown, CAST(sum(label) AS BIGINT) AS clicks,
       sum(CASE WHEN label = 1
                THEN power(2.0E0, -(CAST({cutoff} AS DOUBLE) - t) / 3600.0E0 / {half_life_h})
                ELSE 0.0E0 END) AS decayed_clicks
FROM candidates
WHERE label >= 0 AND t < {cutoff}
GROUP BY news_id
