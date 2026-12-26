# What was tried and rejected

One approach is documented in full because its evidence is the strongest: the estimates were sealed
before the truth was read, so nobody could tune towards the answer. Shorter ones follow.

## Choosing a ranker from the platform's own click logs

**The idea.** Before a team ships a new ranker, it scores the candidates on clicks it has already
logged. Those clicks are biased, because the old feed decided who saw what, so the score is corrected
by how likely each item was to be shown. The plan expected the uncorrected score to pick the wrong
ranker and the best-regarded correction, doubly robust, to come closer to the truth
([PLAN.md](../PLAN.md) section 10).

**The test.** Five rankers were trained on KuaiRand's ordinary logs. Each one's worth was estimated
four ways from those logs, and the hash of the estimates was committed (`18ca2fb`). Only then were
the randomly shown videos read and the true values computed (`6f0f3eb`).

**What happened.** The first half of the expectation held and the second did not.

- Plain popularity is truly the best of the five. The uncorrected, self-normalised and doubly robust
  estimates all put it last.
- Doubly robust missed the true click rate by 0.400 [0.390, 0.409] on average, on true values near
  0.2. With no correction the miss was 0.429 [0.424, 0.435].
- Its order of the five leans backwards: Kendall's tau is -0.4 [-0.4, -0.2], where +1 is the true
  order and -1 its reverse.
- Clipped inverse propensity scores better (0.208 [0.196, 0.219], tau +0.4 [+0.4, +0.6]) because its
  weights add up to too little, which pulls every estimate down towards a truth that happens to be
  low. Repairing the weights removes the advantage.

**Why it failed.** The platform chose who saw each video, and an outsider's correction cannot see how.
The same 1,107 videos were clicked 50 percent of the time when the platform picked the audience and
25 percent when chance did. [docs/ope.md](ope.md) has the working.

**What replaces it.** Show a small share of items at random and score rankers on those, or have the
platform record the probability it showed each item with. The second was not tested here: KuaiRand
does not publish those probabilities.

## Shorter ones

| Tried | Expected | Measured | Where |
|---|---|---|---|
| Correcting the two-tower's training for how often a story appears (the log-frequency correction) | A better first stage | Worse on the tuning day: nDCG@10 0.317 with it, 0.380 without. Dropped | [models.md](models.md) |
| Five percent random stories to keep a self-trained feed open | The model goes on choosing widely | The model's own choices were clearly broader in none of nine reader variants, and narrower in two | [simulator.md](simulator.md) |
| Re-ordering for variety to hold the feed open | The list shown stays varied while the model narrows underneath | Lists more varied in five variants of nine. The share of stories the model chose from fell all the same | [simulator.md](simulator.md) |
| Two stages in place of one reference model | A cross-encoder on a two-tower is enough | It beats every baseline and loses to NRMS by 0.0232 [0.0224, 0.0241] nDCG@10 | [models.md](models.md) |
| Spark for the features | Not needed at this size | DuckDB took under a third of the time at one, four and sixteen times the data | [engines.md](engines.md) |
