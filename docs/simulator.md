# The feedback loop, simulated

**This is a simulation fitted to logs, not an observation of readers.** It asks what a ranker does to
its own feed when it goes on learning from the clicks that feed produced ([PLAN.md](../PLAN.md)
section 2.4). Everything on this page down to "How good the reader is" was
written before the first run.

## The simulated reader

`lede/sim/reader.py`, `lede/sim/prepare.py`. Gradient-boosted trees (XGBoost, 200 of depth 6) over ten
hand features, none of them a score or a vector from the ranker:

- the cosine of the story with the mean of the reader's history, on the frozen sentence vectors, and
  the length of that mean, which is near 1 for a reader of one subject;
- the share of the history in the story's category and in its subcategory, the largest share any
  category has, and the history's length;
- the logged click rate of the story's category and subcategory, and the words in its title and abstract.

It is fitted on every story shown on the training week's days before the last, calibrated on the last
day by isotonic regression, and checked once on the validation day.

- **A click** on the story at place r has chance r to the minus eta, times the calibrated chance. MIND does
  not record where a story stood, so the logged rate the reader is matched to is already an average over
  places. Clicks here are fewer than a real page's by that much, in every condition alike.
- **Interests** are the mean vector and the two shares. With drift alpha, each click moves them that far
  toward the story clicked. At alpha 0 they never change, though the reader's history, which the
  ranker sees, still grows.

## The loop

`lede/sim/loop.py`. 50,000 readers drawn from the training week's readers with a history. Each round:

1. The two-tower orders the day's real stories for each reader, less those they have read. Round zero's
   model is the one in the ranking table (seed 0).
2. The feed shows ten, changed or not by the condition.
3. The reader clicks. Clicked stories join the history and, by alpha, the interests.
4. The two-tower trains on from where it was, on that round's lists that had a click: a softmax over the
   ten shown, three passes, batches of 512, Adam at 1e-3 as at first. Nothing here was tuned.

The training week's six days and the validation day are taken in order and start again. Thirty rounds of
retraining make thirty-one feeds. Each round is compared with round zero, so part of any
change is the day's own mix of stories; the conditions share days, readers and clicking draws, so
differences between them are not.

| Condition | What changes |
|---|---|
| Naive retraining | Nothing: every click counts once |
| Propensity-weighted | A click at place r counts r to the eta, the true inverse of the chance it was looked at |
| Five percent exploration | Each slot goes to a random story of the day with chance 0.05 |
| Weighted and exploration | Both |
| Diversity re-ranker at serving only | The model trains naively; its first 100 are re-ordered by maximal marginal relevance at weight 0.5 |

**Collapse** is the first round in which the mean entropy of the categories in a reader's ten is under
half its value in round zero. It is measured on the list shown and on the model's own first ten before the
condition touches them. Entropy over subcategories, the share of the day's stories shown to anyone, the
Gini coefficient of exposure and the clicks are kept beside it. Nine reader variants (eta 0.5, 1, 1.5
by alpha 0, 0.05, 0.2) by five conditions by three seeds make 135 runs (162 with the reference below). A comparison between conditions
goes in the README only if it holds in all nine.

## How good the reader is

Fitted on 66,107,268 stories shown and 2,712,612 clicks; checked on the validation day's 14,085,557, which
neither the fit nor the calibration saw (`manifests/results/simulator-reader.json`).

- **AUC 0.652** [0.651, 0.653], over readers.
- **Click rate** 3.9 percent predicted, 4.1 percent logged. Over tenths of the predicted chance the mean
  gap is 0.2 points.
- **By category** the mean gap is 0.7 points on a rate of 4.1, which is about a sixth of it. The reader
  puts too little on sports and lifestyle that day and too much on finance: the rates come from the days before.

| Category | Stories shown | Predicted | Logged |
|---|---|---|---|
| news | 3,278,465 | 3.9% | 4.1% |
| lifestyle | 1,855,233 | 4.1% | 5.2% |
| sports | 1,798,273 | 5.7% | 7.4% |
| finance | 1,160,279 | 3.2% | 1.8% |
| foodanddrink | 1,047,427 | 2.8% | 3.3% |
| health | 709,756 | 3.4% | 3.3% |
| travel | 676,025 | 2.8% | 2.0% |
| tv | 655,131 | 4.7% | 4.4% |
| entertainment | 590,160 | 3.5% | 2.5% |
| movies | 570,092 | 3.6% | 3.1% |
| autos | 566,446 | 2.7% | 2.6% |
| music | 459,201 | 4.6% | 4.2% |
| video | 452,319 | 3.3% | 3.2% |
| weather | 266,734 | 2.7% | 3.3% |

## What a trial changed before the grid

Two runs of four rounds at the centre variant (naive, and the diversity re-ranker) were made to time the
loop. They went against the plan's expectation: a reader's list was already narrow in round zero and became
a little wider, while the share of the day's stories shown to anyone fell. After seeing that:

- **The definition of collapse was not changed**, nor any condition, setting or reader variant.
- **A sixth feed was added as a reference: never retrained.** Its readers still click and their histories
  still grow, so what separates it from the naive feed is the retraining and not the day's news.
- **Two measures were added**: the topic entropy of all lists taken together, and that of ten stories drawn at
  random from the day. **The nine-variant check was extended** to the share of stories shown.
