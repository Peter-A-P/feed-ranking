# The feedback loop, simulated

**This is a simulation fitted to logs, not an observation of readers.** It asks what a ranker does to
its own feed when it goes on learning from the clicks that feed produced ([PLAN.md](../PLAN.md)
section 2.4). The two sections on the reader and the loop were written before the first run.

**In short.** Retraining on its own clicks did not leave each reader with fewer topics, which is what the
plan expected. It made the feed the same for everyone: the model came to choose from a small share of the
day's stories. That happened under all nine sets of reader assumptions and under every fix tried. The runs
are in "What thirty rounds did" below.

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

## What thirty rounds did

162 runs on 2026-12-25 and 26 (`manifests/results/simulator-runs.json`), on an AWS m6i.4xlarge. The tables
from here down are written by `lede report`. An interval is Student's t over three seeds, so it is wide, and
"neither" means the interval included zero, not that the two were shown to be equal. No correction is
made for the number of comparisons; asking for all nine variants is the guard against picking one.

### Since round zero

<!-- table:sim-since -->
| Round 30 against round 0 | Naive retraining | Propensity-weighted retraining | Five percent exploration | Weighted and exploration | Diversity re-ranker at serving only | Never retrained (reference) |
| --- | --- | --- | --- | --- | --- | --- |
| Topic entropy, model's own ten | no: more in 6, less in 1, neither in 2 | no: more in 4, less in 2, neither in 3 | no: more in 7, less in 1, neither in 1 | no: more in 3, less in 2, neither in 4 | no: more in 8, neither in 1 | less in all nine |
| Topic entropy, all lists together | less in all nine | less in all nine | less in all nine | less in all nine | less in all nine | no: less in 6, neither in 3 |
| Stories in the model's own ten | less in all nine | less in all nine | less in all nine | less in all nine | less in all nine | less in all nine |
<!-- /table:sim-since -->

**What holds in all nine, whichever way the model is retrained:** the model's own ten reach a smaller share of the
day's stories, and all the lists taken together cover fewer topics. In the centre variant the naive model's
picks go from 99 percent of the day's stories to 14 percent.

**What does not hold:** that each reader's own list narrows. Under naive retraining it held more topics after thirty
rounds in six variants, fewer in one (eta 0.5, alpha 0.2, where it collapsed), and neither in two.

**The model that is never retrained does the reverse.** It goes on reaching most of the day's stories, and each
reader's own list narrows in all nine, to below half. Its weights are fixed, so what moves its lists is the
readers' growing histories and the day's news. A likely reading is that a fixed model follows each
reader's history more and more closely, while a retrained one learns what is clicked in general; the
runs do not separate those causes.

### Against naive retraining

<!-- table:sim-verdicts -->
| Against naive retraining, round 30 | Propensity-weighted retraining | Five percent exploration | Weighted and exploration | Diversity re-ranker at serving only | Never retrained (reference) |
| --- | --- | --- | --- | --- | --- |
| Topic entropy, list shown | no: less in 2, neither in 7 | no: more in 1, neither in 8 | no: less in 2, neither in 7 | no: more in 5, neither in 4 | no: less in 8, neither in 1 |
| Topic entropy, model's own ten | no: less in 2, neither in 7 | no: neither in 9 | no: less in 4, neither in 5 | no: more in 3, neither in 6 | no: less in 8, neither in 1 |
| Topic entropy, all lists together | no: less in 4, neither in 5 | no: more in 1, neither in 8 | no: less in 2, neither in 7 | no: more in 2, neither in 7 | more in all nine |
| Stories shown | no: more in 4, less in 1, neither in 4 | more in all nine | more in all nine | no: less in 2, neither in 7 | more in all nine |
| Stories in the model's own ten | no: more in 4, less in 1, neither in 4 | no: less in 2, neither in 7 | no: more in 2, less in 2, neither in 5 | no: less in 2, neither in 7 | more in all nine |
| Clicks, rounds 1 to 30 | no: more in 5, less in 1, neither in 3 | no: less in 7, neither in 2 | no: more in 1, neither in 8 | no: less in 7, neither in 2 | less in all nine |
<!-- /table:sim-verdicts -->

- **Exploration** raises the share of stories shown in all nine, but the random slots do that by themselves. The
  model's own ten were clearly broader in no variant, and narrower in two. At eta 1.5 the three seeds average up to
  twice naive's share, with intervals too wide to call, so a small gain there is not ruled out.
- **The diversity re-ranker** made the lists more varied in five variants and less varied in none. No narrowing was
  found hiding underneath, which the plan expected: the model's own ten were more varied than naive's in three
  variants and less in none. Its clicks were fewer in seven variants.
- **Weighting by propensity** has no effect with one sign in all nine.
- **Clicks rise under naive retraining in all nine**, by 27 to 67 percent from the first week (rounds 0 to 6) to
  the fourth (rounds 21 to 27), which replay the same seven days of news. At the centre variant it is 55 percent [42, 67].
  So the click count improves while the share of stories falls. Worked out on 2026-12-29, after the runs, for the site.
- **Never retraining** costs clicks in all nine: 34 to 47 percent fewer than naive retraining.

### Rounds to collapse

The first round in which a reader's list holds less than half the topic entropy it had in round zero. Three
numbers are the three seeds, given where they differ.

<!-- table:sim-rounds -->
| eta | alpha | Naive retraining | Propensity-weighted retraining | Five percent exploration | Weighted and exploration | Diversity re-ranker at serving only | Never retrained (reference) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | more than 30 | more than 30 | more than 30 | more than 30 | more than 30 | 11 |
| 0.5 | 0.05 | more than 30 | 30, more than 30, more than 30 | more than 30 | more than 30 | more than 30 | 11, 10, 10 |
| 0.5 | 0.2 | 25, 27, 28 | 18 | more than 30 | 22, 20, 20 | more than 30 | 10 |
| 1 | 0 | more than 30 | more than 30 | more than 30 | more than 30 | more than 30 | 18 |
| 1 | 0.05 | more than 30 | more than 30 | more than 30 | more than 30 | more than 30 | 17 |
| 1 | 0.2 | more than 30 | 28, 28, more than 30 | more than 30 | more than 30 | more than 30 | 17, 16, 16 |
| 1.5 | 0 | more than 30 | more than 30 | more than 30 | more than 30 | more than 30 | 25, 25, 28 |
| 1.5 | 0.05 | more than 30 | more than 30 | more than 30 | more than 30 | more than 30 | 24 |
| 1.5 | 0.2 | more than 30 | more than 30 | more than 30 | more than 30 | more than 30 | 23, 23, 24 |
<!-- /table:sim-rounds -->

Retraining collapses a reader's list only where readers look far down the page (eta 0.5) or change quickly
(alpha 0.2), and sooner with the weights than without.

### Every variant

Bold differs from naive retraining in the same row, by the paired interval. Topic entropy of the list shown, round 30
(round zero: 0.56 as the model ranks, 0.66 with exploration, 0.70 with the diversity re-ranker; ten random stories
give about 1.65):

<!-- table:sim-entropy -->
| eta | alpha | Naive retraining | Propensity-weighted retraining | Five percent exploration | Weighted and exploration | Diversity re-ranker at serving only | Never retrained (reference) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | 0.84 [0.74, 0.93] | 0.78 [0.53, 1.02] | 0.92 [0.78, 1.06] | 0.86 [0.73, 0.99] | 1.13 [0.89, 1.36] | **0.18 [0.18, 0.19]** |
| 0.5 | 0.05 | 0.47 [0.37, 0.56] | **0.30 [0.24, 0.36]** | 0.60 [0.30, 0.91] | 0.43 [0.41, 0.45] | **0.86 [0.62, 1.10]** | **0.17 [0.17, 0.17]** |
| 0.5 | 0.2 | 0.25 [0.05, 0.44] | 0.11 [0.04, 0.19] | **0.44 [0.43, 0.45]** | 0.20 [0.13, 0.28] | 0.51 [0.28, 0.74] | 0.17 [0.16, 0.17] |
| 1 | 0 | 1.06 [0.85, 1.27] | 0.95 [0.89, 1.00] | 1.12 [0.79, 1.46] | 0.96 [0.76, 1.15] | **1.38 [1.28, 1.47]** | **0.22 [0.22, 0.23]** |
| 1 | 0.05 | 0.94 [0.62, 1.26] | 0.77 [0.75, 0.79] | 1.07 [0.99, 1.16] | **0.65 [0.45, 0.84]** | 1.29 [1.14, 1.44] | **0.21 [0.21, 0.21]** |
| 1 | 0.2 | 0.78 [0.28, 1.29] | 0.44 [0.25, 0.63] | 1.06 [0.84, 1.29] | 0.51 [0.23, 0.79] | 1.13 [0.99, 1.27] | **0.21 [0.20, 0.21]** |
| 1.5 | 0 | 1.18 [0.94, 1.42] | 1.02 [0.68, 1.36] | 1.30 [1.06, 1.54] | **0.91 [0.76, 1.06]** | **1.48 [1.36, 1.60]** | **0.26 [0.26, 0.26]** |
| 1.5 | 0.05 | 1.13 [1.02, 1.25] | 0.93 [0.65, 1.21] | 1.18 [0.94, 1.41] | 0.89 [0.58, 1.20] | **1.50 [1.42, 1.58]** | **0.25 [0.25, 0.26]** |
| 1.5 | 0.2 | 1.20 [1.03, 1.37] | **0.71 [0.38, 1.03]** | 1.24 [1.20, 1.28] | 0.78 [0.41, 1.15] | **1.32 [1.22, 1.42]** | **0.25 [0.24, 0.25]** |
<!-- /table:sim-entropy -->

Share of the day's stories in the model's own ten, round 30 (round zero: 0.987):

<!-- table:sim-coverage -->
| eta | alpha | Naive retraining | Propensity-weighted retraining | Five percent exploration | Weighted and exploration | Diversity re-ranker at serving only | Never retrained (reference) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | 0.173 [0.102, 0.244] | 0.162 [0.105, 0.220] | 0.209 [0.175, 0.242] | 0.191 [0.116, 0.266] | 0.160 [0.091, 0.229] | **0.861 [0.851, 0.872]** |
| 0.5 | 0.05 | 0.238 [0.212, 0.265] | 0.153 [0.060, 0.246] | **0.183 [0.171, 0.194]** | **0.107 [0.086, 0.129]** | **0.145 [0.084, 0.207]** | **0.822 [0.816, 0.827]** |
| 0.5 | 0.2 | 0.293 [0.209, 0.377] | **0.219 [0.203, 0.234]** | **0.197 [0.183, 0.211]** | **0.107 [0.062, 0.151]** | **0.152 [0.108, 0.196]** | **0.800 [0.790, 0.809]** |
| 1 | 0 | 0.144 [0.096, 0.193] | 0.145 [0.059, 0.232] | 0.179 [0.064, 0.294] | **0.185 [0.140, 0.230]** | 0.115 [0.084, 0.145] | **0.920 [0.919, 0.922]** |
| 1 | 0.05 | 0.136 [0.110, 0.161] | 0.176 [0.140, 0.211] | 0.155 [0.091, 0.220] | 0.131 [0.048, 0.215] | 0.103 [0.060, 0.146] | **0.908 [0.902, 0.913]** |
| 1 | 0.2 | 0.186 [0.106, 0.266] | **0.327 [0.253, 0.401]** | 0.141 [0.084, 0.198] | 0.114 [0.111, 0.117] | 0.091 [0.053, 0.130] | **0.897 [0.896, 0.897]** |
| 1.5 | 0 | 0.080 [0.076, 0.085] | **0.261 [0.203, 0.318]** | 0.149 [0.072, 0.227] | 0.233 [0.030, 0.435] | 0.078 [0.023, 0.132] | **0.941 [0.937, 0.944]** |
| 1.5 | 0.05 | 0.079 [0.070, 0.088] | **0.222 [0.177, 0.266]** | 0.119 [0.078, 0.159] | 0.166 [0.021, 0.310] | 0.076 [0.038, 0.115] | **0.935 [0.928, 0.943]** |
| 1.5 | 0.2 | 0.064 [0.063, 0.065] | **0.265 [0.072, 0.458]** | 0.069 [0.047, 0.091] | **0.166 [0.083, 0.249]** | 0.064 [0.036, 0.091] | **0.931 [0.926, 0.936]** |
<!-- /table:sim-coverage -->

Clicks in rounds 1 to 30, in thousands:

<!-- table:sim-clicks -->
| eta | alpha | Naive retraining | Propensity-weighted retraining | Five percent exploration | Weighted and exploration | Diversity re-ranker at serving only | Never retrained (reference) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | 918 [903, 933] | **951 [936, 967]** | **898 [885, 912]** | 924 [888, 961] | 914 [900, 928] | **503 [501, 505]** |
| 0.5 | 0.05 | 1128 [1090, 1166] | **1187 [1124, 1250]** | 1100 [1052, 1149] | 1152 [1137, 1166] | 1054 [1009, 1099] | **703 [700, 706]** |
| 0.5 | 0.2 | 1238 [1230, 1246] | **1327 [1270, 1384]** | 1180 [1112, 1247] | **1314 [1253, 1375]** | **1146 [1092, 1201]** | **819 [816, 823]** |
| 1 | 0 | 554 [548, 560] | **576 [567, 585]** | **535 [529, 540]** | 560 [538, 581] | **531 [524, 538]** | **303 [301, 305]** |
| 1 | 0.05 | 641 [634, 648] | **665 [654, 676]** | **617 [611, 623]** | 656 [645, 668] | **579 [560, 599]** | **381 [378, 383]** |
| 1 | 0.2 | 702 [678, 727] | 725 [658, 793] | **665 [650, 681]** | 727 [681, 773] | **635 [619, 651]** | **451 [448, 453]** |
| 1.5 | 0 | 399 [394, 404] | **387 [376, 398]** | **379 [375, 382]** | 382 [361, 403] | **361 [356, 366]** | **210 [209, 211]** |
| 1.5 | 0.05 | 448 [432, 463] | 437 [424, 450] | **425 [412, 438]** | 430 [406, 455] | **398 [390, 405]** | **249 [248, 251]** |
| 1.5 | 0.2 | 492 [484, 500] | 500 [490, 511] | **468 [456, 480]** | 483 [459, 506] | **418 [391, 445]** | **293 [291, 295]** |
<!-- /table:sim-clicks -->

## What this cannot say

- The reader is a model with an AUC of 0.652. Its rates by category come from logged clicks, so a retrained ranker
  can learn them, and part of the convergence may be the ranker finding the reader's own regularities.
- Each round trains on that round's lists alone, from where the last left off. A team that keeps months of clicks in
  its training set may see less of this, and that was not tested.
- Seven days of news are repeated four times and a little more. A real feed never sees the same day twice.
- One ranker family, one learning rate, one exploration rate and one diversity weight were run.
