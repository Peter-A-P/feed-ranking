# The sealed off-policy check

Can an offline estimate, made from the clicks a platform's own feed collected, tell which of
several rankers is best? KuaiRand answers it, because it also holds videos shown to the same
people at random. The estimates were sealed first ([PLAN.md](../PLAN.md) section 2.3).

## The order of events

| Step | Commit | What it holds |
|---|---|---|
| Seal | `18ca2fb`, 2026-12-25 | `sealed/SEALED`: the SHA-256 of the estimates file and nothing else |
| Reveal | `6f0f3eb`, 2026-12-25 | `sealed/estimates.json`, which hashes to it, and the truth in `manifests/results/sealed-kuairand.json` |

The estimates file also holds the hashes of every ranker's order over the catalogue and of the
per-person sums behind the intervals, and the reveal refuses if any has changed. The loader for
the random log refuses without the committed seal. It cannot stop a person opening the file by
hand; the commit order is the evidence.

**One bug was found before the seal, by reading the estimates.** The two-tower trained with
propensity weights was all but identical to the one trained without. Its output was a flat vector,
so Keras averaged each batch before it applied the weights. It was fixed and all the
estimates were made again; a test now fails if the weights stop mattering.

## What was compared

- **Five rankers**, trained on tab 1 of the ordinary logs of 9 to 21 April 2022: clicks per video;
  matrix factorisation; a two-tower; the same two-tower with inverse-propensity weights; and
  XGBoost on person, video and rate features. Each one's single setting was chosen on 20 and 21
  April.
- **Two values.** `dcg10`, the headline: draw 100 videos evenly, let the ranker order them, and take
  the discount-weighted click rate of its first ten. `top100`: the click rate of a video from the
  ranker's first 100 of 7,583. Each person counts equally.
- **Four estimates** from the ordinary logs of 22 April to 8 May. The propensity is a video's share
  of exposures within fifths of people by activity. Weights are clipped at the square root of the
  number of rows, which touched at most 47 rows. The doubly robust reward model is a logistic
  regression on the person's, the video's and the tag's click rates.
- **The truth** from the random log of the same weeks and the same people.

## What happened

The README has the headline. On tab 1:

- Popularity is truly best on both values, with an interval clear of the other four. The naive,
  self-normalised and doubly robust estimates all put it last on `dcg10`.
- Every estimate is far too high. The truth lies between 0.19 and 0.30, and the naive, self-normalised
  and doubly robust estimates between 0.55 and 0.73.
- The picture is much the same over all tabs, and nearly the same on `top100`, where the doubly robust
  estimate's order is no better than chance (tau 0.0).

**Inverse propensity's better score is not a success.** Its weights should average one. They average
0.55 to 0.88, because the ordinary feed seldom shows people the videos these rankers would, so it
adds up less than a whole policy's worth of clicks. That shrinks every estimate towards a truth that
happens to be lower, and it shrinks popularity's least, because popularity's weights come closest to
one. Dividing by the weights' sum, which is the usual repair, removes the shortfall and the
apparent skill together.

## Why the corrections fail

Made after the reveal, so an explanation and not a prediction (`lede ope explain`):

- **The platform chose the audience.** Take the 1,107 videos with at least 50 views in each log.
  When the platform chose who saw them they were clicked 50 percent of the time; when chance chose,
  25 percent. The two rates rank the videos only loosely alike (rank correlation 0.26).
- **The propensity cannot see that.** It knows how often a video was shown and how active a person is.
  The platform knew, for each person, what they were likely to click, and used it. Weighting by a
  propensity that leaves out what drove the choice corrects for how much a video was shown and
  not for whom it was shown to. A reward model fitted on the same clicks inherits the same gap.
- **The personalised rankers probably learn the audience too** (not tested here). A video shown only to
  people who like it looks good for everybody. Popularity counts clicks, which grow with how widely a video was shown, and
  so leans on it less.
- **The truth does not hang on how even the random exposure was.** It was not perfectly even across
  videos (chi-squared 5.8 for each degree of freedom), but weighting by the shares actually observed
  moves no ranker's value by more than 0.0005.

## What this does and does not say

It says that on this platform, with the propensities an outsider can estimate, none of the four
estimates could be trusted to choose between these rankers, and that the way to know was to show
some videos at random. It does not say off-policy estimation fails when the platform records the
probability it showed each item with; KuaiRand does not publish that. It is one dataset of short
videos, and random views were clicked far less than ordinary ones, so the levels say little
about a news feed.
