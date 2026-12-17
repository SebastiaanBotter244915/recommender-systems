# 2 · Design choices

We made four choices before building any model. Each one follows from a finding in the
[EDA](01_eda.md) and applies to every model in the same way, so the comparison stays fair. They build on the
relevance rule (completion ≥ 0.5), which the EDA defines.

## 1. Recommend only videos the user hasn't seen

**Choice.** A model may only recommend videos the user did not interact with in the training period. In the
test, only those new videos count as hits.

**EDA evidence.** A feed's job is discovery. Re-watches are 24% of all interactions and 28% of the test
interactions. If they counted, a model could score well just by repeating the user's history.

**What the results showed.** Every model is scored on discovery only. Re-watches stay in the training data
as evidence of interest, but they never appear in a feed or as a test hit.

## 2. One confidence-weighted positive per pair

**Choice.** For training, each user–video pair is either positive or unknown. A pair is positive if it meets
the relevance rule at least once. Its weight grows with each relevant re-watch, like, share and comment.
Every other pair is *unknown*, not negative (*Day 2 §5*, *Ch. 3 §3.6.6*).

**EDA evidence.** Implicit feedback is one-class: a missing interaction is not a dislike. Likes and shares
only become common above 0.7 completion (like rate ≈ 5% → ≈ 30%), so they mark the strongest interest. That
makes them a weight rather than a separate rule. Using the same rule for training positives and test hits
keeps training aligned with what we measure.

**What the results showed.** The tuned confidence weight came out at its lowest value (α = 1, as good as
α = 20). *Whether* a user engaged matters; *how strongly* barely adds anything. So Model B uses plain
positives without weights.

## 3. Use only information from before the cut-off

**Choice.** Everything a model learns comes from interactions before the cut-off. Popularity and engagement
rates are recounted from the training log. The static `views` and `likes` columns of `videos.csv` are
ignored.

**EDA evidence.** The static columns have no timestamp, so they may contain counts from the test period. That
would be leakage (*Day 5 §4*). They also don't match the log (rank correlations 0.02 and 0.06).

**What the results showed.** The popularity baseline, the ranker's features and all embeddings come from the
training log. The ranker learns from the fit period with labels from the validation period, so it never sees
the test period ([training setup](03_modeling.md#training-and-evaluation-setup)).

## 4. Cold start: a popularity fallback, reported separately

**Choice.** Users without training history get the popularity list, and their scores are reported
separately. Videos that never appear in training can't be recommended by Model A or B.

**EDA evidence.** Neither model can represent an id it has never seen. Switching to a simpler method for such
users is the standard fix (*Day 1 §4*, *Day 4 §1*). Both groups are small: 16 of the 296 users active after
the cut-off have no history, and 117 test videos never appear in training (111 of them were uploaded after the
cut-off). We therefore report cold start as a limitation instead of adding extra machinery.

**What the results showed.** The 16 cold users score NDCG@10 = 0.023 with the popularity list. 10% of the
relevant test videos are new, so no model can reach them. This caps every model's score and feeds into the
popularity-bias discussion in the [conclusions](04_conclusions.md#popularity-bias).

---

[← Previous: 1 · Exploratory data analysis](01_eda.md) · [Next: 3 · Modelling →](03_modeling.md)
