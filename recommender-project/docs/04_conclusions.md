# 4 · Results and conclusions

All numbers are from the test period (16 Oct – 31 Dec 2025), for the 280 users with training history. Every
model is scored with the same split, targets and `evaluate()` function, as described in the
[training setup](03_modeling.md#training-and-evaluation-setup).

## How we measure

Every metric is averaged over users and runs from 0 to 1 (Coverage is shown as a percentage). Higher is better
for all of them (*Day 5 §2–3*, *Ch. 7 §7.3, §7.5*).

| Metric | Question it answers |
|---|---|
| **NDCG@10** | Are the relevant videos near the top of the feed? A hit at position *i* scores 1 / log₂(*i* + 1), divided by the best possible score for that user. |
| **Recall@10** | Which share of the user's relevant test videos is in the top 10? |
| **Diversity@10** | How varied is the feed? 1 minus the share of video pairs in the top 10 that share a category. |
| **Coverage** | Which share of the 1,000 videos appears in at least one user's feed? A low value signals popularity bias. |
| **Recall@100** (stage 1 only) | Which share of the relevant videos survives candidate generation? This cut-off matches the 100 candidates that stage 1 passes on. |

Recall@10 can't reach 1 for most users, because a median user has 16 relevant videos. The best possible
Recall@10 is 0.64. NDCG@10 adjusts for this, since its best possible score is 1 for everyone.

**Noise check.** To compare two models, we take the per-user difference in NDCG@10 and report its mean ± 2
standard errors. If that range includes 0, we call it a tie.

## Results

| Model | NDCG@10 | Recall@10 | Diversity@10 | Coverage |
|---|---|---|---|---|
| Random list (reference) | 0.021 | 0.011 | 0.91 | – |
| Popularity baseline | 0.022 | 0.011 | 0.68 | 3.4% |
| Model A, stage 1 only | 0.118 | 0.064 | 0.39 | 53% |
| Model A, stages 1 + 2 (without reordering) | 0.114 | 0.064 | 0.20 | 56% |
| **Model A, full pipeline (with reordering)** | 0.104 | 0.053 | **0.75** | 55% |
| **Model B (DeepFM)** | **0.114** | **0.067** | 0.32 | 50% |

![Results per metric for the baseline, Model A and Model B](../figures/results_comparison.png)

| Comparison (NDCG@10) | Difference | Verdict |
|---|---|---|
| Model A (full) vs. popularity | +0.082 ± 0.014 | Model A clearly better |
| Model B vs. popularity | +0.092 ± 0.015 | Model B clearly better |
| Model B vs. Model A (without reordering) | −0.000 ± 0.015 | tie |
| Model B vs. Model A (full) | +0.010 ± 0.016 | tie |
| Stage 1 + 2 vs. stage 1 only | −0.004 ± 0.009 | tie: stage 2 adds nothing |
| With vs. without reordering | −0.011 ± 0.010 | small cost |

The 16 cold users, who get the popularity list, score NDCG@10 = 0.023.

## Beyond accuracy: the effect of reordering

Without the reordering step, Model A's feeds are narrow. Diversity@10 is only 0.20, and **55% of users get a
feed from a single category**. Stage 2 makes this worse than stage 1 alone (0.39), because it pushes the
user's favourite category to the top.

![Number of different categories in a user's top 10, with and without the cap](../figures/reordering_categories_per_feed.png)

With the category cap, most users get 4 categories, and Diversity@10 rises to **0.75**. That is more varied
than the popularity list (0.68). The cost is small: NDCG@10 drops 9% (−0.011 ± 0.010) and Recall@10 drops
16%. Coverage stays at 55%. For 39% of users the cap can't be fully met, because their 100 candidates hold
too few other categories. In that case the best skipped videos fill the feed.

We prefer the full pipeline. Its accuracy is within noise of the best model, and its feeds are by far the
most varied.

## What worked and what didn't

**What worked**
- **Personal models beat popularity about 5×.** Both learn each user's categories. 92% of a user's relevant
  test videos are in their preferred categories. DeepFM picks out those categories for 89% of users without
  ever seeing that column (a random guess gets 28%).
- **Stage 1 does almost all the work.** On its own it scores 0.118, the highest NDCG@10 in the table.
- **Reordering does what it should:** a large gain in variety for a small loss in accuracy.
- **Model A and Model B tie.** Two very different architectures learn the same signal. That suggests the
  limit lies in the data, not in the models.

**What didn't work**
- **Popularity is no better than chance.** Popularity before and after the cut-off barely correlates (0.14),
  and only 24% of the popular list falls in a user's preferred categories. 81% of users get no hit at all.

  ![Popularity baseline vs. random, and hits per user](../figures/baseline_vs_random.png)

- **Stage 2 adds no accuracy** (−0.004 ± 0.009). Four of its five features describe the category, which
  stage 1 already knows. Its weights still make sense (skip rate in the category: −1.30).
- **Stage 1 is the bottleneck.** Only half of the relevant test videos reach the ranker (Recall@100 = 0.51),
  partly because 10% of them are new videos that no model can recommend.
- **Absolute scores stay low** (NDCG@10 ≈ 0.11). Which video a user picks inside a category is random in
  this data, so even a model that knows a user's categories perfectly must guess among about 90 videos per
  category.
- **Results depend on the random seed.** Seeds 0–2 move DeepFM's NDCG@10 between 0.106 and 0.121, so
  differences of about 0.01 between models are noise.

## Responsibility

A system that optimises engagement creates three risks (*Day 4 §6*). We treat each as a design constraint
with its own measurement.

### Feedback loops

**Risk in our system.** Without reordering, 55% of users get a feed from a single category, and both models
put a user's favourite categories first. Once deployed, users would mostly watch those categories. The next
retraining would see even more of them, and the feed would narrow further (Pariser's filter bubble). Our
offline test can't show this loop, because the test data were not shaped by our recommender. If anything,
offline accuracy rewards narrowing: the uncapped versions score highest.

**Our position.** The category cap is required, not optional. We accept −9% NDCG@10 for feeds with 4
categories instead of 1, and we would monitor Diversity@10 per user over time. A real system should also
keep a few slots for exploration outside the user's top categories. It should log what was shown, so the
next model can tell "not shown" apart from "not liked".

### Popularity bias

**Risk in our system.** The popularity baseline shows the same 34 videos to everyone (coverage 3.4%). Both
personal models reach 50–56% coverage, partly because popularity in this data is flat. The bias that remains
is against **new** videos. Anything without training history can't be recommended (10% of the relevant test
videos), so new creators get no exposure until users find them some other way.

**Our position.** We report coverage next to accuracy for every model. The popularity list is only the
fallback for cold users, never everyone's default.

### Engagement as a proxy objective

**Risk in our system.** "Relevant" means "watched at least half". That measures attention, not value.
Completion is easier to reach for short or provocative videos, and nothing in the data says whether the user
was glad they watched. The ranker also learned to avoid categories a user skips, which narrows the feed
further. In this synthetic data, the proxy and real taste coincide by construction. In real data they can
drift apart.

**Our position.** Completion is acceptable as a starting proxy, but it should never be the only goal. We keep
explicit signals (likes, shares, comments) in the training weights and report diversity and coverage as
guardrails. A real system should add signals of value that engagement misses, such as "not interested" or
short surveys, and test changes with real users, not only offline.

## Limits of the synthetic data

Most results trace back to how the data were generated:
- **Preferred categories decide almost everything.** They get 82% of the views, and per-video engagement
  doesn't repeat. Once a model knows a user's categories, there is little left to learn. That is why stage 2
  adds nothing, why the two models tie, and why scores stay low.
- **Popularity is flat and unstable.** On real data popularity is usually a strong baseline, so beating it
  here says less than usual.
- **Nothing changes over time.** There is no drift, recency or order effect, so the data can't test online
  training (Monolith's main idea) or sequential models.
- **The scale is tiny.** With 1,500 ids, nothing needs hashing, so Monolith's collisionless table makes no
  difference here.

**What carries over to real data:** the method. That means the temporal split, one evaluation for every
model, a baseline, beyond-accuracy metrics and a noise check. **What doesn't carry over:** the numbers. On
real data we would expect a stronger popularity baseline, a ranker that matters because videos differ in
quality, and gains from online and sequential models where interests change.

## Future improvements

- **Widen stage 1**, the bottleneck. Use more candidates (300 hold 81% of relevant videos), or add a second
  source of candidates, such as the newest videos in the user's top categories.
- **Give new videos a chance.** Reserve a few slots for videos without history and score them through their
  category, using DeepFM's category embedding.
- **Explore and log.** Add exploration slots outside the user's top categories, and record what was shown so
  that later models can learn from exposure.
- **Richer ranker features on real data,** such as creator, video length and freshness, so that stage 2 can
  rank *within* a category.
- **Tune the cap per user** or replace it with a softer diversity method, so that users with few categories
  lose less accuracy.
- **More robust comparisons:** average over several seeds, and test with real users (A/B tests) instead of
  only offline.

---

[← Previous: 3 · Modelling](03_modeling.md) · [Next: 5 · ClickClock demo →](05_demo.md)
