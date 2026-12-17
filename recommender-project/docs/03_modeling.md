# 3 · Modelling

We built three recommenders: a popularity baseline, **Model A** (the required three-stage pipeline) and
**Model B** (DeepFM, from the Monolith paper). All three use the same training setup and are scored by the
same code.

| Model | Code | Notebook |
|---|---|---|
| Popularity baseline | [src/baselines.py](../src/baselines.py) | [02_evaluation_setup](../notebooks/02_evaluation_setup.ipynb) |
| Model A | [src/model_a.py](../src/model_a.py) | [03_model_a](../notebooks/03_model_a.ipynb) |
| Model B | [src/model_b.py](../src/model_b.py) | [04_model_b](../notebooks/04_model_b.ipynb) |

## Training and evaluation setup

![Evaluation flow: split by time, tune, retrain, score](../figures/flow_evaluation.png)

**Temporal split.** A recommender is trained on the past and used on the future, so we sort all interactions
by time and cut them at fixed dates. A random split would leak future behaviour into training (*Day 5 §4*,
*Ch. 7 §7.4.2*). The split is made before any feature or embedding is trained, with one cut-off for all
users. This mirrors deployment: the system is trained up to a date and serves what comes after.

| Block | Period | Interactions | Used for |
|---|---|---|---|
| Fit | first 70%, up to 10 Sep 2025 | 38,139 | training while tuning |
| Validation | next 10%, up to 16 Oct 2025 | 5,449 | choosing settings; labels for the ranker |
| Test | last 20%, up to 31 Dec 2025 | 10,897 | final numbers, used once |

![Interactions per week, coloured by block](../figures/split_timeline.png)

After tuning, every model is retrained on fit + validation and recommends for the test period.

**What a model must find.** For each test user, the targets are the videos that are new to them and that they
watched at least half of in the test period (see the [relevance rule](01_eda.md#defining-a-relevant-interaction)
and [design choice 1](02_design_choices.md#1-recommend-only-videos-the-user-hasnt-seen)). That gives 280
test users with training history and 5,256 relevant pairs, a median of 16 per user.

**The same for every model:** the same 280 users, the same candidate videos (everything the user hasn't seen
in training) and the same `evaluate()` function in [src/metrics.py](../src/metrics.py). The 16 cold users get
the popularity list in every model and are reported separately. The metrics are explained in
[the conclusions](04_conclusions.md#how-we-measure).

## Popularity baseline

![Popularity baseline flow](../figures/flow_popularity.png)

The baseline counts, for every video, how many different users watched at least half of it in the training
period. Everyone gets the same top of that list, minus the videos they have already seen. It is the bar that
every personal model must clearly beat. It is recounted from the training log, not taken from the static
`views` column ([design choice 3](02_design_choices.md#3-use-only-information-from-before-the-cut-off)).

## Model A: candidate generation → ranking → reordering

![Model A: three stages from about 880 videos to a top-10 feed](../figures/flow_model_a.png)

Model A follows the cascade from the brief and from *Day 4 §2* (*Ch. 6 §6.5*). Each stage is a separate class
or function in `src/model_a.py`, so one stage can be swapped without touching the others. About 880 videos
have a relevant interaction before the cut-off; these are the videos stage 1 can recommend.

### Stage 1: candidate generation by embedding similarity

Scoring every video carefully for every user is too slow in a real system, so a cheap first stage picks
100 candidates. **Implicit ALS** (Hu, Koren & Volinsky 2008; *Day 2 §5*, *Ch. 3 §3.6*) gives every user and
every video a vector of 16 numbers (an embedding), learned from who found what relevant. Users who found the
same videos relevant get similar vectors. A user's candidates are the 100 unseen videos with the highest dot
product with the user's vector.

ALS is matrix factorisation for implicit feedback. It tries to predict 1 for positive pairs and 0 for all
other pairs. Each positive pair counts more when its confidence is higher: c = 1 + α · strength, where
strength counts relevant views, likes, shares and comments
([design choice 2](02_design_choices.md#2-one-confidence-weighted-positive-per-pair)). This is the same
"user vector · video vector" geometry as the two-tower model in *Day 4 §2*, learned by factorising the matrix.

![Share of relevant videos that survive stage 1](../figures/stage1_candidate_recall.png)

We tuned the settings on validation by **Recall@100**, the share of a user's relevant videos among the 100
candidates. That is stage 1's job: whatever it drops, the later stages can never recover. 100 candidates hold
55% of the relevant validation videos; 300 would hold 81%.

### Stage 2: ranking model over engagement signals

A **logistic regression** predicts, for each candidate, the probability that the user will find it relevant,
and sorts the candidates by it (*Day 4 §2*, *Ch. 6 §6.8*). It is simple, and its weights show which signals
matter. It has five features, all computed from the training period only:
- the stage-1 score;
- the user's **share of views** in the video's category;
- the user's average **completion** in that category;
- the user's **like rate** in that category;
- the user's **skip rate** in that category.

Together these cover the engagement signals the brief names: views, completions, likes and skips. They are
computed per user and category because the EDA showed that per-video rates are noise, while the user ×
category match drives engagement. The `preferred_categories` column is not used: the history features capture
the same signal from behaviour, without copying the generator's rule.

**Training data.** The ranker has to learn what predicts *future* relevance. Its rows are stage-1 candidates
built from the fit period, labelled 1 if the user watched the video at least half in the validation period
and 0 otherwise.

![Standardised weights of the ranker](../figures/stage2_ranker_weights.png)

The skip rate in the category matters most (−1.30): candidates from a category the user skips are rarely
relevant. Completion, share of views and the stage-1 score help a little. The like rate adds nothing, because
likes follow completion.

### Stage 3: diversity reordering

A ranked list can be accurate and still dull: ten videos from the same category. Stage 3 walks down the
ranked list and **skips a video when its category already has 3 videos in the feed**, until 10 are picked
(*Day 3 §2*, *Ch. 7 §7.3.6*). If the 100 candidates hold too few categories to fill the feed this way, the
best skipped videos fill the remaining slots. N = 3 comes from the EDA: a median user's top 3 categories hold
84% of their views, so the cap always changes the feed. N was not tuned.

For example, test user `u_00005` gets 10 Comedy videos without the cap and 4 categories with it. One of their
two hits is pushed out of the feed. The [demo walkthrough](05_demo.md#3-switch-the-diversity-rule) shows this
feed side by side.

## Model B: DeepFM, from the Monolith paper

![Model B: DeepFM over user, video and category embeddings](../figures/flow_model_b.png)

### The paper

**Monolith** (Liu et al. 2022, *Day 4 §5*, [PDF](../../research_papers/2209.07663v2.pdf)) is ByteDance's
system for training recommendation models in real time, the kind of system behind a TikTok-style feed. It
is a *system*, not a new model, and it makes two points:
- **Every id gets its own embedding.** Many systems squeeze millions of ids into a smaller table with a hash
  function, so unrelated ids share an embedding (a *collision*). Monolith uses a **collisionless** hash table
  and drops rare or inactive ids to save memory.
- **Keep learning while serving.** New user actions stream into training straight away, and the updated
  parameters reach the serving model within minutes, so the feed follows changing interests.

To test these ideas, the paper trains a standard **DeepFM** (Guo et al. 2017; the paper's Figure 6). That
model is our Model B.

### How DeepFM works

Every input field (user id, video id, category) gets an embedding of 16 numbers. Two parts read the **same**
embeddings:
- The **FM part** (factorisation machine, *Ch. 8*) scores every pair of fields with a dot product, for
  example how well this user matches this *category*.
- The **deep part** is a small neural network (48 → 64 → 32 → 1) over all three embeddings together. It can
  learn patterns that the dot products miss (*Day 4 §3*).

The two scores, plus one learned weight per id, are added up and passed through a sigmoid. The result is the
probability that the user finds the video relevant. To recommend, DeepFM scores every unseen video that
appears in the training data and keeps the 10 highest.

### Why we chose it

- **It fits the data.** The EDA showed that the user × category match drives engagement, and the FM part
  models exactly that pair.
- **It is a genuinely different architecture.** Model A is a cascade of matrix factorisation, logistic
  regression on hand-made features, and a rule. DeepFM is one neural model that learns the feature
  interactions itself and ranks the whole catalogue in one step.
- **The alternatives fit less well.** A sequential model such as SASRec needs order or recency effects, and
  the EDA found neither. BPR would be the same matrix factorisation as stage 1 with a different loss.

**What we left out.** With 500 users and 1,000 videos, every id simply gets its own row, which is exactly
what a collisionless table guarantees. Online training helps when behaviour changes quickly, but the EDA
found no drift or recency effect. We therefore train in one batch.

### Training

Positives are the relevant training pairs. For each positive we draw 4 random videos the user hasn't
interacted with as negatives, and we redraw them every epoch. The model minimises binary cross-entropy with
Adam.

![DeepFM training loss and validation NDCG@10 per epoch](../figures/deepfm_training.png)

We tuned the embedding size and the number of epochs on validation NDCG@10. The loss keeps falling, but
validation accuracy levels off after about 7 epochs. From that point the model mostly memorises the training
pairs. The best validation score (0.100) came at 13 epochs with embedding size 16, but all three sizes end up
between 0.08 and 0.10.

## Hyperparameters

All settings were chosen on the validation period, never on test.

| Component | Setting | How it was chosen |
|---|---|---|
| Relevance | completion ≥ 0.5, binary | EDA |
| Stage 1: implicit ALS | 16 factors, α = 1, regularisation 10, 15 iterations | grid of factors {8, 16, 32, 64} × α {1, 5, 20} × regularisation {0.1, 10}, best Recall@100 (0.55) |
| Stage 1: candidates | 100 per user | fixed in advance, as in the brief; the Recall@n curve shows the trade-off |
| Stage 2: logistic regression | standardised features, L2 penalty (C = 1) | scikit-learn defaults, not tuned |
| Stage 3: category cap | at most 3 per category | EDA (top 3 categories = 84% of views), not tuned |
| Model B: DeepFM | embedding size 16, 13 epochs | size {8, 16, 32} × epochs 1–20, best validation NDCG@10 (0.100) |
| Model B: fixed settings | MLP 64 → 32, dropout 0.1, 4 negatives per positive, Adam (learning rate 0.001), batch 1,024, seed 0 | common defaults, not tuned |

---

[← Previous: 2 · Design choices](02_design_choices.md) · [Next: 4 · Results and conclusions →](04_conclusions.md)
