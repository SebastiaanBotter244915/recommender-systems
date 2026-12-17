# TikTok-Style Recommender System

A recommendation system inspired by TikTok, built for the Recommender Systems elective.

The goal is **not** to copy TikTok's production infrastructure. The goal is to understand the core ideas behind modern recommender systems:

- User modelling
- Item modelling
- Behavioural signals
- Recommendation algorithms
- Ranking
- Evaluation

> **Ultimate objective:** understand the principles that make modern recommendation systems so effective, rather than build TikTok itself.

---

## Data

A synthetic TikTok-style dataset made of three files:

| File | Contents |
|---|---|
| `users.csv` | User profiles |
| `videos.csv` | Video metadata |
| `interactions.csv` | Viewing sessions, interaction histories, engagement signals, timestamps |

The data supports experiments with:

- Content-based filtering
- Collaborative filtering
- Hybrid recommendation
- Other methods, such as sequential recommendation

> ⚠️ **The dataset is synthetic.** Behavioural patterns were generated from predefined assumptions about user preferences and engagement. Results show **recommender-system methodology**, not performance on a real production platform. Keep this in mind when interpreting results and writing the discussion.

---

## Problem Formulation

The system outputs a **ranked list of videos for a user**.

- ❌ Not: *"Will the user interact with this video?"* (classification)
- ✅ Instead: *"Which videos should appear at the top of the feed?"* (ranking)

The dataset holds **implicit feedback** (views, completions, likes, skips), not explicit ratings. The ranking formulation follows from the **one-class nature** of these signals (see Study Materials: Day 1, Section 3 and Day 2, Section 5).

---

## Required Pipeline

The system must follow the reduced **retrieval → ranking → reordering** pipeline (Study Materials: Day 4, Section 2). Each stage may be kept simple.

```
 all videos
     │
     ▼
┌─────────────────────────┐
│ 1. Candidate generation │  e.g. embedding similarity (user ↔ video)
└─────────────────────────┘
     │  candidates (e.g. top 100)
     ▼
┌─────────────────────────┐
│ 2. Ranking model        │  scores candidates using engagement signals
└─────────────────────────┘
     │  ranked list
     ▼
┌─────────────────────────┐
│ 3. Reordering           │  diversity, e.g. cap videos per category
└─────────────────────────┘
     │
     ▼
 final top-10 feed
```

1. **Candidate generation**: e.g. embedding similarity.
2. **Ranking model**: over engagement signals.
3. **Reordering**: attends to diversity. Limiting the number of videos per category is enough.

---

## Evaluation

### Required metrics (Study Materials: Day 5, Section 2)

- **NDCG@10**: do relevant videos appear near the top of the ranked feed?
- **Recall@10**: does the recommender find videos the user is likely to engage with?

Together they assess whether the system **finds** relevant content and whether it **ranks** that content well. NDCG@10 and Recall@10 are the required metrics for comparing models.

Other cut-offs are allowed (e.g. **Recall@100** for the candidate-generation stage) **if you justify** why that cut-off is meaningful for the system.

### Avoid errors of method (Study Materials: Day 5, Section 4)

- **Temporal split, not random.** Train on earlier interactions, evaluate on later ones. Interactions are ordered in time, so a random split leaks future information.
- **Popularity baseline.** Always compare against "recommend the most popular videos", which can score deceptively well.
- **Beyond-accuracy metric.** Report at least one of **coverage**, **novelty** or **diversity** (Day 5, Section 3) next to NDCG@10 and Recall@10, so the effect of the reordering step is visible.

---

## Deliverables

- [ ] A working recommendation model (full retrieval → ranking → reordering pipeline)
- [ ] A comparison with a **different type of model architecture** (tip: pick one from a paper)
- [ ] A popularity baseline
- [ ] Evaluation: NDCG@10, Recall@10 and at least one beyond-accuracy metric, on a temporal split
- [ ] A discussion of design choices, including responsibility considerations (Day 4, Section 6):
  - Feedback loops
  - Popularity bias
  - Engagement as a proxy objective
- [ ] *(Ideally)* A simple interactive demo for exploring the system's recommendations

---

## Notes for AI Coding Assistants

- Treat the task as **top-K ranking on implicit feedback**, not rating prediction or binary classification.
- Before modelling, inspect the CSVs (columns, dtypes, timestamp range, signal types) and do not assume column names.
- Split by **time** (per-user or global temporal cut-off) before any feature engineering or embedding training, to avoid leakage.
- Keep the three pipeline stages as separate, swappable components so baselines and alternative architectures can be plugged in and compared under the same evaluation.
- Every model, including the popularity baseline, must be evaluated with the **same** split and metric code.
- Report results with and without the reordering step to show its effect on diversity / coverage / novelty against NDCG@10 and Recall@10.

---

## References

- [Study Materials, Recommender Systems elective (BUas ADS&AI)](https://adsai.buas.nl/Electives/RecommenderSystems/#study-materials)
