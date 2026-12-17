# 5 · ClickClock demo

**ClickClock** is a one-page Streamlit app that shows our recommendations as a TikTok-style vertical feed.
You pick a user and a model, and the app shows the user's top-10 feed, with a short note on each video
explaining why the model chose it.

It is meant for anyone who wants to *see* the system rather than read tables: a mentor checking the project,
or an audience at a presentation. It makes three things from this report visible for a single user: what
each model recommends, what the diversity rule changes, and which recommended videos the user really watched
later.

The code is in [demo/app.py](../demo/app.py).

## How to launch it

With the `recommender-systems` environment active (see the [setup](../README.md#setup)), from inside
`recommender-project/`:

```bash
cd demo
streamlit run app.py
```

The app opens at <http://localhost:8501>. Start it from inside `demo/` so that the dark theme in
`demo/.streamlit/config.toml` is used. On the first load, the app trains all models exactly as the notebooks
do, which takes about 20 seconds. After that, every switch is instant. Stop it with `Ctrl+C` in the
terminal.

## Walkthrough

### 1. Pick a user

![ClickClock with user u_00005 and Model A](../figures/demo_overview.png)

The page has three columns:
- **Left:** the controls, and the user's history before the cut-off (top categories and recent videos).
- **Middle:** the feed. Scroll inside the phone to move through the 10 videos.
- **Right:** the feed at a glance, a short explanation of the model, and its scores on all 280 test users.

The app opens on `u_00005`, a user who mostly watches Comedy (43%) and Sports (37%).

### 2. Read why you see a video

![A video card with its "why you see this" note](../figures/demo_card_why.png)

Each card shows a placeholder visual, the category, the creator and engagement counts from before the
cut-off. The **"Why you see this"** box follows Model A's stages: ① the video's rank among the 100
candidates, ② the ranker's probability and the user's habits in that category, and ③, when it applies, that
the video was moved up for variety. This Sports video was ranked #28 by the ranker. It reached position 4
because higher-ranked Comedy videos were skipped by the cap.

### 3. Switch the diversity rule

![The feed at a glance with the diversity rule on and off](../figures/demo_diversity_on_off.png)

Switch the **Diversity rule** toggle. With the rule off, the feed is 10 Comedy videos. With it on, the feed
spreads over 4 categories, and one of the two videos the user watched later drops out. This is the
accuracy-for-diversity trade-off from the [conclusions](04_conclusions.md#beyond-accuracy-the-effect-of-reordering),
shown for one user.

### 4. Compare the models

![The same user with Model B](../figures/demo_model_b.png)

Choose **Model B · DeepFM**. For the same user, DeepFM fills the feed mostly with Sports, which it ranks as
the user's second category. Choose **Popularity baseline** to see the same list that everyone gets.

## What you can change

| Control | What it does |
|---|---|
| **User** | Any of the 500 users. **Random user** picks one at random. |
| **Model** | Model A (three-stage pipeline), Model B (DeepFM) or the popularity baseline. |
| **Diversity rule** | Turns Model A's stage 3 (max 3 per category) on or off. It is greyed out for the other models. |
| **Show what the user watched later** | Marks the videos the user watched at least half of in the test period, and shows the hits and NDCG@10 for this user. |

The number of results is fixed at **10**, because every metric in the report is measured at 10.

## Known limitations

- **No real videos.** The dataset has no titles or video files, so the visuals and titles are placeholders.
  The category, creator, hashtags and counts are real values from the data.
- **One user is a noisy sample.** A single user's NDCG@10 moves a lot between users and models. The scores
  across all 280 test users in the right panel are the ones that count.
- **Cold users always get the popularity list,** whichever model is selected (design choice 4).
- **The feed does not learn.** Scrolling or switching doesn't update the models. They are trained once, on
  data from before the cut-off.
- **"Watched later" only covers the test period**, and only videos that are new to the user and that they
  watched at least half of, the same targets as in the evaluation.
- **Local only.** The demo runs on your own machine. The first load takes about 20 seconds because all
  models are trained at startup.

---

[← Previous: 4 · Results and conclusions](04_conclusions.md) · [Back to the start: README →](../README.md)
