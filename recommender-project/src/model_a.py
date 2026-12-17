"""Model A: the three-stage pipeline (Day 4 §2, Ch. 6).

    ~1,000 videos -> [1] ~100 candidates per user -> [2] ranked candidates -> [3] top-10 feed

Stage 1  candidate generation: implicit ALS (Hu, Koren & Volinsky 2008) gives every user and video a vector;
         the unseen videos whose vectors match the user's best become candidates.
Stage 2  ranking: logistic regression predicts how likely each candidate is to be relevant, from the stage-1
         score and the user's engagement with the video's category.
Stage 3  reordering: at most N videos per category in the top 10.
"""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .split import is_relevant, seen_videos


# --------------------------------------------------------------------------------------------- stage 1
def confidence_strength(history):
    """One row per positive user-video pair, with how strong the evidence is (design choice 2).

    A pair is positive if at least one of its interactions meets the relevance rule (completion >= 0.5).
    Its strength = number of relevant views + likes + shares + comments: a re-watch or an explicit action
    makes us more confident that the user really likes the video. All other pairs are unknown, not negative.
    """
    relevant = history[is_relevant(history)]
    pairs = relevant.groupby(["user_id", "video_id"]).agg(
        views=("interaction_id", "size"), liked=("liked", "sum"),
        shared=("shared", "sum"), commented=("commented", "sum"))
    return pairs.sum(axis=1).rename("strength").reset_index()


class ImplicitALS:
    """Matrix factorisation for implicit feedback (Hu et al. 2008; Day 2 §3, §5; Ch. 3 §3.6).

    Every user and every video gets a vector of `factors` numbers. The model wants the dot product
    user · video to be close to 1 for positive pairs and close to 0 for all other pairs, and it cares more
    about pairs with a high confidence c = 1 + alpha * strength. ALS (alternating least squares) fixes the
    video vectors and solves every user vector exactly, then the other way round, and repeats.
    """

    def __init__(self, factors=32, reg=0.1, alpha=10.0, iterations=15, seed=0):
        self.factors, self.reg, self.alpha = factors, reg, alpha
        self.iterations, self.seed = iterations, seed

    def fit(self, history):
        pairs = confidence_strength(history)
        # Only videos with at least one positive pair can get a meaningful vector (design choice 4).
        self.user_ids = np.array(sorted(history["user_id"].unique()))
        self.video_ids = np.array(sorted(pairs["video_id"].unique()))
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        video_index = {v: i for i, v in enumerate(self.video_ids)}

        rows = pairs["user_id"].map(self.user_index).to_numpy()
        cols = pairs["video_id"].map(video_index).to_numpy()
        conf = 1 + self.alpha * pairs["strength"].to_numpy()
        # For every user: which videos are positive and how confident we are (and the same per video).
        by_user = [(cols[rows == u], conf[rows == u]) for u in range(len(self.user_ids))]
        by_video = [(rows[cols == v], conf[cols == v]) for v in range(len(self.video_ids))]

        rng = np.random.default_rng(self.seed)
        users = rng.normal(0, 0.01, (len(self.user_ids), self.factors))
        videos = rng.normal(0, 0.01, (len(self.video_ids), self.factors))
        for _ in range(self.iterations):
            users = self._solve(videos, by_user)
            videos = self._solve(users, by_video)
        self.user_vectors, self.video_vectors = users, videos
        self.seen = seen_videos(history)
        return self

    def _solve(self, fixed, groups):
        """Solve the vectors of one side while the other side is fixed (Hu et al. 2008, eq. 4).

        For one user: x = (Y^T C Y + reg * I)^-1 Y^T C p. C is 1 for all unknown pairs, so Y^T Y is the same for
        every user and is computed once; only the positive pairs add an extra term.
        """
        shared = fixed.T @ fixed + self.reg * np.eye(self.factors)
        solved = np.zeros((len(groups), self.factors))
        for i, (idx, conf) in enumerate(groups):
            if len(idx) == 0:
                continue                       # no positives: the vector stays 0
            pos = fixed[idx]
            A = shared + (pos.T * (conf - 1)) @ pos
            b = pos.T @ conf                   # p = 1 for the positives, 0 elsewhere
            solved[i] = np.linalg.solve(A, b)
        return solved

    def candidates(self, users, n=100):
        """Stage 1 output: per user, the n unseen videos with the highest score user · video, best first."""
        rows = []
        for user in users:
            scores = self.video_vectors @ self.user_vectors[self.user_index[user]]
            seen = self.seen.get(user, set())
            order = [j for j in np.argsort(-scores, kind="stable") if self.video_ids[j] not in seen][:n]
            rows.append(pd.DataFrame({"user_id": user, "video_id": self.video_ids[order],
                                      "als_score": scores[order], "als_rank": np.arange(1, len(order) + 1)}))
        return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------------------------- stage 2
ENGAGEMENT = ["cat_view_share", "cat_completion", "cat_like_rate", "cat_skip_rate"]
FEATURES = ["als_score"] + ENGAGEMENT


def category_engagement(history, video_category):
    """Per user and category, the four engagement signals from the brief, counted in `history` only.

    Per-video rates are noise in this data (EDA §6), but the user x category match drives engagement, so we
    measure engagement per category: share of the user's views, average completion, like rate and skip rate.
    """
    h = history.assign(category=history["video_id"].map(video_category),
                       skipped=history["interaction_type"].eq("skip"))
    per_category = h.groupby(["user_id", "category"]).agg(
        views=("interaction_id", "size"), cat_completion=("completion_rate", "mean"),
        cat_like_rate=("liked", "mean"), cat_skip_rate=("skipped", "mean"))
    per_category["cat_view_share"] = per_category["views"] / per_category.groupby("user_id")["views"].transform("sum")
    return per_category[ENGAGEMENT].reset_index()


def add_features(candidates, history, video_category):
    """Attach the ranking features to every candidate (one row per user-video pair)."""
    rows = candidates.assign(category=candidates["video_id"].map(video_category))
    rows = rows.merge(category_engagement(history, video_category), on=["user_id", "category"], how="left")
    # A category the user never watched gets 0 for every signal: there is no evidence of engagement.
    rows[ENGAGEMENT] = rows[ENGAGEMENT].fillna(0)
    return rows


def add_labels(rows, targets):
    """label = 1 if the candidate is one of the user's relevant videos in the next period, else 0."""
    hit = [video in targets.get(user, ()) for user, video in zip(rows["user_id"], rows["video_id"])]
    return rows.assign(label=np.array(hit, dtype=int))


class Ranker:
    """Logistic regression on the candidate features (Day 4 §2, Ch. 6).

    Features are standardised first, so the learned weights are comparable: a bigger weight means the
    signal matters more for being relevant.
    """

    def fit(self, rows):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.model.fit(rows[FEATURES], rows["label"])
        return self

    def weights(self):
        return pd.Series(self.model[-1].coef_[0], index=FEATURES)

    def rank(self, rows):
        """Add the predicted probability and sort every user's candidates from most to least likely."""
        rows = rows.assign(p_relevant=self.model.predict_proba(rows[FEATURES])[:, 1])
        return rows.sort_values(["user_id", "p_relevant"], ascending=[True, False], kind="stable")


# --------------------------------------------------------------------------------------------- stage 3
def category_cap(ranked_videos, video_category, n_per_category=3, k=10):
    """Walk down the ranked list and skip a video when its category already has n videos in the feed.

    If the candidates hold too few categories to fill k slots, the best skipped videos fill the rest.
    """
    feed, skipped, counts = [], [], Counter()
    for video in ranked_videos:
        category = video_category[video]
        if counts[category] < n_per_category:
            feed.append(video)
            counts[category] += 1
            if len(feed) == k:
                return feed
        else:
            skipped.append(video)
    return (feed + skipped)[:k]


# --------------------------------------------------------------------------------------------- helpers
def top_k(ranked_rows, k=10):
    """{user: first k videos} from a table that is already sorted per user."""
    return ranked_rows.groupby("user_id", sort=False)["video_id"].agg(lambda s: list(s)[:k]).to_dict()


def feeds_with_cap(ranked_rows, video_category, n_per_category=3, k=10):
    """{user: top-k feed after the category cap}."""
    return {user: category_cap(list(group["video_id"]), video_category, n_per_category, k)
            for user, group in ranked_rows.groupby("user_id", sort=False)}


def model_a_feeds(split, valid_targets, users, video_category, als_settings, n_candidates=100, n_per_category=3):
    """Run all of Model A exactly as in notebook 03 and return the feeds without and with reordering.

    The ranker learns fit -> validation; stage 1 is then retrained on fit + validation to serve `users`.
    """
    als_fit = ImplicitALS(**als_settings).fit(split.fit)
    rows = add_features(als_fit.candidates(list(valid_targets), n_candidates), split.fit, video_category)
    ranker = Ranker().fit(add_labels(rows, valid_targets))
    als = ImplicitALS(**als_settings).fit(split.train)
    ranked = ranker.rank(add_features(als.candidates(users, n_candidates), split.train, video_category))
    return top_k(ranked), feeds_with_cap(ranked, video_category, n_per_category)
