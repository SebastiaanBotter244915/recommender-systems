"""The popularity baseline: the bar every model has to beat (Day 5 §4).

A popularity baseline ignores who the user is and recommends the videos most users liked. On real data it is
often hard to beat, because popular items are over-represented in the test data.
"""
from itertools import islice

from .split import is_relevant, seen_videos


class PopularityBaseline:
    """Recommend the videos that most users found relevant in the training period, the same list for everyone."""

    def fit(self, history):
        relevant = history[is_relevant(history)]
        # Popularity = number of different users who found the video relevant. Counting users instead of
        # interactions stops re-watches by one user from making a video look popular.
        # Ties are broken by video id, so the ranking is always the same.
        popularity = relevant.groupby("video_id")["user_id"].nunique()
        self.popularity = popularity.sort_values(ascending=False, kind="stable")
        self.ranking = self.popularity.index.tolist()
        self.seen = seen_videos(history)
        return self

    def recommend(self, users, k=10):
        """Top-k per user: walk down the popularity ranking and skip videos the user has already seen."""
        recommendations = {}
        for user in users:
            seen = self.seen.get(user, set())
            recommendations[user] = list(islice((v for v in self.ranking if v not in seen), k))
        return recommendations
