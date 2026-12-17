"""Ranking and beyond-accuracy metrics, and one `evaluate` function used for every model.

Every model hands in the same thing: a dict {user_id: [video_id, ...]} with its ranked recommendations.
"""
import math
from itertools import combinations

import pandas as pd


def ndcg_at_k(recommended, relevant, k=10):
    """NDCG@k with binary relevance (Day 5 §2, Ch. 7 §7.5.3).

    A hit at position i (1, 2, ...) adds 1 / log2(i + 1), so hits near the top count more. We divide by the
    best possible score for this user (all of the first min(#relevant, k) positions are hits), so a perfect
    list scores 1.
    """
    dcg = sum(1 / math.log2(i + 2) for i, video in enumerate(recommended[:k]) if video in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def recall_at_k(recommended, relevant, k=10):
    """Share of the user's relevant videos that appear in the top k (Day 5 §2, Ch. 7 §7.5.4)."""
    if not relevant:
        return 0.0
    return len(set(recommended[:k]) & relevant) / len(relevant)


def diversity_at_k(recommended, video_category, k=10):
    """1 - intra-list similarity (Day 5 §3, Ch. 7 §7.3.6).

    Two videos count as similar if they share a category. 1.0 = all videos from different categories,
    0.0 = all from one category.
    """
    categories = [video_category[v] for v in recommended[:k]]
    pairs = list(combinations(categories, 2))
    if not pairs:
        return 0.0
    return 1 - sum(a == b for a, b in pairs) / len(pairs)


def coverage(recommendations, n_videos):
    """Share of the catalogue that appears in at least one user's list (Day 5 §3, Ch. 7 §7.3.2).

    Low coverage means everyone is sent to the same few videos: the popularity bias of Day 4 §6.
    """
    shown = set()
    for videos in recommendations.values():
        shown.update(videos)
    return len(shown) / n_videos


def evaluate(recommendations, targets, video_category, n_videos, k=10):
    """Score one model.

    recommendations: {user_id: ranked list of video ids}
    targets:         {user_id: set of relevant video ids}, from split.relevant_targets()
    Returns (summary, per_user): the mean of each metric over the users in `targets` plus catalogue
    coverage, and a table with the metric values per user.
    """
    rows = []
    for user, relevant in targets.items():
        recommended = list(recommendations[user])[:k]
        rows.append({
            "user_id": user,
            f"NDCG@{k}": ndcg_at_k(recommended, relevant, k),
            f"Recall@{k}": recall_at_k(recommended, relevant, k),
            f"Diversity@{k}": diversity_at_k(recommended, video_category, k),
        })
    per_user = pd.DataFrame(rows).set_index("user_id")

    summary = per_user.mean()
    summary["Coverage"] = coverage({u: list(recommendations[u])[:k] for u in targets}, n_videos)
    return summary, per_user
