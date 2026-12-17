"""Model B: DeepFM (Guo et al. 2017), the model used in the experiments of the Monolith paper (Liu et al. 2022).

Every input field (user id, video id, video category) gets its own embedding. Two parts read the SAME
embeddings and their scores are added:
- the FM part (factorisation machine) scores every pair of fields with a dot product, e.g. user x category;
- the deep part (a small neural network) reads all embeddings together and can learn non-linear patterns.
The sum goes through a sigmoid: the probability that the user finds the video relevant (Day 4 §3, §5).
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from .split import is_relevant, seen_videos


class DeepFM(nn.Module):
    """The network itself. Input: a batch of rows (user index, video index, category index)."""

    def __init__(self, field_sizes, dim=16, hidden=(64, 32), dropout=0.1):
        super().__init__()
        # One embedding row per id: with 500 users and 1,000 videos nothing has to share a row
        # (that is what Monolith's collisionless table guarantees at a much bigger scale).
        self.embeddings = nn.ModuleList(nn.Embedding(n, dim) for n in field_sizes)
        self.linear = nn.ModuleList(nn.Embedding(n, 1) for n in field_sizes)   # one weight per id (first order)
        self.bias = nn.Parameter(torch.zeros(1))
        layers, size = [], dim * len(field_sizes)
        for width in hidden:
            layers += [nn.Linear(size, width), nn.ReLU(), nn.Dropout(dropout)]
            size = width
        self.mlp = nn.Sequential(*layers, nn.Linear(size, 1))
        for table in self.embeddings:
            nn.init.normal_(table.weight, std=0.01)
        for table in self.linear:
            nn.init.zeros_(table.weight)

    def forward(self, x):
        emb = torch.stack([table(x[:, f]) for f, table in enumerate(self.embeddings)], dim=1)  # (batch, fields, dim)
        first_order = self.bias + sum(table(x[:, f]) for f, table in enumerate(self.linear)).squeeze(1)
        # FM: the sum of the dot products of all field pairs, computed in one go as 0.5 * ((sum v)^2 - sum v^2).
        fm = 0.5 * (emb.sum(dim=1).pow(2) - emb.pow(2).sum(dim=1)).sum(dim=1)
        deep = self.mlp(emb.flatten(start_dim=1)).squeeze(1)
        return first_order + fm + deep          # a logit; the sigmoid is applied in the loss


class DeepFMRecommender:
    """Trains DeepFM on relevant pairs vs. random unseen videos and recommends the top-k unseen videos.

    Positives: user-video pairs that meet the relevance rule in the history.
    Negatives: for every positive, `negatives` random videos the user has not interacted with, drawn again
    every epoch. Loss: binary cross-entropy.
    """

    def __init__(self, video_category, dim=16, negatives=4, lr=1e-3, batch_size=1024, seed=0):
        self.video_category = video_category
        self.dim, self.negatives, self.lr, self.batch_size, self.seed = dim, negatives, lr, batch_size, seed

    def prepare(self, history):
        """Index the ids, collect the positives and build an untrained network."""
        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)
        # Only videos that appear in the history can be learned and recommended (design choice 4).
        self.user_ids = np.array(sorted(history["user_id"].unique()))
        self.video_ids = np.array(sorted(history["video_id"].unique()))
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.video_index = {v: i for i, v in enumerate(self.video_ids)}
        categories = sorted({self.video_category[v] for v in self.video_ids})
        self.categories = categories             # row i of the category embedding belongs to categories[i]
        self.video_cat = np.array([categories.index(self.video_category[v]) for v in self.video_ids])

        u = history["user_id"].map(self.user_index).to_numpy()
        v = history["video_id"].map(self.video_index).to_numpy()
        self.seen = np.zeros((len(self.user_ids), len(self.video_ids)), dtype=bool)
        self.seen[u, v] = True
        relevant = history[is_relevant(history)].drop_duplicates(["user_id", "video_id"])
        self.pos_users = relevant["user_id"].map(self.user_index).to_numpy()
        self.pos_videos = relevant["video_id"].map(self.video_index).to_numpy()

        self.model = DeepFM([len(self.user_ids), len(self.video_ids), len(categories)], dim=self.dim)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.loss_fn = nn.BCEWithLogitsLoss()
        return self

    def _rows(self, users, videos):
        return torch.as_tensor(np.stack([users, videos, self.video_cat[videos]], axis=1), dtype=torch.long)

    def _sample_negatives(self):
        users = np.repeat(self.pos_users, self.negatives)
        videos = self.rng.integers(0, len(self.video_ids), len(users))
        clash = self.seen[users, videos]
        while clash.any():                       # redraw the ones the user has seen
            videos[clash] = self.rng.integers(0, len(self.video_ids), clash.sum())
            clash = self.seen[users, videos]
        return users, videos

    def train_epoch(self):
        """One pass over all positives plus freshly drawn negatives. Returns the mean loss."""
        neg_users, neg_videos = self._sample_negatives()
        x = self._rows(np.concatenate([self.pos_users, neg_users]), np.concatenate([self.pos_videos, neg_videos]))
        y = torch.cat([torch.ones(len(self.pos_users)), torch.zeros(len(neg_users))])
        order = torch.randperm(len(y))
        self.model.train()
        total = 0.0
        for start in range(0, len(y), self.batch_size):
            batch = order[start:start + self.batch_size]
            loss = self.loss_fn(self.model(x[batch]), y[batch])
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += loss.item() * len(batch)
        return total / len(y)

    def fit(self, history, epochs=10):
        self.prepare(history)
        self.losses = [self.train_epoch() for _ in range(epochs)]
        return self

    @torch.no_grad()
    def scores(self, user):
        """Predicted logit for every known video, for one user."""
        self.model.eval()
        videos = np.arange(len(self.video_ids))
        return self.model(self._rows(np.full(len(videos), self.user_index[user]), videos)).numpy()

    def recommend(self, users, k=10):
        """Top-k unseen videos per user, by predicted probability."""
        recommendations = {}
        for user in users:
            s = self.scores(user)
            s[self.seen[self.user_index[user]]] = -np.inf     # never recommend what the user has seen
            recommendations[user] = list(self.video_ids[np.argsort(-s, kind="stable")[:k]])
        return recommendations
