"""Temporal split and relevance targets, shared by every model.

We train on the past and test on the future (Day 5 §4, Ch. 7 §7.4.2): a random split would let a model
learn from interactions that happen after the ones it is tested on.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Relevance rule chosen in the EDA (01_eda.ipynb, §8): the user watched at least half of the video.
RELEVANCE_THRESHOLD = 0.5


def is_relevant(df):
    """True for interactions that count as evidence of interest (completion >= 0.5).

    Skips always have completion <= 0.2, so they are excluded automatically.
    """
    return df["completion_rate"] >= RELEVANCE_THRESHOLD


@dataclass
class Split:
    """The three time blocks. `train` (= fit + validation) is used for the final models."""
    fit: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    fit_end: pd.Timestamp
    valid_end: pd.Timestamp

    @property
    def train(self):
        return pd.concat([self.fit, self.valid])


def temporal_split(interactions, fit_frac=0.7, valid_frac=0.1):
    """Split interactions by time with one global cut-off per block.

    - fit:        the first 70% of interactions, for training while we tune settings
    - validation: the next 10%, to choose settings (and to train the stage-2 ranker later)
    - test:       the last 20%, touched only for the final numbers
    One global cut-off mirrors deployment: a system is trained up to a date and serves what comes after.
    """
    times = interactions["interaction_timestamp"]
    fit_end = times.quantile(fit_frac)
    valid_end = times.quantile(fit_frac + valid_frac)
    return Split(
        fit=interactions[times <= fit_end],
        valid=interactions[(times > fit_end) & (times <= valid_end)],
        test=interactions[times > valid_end],
        fit_end=fit_end,
        valid_end=valid_end,
    )


def relevant_targets(history, future, cold=False):
    """What a model should find: per user, the set of videos that are relevant in `future`.

    Only videos the user did not interact with in `history` count, because we only recommend new videos
    (re-watching history is not discovery).
    cold=False -> users WITH history (the main evaluation)
    cold=True  -> users WITHOUT history (cold start, reported separately)
    """
    relevant = future[is_relevant(future)]
    has_history = relevant["user_id"].isin(set(history["user_id"]))
    relevant = relevant[~has_history] if cold else relevant[has_history]

    seen = set(zip(history["user_id"], history["video_id"]))
    is_new = np.array([(u, v) not in seen for u, v in zip(relevant["user_id"], relevant["video_id"])],
                      dtype=bool)
    return relevant[is_new].groupby("user_id")["video_id"].agg(set).to_dict()


def seen_videos(history):
    """Per user, the set of videos they interacted with in `history` (these are never recommended)."""
    return history.groupby("user_id")["video_id"].agg(set).to_dict()
