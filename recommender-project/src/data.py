"""Load the three project CSV files: users, videos and interactions.

The raw data live in `recommender-project/data/`; this module only reads them.
Every notebook loads the data through these functions, so all steps see exactly the same
columns, types and (for interactions) the same time order.
"""
from pathlib import Path

import pandas as pd

# recommender-project/src/data.py -> parents[1] is the recommender-project folder.
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_users(data_dir=DATA_DIR):
    """One row per user.

    `preferred_categories` is stored as "Music|News|Travel"; we split it into a list
    so that membership checks ("is this category one the user prefers?") are easy.
    """
    users = pd.read_csv(Path(data_dir) / "users.csv")
    users["preferred_categories"] = users["preferred_categories"].str.split("|")
    return users


def load_videos(data_dir=DATA_DIR):
    """One row per video, with `upload_date` as a date and `hashtags` as a list."""
    videos = pd.read_csv(Path(data_dir) / "videos.csv", parse_dates=["upload_date"])
    videos["hashtags"] = videos["hashtags"].str.split("|")
    return videos


def load_interactions(data_dir=DATA_DIR):
    """One row per interaction (a user watching a video), sorted by time.

    The raw file is NOT in time order. We sort here because every later step relies on
    it: the temporal split (train on the past, test on the future) and the watch
    sequences used by a sequential model. `interaction_id` breaks ties so the order is
    always the same.
    """
    inter = pd.read_csv(Path(data_dir) / "interactions.csv",
                        parse_dates=["interaction_timestamp"])
    inter = inter.sort_values(["interaction_timestamp", "interaction_id"], kind="stable")
    return inter.reset_index(drop=True)


def load_all(data_dir=DATA_DIR):
    """Return (users, videos, interactions) in one call."""
    return load_users(data_dir), load_videos(data_dir), load_interactions(data_dir)
