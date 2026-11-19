"""Load MovieLens 1M and make a fixed per user train/val/test split."""
import os

import numpy as np
import pandas as pd


def load_ratings(data_dir="data/ml-1m"):
    """Read ratings.dat (UserID::MovieID::Rating::Timestamp) into a DataFrame.

    Users and items are reindexed to 0..n-1 so they can be used as embedding ids.
    The original ids are kept in the columns orig_user and orig_item.
    """
    path = os.path.join(data_dir, "ratings.dat")
    df = pd.read_csv(path, sep="::", engine="python",
                     names=["orig_user", "orig_item", "rating", "timestamp"])
    df["user"] = df["orig_user"].astype("category").cat.codes.astype(np.int64)
    df["item"] = df["orig_item"].astype("category").cat.codes.astype(np.int64)
    df["rating"] = df["rating"].astype(np.float32)
    return df[["user", "item", "rating", "timestamp", "orig_user", "orig_item"]]


def load_titles(data_dir="data/ml-1m"):
    """Read movies.dat (MovieID::Title::Genres). Returns orig_item -> title."""
    path = os.path.join(data_dir, "movies.dat")
    if not os.path.exists(path):
        return {}
    movies = pd.read_csv(path, sep="::", engine="python", encoding="latin-1",
                         names=["orig_item", "title", "genres"])
    return dict(zip(movies["orig_item"], movies["title"]))


def split_per_user(df, val_frac=0.1, test_frac=0.1, seed=0):
    """Randomly hold out val_frac and test_frac of each user's ratings.

    The split seed stays fixed (0) for the whole project so every condition is
    compared on the same held out data. Every user keeps at least one train rating.
    Returns (train, val, test) DataFrames.
    """
    rng = np.random.default_rng(seed)
    r = rng.random(len(df))
    # rank each rating inside its user by the random number, as a fraction
    order = pd.Series(r, index=df.index).groupby(df["user"]).rank(method="first")
    counts = df.groupby("user")["user"].transform("size")
    frac = (order - 1) / counts
    test_mask = frac < test_frac
    val_mask = (frac >= test_frac) & (frac < test_frac + val_frac)
    train_mask = ~(test_mask | val_mask)
    return (df[train_mask].reset_index(drop=True),
            df[val_mask].reset_index(drop=True),
            df[test_mask].reset_index(drop=True))


def split_leave_last_out(df):
    """Temporal leave last out split, the standard setup for sequential models.

    Each user's ratings are ordered by (timestamp, item), the same order SASRec reads
    them in. The last rating goes to test, the second last to val, the rest to train.
    Every ML-1M user has at least 20 ratings, so train is never empty.
    Returns (train, val, test) DataFrames.
    """
    d = df.sort_values(["user", "timestamp", "item"], kind="stable")
    pos_from_end = d.groupby("user").cumcount(ascending=False)
    return (d[pos_from_end >= 2].reset_index(drop=True),
            d[pos_from_end == 1].reset_index(drop=True),
            d[pos_from_end == 0].reset_index(drop=True))
