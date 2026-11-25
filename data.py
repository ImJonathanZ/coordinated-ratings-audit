"""Load MovieLens 1M and make a fixed per user train/val/test split."""
import os

import numpy as np
import pandas as pd


# Anime subsample (only used when data_dir holds the Kaggle rating.csv)
ANIME_N_USERS = 10000     # users sampled at random from those with enough ratings
ANIME_MIN_USER = 20       # same floor as ML-1M, where every user has at least 20 ratings
ANIME_MIN_ITEM = 5        # drop anime with fewer ratings than this inside the sample


def is_anime(data_dir):
    return os.path.exists(os.path.join(data_dir, "rating.csv"))


def rating_scale(data_dir):
    """(highest rating, lowest rating counted as relevant for Recall@10).

    ML-1M is 1..5 with relevant >= 4. Anime is 1..10; relevant >= 8 keeps the same
    "top 2/5ths of the scale" idea (8, 9, 10 vs 4, 5).
    """
    return (10.0, 8.0) if is_anime(data_dir) else (5.0, 4.0)


def load_anime(data_dir, seed=0):
    """Read the CooperUnion Kaggle rating.csv (user_id, anime_id, rating) and subsample it.

    1. Drop rating == -1 (watched but not rated). MF needs explicit ratings, so these
       rows are removed everywhere (train, eval, "rated" sets).
    2. Drop duplicate (user, anime) rows, keeping the last.
    3. Keep users with >= ANIME_MIN_USER ratings, then sample ANIME_N_USERS of them (seed 0).
    4. Repeatedly drop anime with < ANIME_MIN_ITEM ratings and users with < ANIME_MIN_USER
       ratings inside the sample until nothing changes.
    There are no timestamps, so timestamp is set to 0 (MF does not use it).
    """
    df = pd.read_csv(os.path.join(data_dir, "rating.csv"))
    df.columns = ["orig_user", "orig_item", "rating"]
    df = df[df["rating"] > 0]
    df = df.drop_duplicates(["orig_user", "orig_item"], keep="last")
    counts = df["orig_user"].value_counts()
    pool = np.sort(counts[counts >= ANIME_MIN_USER].index.values)
    rng = np.random.default_rng(seed)
    keep = rng.choice(pool, size=min(ANIME_N_USERS, len(pool)), replace=False)
    df = df[df["orig_user"].isin(keep)]
    while True:
        n = len(df)
        ic = df["orig_item"].value_counts()
        df = df[df["orig_item"].isin(ic[ic >= ANIME_MIN_ITEM].index)]
        uc = df["orig_user"].value_counts()
        df = df[df["orig_user"].isin(uc[uc >= ANIME_MIN_USER].index)]
        if len(df) == n:
            break
    df = df.sort_values(["orig_user", "orig_item"]).reset_index(drop=True)
    df["timestamp"] = 0
    return df


def load_ratings(data_dir="data/ml-1m"):
    """Read ratings.dat (UserID::MovieID::Rating::Timestamp) into a DataFrame.

    Users and items are reindexed to 0..n-1 so they can be used as embedding ids.
    The original ids are kept in the columns orig_user and orig_item.
    """
    if is_anime(data_dir):
        df = load_anime(data_dir)
    else:
        path = os.path.join(data_dir, "ratings.dat")
        df = pd.read_csv(path, sep="::", engine="python",
                         names=["orig_user", "orig_item", "rating", "timestamp"])
    df["user"] = df["orig_user"].astype("category").cat.codes.astype(np.int64)
    df["item"] = df["orig_item"].astype("category").cat.codes.astype(np.int64)
    df["rating"] = df["rating"].astype(np.float32)
    return df[["user", "item", "rating", "timestamp", "orig_user", "orig_item"]]


def load_titles(data_dir="data/ml-1m"):
    """Read movies.dat (MovieID::Title::Genres). Returns orig_item -> title."""
    if is_anime(data_dir):
        path = os.path.join(data_dir, "anime.csv")
        if not os.path.exists(path):
            return {}
        a = pd.read_csv(path)
        return dict(zip(a["anime_id"], a["name"]))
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
