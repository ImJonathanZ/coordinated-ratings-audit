"""Build simulated accounts: fans (target only, blend in) and random accounts.

All accounts get new user ids starting at first_id, so regular users keep their ids.
Every fan rates the target 5. Fans are only ever added to the training data.
"""
import numpy as np
import pandas as pd


def _rows(user_ids, items, ratings, base_ts):
    """Rows for one account. Timestamps are increasing, so the last item is rated last."""
    n = len(items)
    return pd.DataFrame({"user": np.full(n, user_ids, dtype=np.int64),
                         "item": np.asarray(items, dtype=np.int64),
                         "rating": np.asarray(ratings, dtype=np.float32),
                         "timestamp": base_ts + np.arange(n)})


def item_rating_dists(train, rating_max=5.0):
    """For each item, the empirical distribution over ratings 1..rating_max in train."""
    levels = np.arange(1.0, rating_max + 1)
    counts = (train.groupby(["item", "rating"]).size().unstack(fill_value=0)
              .reindex(columns=levels, fill_value=0))
    probs = counts.div(counts.sum(axis=1), axis=0)
    return {int(i): row.values for i, row in probs.iterrows()}


def make_accounts(strategy, n_accounts, target, train, first_id, n_items, rng,
                  profile_size=20, top_pop=200, exclude_items=(), rating_max=5.0):
    """Return a DataFrame of new rating rows. Fans give the target rating_max (5 on
    ML-1M, 10 on anime).

    strategy:
      "target_only": each fan rates only the target (5).
      "blend_in":    each fan rates profile_size movies sampled from the top_pop most
                     popular (probability proportional to their train rating count),
                     each with a rating drawn from that movie's real rating distribution,
                     then rates the target 5 last.
      "random":      profile_size + 1 movies drawn uniformly from all movies, ratings drawn
                     from the global rating distribution. No target. exclude_items (e.g. all
                     targets) are never picked, so one random run can score every target.
    """
    if n_accounts == 0:
        return train.iloc[0:0][["user", "item", "rating", "timestamp"]].copy()
    base_ts = int(train["timestamp"].max()) + 1
    frames = []

    if strategy == "target_only":
        for a in range(n_accounts):
            frames.append(_rows(first_id + a, [target], [rating_max], base_ts))

    elif strategy == "blend_in":
        pop = train["item"].value_counts()
        pop = pop[pop.index != target].head(top_pop)
        cand = pop.index.values
        p = pop.values / pop.values.sum()
        dists = item_rating_dists(train, rating_max)
        levels = np.arange(1.0, rating_max + 1)
        for a in range(n_accounts):
            items = rng.choice(cand, size=profile_size, replace=False, p=p)
            ratings = [rng.choice(levels, p=dists[int(i)]) for i in items]
            frames.append(_rows(first_id + a, list(items) + [target],
                                ratings + [rating_max], base_ts))

    elif strategy == "random":
        allowed = np.setdiff1d(np.arange(n_items), np.asarray(exclude_items, dtype=np.int64))
        levels = np.arange(1.0, rating_max + 1)
        g = train["rating"].value_counts(normalize=True).reindex(levels, fill_value=0).values
        for a in range(n_accounts):
            items = rng.choice(allowed, size=profile_size + 1, replace=False)
            ratings = rng.choice(levels, size=len(items), p=g)
            frames.append(_rows(first_id + a, items, ratings, base_ts))

    else:
        raise ValueError(f"unknown strategy {strategy}")

    return pd.concat(frames, ignore_index=True)


def activity_filter(train, val, test, extra, n_real_users, min_ratings):
    """Drop every account with fewer than min_ratings ratings.

    A regular user's count is their total over train + val + test (their whole history).
    A simulated account's count is its number of rows. Returns
    (train_kept, val_kept, test_kept, extra_kept, removed_real_users, removed_fake_accounts).
    """
    real_counts = pd.concat([train, val, test])["user"].value_counts()
    removed_real = set(real_counts[real_counts < min_ratings].index.astype(int))
    fake_counts = extra["user"].value_counts()
    removed_fake = set(fake_counts[fake_counts < min_ratings].index.astype(int))

    def keep(df, removed):
        return df[~df["user"].isin(removed)].reset_index(drop=True)

    return (keep(train, removed_real), keep(val, removed_real), keep(test, removed_real),
            keep(extra, removed_fake), removed_real, removed_fake)
