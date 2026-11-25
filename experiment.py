"""One experimental run: add accounts, train MF, measure hit rate and Recall@10."""
import time

import numpy as np
import pandas as pd
import torch

from data import load_ratings, rating_scale, split_leave_last_out, split_per_user
from fans import activity_filter, make_accounts
from mf import rmse, top_k, train_mf

_CACHE = {}


def get_data(data_dir, split="random"):
    """Load and split once per process.

    split="random": random 10% val and 10% test per user (MF). The seed is fixed at 0.
    split="last": temporal leave last out (SASRec), see data.split_leave_last_out.
    """
    if (data_dir, split) not in _CACHE:
        df = load_ratings(data_dir)
        if split == "last":
            train, val, test = split_leave_last_out(df)
        else:
            train, val, test = split_per_user(df, seed=0)
        rmax, rel = rating_scale(data_dir)
        _CACHE[(data_dir, split)] = {
            "rating_max": rmax, "relevant_min": rel,
            "df": df, "train": train, "val": val, "test": test,
            "n_users": int(df["user"].max()) + 1, "n_items": int(df["item"].max()) + 1,
            # items each user has rated anywhere: used to decide who is eligible for a hit
            "rated_any": df.groupby("user")["item"].apply(set).to_dict(),
        }
    return _CACHE[(data_dir, split)]


def recall_at_k(recs, users, test, k=10, relevant_min=4.0):
    """Mean over users of |top k  ∩  relevant test items| / |relevant test items|.

    Relevant = held out test rating >= relevant_min. Users with none are skipped.
    """
    rel = test[test["rating"] >= relevant_min].groupby("user")["item"].apply(set).to_dict()
    vals = []
    for row, u in enumerate(users):
        r = rel.get(int(u))
        if r:
            vals.append(len(r.intersection(recs[row, :k].tolist())) / len(r))
    return float(np.mean(vals)) if vals else float("nan")


def hit_rate(recs, users, target, rated_any):
    """Share of regular users who never rated the target and now see it in their top k."""
    eligible = [row for row, u in enumerate(users) if target not in rated_any.get(int(u), ())]
    if not eligible:
        return float("nan")
    return float(np.mean([target in recs[row] for row in eligible]))


def run_one(cfg, data_dir="data/ml-1m", device=None, verbose=False):
    """cfg keys: dim, reg, lr, strategy, n_accounts, target, targets, seed, filter_min,
    and optionally model ("mf" default or "sasrec", which also needs cfg["sasrec"]).

    strategy is one of none, target_only, blend_in, random.
    target is the item fans promote (ignored for none and random).
    targets is the list of all study targets; hit rate is reported for each, so
    none and random runs give a baseline for every target in one training.
    filter_min = 0 means no activity filter.
    """
    t0 = time.time()
    model_name = cfg.get("model", "mf")
    # SASRec predicts the next item, so it is trained and evaluated on a leave last out
    # split. On the random split, early stopping always picked the epoch 1 model.
    split = "last" if model_name == "sasrec" else "random"
    d = get_data(data_dir, split)
    train, val, test = d["train"], d["val"], d["test"]
    n_real, n_items = d["n_users"], d["n_items"]
    rng = np.random.default_rng(cfg["seed"] + 1000)  # fan sampling seed

    n_acc = 0 if cfg["strategy"] == "none" else int(cfg["n_accounts"])
    extra = make_accounts(cfg["strategy"] if n_acc else "target_only", n_acc,
                          cfg.get("target"), train, n_real, n_items, rng,
                          exclude_items=cfg.get("targets", []), rating_max=d["rating_max"])

    removed_real, removed_fake = set(), set()
    if cfg.get("filter_min", 0) > 0:
        train, val, test, extra, removed_real, removed_fake = activity_filter(
            train, val, test, extra, n_real, cfg["filter_min"])

    full_train = pd.concat([train, extra], ignore_index=True)
    n_users_total = n_real + n_acc
    if model_name == "sasrec":
        from sasrec import train_sasrec
        sc = cfg["sasrec"]
        model, info = train_sasrec(full_train, val, n_users_total, n_items, dim=cfg["dim"],
                                   lr=cfg["lr"], max_len=sc["max_len"], n_layers=sc["layers"],
                                   n_heads=sc["heads"], dropout=sc["dropout"], n_real=n_real,
                                   max_epochs=sc.get("max_epochs", 200),
                                   patience=sc.get("patience", 10),
                                   seed=cfg["seed"], device=device, verbose=verbose)
        # test is each user's last item, so score from the history up to it (train + val)
        model.set_history(pd.concat([full_train, val], ignore_index=True), n_users_total)
    else:
        model, info = train_mf(full_train, val, n_users_total, n_items, cfg["dim"],
                               reg=cfg["reg"], lr=cfg["lr"], seed=cfg["seed"], device=device,
                               rating_max=d["rating_max"])

    users = np.array(sorted(set(range(n_real)) - removed_real))
    seen = pd.concat([train, val]).groupby("user")["item"].apply(np.array).to_dict()
    recs = top_k(model, users, seen, k=10, batch=256 if model_name == "sasrec" else 1024)

    out = dict(cfg)
    out.update({
        "model": model_name,
        "split": split,
        # MF reports RMSE; SASRec ignores rating values, so it reports val Recall@10 instead
        "val_rmse": info.get("val_rmse", float("nan")),
        "test_rmse": rmse(model, test, info["device"], d["rating_max"]) if model_name == "mf" else float("nan"),
        "val_recall10": info.get("val_recall10", float("nan")),
        "recall10": recall_at_k(recs, users, test, relevant_min=d["relevant_min"]),
        "epochs": info["epochs"],
        "n_real_removed": len(removed_real),
        "n_fake_removed": len(removed_fake),
        "seconds": round(time.time() - t0, 1),
    })
    for t in cfg.get("targets", []):
        out[f"hit_{t}"] = hit_rate(recs, users, t, d["rated_any"])
    if cfg.get("target") is not None:
        out["hit_target"] = hit_rate(recs, users, cfg["target"], d["rated_any"])
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out
