"""Popularity baseline on the MF random split: Recall@10 on val and test.

Items are ranked by how many train ratings they have (no fans). Each user's seen
items are removed before taking the top 10, the same way experiment.run_one does
for MF:
  - test: seen = train + val, scored on test (matches MF's reported recall10)
  - val:  seen = train only, scored on val
"""
import argparse

import numpy as np
import pandas as pd

from experiment import get_data, recall_at_k


def popularity_top_k(train, users, seen, n_items, k=10):
    counts = np.bincount(train["item"].to_numpy(), minlength=n_items).astype(float)
    order = np.argsort(-counts, kind="stable")  # ties broken by lower item id
    out = np.empty((len(users), k), dtype=np.int64)
    for row, u in enumerate(users):
        s = seen.get(int(u))
        if s is None or not len(s):
            out[row] = order[:k]
        else:
            # k + len(s) candidates always contain k unseen items
            cand = order[:k + len(s)]
            out[row] = cand[~np.isin(cand, s)][:k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/ml-1m")
    args = ap.parse_args()

    d = get_data(args.data_dir, "random")
    train, val, test = d["train"], d["val"], d["test"]
    users = np.arange(d["n_users"])

    seen_val = train.groupby("user")["item"].apply(np.array).to_dict()
    recs_val = popularity_top_k(train, users, seen_val, d["n_items"])
    rel = d["relevant_min"]
    print(f"val  Recall@10: {recall_at_k(recs_val, users, val, relevant_min=rel):.4f}")

    seen_test = pd.concat([train, val]).groupby("user")["item"].apply(np.array).to_dict()
    recs_test = popularity_top_k(train, users, seen_test, d["n_items"])
    print(f"test Recall@10: {recall_at_k(recs_test, users, test, relevant_min=rel):.4f}")


if __name__ == "__main__":
    main()
