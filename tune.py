"""Tune the L2 strength for each latent dimension on validation RMSE (no fans).

Usage: python tune.py            # all dims in config.json
       python tune.py --dims 32  # one dim
Prints a table and writes the best reg per dim back into config.json.
"""
import argparse
import json

import pandas as pd

from experiment import get_data, recall_at_k
from mf import top_k, train_mf

REGS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--dims", type=int, nargs="*")
    ap.add_argument("--regs", type=float, nargs="*", default=REGS)
    ap.add_argument("--out", default="results/tuning.csv")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    d = get_data(cfg["data_dir"])
    dims = args.dims or cfg["dims"]

    rows = []
    for dim in dims:
        for reg in args.regs:
            model, info = train_mf(d["train"], d["val"], d["n_users"], d["n_items"], dim,
                                   reg=reg, lr=cfg["lr"], seed=0,
                                   rating_max=d["rating_max"])
            # Recall@10 on val here, so test stays untouched during tuning
            users = list(range(d["n_users"]))
            seen = d["train"].groupby("user")["item"].apply(lambda s: s.values).to_dict()
            recs = top_k(model, users, seen)
            rec = recall_at_k(recs, users, d["val"], relevant_min=d["relevant_min"])
            rows.append({"dim": dim, "reg": reg, "val_rmse": info["val_rmse"],
                         "val_recall10": rec, "epochs": info["epochs"]})
            print(rows[-1], flush=True)

    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    best = res.loc[res.groupby("dim")["val_rmse"].idxmin()]
    for _, r in best.iterrows():
        cfg["reg"][str(int(r["dim"]))] = float(r["reg"])
    json.dump(cfg, open(args.config, "w"), indent=2)
    print("\nBest reg per dim written to", args.config)
    print(best.to_string(index=False))
    res.to_csv(args.out, index=False)


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    main()
