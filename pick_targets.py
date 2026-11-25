"""List candidate target movies in three popularity bands, with their baseline hit rate.

A good target is rated by few enough users that it is almost never in anyone's top 10
with no fans (baseline hit rate near 0), so there is room to promote it.

Usage: python pick_targets.py --dim 32
Then copy 2 internal item ids per band into "targets" in config.json.
"""
import argparse
import json

import numpy as np

from data import load_titles
from experiment import get_data, hit_rate
from mf import top_k, train_mf

BANDS = {"low": (20, 50), "mid": (100, 200), "high": (300, 600)}  # ML-1M, 6040 users
# On another dataset the bands are scaled by n_users / 6040, so each band covers the same
# share of users as on ML-1M (low 0.33-0.83%, mid 1.7-3.3%, high 5-10%).


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--per_band", type=int, default=8)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    d = get_data(cfg["data_dir"])
    titles = load_titles(cfg["data_dir"])
    orig = d["df"].drop_duplicates("item").set_index("item")["orig_item"].to_dict()

    model, _ = train_mf(d["train"], d["val"], d["n_users"], d["n_items"], args.dim,
                        reg=cfg["reg"][str(args.dim)], lr=cfg["lr"], seed=0,
                        rating_max=d["rating_max"])
    users = np.arange(d["n_users"])
    import pandas as pd
    seen = pd.concat([d["train"], d["val"]]).groupby("user")["item"].apply(np.array).to_dict()
    recs = top_k(model, users, seen)

    counts = d["df"]["item"].value_counts()
    means = d["df"].groupby("item")["rating"].mean()
    rng = np.random.default_rng(0)
    scale = d["n_users"] / 6040
    for band, (lo, hi) in BANDS.items():
        lo, hi = round(lo * scale), round(hi * scale)
        cand = counts[(counts >= lo) & (counts <= hi)].index.values
        pick = rng.choice(cand, size=min(args.per_band, len(cand)), replace=False)
        print(f"\n== {band} band: {lo} to {hi} ratings ({len(cand)} movies), sample of {len(pick)}")
        for it in sorted(pick, key=lambda i: counts[i]):
            hr = hit_rate(recs, users, int(it), d["rated_any"])
            print(f"  item {int(it):5d}  ratings {counts[it]:4d}  mean {means[it]:.2f}  "
                  f"baseline hit {hr:.4f}  {titles.get(orig[it], '')}")


if __name__ == "__main__":
    main()
