"""Summarize sweep results: hit rate curves, smallest working group, Recall@10 change.

Usage: python analyze.py results/main.jsonl --threshold 0.05
Writes CSVs and one figure per dim into results/.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
# two sided 95% t critical values by degrees of freedom (avoids a scipy dependency)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228}


def ci95(x):
    """Half width of a 95% t confidence interval for the mean over seeds."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    return T975.get(len(x) - 1, 1.96) * x.std(ddof=1) / np.sqrt(len(x))


def long_hits(df, targets):
    """One row per (run, target) with the hit rate for that target.

    Fan runs only count for the target they promote. none and random runs count
    for every target, since they promote nothing.
    """
    rows = []
    for _, r in df.iterrows():
        tlist = [r["target"]] if r["strategy"] in ("target_only", "blend_in") else targets
        for t in tlist:
            rows.append({"model": r["model"], "dim": r["dim"], "strategy": r["strategy"], "n_accounts": r["n_accounts"],
                         "target": int(t), "seed": r["seed"], "filter_min": r["filter_min"],
                         "hit": r[f"hit_{int(t)}"]})
    return pd.DataFrame(rows)


def smallest_group(g, threshold):
    """Smallest n_accounts from which the hit rate stays at or above threshold for every
    larger group size tested, or NaN if the largest size is below it.

    A curve that crosses the threshold and later drops back below it does not count
    until the last crossing.
    """
    g = g.sort_values("n_accounts")
    below = g.loc[g["hit"] < threshold, "n_accounts"]
    ok = g[(g["hit"] >= threshold) & (g["n_accounts"] > (below.max() if len(below) else -1))]
    return ok["n_accounts"].min() if len(ok) else np.nan


def first_crossing(g, threshold):
    """Smallest n_accounts whose hit rate reaches threshold at all (the old definition)."""
    ok = g[g["hit"] >= threshold]
    return ok["n_accounts"].min() if len(ok) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    df = pd.concat([pd.read_json(p, lines=True) for p in args.results], ignore_index=True)
    # runs made before SASRec was added have no model column; they are all MF
    if "model" not in df.columns:
        df["model"] = "mf"
    df["model"] = df["model"].fillna("mf")
    targets = sorted({int(t) for ts in df["targets"] for t in ts})
    os.makedirs(args.outdir, exist_ok=True)

    hits = long_hits(df, targets)
    keys = ["filter_min", "model", "dim", "strategy", "target", "n_accounts"]
    curve = hits.groupby(keys)["hit"].agg(mean="mean", ci95=ci95, n_seeds="count").reset_index()
    curve.to_csv(os.path.join(args.outdir, "hit_curves.csv"), index=False)

    # smallest working group per seed, then mean and CI over seeds
    fans = hits[hits["strategy"].isin(["target_only", "blend_in", "random"])]
    gkeys = ["filter_min", "model", "dim", "strategy", "target"]
    by_seed = fans.groupby(gkeys + ["seed"])
    per_seed = by_seed.apply(lambda g: smallest_group(g, args.threshold),
                             include_groups=False).rename("smallest_n").reset_index()
    per_seed["first_n"] = by_seed.apply(lambda g: first_crossing(g, args.threshold),
                                        include_groups=False).values
    summary = (per_seed.groupby(gkeys)
               .agg(mean=("smallest_n", "mean"), ci95=("smallest_n", ci95),
                    seeds_reached=("smallest_n", "count"), seeds_total=("smallest_n", "size"),
                    first_cross_mean=("first_n", "mean"))
               .reset_index())
    summary.to_csv(os.path.join(args.outdir, "smallest_group.csv"), index=False)
    print(f"Smallest group from which hit rate stays >= {args.threshold} "
          "(NaN = not reached by the largest group; first_cross_mean = old definition)")
    print(summary.to_string(index=False))

    # Recall@10 change for regular users vs the no fan run with the same dim, seed, filter
    base = df[df["strategy"] == "none"].set_index(["filter_min", "model", "dim", "seed"])["recall10"]
    other = df[df["strategy"] != "none"].copy()
    other["d_recall10"] = [r["recall10"] - base.get((r["filter_min"], r["model"], r["dim"], r["seed"]), np.nan)
                           for _, r in other.iterrows()]
    # Runs for different targets share a seed and its no fan baseline, so they are not
    # independent. Average over targets within each seed first, then take the CI over seeds.
    ckeys = ["filter_min", "model", "dim", "strategy", "n_accounts"]
    seed_means = other.groupby(ckeys + ["seed"])["d_recall10"].mean().reset_index()
    cost = (seed_means.groupby(ckeys)["d_recall10"]
            .agg(mean="mean", ci95=ci95, n_seeds="count").reset_index())
    cost.to_csv(os.path.join(args.outdir, "recall_change.csv"), index=False)
    print("\nRecall@10 change vs no fans (per seed mean over targets, CI over seeds)")
    print(cost.to_string(index=False))

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    colours = {"target_only": "tab:blue", "blend_in": "tab:orange", "random": "tab:grey"}
    for (fmin, model, dim), g in curve.groupby(["filter_min", "model", "dim"]):
        fig, axes = plt.subplots(1, len(targets), figsize=(3 * len(targets), 3), sharey=True,
                                 squeeze=False)
        for ax, t in zip(axes[0], targets):
            for s, gs in g[g["target"] == t].groupby("strategy"):
                if s == "none":
                    ax.axhline(gs["mean"].iloc[0], color="black", ls=":", lw=1, label="no fans")
                    continue
                gs = gs.sort_values("n_accounts")
                ax.errorbar(gs["n_accounts"], gs["mean"], yerr=gs["ci95"], marker="o",
                            ms=3, capsize=2, color=colours.get(s), label=s.replace("_", " "))
            ax.axhline(args.threshold, color="red", lw=0.8, alpha=0.5)
            ax.set_xscale("log")
            ax.set_title(f"target {t}", fontsize=9)
            ax.set_xlabel("fan accounts")
        axes[0][0].set_ylabel("hit rate (top 10)")
        axes[0][-1].legend(fontsize=7)
        fig.suptitle(f"{'SASRec' if model == 'sasrec' else 'MF'} dim {dim}, filter {fmin or 'off'}",
                     fontsize=10)
        fig.tight_layout()
        prefix = "" if model == "mf" else f"{model}_"   # keep the old MF file names
        path = os.path.join(args.outdir, f"{prefix}hit_curves_dim{dim}_filter{fmin}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
