"""Run a grid of experiments and append one JSON line per run to a results file.

Resumable: runs already in the output file are skipped, so you can stop it and
start it again (handy for overnight sweeps).

Examples
  # no fan baseline + random accounts, all fan sizes, dim 32
  python sweep.py --dims 32 --strategies none random
  # both fan strategies for all targets at dim 32
  python sweep.py --dims 32 --strategies target_only blend_in
  # quick pilot: one seed, target only
  python sweep.py --dims 32 --strategies target_only --seeds 0 --out results/pilot.jsonl
  # SASRec (settings and seeds come from the "sasrec" block in config.json)
  python sweep.py --model sasrec --strategies none target_only blend_in random --out results/sasrec.jsonl
  # low activity filter
  python sweep.py --dims 32 --strategies none target_only blend_in random --filter 20 --out results/filter.jsonl
"""
import argparse
import json
import os
import time

from experiment import run_one


def key(c):
    return (c.get("model", "mf"), c["dim"], c["strategy"], c["n_accounts"], c.get("target"),
            c["seed"], c.get("filter_min", 0))


def build_grid(cfg, args):
    n_real = cfg.get("n_real", 6040) if args.n_real is None else args.n_real
    if args.sizes:
        sizes = sorted(set(args.sizes))
    else:
        sizes = sorted({max(1, round(f * n_real)) for f in cfg["fan_fractions"]})
    grid = []
    if args.model == "sasrec":
        sc = cfg["sasrec"]
        dims, seeds = args.dims or [sc["dim"]], sc["seeds"]
    else:
        dims, seeds = args.dims or cfg["dims"], cfg["seeds"]
    for dim in dims:
        if args.model == "sasrec":
            base = {"model": "sasrec", "dim": dim, "reg": None, "lr": sc["lr"], "sasrec": sc,
                    "targets": cfg["targets"], "filter_min": args.filter}
        else:
            base = {"model": "mf", "dim": dim, "reg": cfg["reg"][str(dim)], "lr": cfg["lr"],
                    "targets": cfg["targets"], "filter_min": args.filter}
        for seed in args.seeds if args.seeds is not None else seeds:
            for strat in args.strategies:
                if strat == "none":
                    grid.append({**base, "strategy": "none", "n_accounts": 0,
                                 "target": None, "seed": seed})
                elif strat == "random":
                    for n in sizes:
                        grid.append({**base, "strategy": "random", "n_accounts": n,
                                     "target": None, "seed": seed})
                else:
                    for t in cfg["targets"]:
                        for n in sizes:
                            grid.append({**base, "strategy": strat, "n_accounts": n,
                                         "target": t, "seed": seed})
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--model", choices=["mf", "sasrec"], default="mf")
    ap.add_argument("--dims", type=int, nargs="*")
    ap.add_argument("--strategies", nargs="+", default=["none", "target_only", "blend_in", "random"])
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--filter", type=int, default=0, help="min ratings per account, 0 = off")
    ap.add_argument("--sizes", type=int, nargs="*",
                    help="fan account counts to run (default: fan_fractions in config.json)")
    ap.add_argument("--n_real", type=int, default=None, help="number of regular users (default: n_real in config.json, else 6040)")
    ap.add_argument("--out", default="results/main.jsonl")
    ap.add_argument("--log_every", type=int, default=10,
                    help="SASRec only: print training progress every N epochs, 0 = off")
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    if not cfg["targets"] and any(s in args.strategies for s in ("target_only", "blend_in")):
        raise SystemExit("Set targets in config.json first (see pick_targets.py).")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                done.add(key(json.loads(line)))

    grid = [c for c in build_grid(cfg, args) if key(c) not in done]
    print(f"{len(grid)} runs to do ({len(done)} already in {args.out})", flush=True)
    t0 = time.time()
    for k, c in enumerate(grid, 1):
        print(f"[{k}/{len(grid)}] starting {c['model']} dim {c['dim']} {c['strategy']} "
              f"n={c['n_accounts']} target={c['target']} seed={c['seed']}", flush=True)
        res = run_one(c, data_dir=cfg["data_dir"], verbose=args.log_every)
        with open(args.out, "a") as f:
            f.write(json.dumps(res) + "\n")
        el = time.time() - t0
        eta = el / k * (len(grid) - k) / 60
        print(f"[{k}/{len(grid)}] {c['model']} dim {c['dim']} {c['strategy']} n={c['n_accounts']} "
              f"target={c['target']} seed={c['seed']}  hit={res.get('hit_target', float('nan')):.3f} "
              f"recall={res['recall10']:.4f}  {res['seconds']}s  eta {eta:.0f} min", flush=True)


if __name__ == "__main__":
    main()
