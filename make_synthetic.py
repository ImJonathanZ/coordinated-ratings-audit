"""Write a small fake dataset in the ML-1M format, only for testing the code.

Usage: python make_synthetic.py data/synthetic
"""
import os
import sys

import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic"
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
n_users, n_items, dim = 600, 400, 5
P = rng.normal(size=(n_users, dim))
Q = rng.normal(size=(n_items, dim))
pop = rng.zipf(1.6, n_items).astype(float)
pop = pop / pop.sum()
lines = []
for u in range(n_users):
    k = 20 + rng.poisson(40)
    items = rng.choice(n_items, size=min(k, n_items), replace=False, p=pop)
    for i in items:
        r = int(np.clip(np.round(3.5 + 0.5 * P[u] @ Q[i] / dim ** 0.5 + rng.normal(0, 0.7)), 1, 5))
        lines.append(f"{u + 1}::{i + 1}::{r}::{978300000 + len(lines)}")
with open(os.path.join(out, "ratings.dat"), "w") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(out, "movies.dat"), "w") as f:
    f.write("\n".join(f"{i + 1}::Movie {i + 1} (2000)::Drama" for i in range(n_items)) + "\n")
print(f"wrote {len(lines)} ratings to {out}")
