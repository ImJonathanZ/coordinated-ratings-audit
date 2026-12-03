# Fan collective experiments (ECE750T)

Code for my ECE750T (Responsible AI) project at the University of Waterloo: how many
coordinated fan accounts it takes to push a movie into regular users' top 10
recommendations on MovieLens 1M, for a matrix factorization (MF) model and a sequential
model (SASRec), and whether a low activity filter stops them. MF results are replicated on
an anime ratings dataset as a check.

The final report describes the method and results. This README is about running the code.

## Status (final, Dec 2026)

All experiments are done. Everything ran on one RTX 2070 SUPER (8 GB).

| Experiment | Output | Runs |
| --- | --- | --- |
| MF tuning, dims 8/32/128 | `results/tuning.csv` | |
| MF pilot, dim 32, seed 0 | `results/pilot.jsonl` | |
| MF main, dims 8/32/128, 5 seeds | `results/main.jsonl` | 525 per dim |
| MF filter 5/20/50, dim 32, 5 seeds | `results/filter{5,20,50}.jsonl` | 525 each |
| MF λ = 0.01 check, dim 32, 5 seeds | `results/reg001/main.jsonl` | 525 |
| SASRec main, leave last out | `results/sasrec_loo.jsonl` | 333 |
| SASRec extra sizes 750/900/1050, blend in | `results/sasrec_loo_mid.jsonl` | 90 |
| Anime MF replication, dim 32 | `results/anime/main.jsonl` | 525 |
| Popularity baseline, ML-1M and anime | printed by `popularity.py` | |

`results/` and `data/` are gitignored, so result files are not in the repo. Rerun the
commands below to regenerate them. `results/sasrec.jsonl` (if present) is from the first
SASRec sweep on the random split and is **invalid**; do not use it (see the SASRec section).

## Setup

Python 3 with a CUDA build of PyTorch (CPU works but SASRec is slow).

```
pip install -r requirements.txt
```

Download MovieLens 1M from GroupLens (https://grouplens.org/datasets/movielens/1m/) and
unzip it so you have `data/ml-1m/ratings.dat` and `data/ml-1m/movies.dat`. For the anime
replication, see the anime section.

Quick check without real data: `python make_synthetic.py data/synthetic` writes a small
fake dataset in the ML-1M format; point `data_dir` in a copy of the config at it.

## Files

| File | What it does |
| --- | --- |
| `data.py` | Loads ML-1M or anime ratings, reindexes ids, fixed 80/10/10 per user split (MF) or leave last out split (SASRec) |
| `mf.py` | Biased MF (global + user + item bias + dot product), MSE + L2, Adam, early stopping on val RMSE, top 10 scoring |
| `sasrec.py` | Small SASRec, full softmax next item loss, early stopping on val Recall@10 |
| `fans.py` | Builds target only fans, blend in fans, random accounts, and the low activity filter |
| `experiment.py` | One run: add accounts, train, measure hit rate per target, Recall@10, RMSE |
| `tune.py` | Grid over L2 strength per MF dimension; writes the best into the config |
| `pick_targets.py` | Lists candidate targets in three popularity bands with their baseline hit rate and title |
| `sweep.py` | Runs a grid, appends one JSON line per run; resumable (skips finished runs) |
| `analyze.py` | Hit rate curves with 95% CIs, smallest working group, Recall@10 change, plots |
| `popularity.py` | Popularity baseline Recall@10 on the MF split (val and test) |
| `make_synthetic.py` | Fake data for testing only |
| `config.json` | ML-1M settings: MF dims, lr and L2 per dim, targets, fan fractions, seeds, filter thresholds, SASRec settings |
| `config_anime.json` | Anime settings (dim 32 only, own targets, `n_real` 9998) |

### Target ids

Target ids in the configs and results are the code's internal 0-based item indices, not
MovieLens movie ids. For ML-1M:

| Band | Index | Movie |
| --- | --- | --- |
| low | 1349 | Touch |
| low | 2392 | Hideous Kinky |
| mid | 533 | Surviving the Game |
| mid | 130 | Down Periscope |
| high | 2939 | Anna and the King |
| high | 2346 | Cruel Intentions |

`pick_targets.py` prints the title next to each index.

## Reproducing the MF results

1. **Tune.** `python tune.py` (all three dims), writes `results/tuning.csv` and the best L2
   into `config.json`. L2 0.05 won at every dim.
2. **Pick targets.** `python pick_targets.py --dim 32`. Two per band with baseline hit rate
   near 0 are in `config.json` under `targets` (see the table above).
3. **Pilot.** `python sweep.py --dims 32 --strategies none target_only --seeds 0 --out results/pilot.jsonl`.
4. **Main sweep.** `python sweep.py --dims 32`, then `python sweep.py --dims 8 128`
   (none, both fan strategies, random, 5 seeds; about 11 s per run).
5. **Filter sweeps.** `python sweep.py --dims 32 --filter N --out results/filterN.jsonl` for N = 5, 20, 50.
6. **Analysis** (run each at `--threshold 0.01` and `0.05`; 0.01 is the main threshold, and
   the script's default is 0.05, so always pass it):

```
python analyze.py results/main.jsonl --threshold 0.01 --outdir results/main_all_t001
python analyze.py results/main.jsonl results/filter5.jsonl results/filter20.jsonl results/filter50.jsonl --threshold 0.01 --outdir results/filter_t001
```

`analyze.py` prints and saves `hit_curves.csv`, `smallest_group.csv`, `recall_change.csv`
and one `hit_curves_dim{D}_filter{F}.png` per model, dim and filter.

7. **Popularity baseline.** `python popularity.py` prints val and test Recall@10 for a
   ranking by train rating count (test 0.0936, val 0.0895). MF test Recall@10 is 0.0246,
   0.0382 and 0.041 at dims 8, 32 and 128, so MF is below this baseline (see limitations).

### λ = 0.01 check (MF dim 32)

Tuning picks L2 by val RMSE. Since λ = 0.01 gives better ranking, the dim 32 sweep was
rerun with it to see whether the findings depend on regularization. It uses a copy of
`config.json` with `"32": 0.01` under `reg`:

```
python sweep.py --config results/reg001/config_reg001.json --dims 32 --out results/reg001/main.jsonl
python analyze.py results/reg001/main.jsonl --threshold 0.01 --outdir results/reg001/t001
```

Test Recall@10 rises to about 0.052, still below popularity. At threshold 0.01 target only
fans tie or beat blend in fans, while at 0.05 blend in still wins for every target, so the
MF blend in advantage depends on regularization. λ = 0.05 stays the main setting because
it was chosen before the attack runs.

## Design choices

- **Model:** biased MF, prediction = mean + b_u + b_i + p_u . q_i, loss = MSE + reg × (squared
  norms of the batch's embeddings and biases), Adam lr 0.005, batch 4096, early stopping on
  val RMSE with patience 5, max 60 epochs. Dimensions 8, 32, 128, L2 tuned per dimension.
- **Split:** each user's ratings split 80/10/10 at random, same split for every run. Fans
  only ever go into training.
- **Ranking:** top 10 over items the user has not rated in train or val.
- **Recall@10:** relevant = test rating of 4 or more; per user hits / number relevant, averaged
  over users with at least one relevant item.
- **Hit rate:** share of regular users who never rated the target (anywhere) whose top 10
  contains it.
- **Target only fan:** one rating, target = 5.
- **Blend in fan:** 20 movies sampled without replacement from the 200 most rated (probability
  proportional to rating count), each rating drawn from that movie's real rating distribution,
  then target = 5 rated last (timestamps increase, which SASRec needs).
- **Random account:** 21 movies uniform at random (never a study target), ratings from the
  global distribution. Since it promotes nothing, one random run gives a baseline hit rate
  for every target.
- **Fan counts:** `fan_fractions` in the config times the number of regular users (`n_real`
  in the config, 6040 for ML-1M), or exact counts with `sweep.py --sizes`.
- **Seeds:** the seed sets model init, batch order and fan sampling. The data split is fixed.
- **Activity filter:** drops any account with fewer than N ratings. Regular users are counted
  on their full history, fans on their rows. Removed regular users are left out of the
  evaluation and counted in `n_real_removed`, which is the cost to regular users.
- **Smallest working group:** per seed, the smallest fan count from which the hit rate stays
  at or above the threshold for every larger count tested (a curve that crosses and then
  drops back below only counts from its last crossing). Reported as mean and 95% CI over the
  seeds that reach it, plus how many seeds reached it. `first_cross_mean` keeps the old
  "first crossing" value for comparison.
- **Recall@10 change:** each run minus the no fan run with the same model, dim, seed and
  filter. Runs for different targets share that baseline, so they are averaged within each
  seed first and the 95% CI is taken over seeds (5 values), not over runs.

## Known limitations

- Tuning picks L2 by val RMSE, as the proposal says. At dim 32, smaller L2 has nearly the
  same RMSE but better Recall@10, so the RMSE pick costs ranking quality (see the λ = 0.01
  check above).
- MF test Recall@10 is below the popularity baseline at every dim.
- A filter of 22 or more also removes blend in fans (they have 21 ratings). Every ML-1M user
  has at least 20 ratings, so filters of 5 and 20 remove target only fans and no real users.
  Filter 50 removes all fans but also 1,743 real users (29%).
- At filter 50 every strategy shows the same small Recall@10 change even though all fake
  accounts are removed. The embedding table is sized for regular users plus fans, which
  changes the random init compared with the no fan run, so treat it as the noise floor.
- SASRec training on the GPU is not bit reproducible, so report means over seeds.

## SASRec (sequential model)

`sasrec.py` is a small SASRec (self attention over each account's rating history in
timestamp order, 2 blocks, 2 heads, full softmax next item loss, early stopping on
validation Recall@10 with patience 10). Settings are in the `sasrec` block of
`config.json` (dim 64, lr 0.001, max length 200, dropout 0.2, seeds 0 to 4). Same targets,
fan fractions, fans, filter, ranking, Recall@10 and hit rate as MF, but a leave last out
split (see below), so compare attack effects within each model, not raw Recall@10 across
models (SASRec no fan Recall@10 is about 0.29 vs MF's 0.038).

Commands used for the leave last out sweep:

```
# 1. timing run
python sweep.py --model sasrec --strategies none --seeds 0 --out results/sasrec_loo.jsonl
# 2. none, blend in, random over 5 seeds (285 runs incl. step 1)
python sweep.py --model sasrec --strategies none blend_in random --out results/sasrec_loo.jsonl
# 3. target only at one seed (48 runs; no effect by construction, see below)
python sweep.py --model sasrec --strategies target_only --seeds 0 --out results/sasrec_loo.jsonl
# 4. extra blend in sizes between 604 and 1208 fans, to look at where the hit rate drops (90 runs)
python sweep.py --model sasrec --strategies blend_in --sizes 750 900 1050 --out results/sasrec_loo_mid.jsonl
# 5. analysis (also at --threshold 0.05)
python analyze.py results/main.jsonl results/sasrec_loo.jsonl --threshold 0.01 --outdir results/sasrec_loo_t001
python analyze.py results/sasrec_loo.jsonl results/sasrec_loo_mid.jsonl --threshold 0.01 --outdir results/sasrec_loo_mid_t001
```

On the 2070 SUPER, runs took about 146 s and stopped at 39 to 148 epochs (median 76), so
the 333 main runs take about 13.5 hours. SASRec plots are saved as
`sasrec_hit_curves_dim64_filter{F}.png`. Filter runs work the same way as for MF
(`--model sasrec --filter 50 --out results/sasrec_loo_filter50.jsonl`) but were not run.

The sweep prints a `[k/N] starting ...` line before each run and, for SASRec, a training
progress line every 10 epochs (epoch, val Recall@10, best so far, epochs without
improvement, seconds). Change it with `--log_every N` (0 = off).

Things that differ from MF:
- SASRec ignores rating values. A 1 star rating is an interaction just like a 5 star one.
- It learns from (earlier item -> next item) pairs, so an account with one rating gives no
  training signal. **Target only fans have no effect on SASRec by construction.** In the
  sweep, their hit rates equal the no fan runs. Their Recall@10 change is not exactly 0
  (about -0.005 to +0.005 per run) because SASRec training on the GPU is not bit
  reproducible: the same config and seed can give a slightly different model and stopping
  epoch. One seed of target only is enough to show this.
- Blend in fans rate the target last, after their 20 popular movies.
- Split: leave last out, the usual SASRec setup. Each user's last rating (by timestamp,
  ties broken by item id) is test, the second last is val, the rest is train. Early
  stopping scores val from the train sequence; test is scored from train + val. Recall@10
  only counts users whose test rating is >= 4, as for MF. MF keeps the random 80/10/10
  split.
- **The first SASRec sweep (`results/sasrec.jsonl`) is invalid.** It used MF's random
  split, where val Recall@10 peaked after epoch 1 in all 333 runs (learning the sequence
  hurt prediction of random holdouts), so early stopping kept a nearly untrained,
  popularity like model. Use only `results/sasrec_loo.jsonl` and `results/sasrec_loo_mid.jsonl`.
- `analyze.py` groups by model; old result files without a `model` column count as MF.

## Anime replication (MF dim 32 only)

Backup dataset from the proposal: CooperUnion anime recommendations database (Kaggle).
Put `rating.csv` and `anime.csv` in `data/anime/`. `data.py` drops rating -1 rows (watched,
not rated), samples 10,000 users with at least 20 ratings (seed 0), then drops anime with
fewer than 5 and users with fewer than 20 ratings in the sample until stable (9,998 users,
6,356 anime, 1.32M ratings). The scale is 1 to 10: fans rate 10, relevant for Recall@10 is
8 or more. Target bands are the ML-1M bands scaled by user count.

```
python tune.py --config config_anime.json --out results/anime/tuning.csv
python pick_targets.py --config config_anime.json --dim 32
python sweep.py --config config_anime.json --dims 32 --out results/anime/main.jsonl
python analyze.py results/anime/main.jsonl --threshold 0.01 --outdir results/anime/t001
python popularity.py --data_dir data/anime
```

The anime popularity baseline gets test Recall@10 0.1038 (val 0.1002).
