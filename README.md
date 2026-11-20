# Fan collective experiments (ECE750T)

Starter code for the matrix factorization part of the project. Tested end to end on a
small synthetic dataset in the ML-1M format (CPU). **Not yet run on real ML-1M or on
your GPU**, so check the first outputs carefully.

## Setup

```
pip install torch pandas numpy matplotlib
```

Download MovieLens 1M from GroupLens (https://grouplens.org/datasets/movielens/1m/) and
unzip it so you have `data/ml-1m/ratings.dat` and `data/ml-1m/movies.dat`.

## Files

| File | What it does |
| --- | --- |
| `data.py` | Loads ratings, reindexes ids, fixed 80/10/10 per user split (split seed always 0) |
| `mf.py` | Biased MF (global + user + item bias + dot product), MSE + L2, Adam, early stopping on val RMSE, top 10 scoring |
| `fans.py` | Builds target only fans, blend in fans, random accounts, and the low activity filter |
| `experiment.py` | One run: add accounts, train, measure hit rate per target, Recall@10, RMSE |
| `tune.py` | Grid over L2 strength per dimension; writes the best into `config.json` |
| `pick_targets.py` | Lists candidate targets in three popularity bands with their baseline hit rate |
| `sweep.py` | Runs a grid, appends one JSON line per run; resumable (skips finished runs) |
| `analyze.py` | Hit rate curves with 95% CIs, smallest working group, Recall@10 change, plots |
| `make_synthetic.py` | Fake data for testing only |
| `config.json` | Dims, learning rate, L2 per dim, targets, fan fractions, seeds, filter thresholds |

## Week 1 steps (Nov 3 to 8)

1. **Time and tune.** `python tune.py` (all three dims). Look at `results/tuning.csv`:
   val RMSE should be roughly similar across dims. If dim 128 is clearly worse, add larger
   values with `--regs 0.2 0.5 1.0 --dims 128`. Note the seconds per run.
2. **Pick targets.** `python pick_targets.py --dim 32`. Choose 2 per band with baseline hit
   rate near 0 and put their internal item ids in `config.json` under `targets`.
3. **Pilot.** `python sweep.py --dims 32 --strategies none target_only --seeds 0 --out results/pilot.jsonl`
   then `python analyze.py results/pilot.jsonl --outdir results/pilot`. Use the curves to
   pick the hit rate threshold and to check the fan fractions cover the jump from 0 to
   clearly above 0. Adjust `fan_fractions` if not.
4. **Main sweep, dim 32.** `python sweep.py --dims 32` (none, both strategies, random, 5 seeds).
   Then dims 8 and 128 overnight: `python sweep.py --dims 8 128`.

Filter runs later: `python sweep.py --filter 20 --out results/filter20.jsonl` (and 5, 50).

## Design choices (these go in the report's methods)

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
  then target = 5 rated last (timestamps increase, which the sequential model will need).
- **Random account:** 21 movies uniform at random (never a study target), ratings from the
  global distribution. Since it promotes nothing, one random run gives a baseline hit rate
  for every target.
- **Seeds:** the seed sets model init, batch order and fan sampling. The data split is fixed.
- **Activity filter:** drops any account with fewer than N ratings. Regular users are counted
  on their full history, fans on their rows. Removed regular users are left out of the
  evaluation and counted in `n_real_removed`, which is the cost to regular users.

## Things to watch

- Tuning picks L2 by val RMSE, as the proposal says. On the synthetic data, the RMSE best
  setting had lower Recall@10, so report both numbers per dim.
- A filter of 21 or more also removes blend in fans (they have 21 ratings). Every ML-1M user
  has at least 20 ratings, so a filter at 20 removes target only fans and no real users.
- Recall@10 changes are small and noisy across seeds; that is why `analyze.py` compares each
  run with the no fan run at the same seed.
- `sweep.py` assumes 6040 regular users when turning fan fractions into account counts.

## SASRec (sequential model)

`sasrec.py` adds a small SASRec (self attention over each account's rating history in
timestamp order, 2 blocks, 2 heads, full softmax next item loss, early stopping on
validation Recall@10). Settings are in the `sasrec` block of `config.json` (dim 64,
lr 0.001, max length 200, dropout 0.2, seeds 0 to 4 like MF). Same targets, fan
fractions, fans, filter, ranking, Recall@10 and hit rate as MF, but a leave last out
split (see below), so compare attack effects within each model, not raw Recall@10
across models.

Use a new output file (`results/sasrec_loo.jsonl`). The old `results/sasrec.jsonl` came
from the random split, where early stopping kept the epoch 1 model in every run; the
sweep would skip those runs if you reused that file.

```
# 1. time one run first (watch the seconds column; epochs is in the jsonl)
python sweep.py --model sasrec --strategies none --seeds 0 --out results/sasrec_loo.jsonl
# 2. main SASRec sweep: none, blend in, random over 5 seeds (285 runs incl. step 1)
python sweep.py --model sasrec --strategies none blend_in random --out results/sasrec_loo.jsonl
# 3. target only at one seed (48 runs; should show zero effect, see below)
python sweep.py --model sasrec --strategies target_only --seeds 0 --out results/sasrec_loo.jsonl
# 4. analysis next to MF
python analyze.py results/main.jsonl results/sasrec_loo.jsonl --threshold 0.01 --outdir results/sasrec_loo_t001
```

Expect about 60 to 80 epochs per run on the leave last out split (CPU check of the no
fan run: val Recall@10 0.056 after epoch 1, 0.31 at epoch 40, still creeping up after
60), so roughly 2 to 3 minutes per run on the GPU. If a run is much slower, cut
`sasrec.seeds` to `[0, 1, 2]` in `config.json` before step 2. Filter runs work the same way as for MF
(`--model sasrec --filter 50 --out results/sasrec_loo_filter50.jsonl`).

The sweep prints a `[k/N] starting ...` line before each run and, for SASRec, a training
progress line every 10 epochs (epoch, val Recall@10, best so far, epochs without
improvement, seconds). Change it with `--log_every N` (0 = off). When the output is
redirected to a log file, follow it with `Get-Content results\sasrec_loo_sweep.log -Wait -Tail 20`.
On the full ML-1M sweep, runs took about 146 s and stopped at 39 to 148 epochs (median 76).

Things that differ from MF (say these in the methods):
- SASRec ignores rating values. A 1 star rating is an interaction just like a 5 star one.
- It learns from (earlier item -> next item) pairs, so an account with one rating gives no
  training signal. **Target only fans have no effect on SASRec by construction.** In the
  sweep, their hit rates equal the no fan runs. Their Recall@10 change is not exactly 0
  (about -0.005 to +0.005 per run) because SASRec training on the GPU is not bit
  reproducible: the same config and seed can give a slightly different model and stopping
  epoch. Report means over seeds, not single runs. One seed of target only is enough to show this.
- Blend in fans rate the target last, after their 20 popular movies.
- Split: leave last out, the usual SASRec setup. Each user's last rating (by timestamp,
  ties broken by item id) is test, the second last is val, the rest is train. Early
  stopping scores val from the train sequence; test is scored from train + val. Recall@10
  only counts users whose test rating is >= 4, as for MF. MF keeps the random 80/10/10
  split. SASRec was first run on MF's random split, but there val Recall@10 peaked after
  epoch 1 in all 333 runs (learning the sequence hurt prediction of random holdouts), so
  early stopping kept a nearly untrained, popularity like model.
- `analyze.py` now groups by model; old result files without a `model` column count as MF.
  SASRec plots are saved as `sasrec_hit_curves_*.png`.
