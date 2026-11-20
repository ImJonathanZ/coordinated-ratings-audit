"""SASRec: a small self-attention sequential recommender (Kang and McAuley, 2018).

Used as the second model family next to MF. Differences from MF that matter here:
- It only sees which movies an account rated and in what order (timestamps), not the
  rating values. A 1 star rating counts the same as a 5 star rating.
- It learns to predict the next movie in each account's sequence (full softmax
  cross entropy over all movies). An account with a single rating gives no training
  pair, so target only fans (one rating) have no effect on it by construction.
- Blend in fans rate the target last, so the training pairs they add are
  "popular movie -> target".

Evaluation uses a temporal leave last out split (experiment.get_data(split="last")):
each user's last rating is test and the second last is val. Early stopping scores val
from the train sequence; test is scored from train + val (set_history). The rest
matches MF: top 10 over movies not in train or val, Recall@10 on test ratings >= 4,
and the same hit rate definition. (On MF's random 10% holdout split, val Recall@10
peaked after epoch 1 in every run, so early stopping kept a nearly untrained model.)
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_sequences(train, n_users_total, max_len):
    """Left padded item sequences, one row per account, oldest to newest.

    Item ids are shifted by +1 so 0 can be padding. Ties in timestamp are broken by
    item id so the order is deterministic. Only the last max_len items are kept.
    Called with max_len + 1 so that training (input = first max_len columns, target =
    last max_len columns) and scoring (input = last max_len columns) put the newest
    input item at the same position, max_len - 1.
    """
    seqs = np.zeros((n_users_total, max_len), dtype=np.int64)
    df = train.sort_values(["user", "timestamp", "item"], kind="stable")
    for u, items in df.groupby("user")["item"]:
        s = items.values[-max_len:] + 1
        seqs[int(u), max_len - len(s):] = s
    return torch.as_tensor(seqs)


class Block(nn.Module):
    """Pre layer norm self attention block, as in the SASRec paper."""

    def __init__(self, dim, n_heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(dim, dim), nn.Dropout(dropout))

    def forward(self, x, mask, keep):
        q = self.ln1(x)
        a, _ = self.attn(q, q, q, attn_mask=mask, need_weights=False)
        x = (x + a) * keep
        x = (x + self.ffn(self.ln2(x))) * keep
        return x


class SASRec(nn.Module):
    def __init__(self, n_items, dim, max_len, n_layers=2, n_heads=2, dropout=0.2):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([Block(dim, n_heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.n_heads = n_heads
        self.max_len = max_len
        causal = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal", causal)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def hidden(self, seq):
        """Hidden state at every position. seq: (B, L) with 0 = padding.

        A position may attend to itself and to earlier non padding positions. Padding
        positions only attend to themselves (avoids NaN) and are zeroed after each block.
        """
        B, L = seq.shape
        pos = torch.arange(L, device=seq.device)
        pad = seq == 0
        keep = (~pad).unsqueeze(-1).float()
        x = self.drop(self.item_emb(seq) * self.item_emb.embedding_dim ** 0.5 + self.pos_emb(pos))
        x = x * keep
        mask = self.causal[:L, :L].unsqueeze(0) | pad.unsqueeze(1)    # (B, L, L), True = blocked
        mask = mask & ~torch.eye(L, dtype=torch.bool, device=seq.device)
        mask = mask.repeat_interleave(self.n_heads, dim=0)            # (B * heads, L, L)
        for blk in self.blocks:
            x = blk(x, mask, keep)
        return self.norm(x)

    def logits(self, h):
        """Scores over real items (ids 1..n), returned in original 0..n-1 order."""
        return h @ self.item_emb.weight[1:].T


class SASRecRecommender(nn.Module):
    """Holds the trained model plus each account's input sequence, so it can be used
    exactly like BiasedMF.score_all() in top_k()."""

    def __init__(self, net, seqs):
        super().__init__()
        self.net = net
        # seqs has max_len + 1 columns; scoring uses the newest max_len items
        self.register_buffer("seqs", seqs[:, 1:].contiguous())

    def set_history(self, df, n_users_total):
        """Replace the scoring sequences, e.g. with train + val before scoring test."""
        seqs = build_sequences(df, n_users_total, self.net.max_len + 1)
        self.seqs = seqs[:, 1:].contiguous().to(self.seqs.device)

    @torch.no_grad()
    def score_all(self, users):
        self.net.eval()
        h = self.net.hidden(self.seqs[users])
        return self.net.logits(h[:, -1])


def _val_recall(rec, val, n_real, seen, device, k=10):
    """Recall@10 on validation ratings >= 4, used for early stopping."""
    rel = val[val["rating"] >= 4].groupby("user")["item"].apply(set).to_dict()
    users = np.array([u for u in rel if u < n_real])
    vals = []
    for start in range(0, len(users), 1024):
        ub = users[start:start + 1024]
        s = rec.score_all(torch.as_tensor(ub, device=device))
        for row, u in enumerate(ub):
            si = seen.get(int(u))
            if si is not None and len(si):
                s[row, torch.as_tensor(si, device=device)] = -float("inf")
        top = torch.topk(s, k, dim=1).indices.cpu().numpy()
        for row, u in enumerate(ub):
            r = rel[int(u)]
            vals.append(len(r.intersection(top[row].tolist())) / len(r))
    return float(np.mean(vals)) if vals else float("nan")


def train_sasrec(train, val, n_users, n_items, dim=64, lr=1e-3, max_len=200, n_layers=2,
                 n_heads=2, dropout=0.2, batch_size=128, max_epochs=200, patience=10,
                 n_real=None, seed=0, device=None, verbose=False):
    """Train with Adam on next item prediction; early stopping on validation Recall@10.

    verbose: False for no output, True to print every epoch, or an int N to print every
    N epochs (plus the last one).

    train may include fan accounts (users >= n_real); val only has regular users.
    Returns (SASRecRecommender, info dict).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n_real = n_real or n_users
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    seqs = build_sequences(train, n_users, max_len + 1)
    net = SASRec(n_items, dim, max_len, n_layers, n_heads, dropout).to(device)
    rec = SASRecRecommender(net, seqs.to(device))
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.98))
    seen = train.groupby("user")["item"].apply(np.array).to_dict()

    # accounts with at least 2 items give at least one (input -> next item) pair
    trainable = torch.nonzero((seqs > 0).sum(1) >= 2).squeeze(1)

    best, best_state, bad, epoch = -1.0, None, 0, 0
    every = int(verbose)
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        net.train()
        perm = trainable[torch.randperm(len(trainable), generator=gen)]
        for start in range(0, len(perm), batch_size):
            s = seqs[perm[start:start + batch_size]].to(device)
            inp, tgt = s[:, :-1], s[:, 1:]
            h = net.hidden(inp)
            mask = (tgt > 0) & (inp > 0)
            logit = net.logits(h[mask])
            loss = F.cross_entropy(logit, tgt[mask] - 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = _val_recall(rec, val, n_real, seen, device)
        if v > best + 1e-4:
            best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
        stop = bad >= patience
        if every and (epoch % every == 0 or stop):
            print(f"  epoch {epoch:3d}  loss {loss.item():.3f}  val Recall@10 {v:.4f}  "
                  f"best {best:.4f}  no gain {bad}/{patience}  {time.time() - t0:.0f}s", flush=True)
        if stop:
            break
    net.load_state_dict(best_state)
    net.eval()
    return rec, {"val_recall10": best, "epochs": epoch, "device": device}
