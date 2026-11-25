"""Biased matrix factorization trained with MSE on explicit ratings.

prediction(u, i) = global_mean + b_u + b_i + p_u . q_i
loss = MSE + reg * (|p_u|^2 + |q_i|^2 + b_u^2 + b_i^2), averaged over the batch.
"""
import copy

import numpy as np
import torch
import torch.nn as nn


class BiasedMF(nn.Module):
    def __init__(self, n_users, n_items, dim, global_mean):
        super().__init__()
        self.P = nn.Embedding(n_users, dim)
        self.Q = nn.Embedding(n_items, dim)
        self.bu = nn.Embedding(n_users, 1)
        self.bi = nn.Embedding(n_items, 1)
        nn.init.normal_(self.P.weight, std=0.1 / dim ** 0.5)
        nn.init.normal_(self.Q.weight, std=0.1 / dim ** 0.5)
        nn.init.zeros_(self.bu.weight)
        nn.init.zeros_(self.bi.weight)
        self.mu = global_mean

    def forward(self, u, i):
        p, q = self.P(u), self.Q(i)
        pred = self.mu + self.bu(u).squeeze(-1) + self.bi(i).squeeze(-1) + (p * q).sum(-1)
        reg = (p.pow(2).sum(-1) + q.pow(2).sum(-1)
               + self.bu(u).squeeze(-1).pow(2) + self.bi(i).squeeze(-1).pow(2))
        return pred, reg

    @torch.no_grad()
    def score_all(self, users):
        """Predicted rating of every item for the given user ids. Shape (len(users), n_items)."""
        s = self.P(users) @ self.Q.weight.T
        return s + self.bu(users) + self.bi.weight.T + self.mu


def _tensors(df, device):
    return (torch.as_tensor(df["user"].values, device=device),
            torch.as_tensor(df["item"].values, device=device),
            torch.as_tensor(df["rating"].values, dtype=torch.float32, device=device))


@torch.no_grad()
def rmse(model, df, device, rating_max=5.0):
    u, i, r = _tensors(df, device)
    pred, _ = model(u, i)
    pred = pred.clamp(1, rating_max)
    return torch.sqrt(((pred - r) ** 2).mean()).item()


def train_mf(train, val, n_users, n_items, dim, reg=0.05, lr=5e-3, batch_size=4096,
             max_epochs=60, patience=5, seed=0, device=None, verbose=False, rating_max=5.0):
    """Train with Adam and early stopping on validation RMSE.

    train may include fan accounts; val only has regular users.
    Returns (best model, info dict).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model = BiasedMF(n_users, n_items, dim, float(train["rating"].mean())).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    u, i, r = _tensors(train, device)
    n = len(r)

    best, best_state, bad, epoch = float("inf"), None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            pred, penalty = model(u[idx], i[idx])
            loss = ((pred - r[idx]) ** 2).mean() + reg * penalty.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        v = rmse(model, val, device, rating_max)
        if verbose:
            print(f"  epoch {epoch:3d}  val RMSE {v:.4f}")
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"val_rmse": best, "epochs": epoch, "device": device}


@torch.no_grad()
def top_k(model, users, seen, k=10, device=None, batch=1024):
    """Top k unseen items for each user id in users.

    seen: dict user -> np.array of item ids to exclude (train and val items).
    Returns np.array of shape (len(users), k).
    """
    device = device or next(model.parameters()).device
    out = []
    for start in range(0, len(users), batch):
        ub = users[start:start + batch]
        scores = model.score_all(torch.as_tensor(ub, device=device))
        for row, uid in enumerate(ub):
            s = seen.get(int(uid))
            if s is not None and len(s):
                scores[row, torch.as_tensor(s, device=device)] = -float("inf")
        out.append(torch.topk(scores, k, dim=1).indices.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, k), dtype=np.int64)
