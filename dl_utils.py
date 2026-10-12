"""
dl_utils.py - framework-independent helpers for the Task 14 notebooks (NumPy / pandas only)
===========================================================================================
  * prepare_implicit()      implicit-feedback leave-one-out split + fixed 1+99 evaluation candidates (NCF protocol)
  * make_epoch_data()       fresh negative sampling for every training epoch
  * evaluate_candidates()   HR@K / NDCG@K for any score_fn(users, items)
  * baselines               popularity, Task-12-style MF (ALS, from recsys_utils), BPR-MF (NumPy)
  * prepare_subset()        small catalogue (top-N movies) for the softmax models + full-ranking evaluation
  * history features        avg-genre-of-recent-items, item sequences, time-of-day buckets
  * train_pointwise()       epoch loop used by GMF / MLP / NeuMF / Wide&Deep (works with any Keras model)

Results are saved to ./results_task14/ with recsys_utils.save_results().
"""
import time
import random
import numpy as np
import pandas as pd
import recsys_utils as ru

ru.RESULTS_DIR = "results_task14"          # keep Task 14 scores separate from Task 13
SEED = 42


def set_seeds(seed=SEED, tf=None):
    random.seed(seed); np.random.seed(seed)
    if tf is not None:
        try:
            tf.keras.utils.set_random_seed(seed)
        except Exception:
            tf.random.set_seed(seed)


# ----------------------------------------------------------------------------------------
# 1. IMPLICIT-FEEDBACK DATA + NCF EVALUATION PROTOCOL
# ----------------------------------------------------------------------------------------
class Prep:
    pass


def prepare_implicit(data, n_neg_eval=99, seed=SEED):
    """Every rating counts as a positive interaction (implicit feedback).
    Leave-one-out: each user's MOST RECENT interaction is the test item.
    Evaluation candidates = the test item + `n_neg_eval` random items the user never interacted with (fixed once,
    so every model is ranked on exactly the same 1+99 candidates)."""
    train, test = ru.leave_one_out_split(data.ratings)
    p = Prep()
    p.n_users, p.n_items = data.n_users, data.n_items
    p.train, p.test = train, test
    p.train_u, p.train_i = train.u.values.astype(np.int32), train.i.values.astype(np.int32)
    p.test_u, p.test_i = test.u.values.astype(np.int32), test.i.values.astype(np.int32)
    p.train_keys = np.sort(p.train_u.astype(np.int64) * p.n_items + p.train_i)
    all_keys = np.sort(data.ratings.u.values.astype(np.int64) * p.n_items + data.ratings.i.values)
    p.item_count = np.bincount(p.train_i, minlength=p.n_items)
    rng = np.random.default_rng(seed)
    neg = rng.integers(0, p.n_items, (len(test), n_neg_eval))
    bad = np.isin(p.test_u[:, None].astype(np.int64) * p.n_items + neg, all_keys)
    while bad.any():
        neg[bad] = rng.integers(0, p.n_items, int(bad.sum()))
        bad = np.isin(p.test_u[:, None].astype(np.int64) * p.n_items + neg, all_keys)
    p.cand = np.concatenate([p.test_i[:, None], neg], axis=1).astype(np.int32)     # column 0 = the true test item
    return p


def make_epoch_data(prep, num_neg=4, rng=None):
    """All training positives + `num_neg` freshly-sampled negatives per positive (never a training positive)."""
    rng = rng or np.random.default_rng(SEED)
    neg_u = np.repeat(prep.train_u, num_neg)
    neg_i = rng.integers(0, prep.n_items, len(neg_u)).astype(np.int32)
    bad = np.isin(neg_u.astype(np.int64) * prep.n_items + neg_i, prep.train_keys)
    while bad.any():
        neg_i[bad] = rng.integers(0, prep.n_items, int(bad.sum()))
        bad = np.isin(neg_u.astype(np.int64) * prep.n_items + neg_i, prep.train_keys)
    u = np.concatenate([prep.train_u, neg_u]); i = np.concatenate([prep.train_i, neg_i])
    y = np.concatenate([np.ones(len(prep.train_u), np.float32), np.zeros(len(neg_u), np.float32)])
    perm = rng.permutation(len(u))
    return u[perm], i[perm], y[perm]


def metrics_from_ranks(ranks, k=10):
    ranks = np.asarray(ranks)
    return {f"HR@{k}": float((ranks <= k).mean()),
            f"NDCG@{k}": float(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0.0).mean())}


def evaluate_candidates(score_fn, prep, k=10):
    """score_fn(users_flat, items_flat) -> scores. Rank of the true item among its 100 candidates (ties are pessimistic)."""
    n, c = prep.cand.shape
    users = np.repeat(prep.test_u, c); items = prep.cand.reshape(-1)
    s = np.asarray(score_fn(users, items), dtype=np.float64).reshape(n, c)
    ranks = 1 + (s[:, 1:] >= s[:, [0]]).sum(1)
    out = metrics_from_ranks(ranks, k); out["ranks"] = ranks
    return out


def default_inputs(u, i):
    """Keras models expect (N,1) integer inputs"""
    return [np.asarray(u).astype("int32").reshape(-1, 1), np.asarray(i).astype("int32").reshape(-1, 1)]


def keras_score_fn(model, make_inputs=None, batch_size=8192):
    make_inputs = make_inputs or default_inputs
    return lambda u, i: np.asarray(model.predict(make_inputs(u, i), batch_size=batch_size, verbose=0)).reshape(-1)


def train_pointwise(model, prep, epochs=10, num_neg=4, batch_size=512, seed=SEED, make_inputs=None, k=10, verbose=True):
    """Epoch loop: new negatives every epoch -> model.fit(1 epoch) -> HR/NDCG on the fixed 1+99 candidates."""
    make_inputs = make_inputs or default_inputs
    score_fn = keras_score_fn(model, make_inputs)
    rng = np.random.default_rng(seed)
    rows, t_train = [], 0.0
    for ep in range(1, epochs + 1):
        u, i, y = make_epoch_data(prep, num_neg, rng)
        t0 = time.time()
        h = model.fit(make_inputs(u, i), y, batch_size=batch_size, epochs=1, verbose=0, shuffle=False)
        t_train += time.time() - t0
        m = evaluate_candidates(score_fn, prep, k)
        rows.append({"epoch": ep, "loss": float(h.history["loss"][-1]), f"HR@{k}": m[f"HR@{k}"], f"NDCG@{k}": m[f"NDCG@{k}"]})
        if verbose:
            print(f"epoch {ep:2d}  loss={rows[-1]['loss']:.4f}  HR@{k}={m[f'HR@{k}']:.4f}  NDCG@{k}={m[f'NDCG@{k}']:.4f}")
    final = evaluate_candidates(score_fn, prep, k)
    final["train_seconds"] = t_train
    return pd.DataFrame(rows), final


# ----------------------------------------------------------------------------------------
# 2. BASELINES (same protocol)
# ----------------------------------------------------------------------------------------
def popularity_score_fn(prep):
    return lambda u, i: np.log1p(prep.item_count[np.asarray(i)])


def als_mf_score_fn(data, prep):
    """Task-12-style matrix factorization (ALS, from recsys_utils) trained on the same leave-one-out train set."""
    mf = ru.MatrixFactorization().fit(prep.train, data.n_users, data.n_items)
    return (lambda u, i: mf.predict(np.asarray(u), np.asarray(i))), mf


class BPRMF:
    """Matrix factorization trained with the BPR pairwise loss (Task 12, Phase 7), mini-batch SGD in NumPy."""

    def __init__(self, d=32, lr=0.05, reg=0.01, epochs=30, batch=1024, seed=SEED):
        self.d, self.lr, self.reg, self.epochs, self.batch, self.seed = d, lr, reg, epochs, batch, seed

    def fit(self, prep):
        rng = np.random.default_rng(self.seed)
        nu, ni = prep.n_users, prep.n_items
        self.P = rng.normal(0, 0.1, (nu, self.d)); self.Q = rng.normal(0, 0.1, (ni, self.d)); self.b = np.zeros(ni)
        u_all, i_all = prep.train_u, prep.train_i
        for _ in range(self.epochs):
            j_all = rng.integers(0, ni, len(u_all))
            bad = np.isin(u_all.astype(np.int64) * ni + j_all, prep.train_keys)
            while bad.any():
                j_all[bad] = rng.integers(0, ni, int(bad.sum()))
                bad = np.isin(u_all.astype(np.int64) * ni + j_all, prep.train_keys)
            perm = rng.permutation(len(u_all))
            for s in range(0, len(perm), self.batch):
                idx = perm[s:s + self.batch]
                u, i, j = u_all[idx], i_all[idx], j_all[idx]
                pu, qi, qj = self.P[u], self.Q[i], self.Q[j]
                x = (pu * (qi - qj)).sum(1) + self.b[i] - self.b[j]
                g = 1.0 / (1.0 + np.exp(np.clip(x, -30, 30)))                      # sigmoid(-x)
                np.add.at(self.P, u, self.lr * (g[:, None] * (qi - qj) - self.reg * pu))
                np.add.at(self.Q, i, self.lr * (g[:, None] * pu - self.reg * qi))
                np.add.at(self.Q, j, self.lr * (-g[:, None] * pu - self.reg * qj))
                np.add.at(self.b, i, self.lr * (g - self.reg * self.b[i]))
                np.add.at(self.b, j, self.lr * (-g - self.reg * self.b[j]))
        return self

    def score(self, u, i):
        u, i = np.asarray(u), np.asarray(i)
        return (self.P[u] * self.Q[i]).sum(1) + self.b[i]


# ----------------------------------------------------------------------------------------
# 3. SMALL-CATALOGUE PROTOCOL FOR THE SOFTMAX MODELS (Phases 2, 3, 6, 8, Exercise 3)
# ----------------------------------------------------------------------------------------
class Sub:
    pass


def hour_bucket(ts):
    """0=night(23-4h) 1=morning(5-11h) 2=afternoon(12-17h) 3=evening(18-22h)   (UTC hour of the rating)"""
    h = (np.asarray(ts) // 3600) % 24
    return np.select([h >= 23, h < 5, h < 12, h < 18], [0, 0, 1, 2], default=3).astype(np.int32)


def prepare_subset(data, n_items_sub=1000, min_user_inter=5):
    """Keep the `n_items_sub` most-rated movies (tractable full softmax), users with >= min_user_inter interactions on them,
    leave-one-out inside this sub-catalogue (latest interaction = test)."""
    r = data.ratings
    top = r.groupby("i").size().sort_values(ascending=False).index[:n_items_sub].values
    remap = -np.ones(data.n_items, dtype=int); remap[top] = np.arange(len(top))
    rs = r[remap[r.i.values] >= 0].copy()
    rs["si"] = remap[rs.i.values]
    cnt = rs.groupby("u").size()
    rs = rs[rs.u.isin(cnt[cnt >= min_user_inter].index)]
    umap = {u: k for k, u in enumerate(sorted(rs.u.unique()))}
    rs["su"] = rs.u.map(umap).astype(int)
    rs = rs.sort_values(["su", "timestamp"], kind="stable").reset_index(drop=True)
    last = rs.groupby("su").cumcount(ascending=False) == 0
    s = Sub()
    s.train_df, s.test_df = rs[~last].reset_index(drop=True), rs[last].reset_index(drop=True)
    s.n_users, s.n_items = len(umap), len(top)
    s.sub_items = top                                               # original item index of each sub-item
    s.train_u, s.train_i = s.train_df.su.values.astype(np.int32), s.train_df.si.values.astype(np.int32)
    s.train_ts = s.train_df.timestamp.values
    s.test_u, s.test_i = s.test_df.su.values.astype(np.int32), s.test_df.si.values.astype(np.int32)
    s.item_genre = data.item_features[top]                         # (n_items, n_genres) multi-hot
    s.titles = data.movies.title.values[top]
    s.genre_names = data.genres
    s.train_counts = np.bincount(s.train_u, minlength=s.n_users)
    s.item_count = np.bincount(s.train_i, minlength=s.n_items)
    s.light_users = s.train_counts <= np.quantile(s.train_counts, 0.25)      # lightest quarter of users
    return s


def eval_subset(S, sub, k=10):
    """Full ranking over the sub-catalogue (rows = users 0..n_users-1). Train items are masked out. Ties are pessimistic."""
    S = np.array(S, dtype=np.float64, copy=True)
    S[~np.isfinite(S)] = -np.inf
    S[sub.train_u, sub.train_i] = -np.inf
    pos = S[np.arange(sub.n_users), sub.test_i]
    ranks = (S >= pos[:, None]).sum(1)
    out = metrics_from_ranks(ranks, k); out["ranks"] = ranks
    return out


def topk_subset(S, sub, k=10):
    """top-k item indices per user from a score matrix over the sub-catalogue, train items excluded"""
    S = np.array(S, dtype=np.float64, copy=True)
    S[~np.isfinite(S)] = -np.inf
    S[sub.train_u, sub.train_i] = -np.inf
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, idx, 1), axis=1)
    return np.take_along_axis(idx, order, 1)


def baseline_results(data, prep, bpr_epochs=30):
    """HR/NDCG@10 of popularity, Task-12-style MF (ALS) and BPR-MF on the shared 1+99 protocol."""
    out = {}
    out["Popularity"] = evaluate_candidates(popularity_score_fn(prep), prep)
    f, mf = als_mf_score_fn(data, prep)
    out["Task 12 MF (ALS)"] = evaluate_candidates(f, prep)
    bpr = BPRMF(epochs=bpr_epochs).fit(prep)
    out["Task 12 BPR-MF"] = evaluate_candidates(bpr.score, prep)
    return out, mf, bpr


def popularity_scores_subset(sub):
    return np.tile(np.log1p(sub.item_count.astype(float)), (sub.n_users, 1))


def history_genre_features(sub, K=10):
    """avg genre multi-hot of the user's previous K items.  Returns (train_feats aligned with sub.train_df, test_feats per user)."""
    users, items, g = sub.train_u, sub.train_i, sub.item_genre
    X = g[items]
    cum = np.vstack([np.zeros((1, g.shape[1])), np.cumsum(X, axis=0)])
    idx = np.arange(len(users))
    ustart = np.searchsorted(users, users, side="left")
    start = np.maximum(idx - K, ustart)
    train_f = (cum[idx] - cum[start]) / np.maximum(idx - start, 1)[:, None]
    us = np.arange(sub.n_users)
    s0, e0 = np.searchsorted(users, us, "left"), np.searchsorted(users, us, "right")
    st = np.maximum(e0 - K, s0)
    test_f = (cum[e0] - cum[st]) / np.maximum(e0 - st, 1)[:, None]
    return train_f.astype(np.float32), test_f.astype(np.float32)


def sequence_arrays(sub, N=5):
    """Next-item examples: previous <=N items (left-padded with 0; item ids shifted by +1) -> next item.
    Returns (train_seq, train_target, test_seq) with test_seq = last N train items of every user."""
    users, items = sub.train_u, sub.train_i
    idx = np.arange(len(users))
    ustart = np.searchsorted(users, users, "left")
    seq = np.zeros((len(users), N), np.int32)
    for c, j in enumerate(range(N, 0, -1)):
        pos = idx - j
        ok = pos >= ustart
        seq[ok, c] = items[pos[ok]] + 1
    keep = (idx - ustart) >= 1
    us = np.arange(sub.n_users)
    s0, e0 = np.searchsorted(users, us, "left"), np.searchsorted(users, us, "right")
    tseq = np.zeros((sub.n_users, N), np.int32)
    for c, j in enumerate(range(N, 0, -1)):
        pos = e0 - j
        ok = pos >= s0
        tseq[ok, c] = items[pos[ok]] + 1
    return seq[keep], items[keep], tseq


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)
