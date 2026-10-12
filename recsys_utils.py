"""
recsys_utils.py  -  shared helpers for the Task 13 notebooks
=============================================================
Keep this file in the SAME folder as the notebooks.

Contents
  * load_data()                    MovieLens loader (falls back to a synthetic dataset if the
                                   real files are not found - a loud warning is printed)
  * split functions                random / temporal / leave-one-out / per-user holdout
  * MatrixFactorization            biased MF trained with ALS     (stand-in for Task 12 model)
  * ContentBased                   genre TF-IDF + user profile    (stand-in for Task 11 model)
  * PopularityRecommender          most-popular baseline
  * ranking metrics                Precision/Recall/F1@K, AP/MAP, DCG/NDCG, MRR
  * beyond-accuracy metrics        coverage, intra-list diversity, novelty, serendipity
  * hybrid helpers                 rank-normalisation, weighted + switching hybrids
  * results I/O                    save_results() -> results/*.json  (read by the summary notebook)

If you already have your own Task 11 / Task 12 models, you can plug them in: any object that has
`score_matrix(users) -> array[len(users), n_items]` (NaN = cannot score) works with every
evaluation function in this file.
"""
import os
import json
import copy
import glob
import time
import zipfile
import datetime
import urllib.request

import numpy as np
import pandas as pd
import scipy.sparse as sp

SEED = 42
RESULTS_DIR = "results"
ML_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

GENRES = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary",
          "Drama", "Fantasy", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
          "War", "Western"]


# ----------------------------------------------------------------------------------------
# 1. DATA LOADING
# ----------------------------------------------------------------------------------------
class Data:
    """Container: ratings (with integer ids u,i), movies, item genre matrix."""
    pass


def _find_local():
    dirs = [".", "data", "ml-latest-small", "data/ml-latest-small", "..", "../data",
            "../ml-latest-small", "../data/ml-latest-small", "ml-latest-small/ml-latest-small"]
    for d in dirs:
        if os.path.exists(os.path.join(d, "ratings.csv")) and os.path.exists(os.path.join(d, "movies.csv")):
            return d
    return None


def _try_download():
    try:
        os.makedirs("data", exist_ok=True)
        with urllib.request.urlopen(ML_URL, timeout=10) as resp:
            blob = resp.read()
        with zipfile.ZipFile(__import__("io").BytesIO(blob)) as z:
            z.extractall("data")
        return "data/ml-latest-small"
    except Exception:
        return None


def make_synthetic(n_users=600, n_items=1800, seed=SEED):
    """MovieLens-like synthetic data (genre taste + latent CF structure + popularity skew +
    taste drift over time + new releases appearing over time). ONLY a fallback for testing."""
    rng = np.random.default_rng(seed)
    G = len(GENRES)
    item_genre = np.zeros((n_items, G))
    for i in range(n_items):
        k = rng.choice([1, 2, 3], p=[.35, .45, .20])
        item_genre[i, rng.choice(G, k, replace=False)] = 1
    years = rng.integers(1980, 2019, n_items)
    release_t = (years - 1980) / (2018 - 1980) * 0.8
    quality = rng.normal(0, 0.45, n_items)
    pop = rng.lognormal(0, 1.1, n_items) * np.exp(0.6 * quality)
    U = rng.normal(0, 1, (n_users, 8)); V = rng.normal(0, 1, (n_items, 8))
    taste = rng.normal(0, 0.55, (n_users, G)); drift = rng.normal(0, 0.45, (n_users, G))
    bu = rng.normal(0, 0.4, n_users)
    aff = (taste @ item_genre.T) / 1.4 + 0.30 * (U @ V.T) / np.sqrt(8) * 2
    drf = (drift @ item_genre.T) / 1.4
    rows = []
    for u in range(n_users):
        n_u = int(np.clip(rng.lognormal(3.9, 0.75), 20, 450))
        times = np.sort(rng.uniform(0, 1, n_u))
        w_base = pop * np.exp(0.8 * aff[u])
        used = np.zeros(n_items, bool)
        for t in times:
            w = w_base * (release_t <= t) * (~used)
            s = w.sum()
            if s <= 0:
                continue
            i = rng.choice(n_items, p=w / s)
            used[i] = True
            r = 3.3 + bu[u] + quality[i] + aff[u, i] + t * drf[u, i] + rng.normal(0, 0.6)
            r = float(np.clip(np.round(r * 2) / 2, 0.5, 5.0))
            rows.append((u + 1, i + 1, r, int(1.42e9 + t * 9.5e7)))
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    movies = pd.DataFrame({
        "movieId": np.arange(1, n_items + 1),
        "title": [f"Synthetic Movie {i + 1} ({years[i]})" for i in range(n_items)],
        "genres": ["|".join(np.array(GENRES)[item_genre[i] > 0]) for i in range(n_items)]})
    return ratings, movies


def _build(ratings, movies, source):
    movies = movies.reset_index(drop=True).copy()
    movies["i"] = np.arange(len(movies))
    ratings = ratings.merge(movies[["movieId", "i"]], on="movieId", how="inner")
    uid = {v: k for k, v in enumerate(sorted(ratings.userId.unique()))}
    ratings["u"] = ratings.userId.map(uid).astype(int)
    ratings = ratings.sort_values(["u", "timestamp"], kind="stable").reset_index(drop=True)
    genres = sorted({g for s in movies.genres for g in str(s).split("|") if g and g != "(no genres listed)"})
    gidx = {g: k for k, g in enumerate(genres)}
    F = np.zeros((len(movies), len(genres)))
    for row, s in enumerate(movies.genres):
        for g in str(s).split("|"):
            if g in gidx:
                F[row, gidx[g]] = 1
    d = Data()
    d.ratings, d.movies, d.genres, d.item_features = ratings, movies, genres, F
    d.n_users, d.n_items, d.source = len(uid), len(movies), source
    d.is_synthetic = source.startswith("SYNTHETIC")
    d.new_i = None
    return d


def load_data():
    d = _find_local() or _try_download()
    if d is not None:
        ratings = pd.read_csv(os.path.join(d, "ratings.csv"))
        movies = pd.read_csv(os.path.join(d, "movies.csv"))
        return _build(ratings, movies, f"MovieLens (real files in '{d}')")
    ratings, movies = make_synthetic()
    return _build(ratings, movies, "SYNTHETIC fallback data (real MovieLens not found)")


def banner(data):
    print("=" * 78)
    print("DATA SOURCE :", data.source)
    print(f"users={data.n_users:,}  items={data.n_items:,}  ratings={len(data.ratings):,}  "
          f"sparsity={1 - len(data.ratings) / (data.n_users * data.n_items):.4f}")
    if data.is_synthetic:
        print("!! WARNING: real MovieLens files were NOT found - numbers below are from SYNTHETIC data.")
        print("!! Put 'ratings.csv' and 'movies.csv' (ml-latest-small) next to this notebook and re-run")
        print("!! before you submit / show scores to your mentor.")
    print("=" * 78)


def add_new_movie(data, title, genres):
    """Return a copy of `data` with one brand-new movie (no ratings at all) appended."""
    d2 = copy.copy(data)
    new_i = data.n_items
    row = pd.DataFrame({"movieId": [int(data.movies.movieId.max()) + 1], "title": [title],
                        "genres": [genres], "i": [new_i]})
    d2.movies = pd.concat([data.movies, row], ignore_index=True)
    feat = np.zeros((1, len(data.genres)))
    for g in genres.split("|"):
        if g in data.genres:
            feat[0, data.genres.index(g)] = 1
    d2.item_features = np.vstack([data.item_features, feat])
    d2.n_items = new_i + 1
    d2.new_i = new_i
    return d2


# ----------------------------------------------------------------------------------------
# 2. SPLITS
# ----------------------------------------------------------------------------------------
def random_split(df, test_frac=0.2, seed=SEED):
    """NAIVE random row split (the 'wrong' one for recommenders - kept for comparison)."""
    rng = np.random.default_rng(seed)
    is_test = rng.random(len(df)) < test_frac
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def temporal_split(df, test_frac=0.2):
    """Per user: earliest (1-test_frac) of ratings -> train, most recent test_frac -> test."""
    df = df.sort_values(["u", "timestamp"], kind="stable").reset_index(drop=True)
    n = df.groupby("u")["u"].transform("size")
    pos = df.groupby("u").cumcount()
    n_test = (n * test_frac).round().astype(int).clip(lower=1)
    n_test = np.minimum(n_test, n - 1)                 # always keep >= 1 train row per user
    is_test = pos >= (n - n_test)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def leave_one_out_split(df):
    """Per user: single most recent interaction -> test, everything else -> train."""
    df = df.sort_values(["u", "timestamp"], kind="stable").reset_index(drop=True)
    n = df.groupby("u")["u"].transform("size")
    pos = df.groupby("u").cumcount()
    is_test = (pos == n - 1) & (n >= 2)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def per_user_holdout_split(df, test_frac=0.2, seed=SEED):
    """Per user: random test_frac of that user's ratings -> test (every user in train AND test)."""
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True).copy()
    df["_r"] = rng.random(len(df))
    n = df.groupby("u")["u"].transform("size")
    rank = df.groupby("u")["_r"].rank(method="first")
    n_test = (n * test_frac).round().astype(int).clip(lower=1)
    n_test = np.minimum(n_test, n - 1)
    is_test = rank <= n_test
    df = df.drop(columns="_r")
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def make_cold_cohort(train, test, n_users=150, keep=2, min_train=30, seed=SEED):
    """Simulate NEW USERS: pick `n_users` well-known users and keep only their first `keep`
    chronological train interactions. Returns (cohort_user_ids, masked_train)."""
    t = test[test.rating >= 4]
    cnt = train.groupby("u").size()
    eligible = np.array(sorted(set(t.u) & set(cnt[cnt >= min_train].index)))
    rng = np.random.default_rng(seed)
    cohort = np.sort(rng.choice(eligible, min(n_users, len(eligible)), replace=False))
    tr = train.sort_values(["u", "timestamp"], kind="stable").reset_index(drop=True)
    rank = tr.groupby("u").cumcount()
    drop = tr.u.isin(cohort) & (rank >= keep)
    return cohort, tr[~drop].reset_index(drop=True)


# ----------------------------------------------------------------------------------------
# 3. MODELS
# ----------------------------------------------------------------------------------------
def _group(idx, n, other, val):
    order = np.argsort(idx, kind="stable")
    ptr = np.concatenate([[0], np.bincount(idx, minlength=n).cumsum()])
    return ptr, other[order], val[order]


class MatrixFactorization:
    """Biased matrix factorisation trained with ALS-WR.
         r_hat(u,i) = mu + b_u + b_i + p_u . q_i
    Users / items with NO training ratings have no embedding:
       * unknown item -> predict() returns NaN (or user-baseline if fallback=True)
       * unknown user -> falls back to mu + b_i
    """

    def __init__(self, n_factors=20, reg=0.1, n_iters=12, item_bias_reg=25, user_bias_reg=10, seed=SEED):
        self.d, self.reg, self.n_iters = n_factors, reg, n_iters
        self.ibr, self.ubr, self.seed = item_bias_reg, user_bias_reg, seed

    def fit(self, train, n_users, n_items):
        u, i = train.u.values, train.i.values
        r = train.rating.values.astype(float)
        self.n_users, self.n_items = n_users, n_items
        self.mu = r.mean()
        ci = np.bincount(i, minlength=n_items); cu = np.bincount(u, minlength=n_users)
        self.bi = np.bincount(i, weights=r - self.mu, minlength=n_items) / (ci + self.ibr)
        self.bu = np.bincount(u, weights=r - self.mu - self.bi[i], minlength=n_users) / (cu + self.ubr)
        self.item_known, self.user_known = ci > 0, cu > 0
        resid = r - self.mu - self.bu[u] - self.bi[i]
        rng = np.random.default_rng(self.seed)
        d, lam = self.d, self.reg
        P = np.zeros((n_users, d)); Q = rng.normal(0, 0.1, (n_items, d)); Q[~self.item_known] = 0
        uptr, uit, uval = _group(u, n_users, i, resid)
        iptr, ius, ival = _group(i, n_items, u, resid)
        eye = np.eye(d)
        for _ in range(self.n_iters):
            for a in np.nonzero(self.user_known)[0]:
                s, e = uptr[a], uptr[a + 1]
                Qs = Q[uit[s:e]]
                P[a] = np.linalg.solve(Qs.T @ Qs + lam * (e - s) * eye, Qs.T @ uval[s:e])
            for b in np.nonzero(self.item_known)[0]:
                s, e = iptr[b], iptr[b + 1]
                Ps = P[ius[s:e]]
                Q[b] = np.linalg.solve(Ps.T @ Ps + lam * (e - s) * eye, Ps.T @ ival[s:e])
        self.P, self.Q = P, Q
        return self

    def predict(self, users, items, fallback=True, include_factors=True):
        users, items = np.asarray(users), np.asarray(items)
        pred = self.mu + self.bu[users] + self.bi[items]
        if include_factors:
            pred = pred + (self.P[users] * self.Q[items]).sum(1)
        pred = np.clip(pred, 0.5, 5.0)
        unknown = ~self.item_known[items]
        if fallback:
            pred = np.where(unknown, np.clip(self.mu + self.bu[users], 0.5, 5.0), pred)
        else:
            pred = np.where(unknown, np.nan, pred)
        return pred

    def score_matrix(self, users, include_factors=True):
        users = np.asarray(users)
        S = self.mu + self.bu[users, None] + self.bi[None, :]
        if include_factors:
            S = S + self.P[users] @ self.Q.T
        S[:, ~self.item_known] = np.nan
        return S

    def fold_in_scores(self, items, ratings):
        """Score all items for a brand-new user described only by (items, ratings), without refitting."""
        items, ratings = np.asarray(items), np.asarray(ratings, float)
        b_u = np.sum(ratings - self.mu - self.bi[items]) / (len(items) + self.ubr)
        resid = ratings - self.mu - b_u - self.bi[items]
        Qs = self.Q[items]
        p = np.linalg.solve(Qs.T @ Qs + self.reg * len(items) * np.eye(self.d), Qs.T @ resid)
        s = self.mu + b_u + self.bi + self.Q @ p
        s[~self.item_known] = np.nan
        return s


class ContentBased:
    """Genre TF-IDF item vectors + user taste profile (rating-weighted mean of liked item vectors).
    Replace `item_features` with your Task 11 feature matrix if you have a richer one."""

    def __init__(self, item_features):
        F = np.asarray(item_features, float)
        idf = np.log((1 + len(F)) / (1 + F.sum(0))) + 1
        X = F * idf
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        self.X = np.divide(X, nrm, out=np.zeros_like(X), where=nrm > 0)   # L2-normalised item vectors
        self.n_items = len(F)

    def fit(self, train, n_users, prior=5):
        u, i = train.u.values, train.i.values
        r = train.rating.values.astype(float)
        mu = r.mean()
        cnt = np.bincount(u, minlength=n_users); sm = np.bincount(u, weights=r, minlength=n_users)
        m_u = (sm + prior * mu) / (cnt + prior)                    # shrunk user mean
        Wc = sp.csr_matrix((r - m_u[u], (u, i)), shape=(n_users, self.n_items))
        Wr = sp.csr_matrix((r, (u, i)), shape=(n_users, self.n_items))
        prof = np.asarray(Wc @ self.X); raw = np.asarray(Wr @ self.X)
        flat = np.linalg.norm(prof, axis=1) < 1e-9
        prof[flat] = raw[flat]
        nrm = np.linalg.norm(prof, axis=1, keepdims=True)
        self.profile = prof / np.where(nrm > 0, nrm, 1)
        return self

    def score_matrix(self, users):
        S = self.profile[np.asarray(users)] @ self.X.T
        jitter = np.random.RandomState(0).random_sample(S.shape) * 1e-7   # random tie-break
        return S + jitter


class PopularityRecommender:
    def fit(self, train, n_items):
        self.count = np.bincount(train.i.values, minlength=n_items)
        return self

    def score_matrix(self, users):
        return np.tile(np.log1p(self.count.astype(float)), (len(users), 1))


# ----------------------------------------------------------------------------------------
# 4. METRICS
# ----------------------------------------------------------------------------------------
def rmse(pred, actual):
    pred, actual = np.asarray(pred, float), np.asarray(actual, float)
    return float(np.sqrt(np.mean((pred - actual) ** 2)))


def mae(pred, actual):
    pred, actual = np.asarray(pred, float), np.asarray(actual, float)
    return float(np.mean(np.abs(pred - actual)))


def build_truth(test):
    """dict: user -> {item: rating} for every held-out interaction."""
    truth = {}
    for u, i, r in zip(test.u.values, test.i.values, test.rating.values):
        truth.setdefault(int(u), {})[int(i)] = float(r)
    return truth


def relevant_set(truth_u, threshold=4.0):
    return {i for i, r in truth_u.items() if r >= threshold}


def top_k_items(S, users, train, k=10):
    """Top-k item indices per row of S (rows = `users`), excluding items already in `train`.
    Items that cannot be scored (NaN/-inf) are never recommended; padded with -1."""
    S = np.array(S, dtype=np.float64, copy=True)
    S[~np.isfinite(S)] = -np.inf
    users = np.asarray(users)
    pos = np.full(max(int(users.max()), int(train.u.max())) + 1, -1)
    pos[users] = np.arange(len(users))
    rows = pos[train.u.values]
    m = rows >= 0
    S[rows[m], train.i.values[m]] = -np.inf
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    top = np.take_along_axis(S, idx, 1)
    order = np.argsort(-top, axis=1, kind="stable")
    idx, top = np.take_along_axis(idx, order, 1), np.take_along_axis(top, order, 1)
    return np.where(np.isfinite(top), idx, -1)


def precision_at_k(rec, rel, k):
    return sum(1 for i in rec[:k] if i in rel) / k


def recall_at_k(rec, rel, k):
    return sum(1 for i in rec[:k] if i in rel) / len(rel) if rel else 0.0


def f1_at_k(p, r):
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def average_precision_at_k(rec, rel, k):
    """AP@K = 1/min(K,|rel|) * sum_n P@n * rel(n)"""
    hits, s = 0, 0.0
    for n, i in enumerate(rec[:k], 1):
        if i in rel:
            hits += 1
            s += hits / n
    return s / min(k, len(rel)) if rel else 0.0


def dcg_at_k(gains, k):
    g = np.asarray(list(gains)[:k], float)
    return float(((2 ** g - 1) / np.log2(np.arange(2, len(g) + 2))).sum()) if len(g) else 0.0


def ndcg_at_k(rec, graded, k):
    """graded: dict item -> relevance grade (e.g. the user's held-out star rating)."""
    dcg = dcg_at_k([graded.get(i, 0.0) for i in rec[:k]], k)
    idcg = dcg_at_k(sorted(graded.values(), reverse=True), k)
    return dcg / idcg if idcg > 0 else 0.0


def reciprocal_rank(rec, rel):
    for n, i in enumerate(rec, 1):
        if i in rel:
            return 1.0 / n
    return 0.0


def evaluate_ranking(recs, users, truth, ks=(5, 10, 20), threshold=4.0):
    """Average ranking metrics over users that have >=1 relevant held-out item (rating>=threshold).
    NDCG uses graded relevance (star rating); NDCG_bin uses binary relevance."""
    acc = {}
    n_eval = 0
    for row, u in enumerate(np.asarray(users)):
        t = truth.get(int(u))
        if not t:
            continue
        rel = relevant_set(t, threshold)
        if not rel:
            continue
        rec = [int(x) for x in recs[row] if x >= 0]
        n_eval += 1
        binary = {i: 1.0 for i in rel}
        for k in ks:
            p, r = precision_at_k(rec, rel, k), recall_at_k(rec, rel, k)
            vals = {f"P@{k}": p, f"R@{k}": r, f"F1@{k}": f1_at_k(p, r),
                    f"MAP@{k}": average_precision_at_k(rec, rel, k),
                    f"NDCG@{k}": ndcg_at_k(rec, t, k), f"NDCG_bin@{k}": ndcg_at_k(rec, binary, k),
                    f"HitRate@{k}": float(any(i in rel for i in rec[:k]))}
            for name, v in vals.items():
                acc.setdefault(name, []).append(v)
        acc.setdefault("MRR", []).append(reciprocal_rank(rec, rel))
    out = {m: float(np.mean(v)) for m, v in acc.items()}
    out["n_users_evaluated"] = n_eval
    return out


def eval_scores(S, users, train, truth, ks=(5, 10, 20), threshold=4.0):
    """Convenience: score matrix -> top-K lists -> metrics.  Returns (metrics, recs)."""
    recs = top_k_items(S, users, train, max(ks))
    return evaluate_ranking(recs, users, truth, ks, threshold), recs


# ---- beyond accuracy -------------------------------------------------------------------
def catalog_coverage(recs, n_items):
    r = np.asarray(recs).ravel()
    return len(np.unique(r[r >= 0])) / n_items


def intra_list_diversity(recs, Xn):
    """Mean over users of average pairwise (1 - cosine) between items in the list.
    Xn must be L2-normalised item vectors (ContentBased(...).X)."""
    vals = []
    for row in recs:
        items = [int(x) for x in row if x >= 0]
        if len(items) < 2:
            continue
        sub = Xn[items]
        sim = sub @ sub.T
        n = len(items)
        vals.append(1 - (sim.sum() - np.trace(sim)) / (n * (n - 1)))
    return float(np.mean(vals))


def novelty(recs, train, n_users):
    """Mean of -log2(p(item)) over recommended items; p = share of users who interacted with the item."""
    size = max(int(train.i.max()), int(np.max(recs))) + 1
    cnt = np.bincount(train.i.values, minlength=size)
    p = np.maximum(cnt, 1) / n_users            # items nobody has seen get the floor 1/n_users
    vals = []
    for row in recs:
        items = np.array([x for x in row if x >= 0], dtype=int)
        if len(items):
            vals.append(np.mean(-np.log2(p[items])))
    return float(np.mean(vals))


def serendipity(recs, pop_recs, users, truth, k=10, threshold=4.0):
    """Share of the top-k that is BOTH relevant AND not in the popularity baseline's list."""
    vals = []
    for row, u in enumerate(np.asarray(users)):
        t = truth.get(int(u))
        if not t:
            continue
        rel = relevant_set(t, threshold)
        if not rel:
            continue
        pop = set(int(x) for x in pop_recs[row][:k])
        vals.append(sum(1 for i in recs[row][:k] if i in rel and i not in pop) / k)
    return float(np.mean(vals))


# ----------------------------------------------------------------------------------------
# 5. HYBRIDS
# ----------------------------------------------------------------------------------------
def rank_normalize(S):
    """Per-user rank -> [0,1] so scores from different models are comparable. NaN = lowest."""
    S = np.array(S, dtype=np.float64, copy=True)
    S[~np.isfinite(S)] = -np.inf
    order = np.argsort(S, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.tile(np.arange(S.shape[1]), (S.shape[0], 1)), axis=1)
    return ranks / (S.shape[1] - 1)


def weighted_hybrid(S_cf, S_cb, alpha):
    """hybrid = alpha * CF + (1 - alpha) * content   (both rank-normalised per user)"""
    return alpha * rank_normalize(S_cf) + (1 - alpha) * rank_normalize(S_cb)


def switching_hybrid(S_cf, S_cb, n_interactions, N):
    """Rows whose user has < N training interactions use the content scores, others use CF."""
    use_cb = (np.asarray(n_interactions) < N)[:, None]
    return np.where(use_cb, np.nan_to_num(S_cb, nan=-np.inf), S_cf)


def mmr_rerank(S, Xn, k=10, n_candidates=50, lam=0.7, exclude=None):
    """Maximal-Marginal-Relevance re-ranking of the top `n_candidates` of each row of S."""
    S = np.array(S, dtype=np.float64, copy=True)
    S[~np.isfinite(S)] = -np.inf
    if exclude is not None:
        S = np.where(exclude, -np.inf, S)
    cand = np.argpartition(-S, n_candidates - 1, axis=1)[:, :n_candidates]
    out = np.full((S.shape[0], k), -1)
    for r in range(S.shape[0]):
        c = cand[r]
        sc = S[r, c]
        ok = np.isfinite(sc)
        c, sc = c[ok], sc[ok]
        if len(c) == 0:
            continue
        rel = (sc - sc.min()) / (np.ptp(sc) if np.ptp(sc) > 0 else 1)
        sim = Xn[c] @ Xn[c].T
        chosen = [int(np.argmax(rel))]
        while len(chosen) < min(k, len(c)):
            mx = sim[:, chosen].max(1)
            mmr = lam * rel - (1 - lam) * mx
            mmr[chosen] = -np.inf
            chosen.append(int(np.argmax(mmr)))
        out[r, :len(chosen)] = c[chosen]
    return out


# ----------------------------------------------------------------------------------------
# 6. RESULTS I/O  (read by the summary notebook)
# ----------------------------------------------------------------------------------------
def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def save_results(key, title, metrics, data):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    payload = {"phase": key, "title": title, "data_source": data.source,
               "is_synthetic": bool(data.is_synthetic),
               "saved_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "metrics": _py(metrics)}
    path = os.path.join(RESULTS_DIR, f"{key}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[saved] {path}")
    return path


def load_all_results():
    out = {}
    for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json"))):
        with open(p) as f:
            d = json.load(f)
        out[d["phase"]] = d
    return out


def flatten(d, prefix=""):
    flat = {}
    for k, v in d.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(flatten(v, name + "."))
        else:
            flat[name] = v
    return flat
