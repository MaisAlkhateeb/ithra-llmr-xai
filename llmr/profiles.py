"""Exploratory six-item profiling. Only aggregate summaries leave the module."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

ITEMS = [f"i{i}" for i in range(1, 7)]
CONTRASTS = [
    "class",
    "reference",
    "adjusted_difference",
    "conditional_se",
    "conditional_lower_95",
    "conditional_upper_95",
]


def _em(x, counts, k, rng, max_iter=600):
    """Multinomial indicators with all-zero blocks for unobserved items."""
    share = np.full(k, 1 / k)
    prob = rng.dirichlet(np.ones(4), size=(k, 6))
    previous = -np.inf
    for iteration in range(1, max_iter + 1):
        joint = x @ np.log(prob.reshape(k, -1)).T + np.log(share)
        log_p = logsumexp(joint, axis=1)
        ll = float(counts @ log_p)
        posterior = np.exp(joint - log_p[:, None])
        converged = abs(ll - previous) <= 1e-8 * (1 + abs(ll))
        if converged or iteration == max_iter:
            break
        previous = ll
        mass = posterior * counts[:, None]
        share = mass.sum(axis=0) + 1e-10
        share /= share.sum()
        freq = (mass.T @ x).reshape(k, 6, 4) + 1e-10
        prob = freq / freq.sum(axis=2, keepdims=True)
    return ll, converged, iteration, share, prob, posterior


def _fit_candidates(items, w, max_classes, starts, seed):
    # Collapse duplicate response patterns for a much smaller EM problem.
    patterns, ix = np.unique(np.nan_to_num(items).astype(int), axis=0, return_inverse=True)
    ix = ix.ravel()
    counts = np.bincount(ix, weights=w)
    x = (patterns[:, :, None] == np.arange(1, 5)).reshape(len(patterns), -1).astype(float)
    rng = np.random.default_rng(seed)
    rows, winner = [], None
    for k in range(1, max_classes + 1):
        runs = [_em(x, counts, k, rng) for _ in range(1 if k == 1 else starts)]
        good = [fit for fit in runs if fit[1]]
        ll, _, iters, pi, prob, post = max(good or runs, key=lambda fit: fit[0])
        params = 6 * 3 * k + k - 1
        bic = params * np.log(len(w)) - 2 * ll
        entropy = np.sum(post * np.log(post.clip(min=1e-300)), axis=1)
        rows.append(
            {
                "classes": k,
                "log_likelihood": ll,
                "aic": 2 * params - 2 * ll,
                "bic": bic,
                "n_starts": len(runs),
                "converged": len(good),
                "iterations": iters,
                "replicated_optima": sum(abs(r[0] - ll) < 0.01 for r in good),
                "min_share": pi.min(),
                "mean_max_posterior": np.average(post.max(axis=1), weights=counts),
                "relative_entropy": 1 + np.average(entropy, weights=counts) / np.log(k)
                if k > 1
                else np.nan,
            }
        )
        if good and (winner is None or bic < winner[0]):
            order = np.argsort((prob @ np.arange(1, 5)).sum(axis=1))
            winner = (bic, prob[order], post[:, order][ix])
    return pd.DataFrame(rows), winner[1], winner[2]


def _agreement(items, w, post, seed):
    """Compare to a separate distance-based clustering of ordinal thresholds."""
    ordinal = (items[:, :, None] > np.arange(1, 4)).astype(float)
    ordinal[np.isnan(items)] = np.nan
    observed = np.isfinite(ordinal)
    means = np.nansum(ordinal * w[:, None, None], axis=0) / np.sum(
        observed * w[:, None, None], axis=0
    )
    x = np.where(observed, ordinal, means).reshape(len(items), -1)
    labels = KMeans(n_clusters=post.shape[1], random_state=seed, n_init=10).fit_predict(
        x, sample_weight=w
    )
    return float(adjusted_rand_score(post.argmax(axis=1), labels))


def _contrasts(df, post, w):
    """BCH modal error correction and common-slope regression, HC1 by respondent."""
    n, k = post.shape
    if k == 1:
        return [], "One class selected"
    modal = np.eye(k)[post.argmax(axis=1)]
    counts = (post * w[:, None]).T @ modal
    if min(counts.sum(axis=0).min(), counts.sum(axis=1).min()) < 20:
        return [], "A class has fewer than 20 weighted modal or expected members"
    # Rows are true classes, columns are modal assignments.
    error = counts / counts.sum(axis=1, keepdims=True)
    if np.linalg.cond(error) > 100:
        return [], "Unstable classification error correction"
    bch = np.linalg.solve(error.T, modal.T).T * w[:, None]
    z = pd.get_dummies(
        df[["gender", "education", "country"]].astype(str), drop_first=True, dtype=float
    )
    z["age"] = df["age"].astype(float)
    z = z.to_numpy(copy=True)
    z -= np.average(z, axis=0, weights=w)
    z /= np.sqrt(np.average(z**2, axis=0, weights=w)).clip(min=1e-8)
    y = df["ucla"].to_numpy(dtype=float)
    # Summation across pseudo-observations avoids expanding n rows into n*k.
    cross = bch.T @ z
    bread = np.block([[np.diag(bch.sum(axis=0)), cross], [cross.T, z.T @ (w[:, None] * z)]])
    dim = len(bread)
    if n <= dim or np.linalg.eigvalsh(bread).min() <= 0 or np.linalg.cond(bread) > 1e10:
        return [], "Unstable or rank-deficient adjusted regression"
    inverse = np.linalg.inv(bread)
    coef = inverse @ np.r_[bch.T @ y, z.T @ (w * y)]
    residuals = y[:, None] - coef[:k] - (z @ coef[k:])[:, None]
    score = bch * residuals
    influence = np.column_stack((score, z * score.sum(axis=1, keepdims=True))) @ inverse.T
    rows = []
    for c in range(1, k):
        diff = coef[c] - coef[0]
        se = np.sqrt(np.sum((influence[:, c] - influence[:, 0]) ** 2) * n / (n - dim))
        rows.append([c + 1, 1, diff, se, diff - 1.96 * se, diff + 1.96 * se])
    return rows, "Conditional BCH contrasts estimated"


def run_profiles(df, out, weighted, seed, max_classes=5, starts=8):
    """Fit classes without UCLA or covariates. Use a fresh out directory per mode."""
    if len(df) < 2 or starts < 1 or not 1 <= max_classes <= len(df):
        raise ValueError("Check sample size, max_classes and starts")
    items = df[ITEMS].to_numpy(dtype=float, na_value=np.nan)
    observed = ~np.isnan(items)
    if (
        not np.isin(items[observed], [1, 2, 3, 4]).all()
        or observed.sum(axis=1).min() < 4
        or not observed.any(axis=0).all()
    ):
        raise ValueError("Require items coded 1 to 4, at least four per person and one per item")
    w = df["weight"].to_numpy(dtype=float) if weighted else np.ones(len(df))
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Require positive finite weights")
    w = w / w.mean()
    if (
        not np.isfinite(df[["age", "ucla"]].to_numpy(dtype=float)).all()
        or not df.ucla.between(3, 9).all()
        or df[["gender", "education", "country"]].isna().any().any()
    ):
        raise ValueError("Require complete covariates and UCLA scores in [3, 9]")
    with threadpool_limits(limits=1):
        fits, prob, post = _fit_candidates(items, w, max_classes, starts, seed)
        k = len(prob)
        fits["selected"] = fits.classes == k
        ari = _agreement(items, w, post, seed) if k > 1 else None
        contrasts, status = _contrasts(df, post, w)
    summary = {
        "weighted": bool(weighted),
        "n": len(df),
        "selected_classes": k,
        "kmeans_ari": ari,
        "contrast_status": status,
    }
    proportions = np.average(post, axis=0, weights=w)
    rows = [
        [c + 1, proportions[c], name, *prob[c, j], prob[c, j] @ np.arange(1, 5)]
        for c in range(k)
        for j, name in enumerate(ITEMS)
    ]
    detail = pd.DataFrame(
        rows, columns=["class", "share", "item", "p1", "p2", "p3", "p4", "expected_rating"]
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fits.to_csv(out / "profile_models.csv", index=False)
    detail.to_csv(out / "profile_items.csv", index=False)
    pd.DataFrame(contrasts, columns=CONTRASTS).to_csv(out / "profile_contrasts.csv", index=False)
    (out / "profile_diagnostics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary
