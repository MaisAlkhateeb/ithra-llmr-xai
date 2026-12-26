"""Out-of-fold TreeSHAP and first-order accumulated local effects (ALE)."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

_NUMERIC = {"age", "total", *(f"i{i}" for i in range(1, 7))}


def _group(name):
    for category in ("gender", "education", "country"):
        if name.startswith(category + "_"):
            return category
    return name


def _ale(model, x, weights, feature, bins=10):
    """Return a centered fold curve and its mass, or None for a constant input."""
    raw = x[feature].to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(raw)
    values, w = raw[valid], weights[valid]
    levels, ids = np.unique(values, return_inverse=True)
    if len(levels) < 2:
        return None
    if len(levels) > bins + 1:
        mass = np.bincount(ids, weights=w).cumsum()
        cuts = np.searchsorted(mass, np.linspace(0, mass[-1], bins + 1))
        levels = levels[np.unique(cuts)]

    # Intervals are open on the left except for the first, which includes the minimum.
    interval = np.searchsorted(levels[1:], values)
    modified = x.loc[valid].copy()
    modified[feature] = levels[interval]
    lower = np.asarray(model.predict(modified), dtype=float)
    modified[feature] = levels[interval + 1]
    delta = np.asarray(model.predict(modified), dtype=float) - lower
    means = np.bincount(interval, weights=w * delta) / np.bincount(interval, weights=w)
    curve = np.r_[0, means.cumsum()]
    curve -= np.average(np.interp(values, levels, curve), weights=w)
    return levels, curve, w.sum()


def explain_fold(model, X_test, weights, fold, seed=42, max_rows=512):
    """Explain one validation fold of a fitted, single-output XGBRegressor.

    X_test is the transformed numeric DataFrame in the model's column order.
    weights must align positionally. Only aggregate quantities leave this function.
    """
    from xgboost import DMatrix

    n = len(X_test)
    if not n or max_rows < 1 or not X_test.columns.is_unique:
        raise ValueError("Require test rows, a positive sample cap and unique columns")
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Each test row needs one finite positive weight")

    sample = np.random.default_rng(seed).choice(n, size=min(n, max_rows), replace=False)
    # Expansion accounts for different sampling fractions across folds.
    sw = w[sample] * (n / len(sample))
    matrix = DMatrix(X_test.iloc[sample], nthread=1)
    booster = model.get_booster()
    end = getattr(model, "best_iteration", None)
    options = {"iteration_range": (0, end + 1)} if end is not None else {}
    margin = booster.predict(matrix, output_margin=True, **options)
    phi = booster.predict(matrix, pred_contribs=True, **options)
    pair = booster.predict(matrix, pred_interactions=True, **options)
    error = np.max(np.abs(phi.sum(axis=1) - margin))
    row_error = np.max(np.abs(pair.sum(axis=2) - phi))
    if not (error <= 1e-3 and row_error <= 1e-3):
        raise ValueError("TreeSHAP additivity failed for this regression model")

    labels = [_group(c) for c in X_test.columns]
    groups = sorted(set(labels))
    indicator = np.equal.outer(labels, groups).astype(float)
    # Drop the bias column. Add signed contributions within each feature first.
    grouped = phi[:, :-1] @ indicator
    blocks = indicator.T @ (pair[:, :-1, :-1] @ indicator)
    importance = {}
    interactions = {}
    for i, name in enumerate(groups):
        importance[name] = np.dot(sw, np.abs(grouped[:, i]))
    for i, j in combinations(range(len(groups)), 2):
        # XGBoost splits each pair's contribution across two symmetric cells.
        both = blocks[:, i, j] + blocks[:, j, i]
        interactions[groups[i], groups[j]] = np.dot(sw, np.abs(both))

    curves = {}
    for feature in sorted(_NUMERIC.intersection(X_test.columns)):
        result = _ale(model, X_test, w, feature)
        if result is not None:
            curves[feature] = result
    return {
        "importance": importance,
        "interactions": interactions,
        "curves": curves,
        "diagnostic": {
            "fold": fold,
            "n_test": n,
            "n_explained": len(sample),
            "expanded_weight": sw.sum(),
            "max_prediction_error": error,
            "max_interaction_error": row_error,
        },
    }


def _pool_curves(parts):
    """Interpolate fold curves only on common support, skipping constant folds."""
    rows = []
    for name in sorted(set().union(*(part["curves"] for part in parts))):
        curves = [p["curves"][name] for p in parts if name in p["curves"]]
        lo, hi = max(x[0] for x, _, _ in curves), min(x[-1] for x, _, _ in curves)
        if hi <= lo:
            continue
        grid = np.unique(np.concatenate([x for x, _, _ in curves]))
        grid = grid[(grid >= lo) & (grid <= hi)]
        fitted = [np.interp(grid, x, y) for x, y, _ in curves]
        estimates = np.average(fitted, axis=0, weights=[w for _, _, w in curves])
        rows.extend((name, x, y, len(curves)) for x, y in zip(grid, estimates))
    return pd.DataFrame(rows, columns=["feature", "value", "ale", "folds"])


def save_explanations(parts, out):
    """Pool validation folds from the same experiment and weighting into one folder."""
    from matplotlib.figure import Figure

    parts = list(parts)
    if not parts:
        raise ValueError("At least one fold is required")
    report = pd.DataFrame([p["diagnostic"] for p in parts])
    if not report.fold.is_unique:
        raise ValueError("Duplicate explanation fold")
    groups = list(parts[0]["importance"])
    if any(p["importance"].keys() != parts[0]["importance"].keys() for p in parts):
        raise ValueError("Folds have different feature groups")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mass = report.expanded_weight.sum()
    report.to_csv(out / "explanation_checks.csv", index=False)

    def pooled(key, feature):
        return sum(p[key][feature] for p in parts) / mass

    importance = pd.DataFrame(
        [(g, pooled("importance", g)) for g in groups],
        columns=["feature", "mean_abs_shap"],
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(out / "shap_importance.csv", index=False)
    pairs = pd.DataFrame(
        [(a, b, pooled("interactions", (a, b))) for a, b in parts[0]["interactions"]],
        columns=["feature_a", "feature_b", "mean_abs_pair_contribution"],
    ).sort_values("mean_abs_pair_contribution", ascending=False)
    pairs.to_csv(out / "shap_interactions.csv", index=False)

    fig = Figure(figsize=(11, 5), layout="constrained")
    left, right = fig.subplots(1, 2)
    left.barh(importance.feature, importance.mean_abs_shap, color="#14696c")
    left.invert_yaxis()
    left.set(title="Feature contributions", xlabel="Mean absolute SHAP (UCLA-3 points)")
    top = pairs.head(10)
    right.barh(
        top.feature_a + " × " + top.feature_b, top.mean_abs_pair_contribution, color="#4c5799"
    )
    right.invert_yaxis()
    right.set(
        title="Largest pair interactions", xlabel="Mean absolute pair contribution (UCLA-3 points)"
    )
    fig.savefig(out / "shap.png", dpi=160)

    curves = _pool_curves(parts)
    curves.to_csv(out / "ale.csv", index=False)
    if curves.empty:
        return
    k = curves.feature.nunique()
    cols = min(3, k)
    rows = (k + cols - 1) // cols
    fig = Figure(figsize=(4 * cols, 3 * rows), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False, sharey=True)
    for ax, (name, group) in zip(axes.flat, curves.groupby("feature")):
        ax.axhline(0, color="#888888", ls="--", lw=0.8)
        ax.plot(group.value, group.ale, marker=".", color="#14696c")
        ax.set_xlabel(name)
    for ax in list(axes.flat)[k:]:
        ax.set_visible(False)
    fig.supylabel("Centered ALE (UCLA-3 points)")
    fig.suptitle("Accumulated local effects on held-out predictions")
    fig.savefig(out / "ale.png", dpi=160)
