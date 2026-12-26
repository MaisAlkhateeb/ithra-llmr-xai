"""Statistical benchmarks with concurrent UCLA-3 as the outcome."""

import numpy as np
import pandas as pd
from scipy.stats import f, t

from .validation import (
    EXPERIMENTS,
    ITEMS,
    compare,
    country_sums,
    design,
    encode,
    metrics,
    splits,
)


def _curvature(x, knots):
    """Two nonlinear terms of a four-knot restricted cubic spline."""
    a, b, c, d = knots

    def truncated(k):
        return (np.maximum(x - k, 0) ** 3 - np.maximum(x - d, 0) ** 3) / (d - k)

    return [(truncated(k) - truncated(c)) / (d - a) ** 2 for k in (a, b)]


def _features(df, scheme, items):
    """All knots and centers are fixed in advance, and fills are within person."""
    x, cats = design(df, "E2", scheme, items)
    ratings, _ = design(df, "E3", scheme, items)
    if not np.allclose(x.total, ratings[items].sum(axis=1)):
        raise ValueError("Prorated total must equal the sum of the item predictors")
    x["constant"] = 1.0
    x["age_curve1"], x["age_curve2"] = _curvature(x.age, (18, 35, 55, 84))
    x["score_curve1"], x["score_curve2"] = _curvature(x.total / len(items), (1, 2, 3, 4))
    x["age"] = (x.age - 45) / 10
    x["total"] -= 2.5 * len(items)
    x[items] = ratings[items] - 2.5
    x["score_age"] = x.total * x.age
    x["score_gender"] = x.total * (x.gender == "2")
    return x, cats


def _terms(frame, items):
    base = ["constant", "age"] + [
        c for c in frame if c.startswith(("gender_", "education_", "country_"))
    ]
    age = base + ["age_curve1", "age_curve2"]
    curve = ["score_curve1", "score_curve2"]
    interactions = ["score_age", "score_gender"]
    return {
        "S0": base,
        "S1": base + ["total"],
        "S2": base + items,
        "S3": age + ["total"],
        "S4": age + ["total"] + curve,
        "S5": age + ["total"] + curve + interactions,
        "S6": age + items,
        "S7": age + items + curve + interactions,
    }


def _wald(x, y, w, country, restriction):
    """Test Lβ = 0 with a CR1 sandwich. Withhold unreliable or unidentified contrasts."""
    n, k = x.shape
    g = int(country.max()) + 1
    q = len(restriction)
    result = {
        "df_num": q,
        "df_den": g - 1,
        "estimate": np.nan,
        "lower": np.nan,
        "upper": np.nan,
        "wald_f": np.nan,
        "p": np.nan,
    }
    if n <= k or g <= q:
        return {**result, "status": "insufficient degrees of freedom"}
    root = np.sqrt(w)
    u, s, vt = np.linalg.svd(x * root[:, None], full_matrices=False)
    if s[-1] <= s[0] * 1e-10:
        return {**result, "status": "rank-deficient or unstable design"}
    beta = vt.T @ ((u.T @ (root * y)) / s)
    effect = restriction @ beta
    residual = (y - x @ beta) * root
    if np.linalg.norm(residual) <= 1e-12 * np.linalg.norm(y * root):
        return {**result, "status": "zero residual variance"}
    # X_w (X_w' X_w)^(-1) L' = U diag(1 / s) V' L'.
    scores = (u @ ((vt @ restriction.T) / s[:, None])) * residual[:, None]
    by_country = np.zeros((g, q))
    np.add.at(by_country, country, scores)
    cov = by_country.T @ by_country * (g / (g - 1)) * ((n - 1) / (n - k))
    eig = np.linalg.eigvalsh(cov)
    if eig[0] <= eig[-1] * 1e-10:
        return {**result, "status": "singular or unstable cluster covariance"}
    stat = effect @ np.linalg.solve(cov, effect) / q
    if q == 1:
        half_width = t.ppf(0.975, g - 1) * np.sqrt(cov[0, 0])
        result.update(
            estimate=effect[0], lower=effect[0] - half_width, upper=effect[0] + half_width
        )
    return {**result, "wald_f": stat, "p": f.sf(stat, q, g - 1), "status": "ok"}


def _inference(df, y, w, items):
    # Full-sample inference always adjusts for country, even during a LOCO run.
    x, cats = _features(df, "cv", items)
    frame, _ = encode(x, x, cats, drop_first=True)
    terms = _terms(frame, items)
    country, levels = pd.factorize(df.country)
    rows = []
    for label, model, tested in [
        ("score_curvature", "S4", ["score_curve1", "score_curve2"]),
        ("equal_item_slopes", "S6", items),
        ("score_by_age_decade", "S5", ["score_age"]),
        ("score_by_gender_2_vs_1", "S5", ["score_gender"]),
    ]:
        cols = terms[model]
        restriction = np.eye(len(cols))[[cols.index(c) for c in tested]]
        if label == "equal_item_slopes":
            restriction = restriction[1:] - restriction[0]
        result = _wald(frame[cols].to_numpy(float), y, w, country, restriction)
        rows.append(
            {"test": label, "model": model, "n": len(y), "countries": len(levels), **result}
        )
    table = pd.DataFrame(rows)
    # Keep all four hypotheses in the family, even if one cannot be estimated.
    p = table.p.fillna(1).to_numpy()
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)).clip(max=1)
    table.loc[order, "holm_4"] = adjusted
    table.loc[table.p.isna(), "holm_4"] = np.nan
    return table


def _gains(y, predictions, w, groups, seed):
    """Use exactly the main benchmark's country resampling for each model trio."""
    for trio in [("S0", "S1", "S2"), ("S1", "S3", "S4"), ("S3", "S6", "S7"), ("S4", "S5", "S7")]:
        labels = dict(zip(EXPERIMENTS, trio, strict=True))
        matched = {name: predictions[model] for name, model in labels.items()}
        for row in compare(y, matched, w, groups, seed):
            yield {**row, "base": labels[row["base"]], "extended": labels[row["extended"]]}


def run_statistics(df, out, *, weighted, scheme, folds, seed, items=ITEMS):
    """Evaluate eight fixed regression specifications. Save only aggregate statistics."""
    items = list(items)
    out.mkdir(parents=True, exist_ok=False)
    y = df.ucla.to_numpy(float)
    w = df.weight.to_numpy(float) if weighted else np.ones(len(df))
    groups = df.country.to_numpy()
    x, cats = _features(df, scheme, items)
    predictions, rows = {}, []
    seen = np.zeros(len(df), dtype=bool)
    for fold, (tr, te) in enumerate(splits(df, scheme, folds, seed), 1):
        if seen[te].any():
            raise RuntimeError("Overlapping test folds")
        seen[te] = True
        train, test = encode(x.iloc[tr], x.iloc[te], cats, drop_first=True)
        root = np.sqrt(w[tr])
        for model, cols in _terms(train, items).items():
            if model not in predictions:
                predictions[model] = np.full(len(df), np.nan)
            mat = train[cols].to_numpy(float)
            beta, _, rank, _ = np.linalg.lstsq(mat * root[:, None], y[tr] * root, rcond=None)
            pred = test[cols].to_numpy(float) @ beta
            predictions[model][te] = pred
            rows.append(
                {
                    "model": model,
                    "fold": fold,
                    "held_country": groups[te[0]] if scheme == "loco" else "",
                    "train_n": len(tr),
                    "test_n": len(te),
                    "rank": rank,
                    "parameters": len(cols),
                    **metrics(y[te], pred, w[te]),
                }
            )
    if not seen.all() or any(not np.isfinite(v).all() for v in predictions.values()):
        raise RuntimeError("Incomplete out-of-fold predictions")
    pooled = pd.DataFrame(
        [{"model": m, "n": len(y), **metrics(y, pred, w)} for m, pred in predictions.items()]
    )
    country = [
        country_sums(y, pred, w, groups).assign(model=key) for key, pred in predictions.items()
    ]
    pd.concat(country, ignore_index=True).to_csv(out / "country_sums.csv", index=False)
    pooled.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "folds.csv", index=False)
    pd.DataFrame(_gains(y, predictions, w, groups, seed)).to_csv(out / "gains.csv", index=False)
    _inference(df, y, w, items).to_csv(out / "tests.csv", index=False)
    return pooled
