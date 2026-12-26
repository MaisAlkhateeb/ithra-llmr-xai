"""Paired, out-of-fold prediction using only the prespecified features."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

ITEMS = [f"i{i}" for i in range(1, 7)]
MODELS = ("ols", "rf", "xgb", "cat")
EXPERIMENTS = ("E1", "E2", "E3")


def splits(df, scheme, folds, seed):
    """Generate paired splits. LOCO uses geography only for splitting."""
    groups = df["country"].to_numpy()
    if scheme == "loco":
        if len(np.unique(groups)) < 3:
            raise ValueError("Country validation requires at least three countries")
        yield from LeaveOneGroupOut().split(df, groups=groups)
    elif scheme == "cv":
        if not 2 <= folds <= df["country"].value_counts().min():
            raise ValueError("Choose 2 or more folds, up to the smallest country count")
        yield from StratifiedKFold(folds, shuffle=True, random_state=seed).split(df, groups)
    else:
        raise ValueError("Unknown validation scheme")


def design(df, experiment, scheme, items=ITEMS):
    """Exclude non-predictors by construction. No pooled imputation or scaling."""
    cats = ["gender", "education"] + (["country"] if scheme == "cv" else [])
    x = df[["age", *cats]].copy()
    if experiment == "E2":
        x["total"] = df["total"] if list(items) == ITEMS else len(items) * df[items].mean(axis=1)
    elif experiment == "E3":
        # Preserve each person's prorated score. No UCLA or other people enter.
        ratings = df[items]
        x[items] = np.where(
            ratings.isna().to_numpy(),
            ratings.mean(axis=1).to_numpy()[:, None],
            ratings.to_numpy(float),
        )
    elif experiment != "E1":
        raise ValueError("Unknown experiment")
    if x.isna().any().any():
        raise ValueError("Insufficient observed predictors")
    return x, cats


def encode(train, test, cats, drop_first=False):
    """Learn levels on training rows, using safe numeric dummy names."""
    enc = OneHotEncoder(
        drop="first" if drop_first else None,
        handle_unknown="ignore",
        sparse_output=False,
        dtype=float,
    ).fit(train[cats])
    columns = [
        f"{key}_{j}"
        for key, levels in zip(cats, enc.categories_)
        for j in range(int(drop_first), len(levels))
    ]

    def transform(x):
        nums = x.drop(columns=cats).astype(float)
        indicators = pd.DataFrame(enc.transform(x[cats]), index=x.index, columns=columns)
        return pd.concat([nums, indicators], axis=1)

    return transform(train), transform(test)


def estimator(name, trees, seed, jobs, cats):
    if name == "ols":
        return LinearRegression()
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=trees,
            min_samples_leaf=10,
            max_features=0.7,
            random_state=seed,
            n_jobs=jobs,
        )
    if name == "xgb":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=trees,
            max_depth=4,
            learning_rate=0.05,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=seed,
            n_jobs=jobs,
        )
    if name == "cat":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=trees,
            depth=5,
            learning_rate=0.05,
            random_seed=seed,
            cat_features=cats,
            thread_count=jobs,
            verbose=False,
            allow_writing_files=False,
            loss_function="RMSE",
        )
    raise ValueError(f"Unknown model {name}")


def metrics(y, pred, w):
    """Weighted prediction metrics. Undefined R² is explicitly missing."""
    err = y - pred
    mse = np.average(err**2, weights=w)
    variance = np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    return {
        "mae": np.average(np.abs(err), weights=w),
        "rmse": np.sqrt(mse),
        "r2": 1 - mse / variance if np.ptp(y) > 0 and variance > 0 else np.nan,
    }


def country_sums(y, pred, w, groups):
    """Sufficient statistics for paired model comparisons, with no individual predictions."""
    y, pred, w = (np.asarray(a, dtype=float) for a in (y, pred, w))
    aggregates = (
        pd.DataFrame(
            {
                "country": np.asarray(groups, dtype=str),
                "n": np.ones(len(y), dtype=int),
                "mass": w,
                "sy": w * y,
                "sy2": w * y * y,
                "sae": w * np.abs(y - pred),
                "sse": w * (y - pred) ** 2,
            }
        )
        .groupby("country", as_index=False, sort=True)
        .sum()
    )
    if aggregates.n.min() < 5:
        raise ValueError(
            "Private country summaries require at least five observations per country"
        )
    return aggregates


def compare(y, predictions, w, groups, seed, draws=1000):
    """Bootstrap paired country-level sufficient statistics for fixed predictions."""
    idx = pd.factorize(groups, sort=True)[0]
    n = idx.max() + 1
    rng = np.random.default_rng(seed)
    counts = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=draws)])

    def sums(value):
        return counts @ np.bincount(idx, weights=w * value, minlength=n)

    den = sums(1)
    var = sums(y**2) / den - (sums(y) / den) ** 2
    table = {}
    for key, pred in predictions.items():
        err = y - pred
        mse = sums(err**2) / den
        table[key] = {
            "mae": sums(np.abs(err)) / den,
            "rmse": np.sqrt(mse),
            "r2": 1 - np.divide(mse, var, where=var > 1e-12, out=np.full_like(mse, np.nan)),
        }
    for base, extra in combinations(EXPERIMENTS, 2):
        for metric in ("mae", "rmse", "r2"):
            sign = 1 if metric == "r2" else -1
            delta = sign * (table[extra][metric] - table[base][metric])
            valid = delta[1:][np.isfinite(delta[1:])]
            lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
            yield {
                "base": base,
                "extended": extra,
                "metric": metric,
                "improvement": delta[0],
                "lower": lo,
                "upper": hi,
                "valid_draws": len(valid),
            }


def benchmark(
    df, out, *, weighted, scheme, models, folds, trees, seed, jobs, explain, items=ITEMS
):
    """Write aggregate tables. Each participant has one test prediction per fit set."""
    out.mkdir(exist_ok=False, parents=True)
    plan = list(splits(df, scheme, folds, seed))
    y = df["ucla"].to_numpy(float)
    w = df["weight"].to_numpy(float) if weighted else np.ones(len(df))
    groups = df["country"].to_numpy()
    rows, scores, changes, by_country = [], [], [], []
    for name in models:
        predictions = {}
        for experiment in EXPERIMENTS:
            print(f"  {out.name} {name} {experiment} ({len(plan)} folds)", flush=True)
            x, cats = design(df, experiment, scheme, items)
            pred = np.full(len(df), np.nan)
            explain_parts = []
            for fold, (tr, te) in enumerate(plan, 1):
                a, b = x.iloc[tr], x.iloc[te]
                if name != "cat":
                    a, b = encode(a, b, cats, drop_first=name == "ols")
                model = estimator(name, trees, seed + fold, jobs, cats)
                model.fit(a, y[tr], sample_weight=w[tr])
                if np.isfinite(pred[te]).any():
                    raise RuntimeError("Overlapping test folds")
                pred[te] = model.predict(b)
                rows.append(
                    dict(
                        model=name,
                        experiment=experiment,
                        fold=fold,
                        held_country=groups[te[0]] if scheme == "loco" else "",
                        train_n=len(tr),
                        test_n=len(te),
                        **metrics(y[te], pred[te], w[te]),
                    )
                )
                if explain and name == "xgb" and scheme == "cv":
                    from .explain import explain_fold

                    explain_parts.append(explain_fold(model, b, w[te], fold, seed=seed + fold))
            if not np.isfinite(pred).all():
                raise RuntimeError("Missing or non-finite predictions")
            scores.append(dict(model=name, experiment=experiment, n=len(y), **metrics(y, pred, w)))
            predictions[experiment] = pred
            by_country.append(
                country_sums(y, pred, w, groups).assign(model=name, experiment=experiment)
            )
            if explain_parts:
                from .explain import save_explanations

                save_explanations(explain_parts, out / "explanations" / experiment)
        changes.extend(dict(model=name, **row) for row in compare(y, predictions, w, groups, seed))
        # Save completed blocks even if a later estimator fails.
        for filename, records in [("metrics", scores), ("folds", rows), ("gains", changes)]:
            pd.DataFrame(records).to_csv(out / f"{filename}.csv", index=False)
    pd.concat(by_country, ignore_index=True).to_csv(out / "country_sums.csv", index=False)
    return pd.DataFrame(scores)
