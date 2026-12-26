"""Descriptive adjusted slopes and validation figures."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import t

from .validation import ITEMS, design, encode


def associations(df, weighted, items=ITEMS):
    """WLS with a country-clustered CR1 covariance and t(G-1) intervals."""
    y = df.ucla.to_numpy(float)
    w = df.weight.to_numpy(float) if weighted else np.ones(len(df))
    country, levels = pd.factorize(df.country)
    g = len(levels)
    if g < 3:
        raise ValueError("At least three countries are required for clustered inference")
    rows = []
    for experiment, terms in [("E2", ["total"]), ("E3", items)]:
        x, cats = design(df, experiment, "cv", items)
        z, _ = encode(x, x, cats, drop_first=True)
        mat = np.column_stack([np.ones(len(df)), z])
        n, k = mat.shape
        scale = np.sqrt(w)
        b, _, rank, _ = np.linalg.lstsq(mat * scale[:, None], y * scale, rcond=None)
        if n <= k or rank < k:
            raise ValueError("Cannot estimate unique slopes with a rank-deficient design")
        by_country = np.zeros((g, k))
        np.add.at(by_country, country, mat * (w * (y - mat @ b))[:, None])
        influence = np.linalg.solve(mat.T @ (mat * w[:, None]), by_country.T)
        se = np.sqrt((influence**2).sum(axis=1) * (g / (g - 1)) * ((n - 1) / (n - k)))
        width = t.ppf(0.975, g - 1) * se
        for name in terms:
            j = z.columns.get_loc(name) + 1
            rows.append(
                {
                    "experiment": experiment,
                    "term": name,
                    "n": n,
                    "countries": g,
                    "estimate": b[j],
                    "clustered_se": se[j],
                    "lower": b[j] - width[j],
                    "upper": b[j] + width[j],
                }
            )
    return pd.DataFrame(rows)


def plot_benchmark(scores, path, title):
    fig = Figure(figsize=(11.5, 4), layout="constrained")
    axes = fig.subplots(1, 3, squeeze=False)[0]
    for ax, metric, label in zip(
        axes,
        ["mae", "rmse", "r2"],
        ["MAE · lower is better", "RMSE · lower is better", "R² · higher is better"],
    ):
        for (model, d), color in zip(
            scores.groupby("model", sort=False), ["#156c72", "#bf520d", "#5353a9", "#9a376a"]
        ):
            ax.plot(d.experiment, d[metric], "o-", color=color, label=model.upper(), linewidth=1.8)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(label, fontsize=11)
        ax.margins(x=0.15)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    axes[-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(path, dpi=160)


def plot_profiles(directory, title):
    table = pd.read_csv(directory / "profile_items.csv")
    fig = Figure(figsize=(7.5, 4), layout="constrained")
    ax = fig.subplots()
    for k, part in table.groupby("class"):
        ax.plot(
            [f"R{i}" for i in range(7, 13)],
            part.expected_rating,
            "o-",
            label=f"Class {k} ({part.share.iloc[0]:.1%})",
        )
    ax.set(ylim=(1, 4), ylabel="Expected rating (4 = strongest agreement)", title=title)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "profiles.png", dpi=160)
