"""Compare fixed predictions across stages using only country-level error totals."""

import hashlib
import json

import numpy as np
import pandas as pd


def cohort_digest(df):
    """Record a single checksum of the ordered analysis rows. Never write row hashes."""
    digest = hashlib.sha256()
    digest.update(",".join(df.columns).encode())
    digest.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def check_reference(path, current, modes, schemes):
    prior = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if prior.get("status") != "completed" or "statistics" not in prior.get("analysis", {}).get(
        "stages", []
    ):
        raise ValueError("Provide a completed statistical baseline directory")
    for key in ["source", "cohort_digest", "items", "code_sha256"]:
        if prior.get(key) != current[key]:
            raise ValueError(f"Reference differs in {key}")
    for key in ["seed", "folds", "sensitivity"]:
        if prior["analysis"][key] != current["analysis"][key]:
            raise ValueError(f"Reference differs in {key}")
    for key in ["pandas", "numpy", "scikit-learn"]:
        if prior["packages"][key] != current["packages"][key]:
            raise ValueError(f"Reference differs in {key} version")
    for mode in modes:
        for scheme in schemes:
            table = path / mode / "statistics" / scheme / "country_sums.csv"
            if (
                not table.is_file()
                or prior.get("baseline_checksums", {}).get(str(table.relative_to(path)))
                != hashlib.sha256(table.read_bytes()).hexdigest()
            ):
                raise ValueError(f"Missing or modified statistical reference for {mode} {scheme}")


def _metrics(d, resamples):
    mass = resamples @ d.mass.to_numpy()
    mean = resamples @ d.sy.to_numpy() / mass
    variance = resamples @ d.sy2.to_numpy() / mass - mean**2
    mse = resamples @ d.sse.to_numpy() / mass
    return {
        "mae": resamples @ d.sae.to_numpy() / mass,
        "rmse": np.sqrt(mse),
        "r2": 1 - np.divide(mse, variance, out=np.full_like(mse, np.nan), where=variance > 1e-12),
    }


def compare_runs(baseline, prediction, seed, draws=1000):
    """Fixed reference comparisons, with positive gains always favouring the candidate."""

    def load(directory):
        return pd.read_csv(directory / "country_sums.csv", dtype={"country": str}).sort_values(
            "country"
        )

    stats = load(baseline)
    ml = load(prediction)
    g = stats.country.nunique()
    resamples = np.vstack(
        [np.ones(g), np.random.default_rng(seed).multinomial(g, np.ones(g) / g, size=draws)]
    )
    rows = []
    for (name, exp), candidate in ml.groupby(["model", "experiment"]):
        for key in {"E1": ["S0"], "E2": ["S1", "S5"], "E3": ["S2", "S7"]}[exp]:
            ref = stats.loc[stats.model == key]
            if (
                len(ref) != g
                or len(candidate) != g
                or not ref.country.is_unique
                or ref.country.tolist() != candidate.country.tolist()
                or not np.allclose(
                    ref[["n", "mass", "sy", "sy2"]],
                    candidate[["n", "mass", "sy", "sy2"]],
                    rtol=1e-10,
                    atol=1e-10,
                )
            ):
                raise ValueError("Mismatched country totals")
            a, b = _metrics(ref, resamples), _metrics(candidate, resamples)
            for metric in a:
                gain = (a[metric] - b[metric]) * (-1 if metric == "r2" else 1)
                valid = gain[1:][np.isfinite(gain[1:])]
                lower, upper = (
                    np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
                )
                rows.append(
                    {
                        "model": name,
                        "experiment": exp,
                        "reference": key,
                        "metric": metric,
                        "reference_value": a[metric][0],
                        "candidate_value": b[metric][0],
                        "improvement": gain[0],
                        "lower": lower,
                        "upper": upper,
                        "valid_draws": len(valid),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(prediction / "vs_statistics.csv", index=False)
    return result
