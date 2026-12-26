"""Read the prior UCLA statistics from private aggregate files, without fitting models."""

import csv
import io
from itertools import product
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

ENDPOINTS = ("Agreement", "Strong agreement")
MAIN = ("M1U", "M1W", "M2U", "M2W")
MODELS = (*MAIN, "M1U without R9", "M1W without R9")
ITEMS = tuple(f"R{i}" for i in range(7, 13))
LEVELS = range(3, 10)
PAIRS = ((6, 3), (8, 3), (9, 3), (9, 8))
COLUMNS = {
    "effects": "outcome model N observed_percent pp_per_point lo95 hi95 p holm_8",
    "influence": "outcome model min_omit1 max_omit1",
    "profiles": "outcome model UCLA adjusted_percent lo95 hi95",
    "contrasts": "outcome model higher lower difference_pp lo95 hi95 p",
    "scale": "score weight N raw_r raw_lo raw_hi partial_r partial_lo partial_hi partial_p slope slope_lo slope_hi slope_p",
    "logits": "outcome weight outcome_code n positive observed_percent beta cluster_se OR OR_lo OR_hi OR_p p_nonlinearity pp_per_point lo95 hi95 p holm_6_OR",
    "score_counts": "UCLA n countries valid_ratings people_with_DK n_agree4 n_strong4",
}
REPORTS = ("01_summary.png", "02_profiles.png", "03_items.png", "LLMR_UCLA.pdf")


def _read_files(source):
    """Only read explicitly named members. Never extract an archive to disk."""
    files = {}
    expected = [f"tables/{k}.csv" for k in COLUMNS] + [f"report/{k}" for k in REPORTS]
    if source.is_dir():
        root = source.parent if source.name == "tables" else source
        for name in expected:
            path = root / name
            if path.exists():
                if (
                    not path.resolve().is_relative_to(root.resolve())
                    or path.stat().st_size > 16_000_000
                ):
                    raise ValueError(f"Unexpected report path or size for {name}")
                files[name] = path.read_bytes()
    else:
        try:
            with ZipFile(source) as z:
                for name in expected:
                    if name in z.namelist():
                        if z.namelist().count(name) != 1 or z.getinfo(name).file_size > 16_000_000:
                            raise ValueError(f"Duplicate or oversized archive member {name}")
                        files[name] = z.read(name)
        except BadZipFile as e:
            raise ValueError("Expected a valid UCLA statistics ZIP") from e
    for name in expected:
        if name.startswith("tables/"):
            if name not in files or len(files[name]) > 250_000:
                raise ValueError(f"Missing or oversized {name}")
        elif name in files:
            magic = b"%PDF-" if name.endswith(".pdf") else b"\x89PNG\r\n\x1a\n"
            if not files[name].startswith(magic):
                raise ValueError(f"Invalid report format for {name}")
    return files


def _holm(p):
    vals = np.asarray(p, dtype=float)
    order = np.argsort(vals)
    adjusted = np.empty_like(vals)
    adjusted[order] = np.maximum.accumulate(vals[order] * np.arange(len(vals), 0, -1)).clip(max=1)
    return adjusted


def _tables(files):
    """Require canonical columns and full grids of aggregate keys."""
    grids = {
        "effects": ("outcome model", product(ENDPOINTS, MODELS)),
        "influence": ("outcome model", product(ENDPOINTS, MODELS)),
        "profiles": ("outcome model UCLA", product(ENDPOINTS, MODELS, LEVELS)),
        "contrasts": (
            "outcome model higher lower",
            ((a, b, *p) for a, b, p in product(ENDPOINTS, MODELS, PAIRS)),
        ),
        "scale": ("score weight", product(("R7-R12", "Omit R9"), "UW")),
        "logits": ("outcome weight outcome_code", product(ENDPOINTS, "UW", (*ITEMS, "M2"))),
        "score_counts": ("UCLA", product(LEVELS)),
    }
    tables = {}
    for name, columns in COLUMNS.items():
        payload = files[f"tables/{name}.csv"]
        rows = list(csv.reader(io.StringIO(payload.decode("utf-8-sig")), strict=True))
        keys, expected = grids[name]
        allowed = set(expected)
        if (
            len(rows) != len(allowed) + 1
            or rows[0] != columns.split()
            or any(len(r) != len(rows[0]) for r in rows)
        ):
            raise ValueError(f"Incorrect aggregate schema in {name}")
        df = pd.read_csv(
            io.BytesIO(payload),
            float_precision="round_trip",
            keep_default_na=False,
            na_values=[""],
        )
        if (
            len(df) != len(allowed)
            or set(df[keys.split()].itertuples(index=False, name=None)) != allowed
        ):
            raise ValueError(f"Incorrect aggregate schema or row keys in {name}")
        for col in set(df) - {"outcome", "model", "weight", "outcome_code", "score"}:
            v = pd.to_numeric(df[col], errors="raise")
            if col == "holm_8":
                if v[~df.model.isin(MAIN)].notna().any():
                    raise ValueError("Unexpected Holm values for sensitivity analyses")
                v = v[df.model.isin(MAIN)]
            if col == "holm_6_OR":
                if v[df.outcome_code == "M2"].notna().any():
                    raise ValueError("Unexpected six-item Holm value for M2")
                v = v[df.outcome_code != "M2"]
            if not np.isfinite(v).all():
                raise ValueError(f"Non-finite {col} in {name}")
            if (
                col
                in ("p", "p_nonlinearity", "holm_8", "holm_6_OR", "OR_p", "partial_p", "slope_p")
                and not v.between(0, 1).all()
            ):
                raise ValueError(f"Invalid probability in {name}")
            if col in ("adjusted_percent", "observed_percent") and not v.between(0, 100).all():
                raise ValueError(f"Invalid percentage in {name}")
            if col in ("partial_r", "raw_r") and not v.between(-1, 1).all():
                raise ValueError(f"Invalid correlation in {name}")
            is_count = name == "score_counts" or col in ("N", "n", "positive")
            if is_count and ((v < 0).any() or (v % 1 != 0).any()):
                raise ValueError(f"Invalid count in {name}")
        for est, low, high in [
            ("pp_per_point", "lo95", "hi95"),
            ("difference_pp", "lo95", "hi95"),
            ("adjusted_percent", "lo95", "hi95"),
            ("partial_r", "partial_lo", "partial_hi"),
            ("raw_r", "raw_lo", "raw_hi"),
            ("slope", "slope_lo", "slope_hi"),
            ("OR", "OR_lo", "OR_hi"),
        ]:
            if est in df and not df[est].between(df[low], df[high]).all():
                raise ValueError(f"Invalid interval in {name}")
        tables[name] = df
    return tables


def _check(tables):
    counts, logit = tables["score_counts"], tables["logits"]
    n = int(counts.n.sum())
    missing = 6 * counts.n - counts.valid_ratings
    if not (
        counts.countries.between(1, counts.n)
        & counts.people_with_DK.between(0, counts.n)
        & missing.between(counts.people_with_DK, 2 * counts.people_with_DK)
        & counts.n_agree4.between(counts.n_strong4, counts.n)
    ).all():
        raise ValueError("Inconsistent score counts")
    if not (
        tables["effects"].N.eq(n).all()
        and tables["scale"].N.eq(n).all()
        and logit.n.between(1, n).all()
        and logit.positive.le(logit.n).all()
        and tables["influence"].min_omit1.le(tables["influence"].max_omit1).all()
    ):
        raise ValueError("Inconsistent sample size or influence range")
    for (endpoint, _), block in logit.groupby(["outcome", "weight"]):
        m2 = block[block.outcome_code == "M2"].iloc[0]
        item = block[block.outcome_code != "M2"]
        expected = counts.n_agree4 if endpoint == "Agreement" else counts.n_strong4
        if (
            m2.n != n
            or m2.positive != expected.sum()
            or item.n.sum() != counts.valid_ratings.sum()
        ):
            raise ValueError("Inconsistent endpoint counts")
        if not np.allclose(item.holm_6_OR, _holm(item.OR_p), rtol=1e-7, atol=1e-16):
            raise ValueError("Invalid six-item Holm adjustment")
    main = tables["effects"].loc[lambda d: d.model.isin(MAIN)]
    if not np.allclose(main.holm_8, _holm(main.p), rtol=1e-7, atol=1e-16):
        raise ValueError("Invalid primary Holm adjustment")
    return {
        "eligible": n,
        "countries": int(counts.countries.max()),
        "partial_llmr": int(counts.people_with_DK.sum()),
        "dk_ratings": int(missing.sum()),
    }


def _summary(audit, effects, scale, nonlinear):
    lines = [
        "# Statistical evidence before prediction",
        "",
        (
            f"The prior analysis covered **{audit['eligible']:,} AI users** from at least "
            f"{audit['countries']} countries. Among them, {audit['partial_llmr']:,} supplied at "
            f"least one “don’t know” response "
            f"({audit['dk_ratings']:,} item responses). The tables below reuse saved estimates."
        ),
        "",
        "## 1. How endorsement varied with UCLA-3 loneliness",
        "",
        (
            "UCLA-3 was the predictor. The outcome was endorsement of relational AI use. "
            "Each estimate gives the adjusted change in percentage points (pp) per additional "
            "UCLA-3 point. M1 averages six item-specific changes among valid raters. M2 uses "
            "at least four observed endorsements. U uses unit weights and W uses the original "
            "survey weights. National estimates contribute equally. Models adjust for a spline "
            "of age, gender, education and country. Intervals use a country jackknife."
        ),
        "",
        "| Threshold | Model | Change in pp (95% CI) | Holm p | Range after omitting one country (pp) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for r in effects.itertuples():
        lines.append(
            f"| {r.outcome} | {r.model} | {r.pp_per_point:+.2f} ({r.lo95:.2f}, {r.hi95:.2f}) "
            f"| {r.holm_8:.3g} | {r.min_omit1:.2f} to {r.max_omit1:.2f} |"
        )
    lines.extend(
        [
            "",
            (
                "The Holm adjustment covers all eight main slopes. The range describes the "
                "sensitivity of the estimate to dropping a country. Predictive validation is separate."
            ),
            "",
            "## 2. Does the association persist without the loneliness-related item?",
            "",
            (
                "The continuous LLM-R measure is each participant’s mean observed rating. "
                "Excluding R9 checks for shared wording about feeling less alone. The same "
                "eligible cohort is used in both calculations."
            ),
            "",
            "| Items | Weights | Unadjusted r | Partial r (95% CI) |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for r in scale.itertuples():
        lines.append(
            f"| {r.score} | {r.weight} | {r.raw_r:.3f} | {r.partial_r:.3f} "
            f"({r.partial_lo:.3f}, {r.partial_hi:.3f}) |"
        )
    lines.extend(
        [
            "",
            "## 3. Is a linear log-odds relationship adequate?",
            "",
            (
                "The saved five-degree-of-freedom tests compare a linear UCLA-3 term with "
                "a separate estimate at each score from 3 through 9. We applied an additional "
                "exploratory Holm adjustment across the 28 tests, covering six individual items "
                "and the M2 classification under two thresholds and two weighting schemes."
            ),
            "",
            (
                f"**{audit['nonlinear_holm_below_05']} of 28** adjusted p-values were below 0.05. "
                "The tests overlap and share respondents. They measure departures from linearity "
                "on the endorsement log-odds scale."
            ),
            "",
            "| Threshold | Weights | Tests below 0.05 | M2 Holm p |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for (outcome, weight), block in nonlinear.groupby(["outcome", "weight"]):
        p = block.loc[block.outcome_code == "M2", "holm_28"].item()
        lines.append(
            f"| {outcome} | {weight} | {(block.holm_28 < 0.05).sum()} of {len(block)} | {p:.3g} |"
        )
    lines.extend(
        [
            "",
            "## 4. What needs to be tested next?",
            "",
            (
                "The prediction question reverses the roles of the variables. UCLA-3 becomes the "
                "outcome and the LLM-R ratings become predictors. The earlier association tests "
                "cannot establish the shape of this new relationship, a causal effect or a need "
                "for machine learning."
            ),
            "",
            (
                "First compare demographic, linear score, spline and item-level regressions. "
                "Assess whether the six ratings improve on the total and whether a flexible "
                "statistical model captures the pattern. Then compare machine learning against "
                "these baselines on identical held-out participants and countries. Report paired "
                "MAE, RMSE and R² changes, including negligible or negative gains. Prefer the "
                "simpler model when added complexity yields no meaningful improvement."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def import_evidence(source: Path, out: Path):
    """Import the earlier seven numerical tables and optional report into a fresh directory."""
    files = _read_files(Path(source))
    tables = _tables(files)
    audit = _check(tables)
    effects = (
        tables["effects"]
        .loc[lambda d: d.model.isin(MAIN)]
        .merge(tables["influence"], on=["outcome", "model"], validate="one_to_one")
        .sort_values(["outcome", "model"])
    )
    nonlinear = tables["logits"][
        ["outcome", "weight", "outcome_code", "n", "p_nonlinearity"]
    ].copy()
    nonlinear["holm_28"] = _holm(nonlinear.p_nonlinearity)
    audit.update(
        main_tests=len(effects),
        nonlinear_tests=len(nonlinear),
        nonlinear_holm_below_05=int((nonlinear.holm_28 < 0.05).sum()),
    )
    summary = _summary(audit, effects, tables["scale"], nonlinear)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any(out.iterdir()):
        raise FileExistsError("Use a fresh destination for the prior evidence")
    for name, data in files.items():
        target = out / name
        target.parent.mkdir(exist_ok=True, mode=0o700)
        target.write_bytes(data)
    effects.to_csv(out / "endorsement.csv", index=False)
    nonlinear.to_csv(out / "nonlinearity.csv", index=False)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    return audit


def match_counts(df, tables):
    """Check that imported marginal counts are compatible with this scored cohort."""
    scores = pd.read_csv(tables / "score_counts.csv").sort_values("UCLA")
    logit = pd.read_csv(tables / "logits.csv")
    ratings = df[[f"i{i}" for i in range(1, 7)]]
    counts = []
    for score, block in df.groupby("ucla", sort=True):
        r = ratings.loc[block.index]
        counts.append(
            [
                score,
                len(block),
                block.country.nunique(),
                r.notna().sum().sum(),
                r.isna().any(axis=1).sum(),
                (r.ge(3).sum(axis=1) >= 4).sum(),
                (r.eq(4).sum(axis=1) >= 4).sum(),
            ]
        )
    if not np.array_equal(np.array(counts), scores.to_numpy()):
        raise ValueError("Previous evidence differs by UCLA level or threshold")
    for row in logit.itertuples():
        if row.outcome_code == "M2":
            continue
        item = ratings.iloc[:, ITEMS.index(row.outcome_code)]
        if (
            row.n != item.notna().sum()
            or row.positive != item.ge(3 if row.outcome == "Agreement" else 4).sum()
        ):
            raise ValueError("Previous evidence differs by item")
