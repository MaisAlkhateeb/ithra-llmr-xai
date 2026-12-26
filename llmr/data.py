"""Read the coded Ithra export and build a single cohort for all experiments."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

ITEMS = [f"i{n}" for n in range(1, 7)]
RAW_ITEMS = [f"Q2026_LLMDEPENDr{n}" for n in range(7, 13)]
UCLA_ITEMS = [f"METRIC_A13_QUCLALONELINESS{n}" for n in range(1, 4)]
UCLA_TOTAL = "QUCLALONELINESS_SCORE"
RAW_COLUMNS = [
    "UniqueID",
    "QCOUNTRY",
    "QGENDER",
    "QAGE",
    "QEDUCATION",
    "allwt",
    "Q2023ET8_NEW",
    *RAW_ITEMS,
    *UCLA_ITEMS,
    UCLA_TOTAL,
]


def _select_columns(rows):
    header = list(next(rows, ()))
    bad = [c for c in RAW_COLUMNS if header.count(c) != 1]
    if bad:
        raise ValueError("Missing or repeated required columns: " + ", ".join(bad))
    positions = [header.index(c) for c in RAW_COLUMNS]
    selected = []
    for row in rows:
        if len(row) != len(header):
            raise ValueError("Inconsistent row width in the source table")
        selected.append([row[p] for p in positions])
    return pd.DataFrame(selected, columns=RAW_COLUMNS)


def load_cohort(path):
    """Read required columns only. Return the analytic table without IDs and a count audit."""
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        from python_calamine import CalamineWorkbook

        with CalamineWorkbook.from_path(str(path)) as book:
            if "Data" not in book.sheet_names:
                raise ValueError("Required worksheet 'Data' is missing")
            raw = _select_columns(iter(book.get_sheet_by_name("Data").iter_rows()))
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            raw = _select_columns(csv.reader(stream, strict=True))
    else:
        raise ValueError("Supply the coded .xlsx workbook or a UTF-8 .csv export")
    return _prepare(raw)


def _numeric(raw, columns):
    """Accept blank cells as missing, but never convert an unknown label to a missing value."""
    out = pd.DataFrame(index=raw.index)
    for name in columns:
        values = raw[name]
        if values.dtype == object:
            values = values.mask(values.astype("string").str.strip().eq(""))
        parsed = pd.to_numeric(values, errors="coerce").astype(float)
        if (values.notna() & ~np.isfinite(parsed)).any():
            raise ValueError(f"Non-numeric or non-finite value in {name}")
        out[name] = parsed
    return out


def _prepare(raw):
    uid = raw["UniqueID"].astype("string").str.strip()
    if uid.isna().any() or uid.eq("").any() or uid.duplicated().any():
        raise ValueError("UniqueID must be present and unique for every source row")

    screen = _numeric(raw, ["Q2023ET8_NEW", "QAGE"])
    users = screen["Q2023ET8_NEW"].eq(1)
    age_ok = users & screen["QAGE"].between(18, 84)
    ratings = _numeric(raw.loc[age_ok], RAW_ITEMS)
    if (ratings.notna() & ~ratings.isin([1, 2, 3, 4, 5])).any().any():
        raise ValueError("Unexpected LLM-R code in age-eligible AI users")
    valid = ratings.isin([1, 2, 3, 4])
    idx = ratings.index[valid.sum(axis=1) >= 4]
    if len(idx) == 0:
        raise ValueError("No eligible respondents after screening")

    fields = ["QCOUNTRY", "QGENDER", "QEDUCATION", "allwt", *UCLA_ITEMS, UCLA_TOTAL]
    cohort = _numeric(raw.loc[idx], fields)
    if not cohort["allwt"].gt(0).all():
        raise ValueError("Every eligible respondent requires a positive allwt")
    for key, allowed in [("QGENDER", [1, 2]), ("QEDUCATION", [1, 2, 3, 4, 5])]:
        if not cohort[key].isin(allowed).all():
            raise ValueError(f"Missing or unexpected {key} code in eligible respondents")
    if not cohort["QCOUNTRY"].mod(1).eq(0).all():
        raise ValueError("Missing or noninteger QCOUNTRY code in eligible respondents")

    raw_ucla = cohort[UCLA_ITEMS]
    supplied = cohort[UCLA_TOTAL]
    if (raw_ucla.notna() & ~raw_ucla.isin([1, 2, 3])).any().any():
        raise ValueError("Unexpected UCLA item code")
    if (supplied.notna() & ~supplied.isin(range(3, 10))).any():
        raise ValueError("Unexpected UCLA score")
    computed = 12 - raw_ucla.sum(axis=1, min_count=3)
    usable = computed.notna() & supplied.notna()
    if not computed[usable].eq(supplied[usable]).all():
        raise ValueError("UCLA score disagrees with the three reverse-coded UCLA items")
    if not usable.any():
        raise ValueError("No eligible respondents have a verifiable UCLA score")

    kept = cohort.loc[usable]
    df = pd.DataFrame(index=kept.index)
    df["age"] = screen.loc[kept.index, "QAGE"]
    for name in ("gender", "education", "country"):
        df[name] = kept["Q" + name.upper()].astype(int).astype(str)
    df["weight"] = kept["allwt"]
    responses = ratings.loc[kept.index]
    df[ITEMS] = 5 - responses.mask(responses.eq(5))
    df["total"] = 6 * df[ITEMS].mean(axis=1)
    df["ucla"] = kept[UCLA_TOTAL]
    complete = int(df[ITEMS].notna().all(axis=1).sum())
    audit = {
        "source_rows": len(raw),
        "excluded_ai_screen": int((~users).sum()),
        "excluded_age": int((users & ~age_ok).sum()),
        "excluded_llmr": len(ratings) - len(idx),
        "eligible": len(idx),
        "eligible_countries": int(cohort["QCOUNTRY"].nunique()),
        "excluded_missing_ucla": int((~usable).sum()),
        "included": len(df),
        "countries": int(df["country"].nunique()),
        "complete_llmr": complete,
        "partial_llmr": len(df) - complete,
        "dk_ratings": int(responses.eq(5).sum().sum()),
        "blank_ratings": int(responses.isna().sum().sum()),
    }
    return df.reset_index(drop=True), audit


def demo_cohort(seed=42):
    """Exercise the same coding checks on invented records with a nonlinear signal."""
    rng = np.random.default_rng(seed)
    n = 360
    country = rng.permutation(np.repeat(np.arange(1, 7), n // 6))
    age = rng.integers(18, 85, n)
    gender = rng.integers(1, 3, n)
    raw = pd.DataFrame(
        {
            "UniqueID": np.arange(n),
            "QCOUNTRY": country,
            "QGENDER": gender,
            "QAGE": age,
            "QEDUCATION": rng.integers(1, 6, n),
            "allwt": rng.lognormal(0, 0.35, n),
            "Q2023ET8_NEW": 1,
        }
    )
    centers = np.array(
        [
            [1.4, 1.5, 1.6, 1.3, 1.5, 1.6],
            [3.5, 3.1, 2.7, 2.0, 1.5, 1.6],
            [2.2, 2.5, 3.3, 3.5, 3.3, 3.1],
        ]
    )
    ratings = centers[rng.integers(0, len(centers), n)] + rng.normal(0, 0.8, (n, 6))
    agreement = np.clip(np.rint(ratings), 1, 4)
    coded = 5 - agreement
    dk = rng.choice(n, n // 10, replace=False)
    coded[dk, rng.integers(0, 6, len(dk))] = 5
    raw[RAW_ITEMS] = coded
    signal = (
        0.45 * (agreement[:, 2] - 2.5)
        + 0.3 * (age < 30)
        + 0.5 * (agreement[:, 4] == 4) * (gender == 2)
        + 0.08 * (country - 3.5)
        + rng.normal(0, 0.8, n)
    )
    raw[UCLA_ITEMS] = 3 - np.digitize(signal[:, None] + rng.normal(size=(n, 3)), [-0.6, 0.9])
    raw[UCLA_TOTAL] = 12 - raw[UCLA_ITEMS].sum(axis=1)
    return _prepare(raw)
