# Data and scoring

Keep the authorised coded export in private storage outside this checkout. The loader reads the `Data` sheet of a single XLSX workbook or a UTF-8, comma-delimited CSV with the same headers on the first row. Each required header must appear exactly once. Extra fields are ignored. Use empty cells for missing responses. The loader rejects unrecognised labels and non-finite values in fields it parses.

| Raw fields | Use |
|---|---|
| `UniqueID` | Verify one record per respondent across the entire input. Discard before analysis. |
| `Q2023ET8_NEW`, `QAGE` | Keep code 1 for AI use and ages 18 through 84 inclusive. Retain age in years. |
| `QGENDER`, `QEDUCATION`, `QCOUNTRY` | Categorical codes, respectively 1–2, 1–5 including non-disclosure, and integer country codes. Use the harmonised education field. |
| `allwt` | Positive finite provider weight. Every eligible user needs a valid weight so weighted and unweighted comparisons can share respondents. |
| `Q2026_LLMDEPENDr7` through `Q2026_LLMDEPENDr12` | Require at least four responses coded 1–4. Code 5 means “Don’t know”. Keep both code 5 and blanks missing and count each separately. |
| `METRIC_A13_QUCLALONELINESS1` through `METRIC_A13_QUCLALONELINESS3` | Raw UCLA responses, each 1–3. All three must be present for the outcome check. |
| `QUCLALONELINESS_SCORE` | Supplied UCLA-3 score, 3–9, higher for greater loneliness. Verify against the three items before use. |

## Scoring decisions

The six model features `i1` through `i6` preserve the workbook order R7, R8, R9, R10, R11, R12. Retain that order when interpreting the modified survey. Check the item wording against the survey before attaching labels from another version of the scale. The coding is `5 − raw` for each of the four valid responses. Thus 4 indicates strong agreement and 1 indicates strong disagreement.

The predictor `total` equals six times the mean of the observed, recoded items. It ranges from 6 to 24. For six valid ratings it equals their sum. With four or five valid ratings this is a prorated score and may be fractional. For example, ratings 4, 3, missing, missing, 2, 1 yield 15. This operation leaves the individual missing items intact. It uses no information from other respondents or from UCLA.

UCLA must equal the sum of the three values `4 − raw item`, equivalently 12 minus the sum of the three raw items. Exclude a respondent if the supplied score or any UCLA item is blank. A discrepancy between complete items and a supplied score stops the run. Missing or invalid required covariates also stop the run. No target values are imputed.

## Cohort audit

Check that the sequential exclusions for AI use, age and insufficient LLM-R ratings sum with `eligible` to the source row count. For the intended export, expect 40,002 unique source respondents and 32,787 eligible AI users in 50 countries before the UCLA check. The final analysis count is `eligible − excluded_missing_ucla`. The audit counts complete and partial LLM-R records as well as DK and blank item responses among those included.

The demo generates 360 fictional age-eligible users in six invented country groups. It introduces known response patterns, DK responses and an outcome signal for testing. Its performance estimates have no empirical interpretation.
