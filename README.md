# Relational AI use and loneliness across 50 countries

**Do the six LLM-R ratings improve prediction of concurrent UCLA-3 loneliness beyond demographics and the total score?** Start by examining the statistical evidence. Then test whether machine learning adds predictive value beyond flexible regression.

The 2026 Ithra survey analysis targets 32,787 eligible AI users before the UCLA check. This repository contains source code and synthetic tests only. All study records and results stay in private storage.

## 1. Review the earlier statistical evidence

The [original four-model study](https://github.com/MaisAlkhateeb/Ithra-LLM-Analysis/commit/855b56b4cf0d354be0c37f7e7bb77f785ee3a8bb) estimated how endorsement changes across UCLA-3 scores. This project reuses its seven numerical tables without rerunning that analysis. Start in the project root with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-statistics.txt
export ITHRA_UCLA_PRIOR="/absolute/private/path/to/Ithra_UCLA_32787.zip"
bash server/run.sh evidence --prior "$ITHRA_UCLA_PRIOR"
```

The evidence command also accepts a prior run directory or its `tables` folder. It requires no participant data. Open `01_endorsement/summary.md` in the resulting private run. This first step can be skipped if using the combined server command below.

- **M1U and M1W** average six item-specific estimates. **M2U and M2W** count at least four observed endorsements. Each definition uses both the broader agreement threshold and strong agreement alone.
- Review the eight main adjusted probability changes with 95% intervals and Holm-adjusted p-values. Inspect the score correlations with and without R9, the item about feeling less alone, and check sensitivity to omitting each country.
- A separate exploratory Holm correction covers the 28 saved tests of departure from linearity in endorsement log odds. These tests address **UCLA-3 as a predictor of endorsement**. They cannot determine whether ML predicts UCLA-3 better.

## 2. Establish statistical baselines with UCLA-3 as the outcome

The survey workflow stops after the statistical comparisons by default. Use the following command on the university server after setting up the environment above. Keep the workbook and outputs outside the checkout.

```bash
bash server/run.sh first
```

This finds the case workbook under `~/Mais/Ithra_Server/input` and looks for one previous UCLA ZIP under `~/Mais/Ithra_Server/ucla-32787`. Set `ITHRA_DATA` and `ITHRA_UCLA_PRIOR` to choose exact files. If no previous ZIP is found, the new regression stage can run separately. Multiple matches stop the launcher. A supplied archive must pass the table checks. The launcher saves a fresh run and a verified ZIP under `~/Mais/Ithra_Server/llmr-xai/statistics`. It never starts trees, explanations, clustering or the original endorsement fits.

For a different machine, set `ITHRA_DATA` to the authorised coded XLSX or CSV. Run `bash server/run.sh audit` to check sample counts, followed by `bash server/run.sh run --prior "$ITHRA_UCLA_PRIOR"`. The default checks expect 32,787 eligible users in 50 countries before any UCLA exclusions. Including the original results requires matched counts by UCLA level, agreement threshold and item. The seven tables alone cannot verify respondent identity. See [data and scoring](docs/data.md).

| Statistical question | Comparison | Why it matters |
| --- | --- | --- |
| Does the total add information beyond demographics? | S1 versus S0 | Establish the incremental signal. |
| Do individual responses improve on the score? | S2 versus S1 and S6 versus S3 | Test the equal-slope assumption behind the sum. |
| Is the relationship curved after allowing for age? | S4 versus S3 | Test whether a restricted cubic spline captures it. |
| Does it vary with age or gender? | S5 versus S4 | Assess prespecified interactions. |
| Do item patterns add value to this flexible regression? | S7 versus S5 | Establish a demanding item-level comparator. |

Use the same participants, original survey weights or unit weights, and folds throughout. The full-sample tests use country-clustered inference and Holm correction over four hypotheses. Predictive validation uses five folds stratified by country and separately holds out each country. Country indicators are omitted for unseen countries. [Details of S0 through S7](docs/statistical_models.md)

### What to review before choosing ML

Open `weighted/statistics/cv/` first, then inspect `weighted/statistics/loco/` and the corresponding `unweighted/` folders. Read the repeated full-sample tests once per weighting. Changes in test error are more relevant to the prediction decision than a statistical significance threshold.

| Output | Interpretation |
| --- | --- |
| `manifest.json` | Sample flow, source, stages, version, settings, checksums and completion status |
| `weighted/associations.csv` | Adjusted UCLA-3 slopes and country-clustered intervals |
| `metrics.csv` and `folds.csv` | Pooled and fold-specific MAE, RMSE and R² |
| `tests.csv` | Score curvature, equal item slopes and two interaction tests |
| `gains.csv` | Paired changes with country bootstrap intervals. Positive means better. |
| `country_sums.csv` | Aggregate statistics for later comparisons, without row-level predictions |

Keep the run directory for future comparisons. A synthetic example can exercise the statistical stage without the workbook.

```bash
bash server/run.sh demo --stages association statistics
```

For separate sensitivity runs on the survey, use `bash server/run.sh run --sensitivity complete` for complete ratings and `bash server/run.sh run --sensitivity omit-r9` for five-item scoring on the original eligible sample.

## 3. Compare machine learning only when requested

Pick a practically meaningful improvement in UCLA-3 points before comparing models. If simpler regressions give comparable results or ML gains fail to generalize, favor the simpler model. The study is cross-sectional and cannot establish causality or forecast future loneliness.

| Predictor set | Inputs | Statistical comparisons |
| --- | --- | --- |
| E1 | Age, gender, education and country | S0 |
| E2 | E1 plus the prorated LLM-R sum | S1 and S5 |
| E3 | E1 plus six separate ratings | S2 and S7 |

Use the **directory** printed by the statistical stage. A prediction run reuses aggregate errors and checks the ordered cohort, feature definitions, software, code, splits and baseline checksums. Use the same code revision and seed. Each requested weighting and validation method must be present in the reference.

```bash
python -m pip install -r requirements.txt
export STATS_RUN="/absolute/private/path/to/survey-primary-XXXXXXXX"
bash server/run.sh run --stages prediction --models rf xgb cat --reference "$STATS_RUN" --jobs 4
```

The comparison writes `vs_statistics.csv` in each prediction folder. It does not refit the statistical baselines. Positive MAE and RMSE gains are reductions in error. Positive R² gains are increases in explained variance. Country bootstrap intervals condition on the fitted predictions. Compare E3 against E2 separately within each learning algorithm. Inspect [TreeSHAP and accumulated local effects](docs/explain.md) only after checking held-out accuracy.

## 4. Explore patterns of relational AI use separately

```bash
bash server/run.sh run --stages profiles
```

This stage fits latent classes to the six categorical items without using UCLA in class selection. It checks agreement with K-means and estimates exploratory adjusted UCLA contrasts accounting for classification error. [Profile methods](docs/profiles.md)

## Reproducibility and privacy

Use `python -m llmr --help` for the full CLI. On Windows use `python -m llmr` in place of `bash server/run.sh`. The university shortcut `first` is Bash only. For the synthetic test suite, install `requirements.txt`, optionally install `openpyxl==3.1.5` for the workbook round trip and run `python -m unittest discover -s tests -v`.

Every run creates a new private directory. The generic CLI defaults to `~/Ithra_XAI/` or the location supplied with `--output`. Verify the final `COMPLETE` line and the adjacent SHA-256 checksum. Never commit private data or results. The Git allowlist excludes them by default.

[Prediction methods and references](docs/methods.md) · [Data dictionary](docs/data.md) · [Statistical models](docs/statistical_models.md)
