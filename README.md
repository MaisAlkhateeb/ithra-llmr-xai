# Relational AI use and loneliness across 50 countries

**Beyond Aggregate Scores: Explainable Machine Learning and Latent User Profiles of Relational AI Use and Loneliness Across 50 Countries**

Can the six LLM-R responses predict concurrent UCLA-3 loneliness scores better than a single aggregate score? Do people show distinct patterns of relational AI use, and how do their adjusted loneliness scores differ?

This repository contains an independent analysis workflow for the 2026 Ithra survey. The target cohort is 32,787 eligible AI users before checking UCLA availability. All examples use synthetic data. No survey records, trained models or empirical results are distributed here.

## Start with a synthetic run

Use Python 3.12 in a fresh environment from the project root. On an Ubuntu server, run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
bash server/run.sh demo
```

The demo generates 360 fictional respondents in six groups, runs both weighting schemes, evaluates all four models and produces a private ZIP with tables and figures. For a faster check, use `bash server/run.sh demo --models ols xgb --validation cv --weights weighted`. On Windows the corresponding entry point is `python -m llmr demo`. The optional XLSX round-trip test uses `openpyxl==3.1.5`.

## What the comparisons measure

| Experiment | Predictors | Question |
| --- | --- | --- |
| E1 | Age, gender, education and country | How accurately can demographics predict UCLA-3? |
| E2 | E1 plus the prorated LLM-R sum | How much does the aggregate score add? |
| E3 | E1 plus the six separate ratings | Do item patterns improve on the aggregate? |

The outcome is a score from 3 to 9. All experiments use the same respondents and test folds. Compare **E3 against E2** within each algorithm to isolate the contribution of representing LLM-R at item level. Compare E2 and E3 against E1 to assess improvement over demographics. The country variable is omitted from all three experiments when predicting an entirely unseen country.

- Fit linear regression, Random Forest, XGBoost and CatBoost with fixed settings. Report MAE, RMSE, R² and paired performance differences.
- Use held-out XGBoost predictions for TreeSHAP, pairwise interactions and accumulated local effects (ALE).
- Fit adjusted linear associations separately from predictive validation. Discover user profiles using six categorical items, check agreement with K-means and estimate exploratory profile contrasts.
- Run all stages with unit weights and with the original survey weights. Interpret predictions as concurrent associations. The survey cannot establish which experience came first.

## Run with the authorised survey export

Keep the input and output outside the code directory. Set `ITHRA_DATA` to the coded XLSX or CSV on the authorised machine. Use the data audit first. It prints counts without training models or saving rows.

```bash
export ITHRA_DATA="/absolute/private/path/to/authorised-workbook.xlsx"
bash server/run.sh audit
bash server/run.sh run --validation cv --jobs 4
```

The default real-data check expects 32,787 eligible AI users in 50 countries before UCLA exclusions. Check the [data definitions](docs/data.md) if the counts differ. The CLI supports explicit expected counts for verified alternative exports. Cases missing a verifiable UCLA score are excluded and counted.

For a separate cross-country run, these options avoid repeating the association, profile and ordinary cross-validation stages.

```bash
bash server/run.sh run --stages prediction --validation loco --jobs 4
```

Alternatively, one invocation of `bash server/run.sh run` runs everything. With 50 countries and five ordinary folds, the full benchmark fits 1,320 models. Use `python -m llmr --help` for stage, model, weighting and seed options.

### Sensitivity checks

```bash
bash server/run.sh run --sensitivity complete --validation cv
bash server/run.sh run --sensitivity omit-r9 --validation cv
```

The first uses six complete ratings. The second removes the item about feeling less alone from both the score and the item predictors while retaining the original eligibility rule. It skips six-item profiling. These runs test different assumptions and each gets a separate folder.

## Results and reproducibility

Each run creates a unique directory under `~/Ithra_XAI/` or the parent supplied to `--output`. Look for the final `COMPLETE` line with the ZIP path. The checksum is beside the archive. The manifest records the sample audit, analysis choices, software versions and source hashes. A completed run contains only aggregate output and its manifest. Keep all results private pending disclosure review.

| Where to look | What to inspect |
| --- | --- |
| `manifest.json` | Source type, cohort flow, settings and completion status |
| `weighted/cv/metrics.csv`, `performance.png` | Pooled held-out performance for each model and experiment |
| `weighted/cv/gains.csv` | Incremental value and country bootstrap intervals. Positive always means better. |
| `weighted/loco/folds.csv` | Performance separately for each held-out country |
| `weighted/associations.csv` | Adjusted UCLA-3 slopes and country-clustered intervals |
| `weighted/cv/explanations/E3/` | Item contributions, pair interactions, ALE curves and numerical checks |
| `weighted/profiles/` | Class selection, response patterns, diagnostics and adjusted contrasts |

The `unweighted/` folder mirrors the weighted analysis. Files depend on the stages requested. Never commit a survey export, private configuration, predictions or results. The Git allowlist deliberately excludes all data and output directories.

### Methods and interpretation

[Data and scoring](docs/data.md) · [Prediction and inference](docs/methods.md) · [XGBoost explanations](docs/explain.md) · [User profiles](docs/profiles.md)

This study models UCLA-3 as the outcome. The earlier [LLM-R agreement analysis](https://github.com/MaisAlkhateeb/Ithra-LLM-Analysis) used endorsement endpoints and a different model naming scheme. Keep the analyses and their outputs separate.
