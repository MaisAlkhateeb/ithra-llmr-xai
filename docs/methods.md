# Analysis plan

## Define the comparison before examining results

The proposed primary comparison is the **weighted change in out-of-fold MAE from E2 to E3**. Report the comparison within each algorithm. A lower MAE means a smaller average absolute error in UCLA-3 points. Report RMSE and R² alongside MAE, and retain zero or negative gains. XGBoost is the prespecified explanation model. The fixed modelling choices provide a benchmark, with no selection on test outcomes.

The study is cross-sectional. Differences in item wording, response styles and shared content can contribute to accuracy. In particular, the R9 item about feeling less alone might partly restate the outcome. Repeating the analysis without R9 tests dependence on that wording. Inspect the complete-response analysis to assess the role of missing items.

## Features, weighting and validation

1. Use one row per respondent, screened once before comparing models. The loader checks the supplied UCLA-3 outcome and discards identifiers. Outcome items never enter the predictors. See [data and scoring](data.md).
2. Prorate the E2 sum to six ratings. For E3 only, fill a missing item with that person's mean across the available ratings. The feature vector therefore sums to exactly E2. This is deterministic single imputation. It shrinks within-person contrasts and fractional values may reveal response missingness. The categorical profile model uses the original missing values. The R9 sensitivity recomputes both representations from the remaining five items, allowing three or more observed items under the original eligibility rule.
3. In ordinary five-fold validation, stratify on country to maintain national representation. In the second validation, hold out each country once and omit its identifier from every model. There is no fitted coefficient or target history for a country absent from training. The two validations answer different questions. Compare E1–E3 within each validation scheme.
4. Use identical splits for all models and both weight settings. Fit categorical encoders using training rows only. In the weighted analysis, use the original positive `allwt` in fitting and in evaluation. In the unweighted analysis, use ones. Pooled prediction metrics give each observation its selected weight. These differ from averaging national rates with equal country weights.
5. Record a prediction once for every test respondent. Compute pooled errors across all test predictions, plus fold-specific metrics. R² uses the relevant weighted outcome mean and is undefined for a constant outcome. Predictions remain unrounded and unclipped. Only aggregate reports leave memory.

## Estimators and uncertainty

| Model | Default settings |
| --- | --- |
| Linear regression | Intercept, linear age and numeric ratings, reference-coded categorical terms |
| Random Forest | 200 trees, minimum leaf size 10, 70% of features per split |
| XGBoost | 200 boosting rounds, depth 4, learning rate 0.05, squared-error objective |
| CatBoost | 200 rounds, depth 5, learning rate 0.05, native categorical variables |

Forest and XGBoost use one-hot categorical columns. Training randomness is seeded by fold. The synthetic demo uses fewer trees, folds and latent class starts. If extending the analysis to tune hyperparameters, use inner training folds and reserve the outer folds for evaluation.

For each algorithm, paired gains use base minus extended MAE or RMSE and extended minus base R². The percentile limits resample whole countries 1,000 times, using the same draw for both predictions. Each draw recomputes the pooled metric, including its outcome mean. Intervals describe geographic variability conditional on the fitted predictions. They omit training and tuning variability and are exploratory. Country-level intervals from the small synthetic example have no research interpretation.

For descriptive associations, fit the score and the six-item specifications separately to the full analytic sample. Adjust for age in years, categorical gender and education, and country fixed effects. The table reports changes in mean UCLA-3 points per one-point increase, holding the other included features fixed. Use a country-clustered sandwich covariance with the CR1 small-sample multiplier and 95% t intervals on G−1 degrees of freedom for G countries. This is a working approximation without provider sampling strata and primary sampling units. Item-specific intervals are exploratory and unadjusted for multiplicity.

## Questions for interpretation

- Does the six-item representation improve on the total score across multiple models? Are gains comparable in unseen countries?
- Are changes in predicted loneliness concentrated at particular observed scores? Examine the centered E2 ALE curve before proposing thresholds.
- Do interactions involving age, gender or country replicate in separate analyses? Correlated items can redistribute SHAP attribution.
- Do the classes have qualitatively different response patterns or mainly different levels of agreement? Confirm local independence, stability and comparability across countries before naming groups.

## Methods references

- [Developing clinical prediction models, a step-by-step guide](https://www.bmj.com/content/386/bmj-2023-078276)
- [TreeSHAP and feature dependence](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)
- [Interpreting predictive models and causal claims](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html)
- [Apley and Zhu, accumulated local effects](https://arxiv.org/abs/1612.08468)
- [Bakk and Kuha, relating latent class membership to external variables](https://pmc.ncbi.nlm.nih.gov/articles/PMC8247311/)
