# Reading the XGBoost explanations

These summaries explain **held-out predictions of UCLA-3 scores** in the standard cross-validation run. Keep each experiment and weighting scheme separate. First compare predictive performance on the same respondents. A high attribution can occur even when a model generalizes poorly.

| Output | Interpretation |
| --- | --- |
| `shap_importance.csv` | Mean absolute contribution of a feature to a prediction, in UCLA-3 points |
| `shap_interactions.csv` | Mean absolute joint contribution of each distinct pair, counting both symmetric halves once in total |
| `shap.png` | Ranked features and up to ten largest pair contributions |
| `explanation_checks.csv` | Validation and explanation sample sizes, expanded weight and maximum numerical discrepancies per fold |
| `ale.csv` | Numeric feature value, centered accumulated local effect (ALE) and number of contributing folds |
| `ale.png` | ALE curves on the overlap of fold ranges, when available |

## TreeSHAP

The routine uses XGBoost's native `pred_contribs` and `pred_interactions` for exact tree-path-dependent explanations. It checks that contributions including the bias reproduce the raw prediction and that interaction rows sum to the corresponding contributions. Each maximum absolute discrepancy must be at most 0.001. The regression objective uses the UCLA-3 score scale.

Within a respondent, signed contributions from one-hot columns are summed into gender, education and country before taking magnitudes. Pair summaries combine both off-diagonal blocks of the interaction matrix. This avoids counting a factor's internal dummy interactions as interactions between two different factors. The grouped ranking describes the fitted encoding. Changing the encoding or adding correlated variables may redistribute attributions.

For computational efficiency, each fold contributes a uniform sample without replacement of up to 512 rows by default. For a fold of size *N* with *m* sampled rows, each sampled row receives its evaluation weight times *N/m*. The pooled mean divides the sum of weighted magnitudes by the sum of expanded weights. The magnitudes describe the sampled predictions. They have no direction or significance test. Use the same fold-specific random seed across comparisons.

## Accumulated local effects

ALE uses all held-out rows with a finite value of the numeric feature under study. The input values are the ones presented to the model after preprocessing. For age, the prorated total and each available item, the calculation uses observed levels when there are at most 11 distinct values, otherwise up to ten weighted quantile intervals. Repeated cut points are merged. Within an interval, the routine changes just the selected predictor from its lower to upper endpoint, averages the prediction differences with evaluation weights and accumulates them. Each fold curve is centered using the weighted empirical mean of its linearly interpolated values.

The pooled curve averages interpolated fold curves over their common support, weighted by each fold's eligible weight. Folds with a constant predictor are skipped. Disjoint ranges yield no curve. In E3 the within-person fill for missing items can produce fractional model values. These values do not represent additional survey response options. Interpret connecting lines as visual guides. A point above zero indicates a higher model prediction relative to that fold's centered curve. It does not estimate the effect of an intervention.

E2 shows the score-level pattern. E3 can show whether individual items differ in shape and relative prominence. For example, a large age–item interaction motivates checking whether an age-specific pattern replicates in other folds or countries. These exploratory outputs cannot establish temporal order or causation. No individual explanations or rows are exported.
