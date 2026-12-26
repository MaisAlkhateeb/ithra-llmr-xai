# Exploring patterns of relational AI use

The question is whether people endorse different combinations of items and whether their adjusted mean UCLA-3 scores differ. A solution that only separates low, medium and high agreement may reflect one underlying dimension. Look at the item distributions before naming groups. No particular number of profiles or labels is assumed.

## Estimation

1. Use the analysis cohort with observed UCLA-3 and complete adjustment variables. **Only the six LLM-R responses** enter the class likelihood. The columns `i1` through `i6` correspond to R7 through R12 in survey order. Higher values indicate stronger agreement. Keep each of the four categories as a separate probability. This polytomous model imposes no proportional-odds constraint.
2. Fit one through five classes by default. Conditional on class, items are assumed independent. A missing item contributes a likelihood factor of one. This observed-data likelihood assumes ignorable missingness and needs at least four valid ratings per person. It does not assign a numeric rating to "don't know".
3. Apply the supplied survey weights in weighted mode and equal weights otherwise. Scaling weights to mean one leaves the parameter estimates unchanged under constant rescaling and makes the pseudo-likelihood penalty comparable across weight units. The weighted BIC is a heuristic. This is not a full complex survey variance analysis.
4. Collapse identical patterns. Run EM with independent seeded initializations, eight per candidate by default and one for the single class. Stop at a log-likelihood change of at most `1e-8 × (1 + |log likelihood|)` or 600 iterations. A tiny numerical floor prevents log zero. For each class count use the best converged solution. Prefer the smallest BIC across those candidates, with `19 × classes − 1` free parameters and the respondent count for the penalty. If the one-class model wins, no group comparison is made.
5. Order the class numbers by the sum of the six expected item ratings. Numbers do not guarantee matching profiles across weighting modes. Compare the shapes before comparing coefficients.
6. For a distance-based check, represent each rating by three cumulative thresholds, filling missing thresholds with weighted observed proportions for that item. Cluster the resulting vectors with K-means at the selected class count. The unweighted adjusted Rand index (ARI) compares these assignments with the modal latent classes. This checks agreement between methods on the same data. It cannot establish external validity.

## Reading the outputs

| File | Interpretation |
| --- | --- |
| `profile_models.csv` | One row per class count. Inspect AIC, BIC, smallest share, mean maximum posterior probability, relative entropy and the number of converged starts within 0.01 log-likelihood units of the best converged fit. Rows with no converged starts show the best attempted fit and are ineligible for selection. |
| `profile_items.csv` | One row per class and item with the class share repeated, estimated probabilities for ratings 1–4 and expected rating. |
| `profile_diagnostics.json` | Selected count, weighting mode, sample size, clustering agreement and the status of the UCLA comparison. |
| `profile_contrasts.csv` | Differences in mean UCLA-3 points relative to class 1, adjusted for linear age and categorical gender, education and country. A positive difference means higher reported loneliness. A header-only table indicates a skipped comparison. |

## Comparing UCLA scores

Use the three-step [Bolck–Croon–Hagenaars correction](https://pmc.ncbi.nlm.nih.gov/articles/PMC8247311/) for modal assignment error. Estimate the probability of each modal assignment conditional on each class using posterior membership probabilities. Multiply modal assignments by the inverse of this matrix to obtain signed class weights. Combine them with respondent weights in a common-slope regression with class intercepts. Sum each respondent's score contributions across classes before computing the HC1 sandwich covariance.

The method assumes classification error is independent of the outcome and adjustment variables within each class. The reported 95% normal intervals are **conditional on the fitted classification model**. They omit uncertainty from class enumeration and estimation, complex survey design and multiple comparisons. The code suppresses contrasts for fewer than 20 expected or modal members on the mean-one weight scale, classification matrix condition number above 100, or unstable regression equations. These are pragmatic numerical safeguards.

Treat all contrasts as exploratory associations. Before publication, inspect local dependence and boundary probabilities, repeat weakly replicated solutions with more starts, assess stability across countries and response languages, and consider resampling the entire procedure with class alignment. A model selected at the upper search limit merits a wider candidate range. A finding about profile contrasts alone does not establish incremental predictive value beyond the total score.
