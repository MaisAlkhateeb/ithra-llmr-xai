# Statistical benchmarks before machine learning

The earlier endorsement study asked how responses to LLM-R vary with UCLA loneliness. This stage changes the outcome to **concurrent UCLA-3**. It asks whether survey responses improve prediction of loneliness beyond demographics and whether a flexible regression already captures the pattern. A small p-value in either direction cannot establish that tree models improve prediction.

## Eight regression specifications

All models include an intercept, age in years, categorical gender and education, and country indicators for ordinary cross-validation. Leave-one-country-out (LOCO) prediction omits country indicators. The regression uses either unit weights or the original positive survey weights for both fitting and scoring. The same respondents, folds, LLM-R coding and deterministic within-person fill as [the main benchmark](methods.md) apply.

| Model | Predictors and functional form | Comparison |
| --- | --- | --- |
| S0 | Demographics with linear age | E1 linear benchmark |
| S1 | S0 plus the prorated LLM-R sum | E2 linear benchmark |
| S2 | S0 plus a separate linear slope for each item | E3 linear benchmark |
| S3 | S1 with a restricted cubic spline for age | Compare with S1 for age curvature |
| S4 | S3 with a restricted cubic spline for the sum | Compare with S3 for score curvature |
| S5 | S4 plus score by age and score by gender products | Flexible E2 comparator |
| S6 | S2 with a restricted cubic spline for age | Compare with S3 for unequal item slopes |
| S7 | S5 with separate linear item slopes replacing the linear sum term | Flexible E3 comparator |

S7 retains the score curvature and interaction terms computed from the item sum. It excludes the redundant linear sum because the separate item predictors add to that sum. The two interactions are products of the centered linear score with age in decades from 45 and with an indicator for gender code 2 versus code 1. Linear item terms are centered on 2.5. The centered sum subtracts 2.5 times the number of items.

Both restricted cubic splines use four fixed knots and linear tails. The age knots are 18, 35, 55 and 84 years. The score knots are 1, 2, 3 and 4 on the mean-item scale, equivalent to 6, 12, 18 and 24 for all six items. Fixed knots allow the same transformation in each fold without using the held-out distribution. In the R9 sensitivity, the sum and all derived terms use the five remaining items. See [data definitions](data.md) for scoring.

## Read the tables

- **metrics.csv** pools one out-of-fold prediction per respondent per model. Compare MAE and RMSE in UCLA-3 points, and R². Lower errors and higher R² indicate better performance.
- **folds.csv** reports the same metrics by fold or held-out country. If rank is below the parameter count, the prediction uses a minimum-norm least-squares solution. Inspect such folds before relying on their estimates.
- **gains.csv** compares all pairs within each of four sets, S0/S1/S2, S1/S3/S4, S3/S6/S7 and S4/S5/S7. Positive values favor the extended model. The 95% percentile intervals resample whole countries 1,000 times with paired predictions held fixed. They omit refitting uncertainty.
- **country_sums.csv** contains only country-level counts, weight totals, weighted outcome sums and sums of squares, and weighted absolute and squared errors. These allow later paired comparisons without saving respondent predictions.
- **tests.csv** contains the full-cohort tests below. The tests always adjust for country and use the same data for both validation settings. Read them once per weighting and sensitivity analysis. They do not affect the held-out fits.

## Four statistical questions

| Test | Null hypothesis | Relevant prediction comparison |
| --- | --- | --- |
| Score curvature in S4 | Both nonlinear score coefficients are zero | S4 versus S3 |
| Equal item slopes in S6 | Every item has the same linear coefficient | S6 versus S3 |
| Score by age in S5 | The linear score slope does not change with age | S5 versus S4 for the combined interactions |
| Score by gender in S5 | The linear score slope does not differ by gender code | S5 versus S4 for the combined interactions |

Use a country-clustered CR1 sandwich estimator and an approximate Wald F test. For each test, the numerator degrees of freedom equal the number of restrictions and the denominator degrees of freedom equal the number of countries minus one. The individual interaction coefficients and 95% t intervals are changes in the UCLA-3 slope per LLM-R sum point, per additional decade or for gender code 2 relative to code 1. Multi-parameter tests have no single coefficient. Unstable tests are flagged and left blank.

Holm correction covers the four tests together within each weighting and sensitivity analysis. An unestimable test retains its place in the four-test family. The adjustment does not extend across alternative weightings or sensitivity runs. These analyses remain exploratory and subject to survey design limitations.

## Deciding whether complexity helps

First compare S1 against S0 and S2 against S1. Then check whether the more flexible regressions improve predictions and whether the gains persist in countries held out entirely. Compare tree models with S5 for the aggregate score and S7 for the six items using matched weighting and validation schemes. Look for practically relevant gains with consistent direction across countries. Small, uncertain or nonreplicating gains favor a simpler regression. Curvature, unequal slopes and moderation can motivate a comparison with machine learning even when the regression already captures these features.
