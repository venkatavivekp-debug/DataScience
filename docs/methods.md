# Regression protocols and historical comparisons

## Historical replay

The [replay](../src/reproduce.py) follows the archived Auto MPG linear and transformed runners. Parse missing horsepower as NA, retain 392 of 398 cars, and use cylinders, displacement, horsepower, weight, acceleration, model year and numeric origin. Names and brands are excluded. The sklearn split uses 20% holdout, seed 42, yielding 313 training and 79 held-out cars.

Fit ordinary least squares with an intercept to MPG and separately to log(1 + MPG). Invert the latter with expm1. Both errors use MPG. Relative reduction is 100 × (baseline RMSE − candidate RMSE) / baseline RMSE. The four model scores match at five decimals. The remaining [differences](../results/reproduced/comparison.csv) reflect report rounding. Adjusted R² uses 1 − (1 − R²)(n − 1)/(n − p − 1) only for original-scale training OLS. Inverse predictions are nonlinear on this scale.

## Corrected evaluation

Auto MPG keeps the historical complete cases. Energy uses the same 80/20 rule. The historical partitions have been examined, so these are retrospective comparisons. For cars and buildings, five shuffled folds (seed 42) divide the training data. Seoul uses expanding windows. The model with the lowest mean validation RMSE is selected before evaluating all candidates on the holdout for diagnostics. No hyperparameter search uses that holdout.

Each fold clones an unfitted pipeline. Median imputation, feature scaling, the optional top-three univariate F screen and learned response transformations use training data alone. No fold shares a fitted estimator. Ridge α=1, Lasso α=0.1 and Bridge α=0.1 are fixed sensitivity checks. The symbolic model is a smaller new run (150 programs, five generations, seed 42, MSE fitness) for affordable comparisons. It differs from the historical 3,000 × 30 configuration. Its 11.46 MPG holdout RMSE on cars was poor.

| Selected by training CV | Mean RMSE ± sample SD | Pooled out-of-fold RMSE | Holdout RMSE | Holdout R² |
|---|---:|---:|---:|---:|
| [Auto MPG](../results/corrected/auto/cv.csv) · log1p | 3.0323 ± 0.5239 | 3.0653 | 2.7741 | .84923 |
| [Heating](../results/corrected/heating/cv.csv) · square root | 2.8050 ± 0.1755 | 2.8096 | 2.9733 | .91519 |
| [Cooling](../results/corrected/cooling/cv.csv) · square root | 3.1793 ± 0.2111 | 3.1852 | 3.1531 | .89270 |
| [Seoul](../results/corrected/bike/cv.csv) · top three | 608.98 ± 103.91 | 616.03 | 612.06 | .00414 |

Fold means weight splits equally. Pooled scores apply the metric once to concatenated predictions. R² and RMSE are nonlinear, so the two summaries can differ. Dispersion describes these folds only.

## Energy inputs

The original linear runner dropped only the chosen target. Heating and cooling have correlation 0.976. Removing both from X changes the question to prediction from building design. Inputs are relative compactness, surface area, wall area, roof area, height, orientation, glazing area and glazing distribution. Some geometry columns are linearly dependent, limiting coefficient interpretation. Random rows can share similar building designs. Performance on entirely unseen geometries remains uncertain.

| Linear holdout | Original R² / RMSE (p. 22) | Design-only R² / RMSE |
|---|---|---|
| Heating | .96372 / 1.94472 | .91218 / 3.02543 |
| Cooling | .95510 / 2.03965 | .89323 / 3.14538 |

The original cooling CV row duplicated heating. Neither historical row is a design-only estimate. Original Ridge and Lasso already excluded both loads. The new suite also scales their inputs. On cooling, ordinary regression slightly beat the CV-selected square-root model on the holdout.

## Seoul

The original Python analysis filtered rows using the outcome before a random split. That split measures performance on a filtered population. The archived Scala CSV puts Hour at position 1, which both drivers selected. The [new Scala check](../scala/Bike.scala) selects Rented Bike Count by name for linear and Ridge regression.

Keep all 8,760 hourly observations, including zeros and demand peaks. Features use hour, weekday, weekend, holiday and sine/cosine pairs for hour and day of year. No observed future weather or operational status is used. Five expanding training windows each predict the next 28 days. The final 73 days (1,752 hours) are held out. Only 3,360 validation rows contribute to pooled scores. The three-feature model transferred poorly. Full calendar OLS scored .08564 R² and 586.48 RMSE. One seasonal holdout provides limited evidence about future performance.

## Response scale

log1p requires y > −1. Square root requires nonnegative y. Squaring a negative fitted root can be misleading. Box–Cox requires positive values, so the bike task skips it. Yeo–Johnson accepts signed observations. Predictions outside an inverse function’s domain trigger a finite-value check. No silent clipping is applied. Inverse conditional means can be biased because nonlinear inversion and expectation do not commute. No smearing adjustment was estimated.

Original transformed CV used transformed targets, and fitted some transformations globally. The corrected folds score inverse predictions in the original units. Historical backward and stepwise routines used marginal F statistics. The new top-three screen explicitly uses marginal association, without claiming conditional significance.

## Bridge estimator

The original Bridge solver took a gradient step on mean error, then applied a heuristic shrinkage to every parameter including the intercept. It checked an objective based on summed error. It used q=0.5, α=0.1, step 0.0001, tolerance 0.000001 and at most 20,000 steps.

The [revised solver](../src/bridge.py) centers y, standardizes X, and minimizes MSE + α Σ |wⱼ|^q. The intercept is unpenalized. For q=0.5 each proximal update chooses zero or the larger positive stationary root after substituting t=√|w|. The step is 0.49 divided by the largest Gram eigenvalue with a floor of one on that denominator. It starts at zero and stops at objective change ≤ 1e−9 or 20,000 iterations. Nonfinite or increasing loss raises an error. The trace measures training objective, without a guarantee of a global minimum.

Tests compare q=1 against sklearn Lasso with α/2 and q=2 against Ridge with nα on standardized features. The [Auto trace](../results/corrected/auto/bridge.csv) converged after 413 updates. Held-out RMSE was 3.3324 MPG. The original solver used a different update rule, so this trace cannot establish historical convergence.
