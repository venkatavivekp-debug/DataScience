# Comparing model complexity across evaluation designs

The [summary](../results/study/summary.csv) includes all fixed baselines and the selected neural configuration for each task. RMSE, MSE, MAE and R² are calculated after reversing target scaling. Neural rows average scores across the five fits. Squaring mean RMSE therefore need not recover mean MSE. The [error table](../results/study/errors.csv) includes signed bias, median and 90th-percentile absolute error, and paired MAE differences.

## Which rows can the model see?

| Task | Outer training / test | Inner neural training / validation | Regression validation |
|---|---:|---:|---|
| [Random cars](../results/study/random/) | 313 / 79 | 251 / 62 | Five shuffled folds |
| [Later cars](../results/study/years/) | 307 / 85 | 278 / 29 | Predict 1975 through 1979 one year at a time |
| [Heating](../results/study/heating/) and [cooling](../results/study/cooling/) | 576 / 192 each | 512 / 64 | Five folds grouped by relative compactness |
| [Rentals](../results/study/bike/) | 7,008 / 1,752 | 6,336 / 672 | Five expanding windows of 28 days |

Neural selection uses the last inner split of each task. Fixed regression models report all five folds. Compare model families on shared outer observations. Their inner scores have different sampling designs. New fits always start from unfitted estimators, including the final refits.

For cars, the random split uses seed 42. The year split trains on 1970–79 and evaluates 1980–82. The latest validation year is 1979. The model-year feature is numeric, so test years lie outside its training range. Average fuel economy also changes. These differences make extrapolation plausible as a source of error, without isolating a causal effect of time. Each split compares models on identical cars, but the splits contain different evaluation sets.

For buildings, 12 relative compactness values define groups of related configurations. Three groups are held out with GroupShuffleSplit (seed 42). The last validation fold contains one group. Low validation error for that group transferred poorly to heating predictions on three other groups. This grouping tests extrapolation across design families and differs from the [earlier random split](methods.md).

For Seoul, inputs contain time-of-day, weekday, holiday, weekend and cyclic hour and day-of-year features. All 8,760 hours remain, including zeros. Observed weather and operating status are excluded. The [daily figure](../assets/figures/seoul-demand.png) averages the hourly predictions across seeds and then by day for display. Reported scores use individual fits and hourly counts. One historical season cannot establish operational forecast quality.

## Regression and reference network

A constant baseline predicts the mean of the current training rows, including within each fold. The seven feature-based regression models use the [same split and score functions](../src/study.py). Ridge uses α=1. Lasso and Elastic Net use α=0.1, with a 0.5 L1 ratio for Elastic Net. Quadratic Ridge expands seven car predictors to 35 terms or eight other predictors to 44 terms before standardization. The log fit uses log1p and expm1. The [half-power Bridge solver](methods.md) uses an unpenalized intercept. Penalty values are specific to each objective.

The [Ridge sensitivity study](../assets/figures/ridge-path.png) uses 13 strengths on five random training folds. Mean coefficient norm falls from 6.34 at α=0.001 to 1.74 at α=1,000. Mean validation RMSE rises from 3.35 to 5.03 MPG across those endpoints. The fixed benchmark keeps α=1. The [earlier regression suite](regression.md) includes symbolic regression, feature screening and additional target transformations.

The reference MLP uses scikit-learn MLPRegressor with 16 tanh units, Adam, a 3,000-iteration cap and library defaults for the other training controls. It fits both standardizers on the outer training partition. The reported RMSE reductions use 100 × (linear RMSE − candidate RMSE) / linear RMSE. The two reference MLP means were 3.002347 and 5.566537 MPG. [Seed-level results](../assets/figures/seed-variation.png) show why single runs are unreliable.

## PyTorch experiment

The [CPU implementation](../src/networks.py) uses float32, PyTorch Linear initialization, one linear output and full-batch MSE on standardized targets. Each run has a 250-epoch budget. At each epoch the model evaluates both losses after the update. A lower validation loss saves an in-memory copy of the weights. Twenty-five consecutive epochs without improvement stop training.

| Label | Hidden widths | Activation | Optimizer | Learning rate |
|---|---|---|---|---:|
| A | 16 | Tanh | Adam | 0.01 |
| B | 32, 16 | Tanh | Adam | 0.01 |
| C | 64, 32, 16 | Tanh | Adam | 0.01 |
| A-relu | 16 | ReLU | Adam | 0.01 |
| A-sgd | 16 | Tanh | SGD without momentum | 0.05 |

The minimum mean validation RMSE across seeds 0–4 selects one configuration per task. Each final fit starts from the same seed and uses its own best validation epoch count, with new scalers on all outer training rows. Validation checkpoints are used for validation scores only. Holdout data never enter the stopping rule. The stored test histories therefore have no validation losses.

On random Auto MPG the 16-unit Adam and SGD settings reached mean validation RMSE of 3.368 and 3.762 MPG. Both used the full epoch budget in every seed. The [curves](../assets/figures/optimization.png) show seed 0 with matched initial weights. Learning rates differ, so this comparison applies to the chosen settings. Width and depth also change together in A, B and C. The [size comparison](../assets/figures/network-size.png) cannot isolate depth alone.

Every task stores configuration, training duration, parameters, train metrics, validation or test metrics and best epochs in networks.csv. History files contain standardized epoch losses. The [random split records](../results/study/random/networks.csv) distinguish validation from full-pool refits. The five seeds quantify initialization variability, not sampling uncertainty or statistical significance.
