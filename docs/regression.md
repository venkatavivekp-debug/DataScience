# Regression experiments

The [Auto MPG replay](../src/reproduce.py) follows the split and response transformations documented in the regression report (pp. 22 and 27). The [comparison table](../results/reproduced/comparison.csv) shows differences from the published precision.

The [extended comparison](../src/compare.py) evaluates ordinary regression, Ridge, Lasso, Bridge, symbolic regression, a three-feature screen and four transformations. Box–Cox is omitted for hourly rentals because zero counts are valid. The screen fits within each training fold. Historical feature-selection scores were fitted values and are excluded from this ranking.

[Run the experiments](./reproduction.md) · [Model definitions](./methods.md) · [Source history](./provenance.md)

## Reproduction and corrections

The original Auto MPG split uses 313 training cars and 79 held-out cars after removing six incomplete records. The building and rental rows below use earlier protocols. The building split samples rows at random, and the rental model uses a three-feature screen.

| Task | Model | Holdout RMSE | Holdout R² | Evidence |
|---|---|---:|---:|---|
| Auto MPG | Linear | 3.27275 MPG | 0.79015 | Reproduced |
| Auto MPG | Log1p | 2.77406 MPG | 0.84923 | Reproduced |
| Heating load | Square root | 2.97328 load units | 0.91519 | Corrected |
| Cooling load | Square root | 3.15306 load units | 0.89270 | Corrected |
| Seoul rentals | Three calendar features | 612.06 rentals/hour | 0.00414 | Corrected |

![Original-scale errors for four transformations and linear regression](../assets/figures/auto-transformations.png)

[Predictions](../assets/figures/auto-predictions.png) · [Residuals](../assets/figures/auto-residuals.png) · [Leakage analysis](../assets/figures/energy-leakage.png) · [Earlier regression methods](methods.md)
