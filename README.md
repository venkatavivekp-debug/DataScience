# Regression and Neural Network Generalization

How well do models trained on earlier observations generalize to new data? On Auto MPG, a PyTorch network averaged **2.35 MPG RMSE**, 28.06% lower than linear regression on the same 79 randomly held-out cars. On 85 later-model-year cars, mean RMSE rose to **4.66 MPG** and the advantage narrowed to **16.28%**.

![Auto MPG errors on random and later-year holdouts for six models](assets/figures/auto-splits.png)

## Results

Each row compares the same observations in the target’s original units. PyTorch columns show mean RMSE ± sample standard deviation across five seeds. Lower is better.

| Holdout | Linear | Log1p | Quadratic Ridge | PyTorch |
|---|---:|---:|---:|---:|
| 79 random cars, MPG | 3.273 | 2.774 | 2.743 | 2.354 ± 0.072 |
| 85 cars from 1980–82, MPG | 5.567 | 5.179 | 4.836 | 4.661 ± 0.195 |
| Unseen designs, heating load | 2.507 | 2.744 | 2.991 | 6.232 ± 2.104 |
| Unseen designs, cooling load | 4.193 | 4.295 | 4.849 | 3.155 ± 0.327 |
| Seoul, rentals/hour | 586.48 | 674.98 | 550.25 | 552.22 ± 16.59 |

[All scores](results/study/summary.csv) · [Paired errors](results/study/errors.csv) · [Study design](docs/study.md) · [Reproduction guide](docs/reproduction.md)

### What changes across holdouts?

**Fuel economy.** Training on 1970–79 vehicles and evaluating on 1980–82 vehicles requires extrapolation. Mean fuel economy rose from 21.08 to 31.98 MPG between those groups. Even the training-mean baseline went from 7.18 MPG RMSE on the random split to 12.44 MPG on later cars. Fitting log(1 + MPG) reduced linear regression RMSE by 15.24% and 6.96% respectively.

![Linear and log-target predictions on the random Auto MPG holdout](assets/figures/auto-predictions.png)

**Building energy.** Holding out three of twelve design groups tests whether models transfer to different building shapes. Ridge achieved 2.455 RMSE on heating, well below the network’s 6.232. The network performed better on cooling. The validation set represented only one group, which limited its usefulness for selecting a heating model. Both loads were excluded from the predictors.

![Heating and cooling load errors on unseen building groups](assets/figures/grouped-loads.png)

**Bicycle demand.** Quadratic Ridge and the network had similar errors on the final 73 days in Seoul. Calendar features missed sharp demand declines. This [retrospective comparison](assets/figures/seoul-demand.png) excludes observed weather and operating status.

## Models and optimization

The [scikit-learn benchmarks](src/study.py) include a training-mean baseline, ordinary least squares, Ridge, Lasso, Elastic Net, [Bridge](src/bridge.py), quadratic Ridge and log-target regression. Five folds respect the random, grouped or chronological split. Each fit learns preprocessing from its own training rows.

The [PyTorch pipeline](src/networks.py) compares three network layouts, two activations and two optimizers. Each task uses one inner validation split to select a configuration across seeds 0–4. Each seed then starts fresh on the full training partition for its chosen epoch count. A separate 16-unit scikit-learn MLP provides a fixed reference on Auto MPG.

![Adam and SGD training and validation loss for matched initial weights](assets/figures/optimization.png)

On the random Auto MPG validation split, Adam at 0.01 averaged 3.368 MPG RMSE and SGD at 0.05 averaged 3.762. The [larger networks](assets/figures/network-size.png) differed by only 0.0033 MPG in mean validation RMSE despite a nearly fourfold difference in parameter count.

## Run on CPU

[![Model checks](https://github.com/venkatavivekp-debug/regression-neural-network-analysis/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/venkatavivekp-debug/regression-neural-network-analysis/actions/workflows/tests.yml)

Use Python 3.13 from the repository root. The first run downloads and verifies the relevant [UCI datasets](data/README.md).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m src.reproduce
python -m pytest -q tests
```

The short replay fits two Auto MPG models. Run `python -m src.run --task years` for the temporal study or `python -m src.run` to rebuild the Python experiments, summaries and figures. The [Scala cross-check](scala/Bike.scala) is optional.

[Source](src/) · [Tests](tests/) · [Results](results/) · [Figures](assets/figures/) · [Documentation](docs/)

## Limits and acknowledgments

The random Auto MPG holdout was examined during coursework. Seed variation measures initialization sensitivity on fixed observations. A single evaluation period or a small number of building groups cannot establish performance across future populations.

This project extends collaborative graduate coursework at the University of Georgia. The current neural training pipeline, temporal comparisons and grouped evaluations were developed after the coursework. See [credits](docs/provenance.md) and [earlier regression results](docs/regression.md).

**Maintainer** — Venkata Vivek Panguluri · M.S. Computer Science, University of Georgia

[Portfolio](https://venkatavivekp.com) · [GitHub](https://github.com/venkatavivekp-debug)
