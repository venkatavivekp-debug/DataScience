"""Shared evaluation partitions and regression benchmarks."""

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .compare import fit_fold, models, split
from .data import CAR, COUNT, DESIGN, auto, bikes, energy
from .metrics import export

OUT = Path("results/study")
SEEDS = range(5)
TASKS = ("random", "years", "heating", "cooling", "bike")


@dataclass
class Task:
    name: str
    x: pd.DataFrame
    y: pd.Series
    pool: np.ndarray
    test: np.ndarray
    folds: list

    def __post_init__(self):
        if (
            not self.x.index.equals(self.y.index)
            or self.y.name in self.x
            or self.y.isna().any()
        ):
            raise ValueError(
                "Expected aligned predictors and a separate complete target"
            )
        if not np.array_equal(
            np.sort(np.r_[self.pool, self.test]), np.arange(len(self.y))
        ):
            raise ValueError("Outer partitions must cover every row exactly once")
        for train, valid in self.folds:
            if (
                np.intersect1d(train, valid).size
                or not np.isin(np.r_[train, valid], self.pool).all()
            ):
                raise ValueError("Invalid inner validation split")


def task(name: str) -> Task:
    """Construct outer and inner row positions for one evaluation protocol."""
    if name in ("random", "years"):
        x, y = auto()
        if list(x) != CAR or x.shape != (392, 7):
            raise ValueError("Expected seven predictors for 392 cars")
        if name == "random":
            return Task(name, x, y, *split(len(y), False))
        years = x.model_year.to_numpy()
        pool, test = np.flatnonzero(years < 80), np.flatnonzero(years >= 80)
        folds = [
            (np.flatnonzero(years < yr), np.flatnonzero(years == yr))
            for yr in range(75, 80)
        ]
    elif name in ("heating", "cooling"):
        x, loads = energy()
        if list(x) != DESIGN or x.shape != (768, 8):
            raise ValueError("Expected eight building design attributes")
        y = loads[name]
        groups = x.compactness
        pool, test = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
                x, groups=groups
            )
        )
        folds = [
            (pool[a], pool[b])
            for a, b in GroupKFold(5).split(pool, groups=groups.iloc[pool])
        ]
    elif name == "bike":
        x, y = bikes()
        if y.name != COUNT:
            raise ValueError("Expected hourly rental count")
        return Task(name, x, y, *split(len(y), True))
    else:
        raise ValueError(f"Unknown study: {name}")
    return Task(name, x, y, pool, test, folds)


def prediction_rows(t, model, seed, pred):
    """Pair fitted values with the original holdout positions and signed errors."""
    actual = t.y.iloc[t.test].to_numpy()
    return pd.DataFrame(
        {
            "task": t.name,
            "model": model,
            "seed": seed,
            "position": t.test,
            "actual": actual,
            "prediction": pred,
            "error": actual - pred,
        }
    )


def reference(seed):
    """Return a fixed tanh MLP with independent feature and response scalers."""
    net = MLPRegressor(
        hidden_layer_sizes=(16,),
        activation="tanh",
        solver="adam",
        max_iter=3000,
        random_state=seed,
    )
    return make_pipeline(
        StandardScaler(),
        TransformedTargetRegressor(regressor=net, transformer=StandardScaler()),
    )


def candidates():
    """Build the constant baseline and seven feature-based estimators."""
    base = models(True)
    result = {k: base[k] for k in ("linear", "ridge", "log1p", "lasso", "bridge")}
    result["mean"] = make_pipeline(DummyRegressor(strategy="mean"))
    result["elastic"] = make_pipeline(
        StandardScaler(), ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)
    )
    result["quadratic"] = make_pipeline(
        PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge(alpha=1)
    )
    return result


def regression(t):
    """Export fold metrics and matched holdout predictions for one task."""
    table, folds, predictions = [], [], []
    for key, base in candidates().items():
        for fold, (a, b) in enumerate(t.folds, 1):
            _, _, metrics = fit_fold(base, t.x, t.y, a, b)
            folds.append(dict(model=key, fold=fold, n_train=len(a), **metrics))
        fitted, pred, metrics = fit_fold(base, t.x, t.y, t.pool, t.test)
        cv = [row["rmse"] for row in folds if row["model"] == key]
        table.append(
            dict(
                model=key,
                seed=-1,
                n_train=len(t.pool),
                features=0 if key == "mean" else fitted[-1].n_features_in_,
                cv_mean=np.mean(cv),
                cv_sd=np.std(cv, ddof=1),
                **metrics,
            )
        )
        predictions.append(prediction_rows(t, key, -1, pred))
    if t.name in ("random", "years"):
        for seed in SEEDS:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ConvergenceWarning)
                fitted, pred, metrics = fit_fold(
                    reference(seed), t.x, t.y, t.pool, t.test
                )
            table.append(
                dict(
                    model="sklearn",
                    seed=seed,
                    n_train=len(t.pool),
                    features=t.x.shape[1],
                    iterations=fitted[-1].regressor_.n_iter_,
                    warnings=" | ".join(str(w.message) for w in captured),
                    **metrics,
                )
            )
            predictions.append(prediction_rows(t, "sklearn", seed, pred))
    path = OUT / t.name
    export(pd.DataFrame(table), path / "regression.csv")
    export(pd.DataFrame(folds), path / "folds.csv")
    export(pd.concat(predictions), path / "regression_predictions.csv")


def sensitivity():
    """Measure coefficient shrinkage across five training folds for each Ridge penalty."""
    t = task("random")
    rows = []
    for alpha in np.logspace(-3, 3, 13):
        for fold, (train, valid) in enumerate(t.folds, 1):
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            fit, _, metrics = fit_fold(model, t.x, t.y, train, valid)
            rows.append(
                dict(
                    alpha=alpha,
                    fold=fold,
                    norm=np.linalg.norm(fit[-1].coef_),
                    **metrics,
                )
            )
    export(pd.DataFrame(rows), OUT / "ridge.csv")


if __name__ == "__main__":
    for name in TASKS:
        regression(task(name))
    sensitivity()
