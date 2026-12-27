"""Corrected comparisons. Selection uses training folds only."""

from pathlib import Path

import numpy as np
import pandas as pd
from gplearn.genetic import SymbolicRegressor
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

from .bridge import Bridge
from .data import auto, bikes, energy
from .metrics import export, scores

OUT = Path("results/corrected")


def models(positive: bool):
    """Box–Cox is available only for tasks with strictly positive responses."""
    registry = {
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=1),
        "lasso": Lasso(alpha=0.1, max_iter=10000),
        "bridge": Bridge(),
        "top3": make_pipeline(SelectKBest(f_regression, k=3), LinearRegression()),
        "log1p": TransformedTargetRegressor(
            regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1
        ),
        "sqrt": TransformedTargetRegressor(
            regressor=LinearRegression(), func=np.sqrt, inverse_func=np.square
        ),
        "symbolic": SymbolicRegressor(
            population_size=150,
            generations=5,
            random_state=42,
            tournament_size=20,
            max_samples=0.9,
            parsimony_coefficient=0.01,
            p_crossover=0.7,
            p_subtree_mutation=0.1,
            p_hoist_mutation=0.05,
            p_point_mutation=0.1,
            metric="mse",
        ),
    }
    for method in (["box-cox"] if positive else []) + ["yeo-johnson"]:
        registry[method] = TransformedTargetRegressor(
            regressor=LinearRegression(),
            transformer=PowerTransformer(method=method, standardize=False),
        )
    return {
        key: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), estimator
        )
        for key, estimator in registry.items()
    }


def split(n: int, temporal: bool):
    """Return integer row positions for the outer split and inner folds."""
    ids = np.arange(n)
    if temporal:
        # Reserve the last 73 complete days. Five expanding windows of 28 days.
        train, test = ids[: -73 * 24], ids[-73 * 24 :]
        cv = TimeSeriesSplit(n_splits=5, test_size=28 * 24)
    else:
        train, test = train_test_split(ids, test_size=0.2, random_state=42)
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
    return train, test, [(train[a], train[b]) for a, b in cv.split(train)]


def fit_fold(base, x, y, train, valid):
    """Clone the entire pipeline so preprocessing and model state stay within one fold."""
    if np.intersect1d(train, valid).size:
        raise ValueError("Training and evaluation rows overlap")
    model = clone(base).fit(x.iloc[train], y.iloc[train])
    pred = model.predict(x.iloc[valid])
    return model, pred, scores(y.iloc[valid], pred)


def compare(task, x, y):
    train, test, folds = split(len(y), task == "bike")
    if task == "bike":
        export(pd.concat([y, x], axis=1), Path("data/prepared/bike.csv"))
    candidates = models(task != "bike")
    records, predictions, summaries = [], [], []
    for name, base in candidates.items():
        oof, truth, rows = [], [], []
        for k, (a, b) in enumerate(folds, 1):
            _, pred, metrics = fit_fold(base, x, y, a, b)
            rows.append(metrics)
            records.append(dict(model=name, partition=f"fold{k}", **metrics))
            oof.extend(pred)
            truth.extend(y.iloc[b])
            predictions.extend((name, k, i, y.iloc[i], v) for i, v in zip(b, pred))
        frame = pd.DataFrame(rows).drop(columns="n")
        summaries.append(
            dict(
                model=name,
                **frame.mean().add_suffix("_mean"),
                **frame.std(ddof=1).add_suffix("_sd"),
            )
        )
        records.append(dict(model=name, partition="pooled_oof", **scores(truth, oof)))
    summary = pd.DataFrame(summaries).sort_values("rmse_mean")
    winner = summary.iloc[0].model
    # Freeze the choice before collecting holdout diagnostics for every candidate.
    for name, base in candidates.items():
        fitted, pred, metrics = fit_fold(base, x, y, train, test)
        records.append(dict(model=name, partition="holdout", **metrics))
        records.append(
            dict(
                model=name,
                partition="train",
                **scores(y.iloc[train], fitted.predict(x.iloc[train])),
            )
        )
        predictions.extend((name, 0, i, y.iloc[i], v) for i, v in zip(test, pred))
        if name == "bridge":
            reg = fitted[-1]
            traces = pd.DataFrame(
                {
                    "iteration": range(len(reg.loss_)),
                    "objective": reg.loss_,
                    "converged": reg.converged_,
                }
            )
    path = OUT / task
    export(pd.DataFrame(records), path / "metrics.csv")
    export(summary.assign(selected=summary.model == winner), path / "cv.csv")
    export(
        pd.DataFrame(
            predictions, columns=["model", "fold", "position", "actual", "prediction"]
        ),
        path / "predictions.csv",
    )
    export(traces, path / "bridge.csv")
    result = next(
        r for r in records if r["model"] == winner and r["partition"] == "holdout"
    )
    print(f"{task} ({winner}) holdout RMSE {result['rmse']:.5f}, R² {result['r2']:.5f}")


def main():
    compare("auto", *auto())
    design, loads = energy()
    for target in loads:
        compare(target, design, loads[target])
    compare("bike", *bikes())


if __name__ == "__main__":
    main()
