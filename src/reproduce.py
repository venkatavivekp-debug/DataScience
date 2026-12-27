"""Replay the original fixed split. Score inverse predictions in MPG."""

import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from .data import auto
from .metrics import export, scores


def replay():
    """Return scores and predictions from the original 80/20 Auto MPG split."""
    x, y = auto()
    train, test = train_test_split(x.index, test_size=0.2, random_state=42)
    rows = []
    predictions = pd.DataFrame({"row": test, "mpg": y.loc[test].values})
    for name, transform, inverse in [
        ("linear", np.asarray, np.asarray),
        ("log1p", np.log1p, np.expm1),
    ]:
        model = LinearRegression().fit(x.loc[train], transform(y.loc[train]))
        for part, ids in [("train", train), ("holdout", test)]:
            pred = inverse(model.predict(x.loc[ids]))
            record = scores(y.loc[ids], pred)
            if part == "train" and name == "linear":
                n, p = len(ids), x.shape[1]
                record["adjusted_r2"] = 1 - (1 - record["r2"]) * (n - 1) / (n - p - 1)
            if part == "holdout":
                predictions[name] = pred
            rows.append(dict(model=name, split=part, **record))
    return pd.DataFrame(rows), predictions


if __name__ == "__main__":
    rows, predictions = replay()
    out = Path("results/reproduced")
    export(rows, out / "metrics.csv")
    export(predictions, out / "predictions.csv")
    observed = rows.query("split == 'holdout'").set_index("model")
    baseline, log = observed.loc["linear"], observed.loc["log1p"]
    reduction = 100 * (1 - log.rmse / baseline.rmse)
    expected = pd.read_csv("results/historical/auto.csv")
    expected["observed"] = [
        reduction if m == "reduction_pct" else observed.loc[k, m]
        for k, m in zip(expected.model, expected.metric)
    ]
    expected["abs_diff"] = (expected.observed - expected.reported).abs()
    expected["relative_diff_pct"] = 100 * expected.abs_diff / expected.reported.abs()
    export(expected, out / "comparison.csv")
    print(
        platform.python_version(),
        sklearn.__version__,
        expected.to_string(index=False),
        sep="\n",
    )
