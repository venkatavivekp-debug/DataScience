"""Summarize matched predictions without averaging predictions across seeds."""

import numpy as np
import pandas as pd

from .metrics import export
from .study import OUT, SEEDS, TASKS


def predictions(name):
    """Read the two prediction exports for one task."""
    directory = OUT / name
    return pd.concat(
        [
            pd.read_csv(directory / f"{kind}_predictions.csv")
            for kind in ("regression", "network")
        ]
    )


def summarize():
    """Aggregate scores per fit and compare paired absolute errors to ordinary regression."""
    rows = []
    errors = []
    for name in TASKS:
        directory = OUT / name
        neural = (
            pd.read_csv(directory / "networks.csv")
            .query("phase=='test'")
            .assign(model="torch")
        )
        regression = pd.read_csv(directory / "regression.csv")
        baseline = regression.query("model=='linear'").rmse.item()
        for label, group in pd.concat([neural, regression]).groupby("model"):
            expected = list(SEEDS) if label in ("sklearn", "torch") else [-1]
            if sorted(group.seed) != expected or group.n.nunique() != 1:
                raise ValueError(
                    f"Inconsistent seeds or sample sizes for {name}/{label}"
                )
            row = {
                "task": name,
                "model": label,
                "runs": len(group),
                "n": group.n.iloc[0],
            }
            for metric in ("rmse", "mae", "mse", "r2"):
                row[metric] = group[metric].mean()
                row[metric + "_sd"] = group[metric].std(ddof=1)
            row["reduction_pct"] = 100 * (1 - row["rmse"] / baseline)
            rows.append(row)
        frame = predictions(name)
        ref = frame.query("model=='linear'").set_index("position")
        for (label, seed), g in frame.groupby(["model", "seed"]):
            if not np.array_equal(g.position, ref.index) or not np.array_equal(
                g.actual, ref.actual
            ):
                raise ValueError(f"Unmatched evaluation rows for {name}/{label}/{seed}")
            absolute = g.error.abs().to_numpy()
            errors.append(
                {
                    "task": name,
                    "model": label,
                    "seed": seed,
                    "bias": g.error.mean(),
                    "median_absolute": np.median(absolute),
                    "p90_absolute": np.quantile(absolute, 0.9),
                    "mae_delta": np.mean(absolute - ref.error.abs().to_numpy()),
                }
            )
    export(pd.DataFrame(rows), OUT / "summary.csv")
    export(pd.DataFrame(errors), OUT / "errors.csv")


if __name__ == "__main__":
    summarize()
