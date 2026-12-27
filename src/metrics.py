"""Original-scale regression scores and CSV output."""

from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score


def scores(y, pred):
    """Compute original-unit errors and R² relative to the evaluation mean."""
    y, pred = np.asarray(y), np.asarray(pred)
    if (
        y.ndim != 1
        or pred.shape != y.shape
        or not np.isfinite(pred).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected aligned finite prediction vectors")
    error = y - pred
    mse = np.mean(error**2)
    return {
        "n": len(y),
        "r2": r2_score(y, pred),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mae": np.mean(abs(error)),
        "sse": error @ error,
    }


def export(table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
