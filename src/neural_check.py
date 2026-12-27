"""Independent numerical checks for gradient updates and five-fold summaries."""

import numpy as np


def first_update():
    """Check the first incremental gradient step in John Miller’s simpleNN7 example."""
    x = np.array([0.1, 0.1])
    y = np.array([0.5, 0.25])
    a = np.array([[0.2, 0.3, 0.2], [-0.1, -0.2, -0.1]])
    b = np.array([[0.1, -0.1], [0.2, -0.2], [0.1, -0.1]])
    alpha = np.full(3, -0.1)
    beta = np.array([-0.1, 0.1])
    z = 1 / (1 + np.exp(-(x @ a + alpha)))
    p = 1 / (1 + np.exp(-(z @ b + beta)))
    d1 = (p - y) * p * (1 - p)
    d0 = (b @ d1) * z * (1 - z)
    return (
        p,
        a - 20 * np.outer(x, d0),
        b - 20 * np.outer(z, d1),
        alpha - 20 * d0,
        beta - 20 * d1,
    )


def summarize(folds, reported):
    """Check reported loss means against complete sets of fold measurements."""
    if (
        set(folds.dataset) != set(reported.dataset)
        or reported.dataset.duplicated().any()
    ):
        raise ValueError("Expected matching datasets and one reported mean per dataset")
    if (
        not folds.groupby("dataset")
        .fold.apply(lambda s: sorted(s) == [1, 2, 3, 4, 5])
        .all()
    ):
        raise ValueError("Expected five distinct folds")
    stats = folds.groupby("dataset").agg(
        mean_loss=("loss", "mean"),
        sd_loss=("loss", "std"),
        mean_r2=("r2", "mean"),
        sd_r2=("r2", "std"),
    )
    table = reported.join(stats, on="dataset")
    table["agrees"] = np.isclose(table.mean_loss, table.reported_loss)
    return table
