from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler

from src.bridge import Bridge
from src.compare import fit_fold, models, split
from src.data import CAR, COUNT, DESIGN, LOADS, auto, bikes, energy
from src.metrics import export, scores
from src.neural_check import first_update, summarize
from src.reproduce import replay


def test_inputs():
    x, y = auto()
    assert list(x) == CAR and y.name == "mpg" and x.shape == (392, 7)
    assert x.isna().sum().sum() == 0 and x.index.equals(y.index)
    design, loads = energy()
    assert list(design) == DESIGN and list(loads) == LOADS
    assert design.shape == (768, 8) and not set(loads).intersection(design)
    calendar, count = bikes()
    assert len(count) == 8760 and count.name == COUNT and COUNT not in calendar
    assert calendar.Hour.iloc[0] == 0 and count.iloc[0] == 254


def test_replay():
    metrics, p = replay()
    assert p.row.is_unique and len(p) == 79
    pd.testing.assert_frame_equal(p, replay()[1])
    obs = metrics.query("split=='holdout'").set_index("model")
    historical = pd.read_csv("results/historical/auto.csv")
    rmse = {m: np.linalg.norm(p.mpg - p[m]) / np.sqrt(len(p)) for m in obs.index}
    for row in historical.itertuples():
        actual = (
            100 * (rmse["linear"] - rmse["log1p"]) / rmse["linear"]
            if row.metric == "reduction_pct"
            else obs.loc[row.model, row.metric]
        )
        assert round(actual, 2 if row.metric == "reduction_pct" else 5) == row.reported


@pytest.mark.parametrize("n,time", [(392, False), (768, False), (8760, True)])
def test_partitions(n, time):
    train, test, folds = split(n, time)
    assert not set(train) & set(test) and len(train) + len(test) == n
    seen = set()
    for a, b in folds:
        assert not set(a) & set(b) and not set(b) & seen
        assert (set(a) | set(b)) <= set(train)
        if time:
            assert max(a) < min(b) < min(test)
        seen.update(b)
    assert len(seen) == (28 * 24 * 5 if time else len(train))


@pytest.mark.parametrize("key", ["box-cox", "yeo-johnson", "sqrt", "log1p"])
def test_transform_and_fresh_state(key):
    x, y = auto()
    x = x.astype(float)
    x.iloc[0, 0] = np.nan
    base = models(True)[key]
    ids = np.arange(200)
    valid = np.arange(200, 250)
    one, pred, _ = fit_fold(base, x, y, ids, valid)
    x.iloc[valid, 0] = 6
    two, _, _ = fit_fold(base, x, y, ids, valid)
    assert one[1] is not two[1] and one[-1].regressor_ is not two[-1].regressor_
    assert one[-1].transformer_ is not two[-1].transformer_
    np.testing.assert_allclose(one[1].mean_, two[1].mean_)
    assert one[0].statistics_[0] == x.iloc[ids, 0].median()
    transform = one[-1].transformer_
    yy = y.iloc[ids].to_numpy()[:, None]
    np.testing.assert_allclose(transform.inverse_transform(transform.transform(yy)), yy)
    assert pred.shape == (50,)
    with pytest.raises(ValueError):
        fit_fold(base, x, y, ids, ids)


def test_metrics_export(tmp_path):
    result = scores([1, 3], [1, 1])
    assert result == {
        "n": 2,
        "r2": -1,
        "mse": 2,
        "sse": 4,
        "rmse": np.sqrt(2),
        "mae": 1,
    }
    with pytest.raises(ValueError):
        scores([1, 2], [[1], [2]])
    dest = tmp_path / "run" / "metrics.csv"
    export(pd.DataFrame([result]), dest)
    assert pd.read_csv(dest).sse[0] == 4


@pytest.mark.parametrize("q", [1, 2])
def test_bridge_reference(q):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(120, 4))
    y = 4 + x @ [1.0, 0.0, 2.0, -1.0]
    z = StandardScaler().fit_transform(x)
    # sklearn Lasso uses half MSE, Ridge uses unnormalized SSE.
    ref = Lasso(alpha=0.05, tol=1e-12) if q == 1 else Ridge(alpha=0.1 * len(x))
    expected = ref.fit(z, y).predict(z)
    np.testing.assert_allclose(
        Bridge(q=q, tol=1e-14).fit(x, y).predict(x), expected, atol=1e-6
    )


def test_bridge_half():
    x, y = auto()
    m = Bridge().fit(x, y)
    assert m.converged_ and max(np.diff(m.loss_)) <= 1e-8
    np.testing.assert_allclose(m.predict(x), Bridge().fit(x, y).predict(x))
    assert m.predict(x).mean() == pytest.approx(y.mean())
    constant = np.ones((10, 2))
    np.testing.assert_allclose(m.fit(constant, np.arange(10)).predict(constant), 4.5)
    with pytest.raises(ValueError):
        Bridge(q=0.9).fit(x, y)


def test_teaching_trace_and_fold_arithmetic():
    p, _a, b, alpha, _beta = first_update()
    np.testing.assert_allclose(p, [0.522736, 0.477264], atol=1e-6)
    np.testing.assert_allclose(b[0], [0.0458287, -0.641489], atol=1e-6)
    np.testing.assert_allclose(alpha, [-0.0745384, -0.0490768, -0.0745384], atol=1e-6)
    # Exercise the arithmetic without distributing the original group measurements.
    folds = pd.DataFrame(
        {
            "dataset": np.repeat(["a", "b", "c"], 5),
            "fold": list(range(1, 6)) * 3,
            "loss": np.arange(15),
            "r2": np.linspace(0, 1, 15),
        }
    )
    reported = pd.DataFrame({"dataset": ["a", "b", "c"], "reported_loss": [1, 8, 12]})
    assert summarize(folds, reported).agrees.tolist() == [False, False, True]
    with pytest.raises(ValueError):
        summarize(folds.iloc[:-1], reported)


@pytest.mark.parametrize("task", ["auto", "bike", "heating", "cooling"])
def test_exported_folds(task):
    root = Path("results/corrected") / task
    pred = pd.read_csv(root / "predictions.csv")
    table = pd.read_csv(root / "metrics.csv")
    summary = pd.read_csv(root / "cv.csv").set_index("model")
    assert (
        summary.selected.sum() == 1
        and summary.rmse_mean.idxmin() == summary.query("selected").index[0]
    )
    for name, g in pred.groupby("model"):
        pool = g[g.fold > 0]
        assert pool.position.is_unique and not set(pool.position) & set(
            g[g.fold == 0].position
        )
        rows = table[table.model == name].set_index("partition")
        assert scores(pool.actual, pool.prediction)["rmse"] == pytest.approx(
            rows.loc["pooled_oof", "rmse"]
        )
        per_fold = [
            scores(b.actual, b.prediction)["rmse"] for _, b in pool.groupby("fold")
        ]
        assert summary.loc[name, "rmse_mean"] == pytest.approx(np.mean(per_fold))
        assert summary.loc[name, "rmse_sd"] == pytest.approx(np.std(per_fold, ddof=1))


def test_boxcox_invalid_extrapolation_fails_closed():
    x, y = auto()
    x.iloc[200:250, 0] = 100000
    with pytest.raises(ValueError, match="finite prediction"):
        fit_fold(models(True)["box-cox"], x, y, np.arange(200), np.arange(200, 250))


def test_holdout_exports_match_predictions():
    """Check all holdout scores and keep row order identical across models."""
    for task in ("auto", "heating", "cooling", "bike"):
        folder = Path("results/corrected") / task
        table = (
            pd.read_csv(folder / "metrics.csv")
            .query("partition == 'holdout'")
            .set_index("model")
        )
        holdout = pd.read_csv(folder / "predictions.csv").query("fold == 0")
        reference = holdout.query("model == 'linear'")[
            ["position", "actual"]
        ].to_numpy()
        assert set(table.index) == set(holdout.model)
        for model, rows in holdout.groupby("model"):
            np.testing.assert_array_equal(
                rows[["position", "actual"]].to_numpy(), reference
            )
            for key, value in scores(rows.actual, rows.prediction).items():
                assert table.loc[model, key] == pytest.approx(value)


def test_bridge_trace_matches_stopping_rule():
    trace = pd.read_csv("results/corrected/auto/bridge.csv")
    assert trace.converged.all()
    np.testing.assert_array_equal(trace.iteration, np.arange(len(trace)))
    improvement = -np.diff(trace.objective)
    assert (improvement[:-1] > Bridge().tol).all()
    assert 0 <= improvement[-1] <= Bridge().tol


def test_reject_nonfinite_target():
    with pytest.raises(ValueError, match="finite"):
        scores([1, np.nan], [1, 2])
