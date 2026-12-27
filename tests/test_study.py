from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from src.metrics import scores
from src.networks import CONFIGS, Config, fit, initialize
from src.study import OUT, SEEDS, TASKS, task
from src.summary import predictions


@pytest.mark.parametrize("label", CONFIGS)
def test_architecture_and_initialization(label):
    config = CONFIGS[label]
    net, opt = initialize(7, config, 2)
    other, _ = initialize(7, config, 2)
    assert net(torch.zeros((3, 7))).shape == (3, 1)
    assert [
        layer.out_features for layer in net if isinstance(layer, torch.nn.Linear)
    ] == [*config.widths, 1]
    assert isinstance(net[-1], torch.nn.Linear)
    assert isinstance(
        net[1], torch.nn.Tanh if config.activation == "tanh" else torch.nn.ReLU
    )
    assert isinstance(
        opt, torch.optim.Adam if config.optimizer == "adam" else torch.optim.SGD
    )
    assert opt.param_groups[0]["lr"] == config.lr
    assert all(
        a is not b and torch.equal(a, b)
        for a, b in zip(net.parameters(), other.parameters())
    )
    assert not torch.equal(net[0].weight, initialize(7, config, 3)[0][0].weight)


@pytest.mark.parametrize(
    "bad",
    [
        {"widths": (0,)},
        {"lr": -1},
        {"activation": "softmax"},
        {"optimizer": "none"},
        {"patience": 0},
    ],
)
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        Config(**bad)


def test_training_checkpoint_and_scaling():
    x = np.arange(24.0).reshape(12, 2)
    y = 100 + np.arange(12.0)
    config = Config(epochs=12, patience=2, lr=1e-20)
    model = fit(x, y, config, 1, (x + 500, y + 200))
    assert model.best == 1 and len(model.history) == 3
    np.testing.assert_allclose(model.features.mean_, x.mean(0))
    assert model.target.mean_[0] == y.mean()
    np.testing.assert_allclose(
        model.target.inverse_transform(model.target.transform(y[:, None])).ravel(), y
    )
    assert model.predict(x).shape == (len(y),)
    refit = fit(x, y, config, 1, steps=1)
    np.testing.assert_array_equal(model.predict(x), refit.predict(x))
    a = fit(x, y, Config(), 2, steps=8)
    b = fit(x, y, Config(), 2, steps=8)
    assert a.history[-1][1] < a.history[0][1]
    np.testing.assert_array_equal(a.predict(x), b.predict(x))
    with pytest.raises(ValueError):
        fit(x, y, Config(), 0)


def test_years_and_building_groups():
    cars = task("years")
    assert len(cars.test) == 85
    assert cars.x.iloc[cars.pool].model_year.max() == 79
    assert cars.x.iloc[cars.test].model_year.min() == 80
    for name in ("years", "bike", "heating", "cooling"):
        t = task(name)
        for a, b in [*t.folds, (t.pool, t.test)]:
            assert not set(a) & set(b)
            if name == "years":
                assert t.x.iloc[a].model_year.max() < t.x.iloc[b].model_year.min()
            elif name == "bike":
                assert max(a) < min(b)
            else:
                assert not set(t.x.iloc[a].compactness) & set(t.x.iloc[b].compactness)
                assert not {"heating", "cooling"}.intersection(t.x)
    with pytest.raises(ValueError):
        replace(cars, test=cars.pool)
    with pytest.raises(ValueError):
        replace(cars, x=cars.x.assign(mpg=cars.y))


@pytest.mark.parametrize("name", TASKS)
def test_selection_and_export(name):
    t = task(name)
    folder = OUT / name
    runs = pd.read_csv(folder / "networks.csv")
    val = runs.query("phase=='validation'")
    final = runs.query("phase=='test'")
    assert len(val) == len(SEEDS) * len(CONFIGS)
    best = val.groupby("label").rmse.mean().idxmin()
    assert set(final.label) == {best}
    assert sorted(final.seed) == list(SEEDS)
    assert final.epochs_run.tolist() == val[val.label == best].best_epoch.tolist()
    history = pd.read_csv(folder / "history.csv")
    for row in val.itertuples():
        h = history[
            (history.phase == "validation")
            & (history.seed == row.seed)
            & (history.label == row.label)
        ]
        assert h.validation_mse.idxmin() == h.index[row.best_epoch - 1]
        assert len(h) == row.epochs_run
    summary = pd.read_csv(OUT / "summary.csv")
    for model, frame in predictions(name).groupby("model"):
        results = []
        for _, fit_rows in frame.groupby("seed"):
            np.testing.assert_array_equal(fit_rows.position, t.test)
            np.testing.assert_allclose(fit_rows.actual, t.y.iloc[t.test])
            results.append(scores(fit_rows.actual, fit_rows.prediction))
        expected = summary[(summary.task == name) & (summary.model == model)].iloc[0]
        for key in ["rmse", "r2", "mae", "mse"]:
            assert np.mean([row[key] for row in results]) == pytest.approx(
                expected[key]
            )
        if len(results) > 1:
            assert np.std([row["rmse"] for row in results], ddof=1) == pytest.approx(
                expected.rmse_sd
            )


@pytest.mark.parametrize("name", TASKS)
def test_train_mean_baseline(name):
    t = task(name)
    constant = predictions(name).query("model=='mean'")
    assert len(constant) == len(t.test)
    np.testing.assert_allclose(constant.prediction, t.y.iloc[t.pool].mean(), rtol=1e-12)


def test_restores_nonfinal_checkpoint():
    x = np.arange(20.0).reshape(10, 2)
    y = np.arange(10.0)
    config = Config(epochs=40, patience=5)
    fitted = fit(x, y, config, 0, (x, y[::-1].copy()))
    assert fitted.best < len(fitted.history)
    expected = fit(x, y, config, 0, steps=fitted.best)
    np.testing.assert_array_equal(fitted.predict(x), expected.predict(x))


def test_reject_broadcasting():
    with pytest.raises(ValueError, match="one response"):
        fit(np.ones((8, 2)), np.ones(1), Config(), 0, steps=1)
