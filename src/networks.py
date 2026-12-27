"""CPU neural regression with validation checkpoints and fixed-epoch refits."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .metrics import export, scores
from .study import OUT, SEEDS, TASKS, prediction_rows, task


@dataclass(frozen=True)
class Config:
    widths: tuple = (16,)
    activation: str = "tanh"
    optimizer: str = "adam"
    lr: float = 0.01
    epochs: int = 250
    patience: int = 25

    def __post_init__(self):
        if not self.widths or any(type(w) is not int or w <= 0 for w in self.widths):
            raise ValueError("Hidden widths must be positive integers")
        if self.activation not in ("tanh", "relu") or self.optimizer not in (
            "sgd",
            "adam",
        ):
            raise ValueError("Choose tanh or relu and adam or sgd")
        if (
            not np.isfinite(self.lr)
            or self.lr <= 0
            or any(type(n) is not int or n < 1 for n in (self.epochs, self.patience))
        ):
            raise ValueError("Learning rate, epochs and patience must be positive")


CONFIGS = {
    "A": Config(),
    "B": Config((32, 16)),
    "C": Config((64, 32, 16)),
    "A-relu": Config(activation="relu"),
    "A-sgd": Config(optimizer="sgd", lr=0.05),
}


def initialize(inputs, config, seed):
    """Initialize a fresh CPU network and optimizer from a fixed seed."""
    torch.manual_seed(seed)
    layers = []
    activation = nn.Tanh if config.activation == "tanh" else nn.ReLU
    for width in config.widths:
        layers.extend([nn.Linear(inputs, width), activation()])
        inputs = width
    net = nn.Sequential(*layers, nn.Linear(inputs, 1))
    solver = torch.optim.Adam if config.optimizer == "adam" else torch.optim.SGD
    return net, solver(net.parameters(), lr=config.lr)


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32)


@dataclass
class Fitted:
    net: nn.Module
    features: StandardScaler
    target: StandardScaler
    history: list
    best: int
    seconds: float

    @torch.no_grad()
    def predict(self, x):
        self.net.eval()
        values = self.net(tensor(self.features.transform(x))).numpy()
        return self.target.inverse_transform(values.astype(float)).ravel()


def fit(x, y, config, seed, validation=None, steps=None):
    """Fit a fresh model. A refit receives only the epoch budget, never validation weights."""
    if (validation is None) == (steps is None) or (
        steps is not None and not 1 <= steps <= config.epochs
    ):
        raise ValueError("Supply a validation set or a fixed positive epoch budget")
    if np.asarray(y).ndim != 1 or len(x) != len(y) or not len(y):
        raise ValueError("Expected one response per training row")
    if validation is not None:
        vx, vy = validation
        if np.asarray(vy).ndim != 1 or len(vx) != len(vy) or not len(vy):
            raise ValueError("Expected one response per validation row")
    start = perf_counter()
    features, target = StandardScaler(), StandardScaler()
    X = tensor(features.fit_transform(x))
    Y = tensor(target.fit_transform(np.asarray(y)[:, None]))
    if validation is not None:
        V = tensor(features.transform(vx))
        W = tensor(target.transform(np.asarray(vy)[:, None]))
    net, optimizer = initialize(X.shape[1], config, seed)
    loss = nn.MSELoss()
    history = []
    minimum = np.inf
    checkpoint = None
    best = 0
    for epoch in range(1, (steps or config.epochs) + 1):
        net.train()
        optimizer.zero_grad()
        loss(net(X), Y).backward()
        optimizer.step()
        net.eval()
        with torch.no_grad():
            train_loss = loss(net(X), Y).item()
            val_loss = loss(net(V), W).item() if validation is not None else None
        if not np.isfinite(train_loss) or (
            val_loss is not None and not np.isfinite(val_loss)
        ):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, seed {seed}")
        history.append((epoch, train_loss, val_loss))
        if val_loss is not None:
            if val_loss < minimum:
                best, minimum, checkpoint = epoch, val_loss, deepcopy(net.state_dict())
            if epoch - best >= config.patience:
                break
    if checkpoint is not None:
        net.load_state_dict(checkpoint)
    return Fitted(net, features, target, history, best or steps, perf_counter() - start)


def run(t):
    """Select one configuration across seeds, then refit without validation weights."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, valid = t.folds[-1]
    records, history, predictions = [], [], []

    def record(model, label, seed, phase, fit_ids, eval_ids):
        config = CONFIGS[label]
        meta = {"label": label, "seed": seed, "phase": phase}
        row = dict(
            **meta,
            **asdict(config),
            n_train=len(fit_ids),
            features=t.x.shape[1],
            parameters=sum(p.numel() for p in model.net.parameters()),
            seconds=model.seconds,
            best_epoch=model.best,
            epochs_run=len(model.history),
            batch=len(fit_ids),
        )
        for epoch, training, validation in model.history:
            history.append(
                dict(**meta, epoch=epoch, train_mse=training, validation_mse=validation)
            )
        row.update(
            {
                "train_" + key: value
                for key, value in scores(
                    t.y.iloc[fit_ids], model.predict(t.x.iloc[fit_ids])
                ).items()
            }
        )
        pred = model.predict(t.x.iloc[eval_ids])
        records.append(dict(**row, **scores(t.y.iloc[eval_ids], pred)))
        return pred

    for label, config in CONFIGS.items():
        for seed in SEEDS:
            model = fit(
                t.x.iloc[train],
                t.y.iloc[train],
                config,
                seed,
                (t.x.iloc[valid], t.y.iloc[valid]),
            )
            record(model, label, seed, "validation", train, valid)
    validation = pd.DataFrame(records)
    winner = validation.groupby("label").rmse.mean().idxmin()
    for row in validation[validation.label == winner].itertuples():
        refit = fit(
            t.x.iloc[t.pool],
            t.y.iloc[t.pool],
            CONFIGS[winner],
            row.seed,
            steps=row.best_epoch,
        )
        pred = record(refit, winner, row.seed, "test", t.pool, t.test)
        predictions.append(prediction_rows(t, "torch", row.seed, pred))
    path = OUT / t.name
    export(pd.DataFrame(records), path / "networks.csv")
    export(pd.DataFrame(history), path / "history.csv")
    export(pd.concat(predictions), path / "network_predictions.csv")
    print(
        t.name,
        winner,
        np.mean([r["rmse"] for r in records if r["phase"] == "test"]),
        flush=True,
    )


if __name__ == "__main__":
    for name in TASKS:
        run(task(name))
