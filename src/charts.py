"""Plot the study from saved scores, predictions and epoch histories."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .figures import BLUE, INK, TEAL, panels, save
from .study import OUT
from .summary import predictions


def comparison():
    data = pd.read_csv(OUT / "summary.csv")
    fig, (ax,) = panels(
        "Auto MPG across two evaluation designs",
        "RMSE in MPG · Neural points show five-seed means with one sample SD.",
        height=5.5,
    )
    names = ["linear", "ridge", "log1p", "quadratic", "sklearn", "torch"]
    fig.subplots_adjust(left=0.24, bottom=0.16, top=0.70)
    for key, label, offset, color, marker in [
        ("random", "Random · 79 cars", -0.14, BLUE, "o"),
        ("years", "1980–82 · 85 cars", 0.14, TEAL, "s"),
    ]:
        values = data[data.task == key].set_index("model").loc[names]
        ax.errorbar(
            values.rmse,
            np.arange(len(names)) + offset,
            xerr=values.rmse_sd.fillna(0),
            fmt=marker,
            color=color,
            label=label,
            capsize=4,
        )
    ax.set(
        yticks=range(6),
        yticklabels=[
            "Linear",
            "Ridge",
            "Log1p",
            "Quadratic Ridge",
            "Reference MLP",
            "PyTorch MLP",
        ],
        xlabel="Holdout RMSE (MPG)",
        xlim=(1.9, 6.1),
    )
    ax.invert_yaxis()
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncol=2,
        frameon=False,
        borderaxespad=0,
    )
    save(fig, "auto-splits")
    fig, axes = panels(
        "Variation across initializations",
        "Auto MPG · Each point is a separate fit on the same rows within a panel.",
        2,
        5.2,
    )
    for ax, key, title in zip(
        axes, ["random", "years"], ["Random split", "Later model years"]
    ):
        folder = OUT / key
        for file, query, marker, c, label in [
            ("regression", "model=='sklearn'", "s", BLUE, "Reference"),
            ("networks", "phase=='test'", "o", TEAL, "PyTorch"),
        ]:
            table = pd.read_csv(folder / f"{file}.csv").query(query)
            ax.scatter(
                table.seed, table.rmse, label=label, color=c, marker=marker, s=55
            )
        ax.set(xticks=range(5), title=title, xlabel="Seed", ylabel="RMSE (MPG)")
    fig.subplots_adjust(bottom=0.25)
    fig.legend(
        *axes[1].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    save(fig, "seed-variation")


def optimization():
    fig, axes = panels(
        "Optimization on the Auto MPG training split",
        "16 tanh units · Identical initial weights for seed 0 · Loss on standardized targets",
        2,
        5.5,
    )
    df = pd.read_csv(OUT / "random/history.csv").query(
        "phase=='validation' and seed==0"
    )
    for ax, key, title in zip(axes, ["A", "A-sgd"], ["Adam · 0.01", "SGD · 0.05"]):
        d = df[df.label == key]
        ax.plot(d.epoch, d.train_mse, label="Training", color=BLUE)
        ax.plot(d.epoch, d.validation_mse, label="Validation", color=TEAL, ls="--")
        ax.set(
            yscale="log",
            ylim=(0.05, 2),
            xlabel="Epoch",
            title=title,
            ylabel="MSE (log scale)",
        )
    axes[1].legend(frameon=False)
    save(fig, "optimization")
    fig, (ax,) = panels(
        "Network size and validation error",
        "Auto MPG · Random split · Tanh and Adam · Mean and sample SD across five seeds",
        height=5.4,
    )
    fig.subplots_adjust(bottom=0.21)
    d = pd.read_csv(OUT / "random/networks.csv").query(
        "phase=='validation' and label in ['A','B','C']"
    )
    for field, offset, c, marker, label in [
        ("train_rmse", -0.05, BLUE, "s", "Training"),
        ("rmse", 0.05, TEAL, "o", "Validation"),
    ]:
        g = d.groupby("label")[field]
        ax.errorbar(
            np.arange(3) + offset,
            g.mean(),
            yerr=g.std(),
            fmt=marker,
            color=c,
            capsize=5,
            label=label,
        )
    ax.set(
        xticks=range(3),
        xticklabels=[
            "16\n145 parameters",
            "32 → 16\n801 parameters",
            "64 → 32 → 16\n3,137 parameters",
        ],
        ylabel="RMSE (MPG)",
        xlim=(-0.4, 2.4),
    )
    ax.legend(loc="center", ncol=2, frameon=False)
    save(fig, "network-size")
    d = pd.read_csv(OUT / "ridge.csv").groupby("alpha")
    fig, axes = panels(
        "Ridge penalty and predictive error",
        "Auto MPG · Training-fold means across five splits · Standardized predictors",
        2,
        5.1,
    )
    for ax, key, label, color in zip(
        axes,
        ["norm", "rmse"],
        ["Slope vector L2 norm", "Validation RMSE (MPG)"],
        [BLUE, TEAL],
    ):
        v = d[key].mean()
        ax.semilogx(v.index, v, "o-", color=color, ms=5)
        ax.set(xlabel="Ridge α (log scale)", ylabel=label)
    save(fig, "ridge-path")


def domains():
    fig, (ax,) = panels(
        "When the other building load is a predictor",
        "Linear regression · Historical and corrected random splits · Energy Efficiency",
        height=4.9,
    )
    fig.subplots_adjust(left=0.16, top=0.68)
    old = pd.read_csv(OUT / "energy_report.csv")
    for i, row in enumerate(old.itertuples()):
        now = (
            pd.read_csv(OUT.parent / "corrected" / row.target / "metrics.csv")
            .query("partition=='holdout' and model=='linear'")
            .r2.item()
        )
        ax.plot([now, row.r2], [i, i], color="#9ab0bf")
        for value, color, marker in [(now, TEAL, "o"), (row.r2, BLUE, "s")]:
            ax.scatter(value, i, color=color, marker=marker, s=70, zorder=4)
            ax.annotate(
                f"{value:.3f}",
                (value, i),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
            )
    ax.set(
        yticks=[0, 1],
        yticklabels=["Heating", "Cooling"],
        xlabel="Holdout R²",
        ylim=(-0.5, 1.6),
        xlim=(0.875, 0.985),
    )
    ax.legend(
        handles=[
            Line2D([], [], color=c, marker=m, ls="", label=legend)
            for c, m, legend in [
                (TEAL, "o", "Design only"),
                (BLUE, "s", "Paired load included · report"),
            ]
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncol=2,
        frameon=False,
    )
    save(fig, "energy-leakage")
    fig, (ax,) = panels(
        "Seoul rentals during the final 73 days",
        "Daily averages of hourly counts · Neural predictions averaged over five fits",
        height=5.2,
    )
    frame = predictions("bike")
    daily = frame.groupby(["model", frame.position // 24]).mean(numeric_only=True)
    for model, field, label, c, ls in [
        ("linear", "actual", "Observed", INK, "-"),
        ("quadratic", "prediction", "Quadratic Ridge", BLUE, ":"),
        ("torch", "prediction", "PyTorch", TEAL, "--"),
    ]:
        v = daily.loc[model, field]
        ax.plot(range(1, len(v) + 1), v, color=c, label=label, ls=ls, lw=2)
    ax.set(
        xlabel="Day of chronological holdout",
        ylabel="Mean rentals per hour",
        xlim=(1, 73),
        ylim=(0, daily.actual.max() * 1.29),
    )
    ax.legend(frameon=False, ncol=3, loc="upper right")
    save(fig, "seoul-demand")


def grouped_loads():
    """Contrast training-only architecture selection with performance on unseen groups."""
    fig, axes = panels(
        "Generalization to new building designs",
        "RMSE in load units · PyTorch shows the mean and sample SD of five seeds",
        2,
        5.2,
    )
    scores = pd.read_csv(OUT / "summary.csv")
    for ax, task in zip(axes, ("heating", "cooling")):
        rows = (
            scores[scores.task == task]
            .set_index("model")
            .loc[["linear", "ridge", "torch"]]
        )
        ax.bar(
            ["Linear", "Ridge", "PyTorch"],
            rows.rmse,
            color=[BLUE, BLUE, TEAL],
            yerr=rows.rmse_sd.fillna(0),
            capsize=4,
            ecolor=INK,
            width=0.65,
        )
        ax.set(title=task.capitalize() + " load", ylim=(0, 9), ylabel="Holdout RMSE")
    save(fig, "grouped-loads")


def main():
    grouped_loads()
    comparison()
    optimization()
    domains()


if __name__ == "__main__":
    main()
