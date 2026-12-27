"""Build README figures from exported tables only."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, BLUE, TEAL, LIGHT = "#142f48", "#3565a0", "#00786f", "#e2eaf0"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b2c1cf",
        "svg.hashsalt": "uga-regression",
    }
)


def panels(title, subtitle, count=1, height=4.9):
    fig, axes = plt.subplots(1, count, figsize=(10, height), squeeze=False)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.17, top=0.74, wspace=0.30)
    fig.text(0.05, 0.91, title, weight="bold", size=18)
    fig.text(0.05, 0.83, subtitle, size=12)
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.grid(color=LIGHT, linewidth=0.8)
    return fig, axes[0]


def save(fig, name):
    directory = Path("assets/figures")
    directory.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "svg"):
        fig.savefig(
            directory / f"{name}.{ext}",
            dpi=180,
            facecolor="white",
            metadata={"Date": None} if ext == "svg" else {},
        )
    svg = directory / f"{name}.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def bars(name, labels, title, subtitle):
    frame = pd.read_csv("results/corrected/auto/metrics.csv")
    values = (
        frame.query("partition=='holdout'").set_index("model").loc[list(labels), "rmse"]
    )
    if "log1p" in values:
        title = title.format(reduction=100 * (1 - values["log1p"] / values["linear"]))
    fig, (ax,) = panels(title, subtitle, height=4.6)
    fig.subplots_adjust(left=0.20, bottom=0.19)
    colors = [TEAL if key == "log1p" else BLUE for key in values.index]
    rects = ax.barh(list(labels.values()), values, color=colors, height=0.57)
    ax.bar_label(rects, fmt="%.3f", padding=6, weight="bold")
    ax.set(
        xlim=(0, values.max() * 1.17),
        xlabel="Holdout RMSE (MPG)    ·    Lower is better",
    )
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    save(fig, name)


def diagnostic():
    p = pd.read_csv("results/reproduced/predictions.csv")
    fig, axes = panels(
        "Observed and predicted fuel economy",
        "The dashed line marks exact predictions for the 79 held-out cars.",
        2,
        5.5,
    )
    for ax, key, label, color in zip(
        axes, ["linear", "log1p"], ["Linear", "Log1p"], [BLUE, TEAL]
    ):
        ax.plot([5, 50], [5, 50], "--", color=INK, lw=1)
        ax.scatter(p.mpg, p[key], color=color, alpha=0.77, s=29)
        ax.set(
            xlim=(5, 50),
            ylim=(5, 50),
            aspect="equal",
            xlabel="Observed MPG",
            ylabel="Predicted MPG",
            title=label,
        )
    save(fig, "auto-predictions")
    fig, axes = panels(
        "Residuals on the same 79 cars",
        "Positive residuals mean the model underestimated fuel economy.",
        2,
    )
    for key, label, color, marker in [
        ("linear", "Linear", BLUE, "o"),
        ("log1p", "Log1p", TEAL, "^"),
    ]:
        res = p.mpg - p[key]
        axes[0].scatter(
            p[key], res, label=label, c=color, alpha=0.72, s=23, marker=marker
        )
        axes[1].hist(
            res,
            bins=np.arange(-18, 20, 2),
            histtype="step",
            color=color,
            label=label,
            lw=2,
        )
    axes[0].axhline(0, color=INK, lw=1, ls="--")
    axes[0].set(xlabel="Predicted MPG", ylabel="Observed − predicted (MPG)")
    axes[1].set(xlabel="Residual (MPG)", ylabel="Cars per 2 MPG interval")
    axes[1].legend(frameon=False)
    save(fig, "auto-residuals")


def main():
    bars(
        "auto-transformations",
        {
            "linear": "Linear",
            "sqrt": "Square root",
            "box-cox": "Box–Cox",
            "yeo-johnson": "Yeo–Johnson",
            "log1p": "Log1p",
        },
        "Log transformation reduced RMSE by {reduction:.2f}%",
        "Auto MPG · Seven predictors and the same 79 cars for every model",
    )
    bars(
        "auto-regularization",
        {"linear": "Linear", "ridge": "Ridge", "lasso": "Lasso", "bridge": "Bridge"},
        "Fixed penalties increased holdout RMSE slightly",
        "Auto MPG · Same predictors and holdout for all four models",
    )
    diagnostic()
    trace = pd.read_csv("results/corrected/auto/bridge.csv")
    fig, axes = panels(
        "Bridge regression on Auto MPG",
        "Training objective with q = 0.5 and α = 0.1. The right panel shows the early descent.",
        2,
        5.4,
    )
    fig.subplots_adjust(wspace=0.36)
    for ax, data, heading in zip(
        axes, [trace, trace.head(31)], ["Full run", "First 30 updates"]
    ):
        ax.plot(data.iteration, data.objective, color=TEAL, lw=2.3)
        ax.set(xlabel="Iteration", title=heading)
    axes[0].set_ylabel("Penalized training MSE")
    axes[1].ticklabel_format(useOffset=False, axis="y")
    save(fig, "bridge-convergence")


if __name__ == "__main__":
    main()
