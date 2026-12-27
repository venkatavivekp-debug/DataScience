"""Check the files a reader needs after cloning and running the examples."""

import re
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def test_relative_links():
    for folder in ("", "docs", "data"):
        for page in (ROOT / folder).glob("*.md"):
            if page.name == "MODERNIZATION_PROGRESS.md":
                continue
            for link in re.findall(r"\]\(([^)]+)\)", page.read_text()):
                if not link.startswith("https://"):
                    path = (page.parent / unquote(link.split("#")[0])).resolve()
                    assert path.is_relative_to(ROOT) and path.exists(), (page, link)


def test_paired_figures():
    directory = ROOT / "assets/figures"
    figures = list(directory.glob("*.png"))
    assert len(figures) == 13
    for path in figures:
        with Image.open(path) as image:
            assert image.width >= 1000
            image.verify()
        assert (
            ElementTree.parse(path.with_suffix(".svg")).getroot().tag.endswith("}svg")
        )


def test_calendar_models_agree_with_scala_snapshot():
    directory = ROOT / "results/corrected"
    scala = pd.read_csv(directory / "scala_bike.csv").set_index("model")
    python = pd.read_csv(directory / "bike/metrics.csv").query("partition == 'holdout'")
    assert set(scala.index) == {"linear", "ridge"}
    assert scala.target.eq("Rented Bike Count").all()
    cols = ["n", "rmse", "r2"]
    np.testing.assert_allclose(
        python.set_index("model").loc[scala.index, cols], scala[cols], rtol=1e-9
    )


def test_readme_holdout_table():
    """Guard the five published rows against changes to the numerical exports."""
    readme = (ROOT / "docs/regression.md").read_text()
    rows = [
        line.split("|")
        for line in readme.splitlines()
        if line.endswith(("Reproduced |", "Corrected |"))
    ]
    assert len(rows) == 5
    for row, (task, model) in zip(
        rows,
        [
            ("auto", "linear"),
            ("auto", "log1p"),
            ("heating", "sqrt"),
            ("cooling", "sqrt"),
            ("bike", "top3"),
        ],
    ):
        if row[5].strip() == "Reproduced":
            scores = pd.read_csv(ROOT / "results/reproduced/metrics.csv").query(
                "split == 'holdout'"
            )
        else:
            scores = pd.read_csv(
                ROOT / "results/corrected" / task / "metrics.csv"
            ).query("partition == 'holdout'")
        result = scores.set_index("model").loc[model]
        digits = 2 if task == "bike" else 5
        assert row[3].split()[0] == f"{result.rmse:.{digits}f}"
        assert row[4].strip() == f"{result.r2:.5f}"


def test_study_readme_rows():
    table = pd.read_csv(ROOT / "results/study/summary.csv").set_index(["task", "model"])
    lines = [
        s
        for s in (ROOT / "README.md").read_text().splitlines()
        if s.startswith("|") and "±" in s
    ]
    assert len(lines) == 5
    for task, line in zip(("random", "years", "heating", "cooling", "bike"), lines):
        digits = 2 if task == "bike" else 3
        values = [s.strip() for s in line.split("|")[2:-1]]
        expected = [
            f"{table.loc[(task, key), 'rmse']:.{digits}f}"
            for key in ("linear", "log1p", "quadratic", "torch")
        ]
        expected[-1] += f" ± {table.loc[(task, 'torch'), 'rmse_sd']:.{digits}f}"
        assert values == expected


def test_headline_percentages():
    summary = pd.read_csv(ROOT / "results/study/summary.csv").set_index(
        ["task", "model"]
    )
    readme = (ROOT / "README.md").read_text()
    for task in ("random", "years"):
        for model in ("torch", "log1p"):
            reduction = 100 * (
                1
                - summary.loc[(task, model), "rmse"]
                / summary.loc[(task, "linear"), "rmse"]
            )
            assert f"{reduction:.2f}%" in readme
