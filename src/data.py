"""Verified UCI inputs. Paths are relative to the checkout root."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

SOURCES = {
    "auto": (
        "9/auto+mpg",
        "auto-mpg.data",
        "5fc1507522b73b8050d3aa45df51eefe1b666ae5f428a5f1347b6483339f1003",
    ),
    "energy": (
        "242/energy+efficiency",
        "ENB2012_data.xlsx",
        "499441eee27929a4b00417f58fd8c63c9cc14b8a71520cd0dd27fcb626738351",
    ),
    "bike": (
        "560/seoul+bike+sharing+demand",
        "SeoulBikeData.csv",
        "139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4",
    ),
}
CAR = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin",
]
DESIGN = [
    "compactness",
    "surface",
    "wall",
    "roof",
    "height",
    "orientation",
    "glazing",
    "distribution",
]
LOADS = ["heating", "cooling"]
COUNT = "Rented Bike Count"


def raw(key: str) -> BytesIO:
    slug, member, expected = SOURCES[key]
    path = Path("data/raw") / (key + ".zip")
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(
            f"https://archive.ics.uci.edu/static/public/{slug}.zip", timeout=45
        ) as response:
            content = response.read()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"UCI archive changed or corrupted: {key}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    with ZipFile(BytesIO(content)) as archive:
        return BytesIO(archive.read(member))


def auto() -> tuple[pd.DataFrame, pd.Series]:
    cars = pd.read_csv(
        raw("auto"), sep=r"\s+", names=["mpg", *CAR, "name"], na_values="?"
    )
    if len(cars) != 398 or cars.horsepower.isna().sum() != 6:
        raise ValueError("Unexpected Auto MPG schema")
    complete = cars.dropna()
    return complete[CAR], complete.mpg


def energy() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_excel(raw("energy"), names=DESIGN + LOADS)
    return frame[DESIGN], frame[LOADS]


def bikes() -> tuple[pd.DataFrame, pd.Series]:
    """Build calendar predictors in hourly order without observed weather."""
    frame = pd.read_csv(raw("bike"), encoding="latin1")
    frame["Date"] = pd.to_datetime(frame.Date, format="%d/%m/%Y")
    frame = frame.sort_values(["Date", "Hour"]).reset_index(drop=True)
    timestamps = frame.Date + pd.to_timedelta(frame.Hour, unit="h")
    if (
        len(frame) != 8760
        or not timestamps.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
    ):
        raise ValueError("Seoul data must cover 8760 consecutive hours")
    x = frame[["Hour"]].copy()
    x["weekday"] = frame.Date.dt.dayofweek
    x["weekend"] = (x.weekday >= 5).astype(int)
    x["holiday"] = frame.Holiday.eq("Holiday").astype(int)
    for field, values, period in [
        ("hour", x.Hour, 24),
        ("year", frame.Date.dt.dayofyear, 365),
    ]:
        theta = 2 * np.pi * values / period
        x[field + "_sin"] = np.sin(theta)
        x[field + "_cos"] = np.cos(theta)
    return x, frame[COUNT]
