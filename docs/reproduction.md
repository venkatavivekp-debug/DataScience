# Reproducing the tables

Clone the repository and enter its directory.

```bash
git clone https://github.com/venkatavivekp-debug/regression-neural-network-analysis.git
cd regression-neural-network-analysis
```

Run from the root in a clean virtual environment. Tested locally with macOS arm64, Python 3.13.13, NumPy 2.3.3, pandas 2.3.2, SciPy 1.16.2, scikit-learn 1.8.0 and PyTorch 2.16.0. The [direct requirements](../requirements.txt) use gplearn 0.4.3, which requires sklearn ≥1.8. The [lock](../requirements.lock) records the complete tested Python environment.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip check
python -m src.run
python -m pytest -q tests
```

The [data guide](../data/README.md) covers downloads. Outputs replace only generated files. The replay compares against a read-only historical table after fitting. Its predictions use zero-based source row IDs. Corrected results use zero-based positions after cleaning or sorting. Fold 0 denotes holdout predictions and 1–5 are validation predictions. Each task has metrics.csv (train, holdout, folds and pool), cv.csv (means, sample deviations and selection), predictions.csv and bridge.csv. SSE is the sum of squared residuals, MSE divides SSE by n, RMSE is its square root and MAE averages absolute errors. R² uses the evaluated sample mean.

## Optional independent Scala check

Tested with Java 21.0.7, Scala CLI 1.9.1, Scala 3.7.2 and Commons Math 3.6.1. After the Python comparison generates data/prepared/bike.csv, run with a local Scala CLI:

```bash
scala-cli run scala/Bike.scala --server=false --jvm system > results/corrected/scala_bike.csv
```

Scala CLI resolves the pinned compiler and Commons Math dependency. QR least squares with augmented rows for Ridge checks both calendar baselines on the same 1,752 observations. Compare [Scala results](../results/corrected/scala_bike.csv) with [Python results](../results/corrected/bike/metrics.csv). Machine precision differences are expected.

The Python suite checks against the included Scala scores. Rebuilding those scores requires Scala CLI and a JDK. The GitHub workflow runs the Python suite only.

## Running individual studies

The [runner](../src/run.py) executes the Python suite on CPU. The neural models use one CPU thread. The first call to a dataset loader downloads and verifies the input. To prepare the caches without fitting, run

```bash
python -c "from src.data import auto, energy, bikes; auto(); energy(); bikes()"
```

| Command | Scope |
|---|---|
| `python -m src.run --task years` | Later-model-year regression, reference MLP and PyTorch fits |
| `python -m src.run --task random` | Random Auto split and Ridge sensitivity |
| `python -m src.run --task heating` | Unseen building designs, heating. Use `cooling` for the other load |
| `python -m src.run --task bike` | Final 73 days of hourly demand |
| `python -m src.study` | All five regression benchmarks and reference MLPs |
| `python -m src.networks` | All PyTorch validation and refit runs |
| `python -m src.summary` | Combine the five saved studies after individual runs |
| `python -m src.charts` | Eight study figures from the combined outputs |
| `python -m src.reproduce` | Original Auto MPG replay |
| `python -m src.compare` | Original corrected regression suite and prepared Scala input |
| `python -m src.figures` | Five regression figures |

The five [study directories](../results/study/) use separate files for regression scores, fold metrics, network configurations and epoch histories. Prediction files include the evaluation position and signed error (actual minus prediction). Seed −1 denotes a deterministic baseline. The [summary](../results/study/summary.csv) reports per-run metric means and sample standard deviations. Blank SD indicates one run. The [paired errors](../results/study/errors.csv) use linear regression as the reference. Positive MAE differences indicate greater error.

Timing in networks.csv is elapsed fit time in seconds, including scaling and validation. It varies by machine. Hardware and library differences can affect floating-point results. For a comparison across machines, use tolerances and check the selected network labels before comparing test scores. The workflow uses the CPU PyTorch package and saved study exports with small training checks.

## Platform notes

The lock pins the versions tested on Apple silicon. For Linux x86-64 CPU installations, install the CPU wheel before the lock with `python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu`. The matching local version satisfies the PyTorch pin. No GPU is needed. For the optional Scala check install [Scala CLI](https://scala-cli.virtuslab.org/install/) and a JDK 21 distribution, then confirm `scala-cli version` and `java -version`.

For the same checks as CI, install `ruff==0.17.8` in the environment and run `ruff check src tests` and `ruff format --check src tests`. The tests train small CPU networks and validate saved results without repeating the full experiment.
