"""Run the full study or one benchmark with matching classical and neural models."""

import argparse
from runpy import run_module


def main():
    from .study import TASKS, regression, sensitivity, task

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    if not args.task:
        from .compare import main as compare

        compare()
        run_module("src.reproduce", run_name="__main__", alter_sys=True)
    from .networks import run

    for name in [args.task] if args.task else TASKS:
        t = task(name)
        regression(t)
        run(t)
    if args.task in (None, "random"):
        sensitivity()
    if not args.task:
        from .charts import main as charts
        from .figures import main as base_figures
        from .summary import summarize

        summarize()
        base_figures()
        charts()


if __name__ == "__main__":
    main()
