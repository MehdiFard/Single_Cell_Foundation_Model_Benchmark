"""Compare the backed pilot configurations using their measured job resources."""
import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for path in args.benchmarks:
        method, chunk, *_ = path.stem.split("_")
        task, = pd.read_table(path).itertuples(index=False)
        records.append(dict(method=method, batch_rows=chunk, seconds=task.s, peak_rss_mib=task.max_rss))
    jobs = pd.DataFrame(records)
    summary = jobs.groupby(["method", "batch_rows"], sort=False).agg(
        jobs=("seconds", "size"), sum_job_seconds=("seconds", "sum"), peak_rss_mib=("peak_rss_mib", "max")
    )
    summary.to_csv(args.output)


if __name__ == "__main__":
    main()
