"""Plot additional atlas learning-curve metrics from saved scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from scripts.onek1k.benchmark_200_donors.plot_benchmark_200 import COLORS, save
from scripts.onek1k.smoke_test.plot_smoke_representations import GRID, INK
from scripts.HIHA.full_frozen.prepare_atlas import CONFIG, load_config, output_dirs, save_table
import matplotlib.pyplot as plt


METRICS = {
    "accuracy": "Test accuracy",
    "balanced_accuracy": "Test balanced accuracy",
    "macro_f1": "Test macro-F1",
    "validation_macro_f1": "Validation macro-F1",
}


def plot_metrics(summary: pd.DataFrame, level: str) -> plt.Figure:
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 6.5), sharex=True, layout="constrained")
    figure.suptitle(f"HIHA · {level} · Learning-curve diagnostics", fontsize=15, weight="bold", color=INK)
    budgets = np.sort(summary.training_donors.unique())
    for axis, (metric, title) in zip(axes.flat, METRICS.items()):
        records = summary.loc[summary.metric.eq(metric)]
        for (name, color), marker in zip(COLORS.items(), ("o", "D", "s")):
            series = records.loc[records.representation.eq(name)].sort_values("training_donors")
            replicated = series.loc[series.draws.gt(1)]
            axis.fill_between(replicated.training_donors, replicated["mean"] - replicated.sd,
                              replicated["mean"] + replicated.sd, color=color, alpha=.13, linewidth=0)
            axis.plot(series.training_donors, series["mean"], marker=marker, color=color, lw=1.8, label=name)
        axis.set(title=title, xticks=budgets)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color=GRID)
        axis.set_axisbelow(True)
    for axis in axes[-1]:
        axis.set_xlabel("Training donors")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False,
                  title=f"Shading shows ±1 SD across draws. {budgets[-1]} donors uses one fit.")
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--size", default="full")
    args = parser.parse_args()
    cfg = load_config(args.config)
    _, metrics, figures = output_dirs(cfg, args.size)
    csv_path = metrics / "learning_curve" / "metric_curves.csv"
    paths = {level: figures / level / "learning_curve_diagnostics.png" for level in cfg["levels"]}
    for path in (*paths.values(), csv_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)

    summaries = []
    for level, path in paths.items():
        scores = pd.read_csv(metrics / level / "learning_curve" / "scores.csv")
        keys = ["training_donors", "representation"]
        tidy = scores.melt(id_vars=keys, value_vars=list(METRICS), var_name="metric", value_name="score")
        summary = tidy.groupby([*keys, "metric"]).score.agg(draws="count", mean="mean", sd="std").reset_index()
        smaller_budgets = summary.training_donors.isin(cfg["learning_donor_sizes"])
        expected_draws = np.where(smaller_budgets, cfg["learning_draws"], 1)
        expected_rows = len(COLORS) * len(METRICS) * (len(cfg["learning_donor_sizes"]) + 1)
        if len(summary) != expected_rows or not summary.draws.eq(expected_draws).all():
            raise ValueError(f"Incomplete learning-curve scores for {level}.")
        save(plot_metrics(summary, level), path)
        summaries.append(summary.assign(level=level))
    save_table(pd.concat(summaries, ignore_index=True), csv_path)


if __name__ == "__main__":
    main()
