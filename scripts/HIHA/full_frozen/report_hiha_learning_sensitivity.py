"""Validate and summarize the scoped HIHA learning-curve sensitivity runs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.onek1k.full.evaluate_onek1k_full import METHODS
from scripts.onek1k.benchmark_200_donors.plot_benchmark_200 import save
from scripts.onek1k.smoke_test.plot_smoke_representations import GRID, INK
from scripts.HIHA.full_frozen.prepare_atlas import CONFIG, load_config, output_dirs, save_table
from scripts.HIHA.full_frozen.run_hiha_learning_sensitivity import BUDGETS, WEIGHTS, DRAW, KEYS, LEVELS, SUBDIRECTORY


PAIR = ["level", "representation", "weight", "grid", "optimization"]
SCORES = ["test_macro_f1", "test_accuracy", "test_balanced_accuracy", "validation_macro_f1"]
GRID_NAMES = {"fixed_original": "Original fixed", "fixed_extended": "Extended fixed",
              "adjusted_original": "Sample-size adjusted", "adjusted_extended": "Extended adjusted"}


def pair_budgets(table, keys, change_columns, carry=()):
    columns = [*keys, *change_columns, *carry]
    small = table.loc[table.training_donors.eq(BUDGETS[0]), columns]
    large = table.loc[table.training_donors.eq(BUDGETS[-1]), columns]
    paired = small.merge(large, on=keys, suffixes=("_10", "_64"), validate="one_to_one")
    if len(paired) != len(small) or len(paired) != len(large):
        raise ValueError("Unmatched training budgets.")
    for name in change_columns:
        paired[f"delta_{name}"] = paired[f"{name}_64"] - paired[f"{name}_10"]
    return paired


def reproduce_original(metrics, selected):
    reference = pd.concat([pd.read_csv(metrics / level / "learning_curve" / "scores.csv").assign(level=level)
                           for level in LEVELS], ignore_index=True)
    prior = reference.loc[reference.replicate.isin((DRAW, -1)) & reference.representation.isin(METHODS[k] for k in KEYS)]
    keys = ["level", "representation", "training_donors", "training_cells"]
    baseline = selected.query("weight == 'balanced' and grid == 'fixed_original' and optimization == 'warm_grid'")
    prior = prior.rename(columns={name: f"test_{name}" for name in ("macro_f1", "accuracy", "balanced_accuracy")})
    merged = baseline[[*keys, "C", *SCORES]].merge(prior[[*keys, "C", *SCORES]], on=keys,
                                                    suffixes=("_recreated", "_original"), validate="one_to_one")
    if len(merged) != 2 * len(LEVELS) * len(KEYS):
        raise ValueError("Expected eight comparisons against the saved benchmark.")
    for metric in ("C", *SCORES):
        merged[f"delta_{metric}"] = merged[f"{metric}_recreated"] - merged[f"{metric}_original"]
    return merged


def plot_class_changes(deltas):
    figure, axes = plt.subplots(len(LEVELS), len(KEYS), figsize=(12, 3.6 * len(LEVELS)),
                                layout="constrained", squeeze=False)
    figure.suptitle("HIHA · Cell types with the largest F1 declines", color=INK, weight="bold", fontsize=15)
    original = deltas.query("weight == 'balanced' and grid == 'fixed_original' and optimization == 'warm_grid'")
    for index, ((level, representation), frame) in enumerate(original.groupby(["level", "representation"], sort=True)):
        axis = axes.flat[index]
        top = frame.nsmallest(5, "delta_f1")
        y = np.arange(len(top))
        for metric, label, color, offset in (("precision", "Precision", "#296291", -.19),
                                              ("recall", "Recall", "#287A69", 0),
                                              ("f1", "F1", "#B84A27", .19)):
            axis.scatter(top[f"delta_{metric}"] * 100, y + offset, color=color, label=label, s=30)
        axis.set(title=f"{level} · {representation}", xlabel="Change from 10 to 64 donors (percentage points)")
        axis.set_yticks(y, [f"{row.cell_type} ({row.true_cells_64:,})" for row in top.itertuples(index=False)])
        axis.invert_yaxis()
        axis.axvline(0, color="#748797", lw=1)
        axis.grid(axis="x", color=GRID)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False,
                  title="Original weighting and grid. Class labels include true test-cell counts.")
    return figure


def report(metrics, figures):
    root = metrics / SUBDIRECTORY
    destination = figures / SUBDIRECTORY
    destination.mkdir(exist_ok=True)
    paths = [root / f"{level}_{key}_{budget}" for level in LEVELS for key in KEYS for budget in BUDGETS]
    tables = {name: pd.concat([pd.read_csv(path / f"{name}.csv") for path in paths], ignore_index=True)
              for name in ("selected", "per_class", "optimization", "trials")}
    selected, per_class = tables["selected"], tables["per_class"]
    if len(selected) != len(paths) * len(WEIGHTS) * 8 or selected.duplicated([*PAIR, "training_donors"]).any():
        raise ValueError("Missing or duplicate selected model records.")
    previous = reproduce_original(metrics, selected)
    budget = pair_budgets(selected, PAIR, SCORES, ("C", "effective_l2", "converged"))
    class_test = per_class.loc[per_class.split.eq("test")]
    totals = class_test.groupby([*PAIR, "training_donors"], sort=True)
    for column in ("true_cells", "predicted_cells"):
        if not totals[column].sum().eq(366958).all():
            raise ValueError(f"Unexpected held-out cell totals for {column}.")
    np.testing.assert_allclose(totals.f1.mean(), selected.set_index([*PAIR, "training_donors"]).test_macro_f1.sort_index(),
                               atol=1e-12, rtol=0)
    class_budget = pair_budgets(class_test, [*PAIR, "cell_type"], ("precision", "recall", "f1", "predicted_cells"),
                                ("true_cells", "training_class_cells"))
    if not class_budget.true_cells_10.eq(class_budget.true_cells_64).all():
        raise ValueError("True labels changed between training budgets.")
    class_budget["macro_f1_contribution"] = class_budget.delta_f1 / class_budget.groupby(PAIR).cell_type.transform("size")
    class_budget["test_cells_at_most_1000"] = class_budget.true_cells_64.le(1000)
    contribution = class_budget.groupby(PAIR).macro_f1_contribution.sum().sort_index()
    np.testing.assert_allclose(contribution, budget.set_index(PAIR).delta_test_macro_f1.sort_index(), atol=1e-12, rtol=0)
    for name, table in {**tables, "benchmark_reproduction": previous, "budget_deltas": budget,
                        "per_class_budget_deltas": class_budget}.items():
        save_table(table, root / f"{name}.csv")
    save(plot_class_changes(class_budget), destination / "precision_recall_changes.png")

    lines = ["# HIHA learning-curve sensitivity", "",
             "This exploratory analysis uses the first existing 10-donor draw and all 64 original training donors. "
             "The validation and test sets are held fixed. Only validation macro-F1 selects C. The sample-size-adjusted "
             "grid uses the 10-donor count as its reference. The stronger grids add reference values 0.0001 and 0.001. "
             "Every distinct selected model is also fit from a cold start at tolerance 1e-6 with a 4,000-iteration limit. "
             "The cold repeats use the same validation-selected C.", "",
             "## Change in test macro-F1 from 10 to 64 training donors", "",
             "| Level | Representation | Class weights | Grid | Warm fit | Cold repeat |",
             "|---|---|---|---|---:|---:|"]
    summary = budget.pivot(index=PAIR[:-1], columns="optimization", values="delta_test_macro_f1")
    for (level, name, weight, grid), row in summary.iterrows():
        lines.append(f"| {level} | {name} | {weight} | {GRID_NAMES[grid]} | "
                     f"{100 * row['warm_grid']:+.2f} pp | {100 * row['cold_tight']:+.2f} pp |")
    checks = tables["optimization"]
    max_shift = (checks.cold_tight_test_macro_f1 - checks.warm_grid_test_macro_f1).abs().max()
    lines.extend(["", "## Optimization and reproducibility", "",
                  f"The recreated benchmark differs from its saved test macro-F1 by at most "
                  f"{previous.delta_test_macro_f1.abs().max():.6f}. At a fixed selected C, the largest absolute "
                  f"difference between warm and cold test macro-F1 is {max_shift:.6f}. Cold repeats met the recorded "
                  f"convergence criterion in {checks.cold_tight_converged.sum()} of {len(checks)} distinct checks.", "",
                  "[Budget changes](budget_deltas.csv) · [Per-class changes](per_class_budget_deltas.csv) · "
                  "[Optimization checks](optimization.csv) · [Validation trials](trials.csv) · "
                  "[Benchmark reproduction](benchmark_reproduction.csv)", ""])
    with (root / "run_report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    _, metrics, figures = output_dirs(load_config(args.config), "full")
    report(metrics, figures)


if __name__ == "__main__":
    main()
