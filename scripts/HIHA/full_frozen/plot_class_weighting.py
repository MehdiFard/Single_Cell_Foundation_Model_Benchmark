"""Plot the HIHA L2 class-weighting sensitivity from the saved result tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "results/metrics/HIHA/full_frozen/learning_sensitivity"
OUTPUT = ROOT / "results/figures/HIHA/full_frozen/learning_sensitivity/class_weighting_effect.png"
SETTING = "level == 'AIFI_L2' and grid == 'fixed_original' and optimization == 'warm_grid'"
CELL_TYPE = "Proliferating NK cell"
INK, GRID = "#22364A", "#DAE4EA"
WEIGHTS = {"balanced": ("Balanced weights", "#B5651D"), "unweighted": ("Unweighted", "#7A5490")}
MARKERS = {"PCA": "o", "scGPT whole-human": "D"}


def main():
    budget = pd.read_csv(SOURCE / "budget_deltas.csv").query(SETTING)
    classes = pd.read_csv(SOURCE / "per_class_budget_deltas.csv").query(SETTING)
    classes = classes[classes.cell_type.eq(CELL_TYPE)]
    if len(budget) != 4 or len(classes) != 4:
        raise ValueError("Expected one row per representation and weighting.")

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    figure.suptitle("HIHA · AIFI_L2 · Effect of class weighting from 10 to 64 training donors",
                    color=INK, weight="bold", fontsize=14)
    for axis, name in zip(axes, MARKERS):
        for row in budget[budget.representation.eq(name)].itertuples():
            label, color = WEIGHTS[row.weight]
            values = [100 * row.test_macro_f1_10, 100 * row.test_macro_f1_64]
            axis.plot([0, 1], values, color=color, lw=2, marker=MARKERS[name], ms=8, label=label)
            axis.annotate(f"{100 * row.delta_test_macro_f1:+.2f} pp", (.5, sum(values) / 2), xytext=(0, 18 if values[1] > values[0] else 11),
                          textcoords="offset points", ha="center", color=INK)
            for x, value, offset, align in ((0, values[0], -10, "right"), (1, values[1], 10, "left")):
                axis.annotate(f"{value:.2f}%", (x, value), xytext=(offset, 0), textcoords="offset points",
                              ha=align, va="center", color=INK, fontsize=9.5,
                              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        axis.set(title=f"{'Frozen ' if name != 'PCA' else ''}{name}", ylabel="Pooled test macro-F1 (%)",
                 xlim=(-.42, 1.42), ylim=(81, 91.5), xlabel="Training donors")
        axis.set_xticks([0, 1], ["10", "64"])

    axis = axes[2]
    for row in classes.itertuples():
        color = WEIGHTS[row.weight][1]
        start, end = (100 * row.recall_10, 100 * row.precision_10), (100 * row.recall_64, 100 * row.precision_64)
        axis.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2, "shrinkA": 5, "shrinkB": 5})
        axis.scatter(*start, marker=MARKERS[row.representation], s=60, facecolor="white", edgecolor=color, lw=1.8, zorder=3)
        axis.scatter(*end, marker=MARKERS[row.representation], s=60, color=color, zorder=3)
    axis.set(title=f"{CELL_TYPE}s ({int(classes.true_cells_64.iloc[0])} test cells)", xlabel="Recall (%)",
             ylabel="Precision (%)", xlim=(55, 95), ylim=(15, 100))
    for name, marker in MARKERS.items():
        axis.scatter([], [], marker=marker, color="#748797", s=50, label=name)
    axis.scatter([], [], marker="s", facecolor="white", edgecolor="#748797", s=50, label="Open: 10 donors")
    axis.scatter([], [], marker="s", color="#748797", s=50, label="Filled: 64 donors")
    axis.legend(frameon=False, fontsize=9, loc="lower left")
    for axis, letter in zip(axes, "ABC"):
        axis.set_title(letter, loc="left", weight="bold", color=INK, fontsize=14)
        axis.grid(axis="both" if axis is axes[2] else "y", color=GRID)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    figure.savefig(OUTPUT, dpi=200, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
