"""Plot one figure from the held-out OneK1K smoke-test classification results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


MODELS = {"PCA": "#285F8F", "scGPT_CP": "#B34D28"}
LABEL = "cell_type_2"
FIGURE_FILES = {
    "f1": "onek1k_smoke_f1_comparison.png",
    "confusion": "onek1k_smoke_confusion_matrices.png",
}


def draw_pairs(axis, values: pd.DataFrame, labels: list[str]) -> None:
    # Connect the two scores on each row to emphasize paired comparisons.
    positions = np.arange(len(values))
    axis.hlines(positions, values.min(axis=1), values.max(axis=1), color="#A8B3BD", lw=1.5)
    # An open PCA marker remains visible when two scores coincide.
    axis.scatter(
        values["PCA"], positions, s=75, facecolors="white", edgecolors=MODELS["PCA"],
        linewidths=1.8, label="PCA", zorder=3,
    )
    axis.scatter(
        values["scGPT_CP"], positions, s=32, color=MODELS["scGPT_CP"], label="scGPT_CP", zorder=4
    )
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.grid(axis="x", color="#E4E9ED")
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)


def plot_f1(
    class_f1: pd.DataFrame,
    donor_f1: pd.DataFrame,
    class_labels: list[str],
) -> plt.Figure:
    # Show the pooled F1 for each class and a paired macro-F1 comparison by donor.
    figure = plt.figure(figsize=(11.8, 6.9), layout="constrained")
    grid = figure.add_gridspec(
        2, 2, height_ratios=(0.07, 1), width_ratios=(2, 1.1)
    )
    legend_axis = figure.add_subplot(grid[0, :])
    class_axis = figure.add_subplot(grid[1, 0])
    donor_axis = figure.add_subplot(grid[1, 1])
    figure.suptitle("OneK1K smoke test · F1 on held-out donors", fontsize=15, weight="bold")
    draw_pairs(class_axis, class_f1, class_labels)
    class_axis.set_title("F1 by cell type", loc="left")
    class_axis.set_xlabel("F1  ·  n is the number of true cells")
    class_axis.set_xlim(0, 1.04)
    class_axis.set_xticks(np.linspace(0, 1, 6))

    # Give the shared marker legend its own row above both panels.
    legend_axis.set_axis_off()
    handles, names = class_axis.get_legend_handles_labels()
    legend_axis.legend(handles, names, loc="center", frameon=False, ncols=2, fontsize=11)

    draw_pairs(donor_axis, donor_f1, donor_f1.index.tolist())
    donor_axis.set_title("Macro-F1 by test donor", loc="left")
    donor_axis.set_xlabel("Macro-F1")
    donor_axis.set_xlim(
        max(0.0, donor_f1.min().min() - 0.05),
        min(1.0, donor_f1.max().max() + 0.05),
    )
    donor_axis.margins(y=0.28)
    donor_axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    donor_axis.set_box_aspect(0.75)
    for name, offset in (("PCA", 8), ("scGPT_CP", -13)):
        for position, value in enumerate(donor_f1[name]):
            donor_axis.annotate(
                f"{value:.3f}", (value, position), (0, offset),
                textcoords="offset points", ha="center", color=MODELS[name], fontsize=9,
            )
    return figure


def plot_confusion(
    matrices: dict[str, np.ndarray],
    classes: list[str],
    class_labels: list[str],
    *,
    study: str = "OneK1K smoke test",
    colors: dict[str, str] | None = None,
    compact_counts: bool = False,
) -> plt.Figure:
    # Divide each row by its true class size, so common and rare classes use the same scale.
    panel_width, figure_height = (8.4, 11.2) if compact_counts else (6.65, 7.0)
    figure, axes = plt.subplots(
        1, len(matrices), figsize=(panel_width * len(matrices), figure_height), sharey=True, layout="constrained"
    )
    count_note = "Numbers show cell counts. k denotes rounded thousands." if compact_counts else "Numbers show cell counts."
    figure.suptitle(
        f"{study} · held-out confusion matrices\n"
        f"Color shows percentage within the true class. {count_note}",
        fontsize=13,
    )
    for axis, (name, counts) in zip(axes, matrices.items()):
        support = counts.sum(axis=1, keepdims=True)
        fractions = np.divide(counts, support, out=np.zeros(counts.shape, dtype=float), where=support > 0)
        image = axis.imshow(fractions, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(name, color=(colors or MODELS)[name], weight="bold")
        axis.set_xticks(range(len(classes)), classes, rotation=70 if compact_counts else 55, ha="right", fontsize=8)
        axis.set_yticks(range(len(classes)), class_labels, fontsize=8)
        axis.set_xlabel("Predicted cell type")
        axis.tick_params(length=0)
        for row, col in zip(*np.nonzero(counts)):
            count = counts[row, col]
            label = str(count)
            if compact_counts and count >= 1_000:
                thousands = f"{count / 1_000:.1f}" if count < 10_000 else f"{count / 1_000:.0f}"
                label = f"{thousands.removesuffix('.0')}k"
            axis.text(
                col, row, label,
                ha="center", va="center", fontsize=6.5 if compact_counts else 7.5,
                color="white" if fractions[row, col] >= 0.55 else "#1C2F43",
            )
    axes[0].set_ylabel("True cell type")
    figure.colorbar(
        image, ax=axes, shrink=0.75, format=PercentFormatter(1), label="Share of true class"
    )
    return figure


def main() -> None:
    # The inputs are saved metrics and predictions, so plotting never refits the classifiers.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--per-class", type=Path,
        default=Path("results/metrics/onek1k/smoke_test/onek1k_smoke_classifier_per_class.csv"),
    )
    parser.add_argument(
        "--predictions", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_test_predictions.csv")
    )
    parser.add_argument("--figure", choices=FIGURE_FILES, default="f1", help="Figure to generate.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures/onek1k/smoke_test"))
    args = parser.parse_args()

    path = args.output_dir / FIGURE_FILES[args.figure]
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{path} already exists. Choose a new --output-dir.")

    predictions = pd.read_csv(args.predictions)
    per_class = pd.read_csv(args.per_class)
    # Use the same class order in both figures, with the most common classes at the top.
    support = predictions[LABEL].value_counts().sort_index().sort_values(ascending=False, kind="stable")
    classes = support.index.tolist()
    labels = [f"{cell_type}  (n={support[cell_type]})" for cell_type in classes]
    class_f1 = per_class.pivot(index="cell_type", columns="representation", values="f1").loc[classes]

    # Recompute the count matrices and check that their F1 agrees with the saved results.
    matrices = {}
    for name in MODELS:
        predicted = predictions[f"{name.lower()}_prediction"]
        matrix = confusion_matrix(predictions[LABEL], predicted, labels=classes)
        if matrix.sum() != len(predictions):
            raise ValueError(f"Unexpected predicted class for {name}.")
        class_score = 2 * np.diag(matrix) / (matrix.sum(axis=1) + matrix.sum(axis=0))
        if not np.allclose(class_score, class_f1[name]):
            raise ValueError(f"Predictions and saved class F1 disagree for {name}.")
        matrices[name] = matrix

    if args.figure == "confusion":
        figure = plot_confusion(matrices, classes, labels)
    else:
        # Average across the classes present for each donor and use generic display labels.
        donor_rows = []
        for _, frame in predictions.groupby("donor_id"):
            donor_rows.append(
                {
                    name: f1_score(
                        frame[LABEL], frame[f"{name.lower()}_prediction"],
                        labels=sorted(frame[LABEL].unique()), average="macro", zero_division=0,
                    )
                    for name in MODELS
                }
            )
        donor_f1 = pd.DataFrame(
            donor_rows, index=[f"Donor {i}" for i in range(1, len(donor_rows) + 1)]
        )
        figure = plot_f1(class_f1, donor_f1, labels)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects plot files from prior runs.
    with path.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=200)
    plt.close(figure)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
