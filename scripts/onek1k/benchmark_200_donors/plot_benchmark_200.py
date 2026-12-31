"""Visualize the final 200-donor OneK1K benchmark."""

import argparse
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from scripts.onek1k.benchmark_200_donors.evaluate_benchmark_200 import CP, WHOLE, LABEL
from scripts.onek1k.smoke_test.plot_smoke_classification import plot_confusion
from scripts.onek1k.smoke_test.plot_smoke_representations import (
    CHECKPOINT_STYLES, GRID, INK, PCA_COLOR, plot_classifier_scores, plot_scree, plot_umaps,
)


STUDY = "OneK1K · 200-donor benchmark"
COLORS = {"PCA": PCA_COLOR, WHOLE: CHECKPOINT_STYLES[WHOLE][0], CP: CHECKPOINT_STYLES[CP][0]}


def save(figure: plt.Figure, path: Path) -> None:
    # A rerun must choose a fresh output location if the benchmark plot already exists.
    with path.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=200)
    plt.close(figure)
    print(f"Saved {path}", flush=True)


def plot_class_f1(f1: pd.DataFrame, cell_labels: list[str], display_names: dict[str, str],
                  study: str = STUDY) -> plt.Figure:
    # Each row compares the three classifiers on the same held-out cells of one true class.
    figure, axis = plt.subplots(figsize=(9, max(7.2, 0.26 * len(f1))), layout="constrained")
    figure.suptitle(f"{study} · F1 on held-out donors", fontsize=15, color=INK, weight="bold")
    positions = np.arange(len(f1))
    axis.hlines(positions, f1.min(axis=1), f1.max(axis=1), color="#A4B2BD", lw=1.3)
    for (name, color), marker in zip(COLORS.items(), ("o", "D", "s")):
        axis.scatter(f1[name], positions, s=48, facecolors="white", edgecolors=color,
                     linewidths=1.5, marker=marker, label=display_names[name], zorder=3)
    axis.set_yticks(positions, cell_labels)
    axis.invert_yaxis()
    axis.set(xlim=(0, 1.04), xlabel="F1 · n is the number of true test cells")
    axis.set_xticks(np.linspace(0, 1, 6))
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.grid(axis="x", color=GRID)
    axis.set_axisbelow(True)
    figure.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=10)
    return figure


def pick_rows(matrix, selected: np.ndarray, dimensions: int) -> np.ndarray:
    # HDF5 serves contiguous slabs, and only the sampled rows remain in the plot arrays.
    result = np.empty((len(selected), dimensions), dtype=np.float32)
    for start in range(0, matrix.shape[0], 10000):
        stop = min(start + 10000, matrix.shape[0])
        lo, hi = np.searchsorted(selected, (start, stop))
        if lo < hi:
            result[lo:hi] = matrix[start:stop, :dimensions][selected[lo:hi] - start]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plots", "umap"), default="plots")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/onek1k/benchmark_200_donors"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/onek1k/benchmark_200_donors"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures/onek1k/benchmark_200_donors"))
    parser.add_argument("--umap-fit-cells", type=int, default=8000)
    parser.add_argument("--umap-test-cells", type=int)
    parser.add_argument("--scree-linear-head", type=int, default=50)
    parser.add_argument("--study", default=STUDY)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    scores = pd.read_csv(args.metrics_dir / "classifier_scores.csv")
    selected_pcs = int(scores.loc[scores["selected_pca"], "dimensions"].unique().item())
    display_names = {"PCA": f"PCA · {selected_pcs} PCs", WHOLE: WHOLE, CP: CP}
    pca = ad.read_h5ad(args.data_dir / "pca.h5ad", backed="r")

    if args.stage == "umap":
        train = np.flatnonzero(pca.obs.split.eq("train"))
        test = np.flatnonzero(pca.obs.split.eq("test"))
        rng = np.random.default_rng(2026)
        train = rng.choice(train, min(args.umap_fit_cells, len(train)), replace=False)
        if args.umap_test_cells is not None and args.umap_test_cells < len(test):
            test = rng.choice(test, args.umap_test_cells, replace=False)
        sample = np.sort(np.concatenate((train, test)))
        panels = [(display_names["PCA"], pick_rows(pca.X, sample, selected_pcs))]
        for name, filename in ((WHOLE, "whole-human.h5ad"), (CP, "cp.h5ad")):
            checkpoint = ad.read_h5ad(args.data_dir / filename, backed="r")
            try:
                pd.testing.assert_frame_equal(pca.obs, checkpoint.obs, check_categorical=False)
                panels.append((name, pick_rows(checkpoint.X, sample, checkpoint.n_vars)))
            finally:
                checkpoint.file.close()
        figure = plot_umaps(tuple(panels), pca.obs.iloc[sample], study=args.study, point_size=5)
        save(figure, args.output_dir / "representation_umaps.png")
        pca.file.close()
        return

    # Use a consistent class order for both the F1 figure and the row-normalized confusion matrices.
    predictions = pd.read_csv(args.data_dir / "test_predictions.csv")
    support = predictions[LABEL].value_counts().sort_index().sort_values(ascending=False, kind="stable")
    classes = support.index.tolist()
    cell_labels = [f"{label}  (n={support[label]:,})" for label in classes]
    per_class = pd.read_csv(args.metrics_dir / "per_class_scores.csv")
    f1 = per_class.pivot(index="cell_type", columns="representation", values="f1").loc[classes]
    matrices = {}
    for name, column in (
        ("PCA", "pca_prediction"), (WHOLE, "whole_human_prediction"), (CP, "scgpt_cp_prediction"),
    ):
        matrix = confusion_matrix(predictions[LABEL], predictions[column], labels=classes)
        assert matrix.sum() == len(predictions)
        np.testing.assert_allclose(2 * np.diag(matrix) / (matrix.sum(0) + matrix.sum(1)), f1[name])
        matrices[display_names[name]] = matrix

    pca_scores = scores.loc[scores.representation.eq("PCA")].copy()
    pca_scores["n_pcs"] = pca_scores["n_pcs"].astype(int)
    score_figure = plot_classifier_scores(
        pca_scores, scores.loc[~scores.representation.eq("PCA")], study=args.study
    )
    save(score_figure, args.output_dir / "pca_checkpoint_comparison.png")
    save(plot_class_f1(f1, cell_labels, display_names, args.study), args.output_dir / "per_class_f1.png")
    save(
        plot_confusion(
            matrices, classes, cell_labels, study=args.study,
            colors={display_names[name]: color for name, color in COLORS.items()},
        ),
        args.output_dir / "confusion_matrices.png",
    )
    save(plot_scree(pca, study=args.study, marks=tuple(sorted({selected_pcs, 512})),
                    linear_head=args.scree_linear_head),
         args.output_dir / "pca_scree.png")
    pca.file.close()


if __name__ == "__main__":
    main()
