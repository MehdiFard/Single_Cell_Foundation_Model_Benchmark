"""Visualize atlas benchmark results and shared held-out UMAP layouts."""

import argparse
from math import ceil
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from scripts.onek1k.full.analyze_onek1k_donors import plot_differences
from scripts.onek1k.full.evaluate_onek1k_full import METHODS
from scripts.onek1k.benchmark_200_donors.plot_benchmark_200 import COLORS, pick_rows, plot_class_f1, save
from scripts.onek1k.smoke_test.plot_smoke_classification import plot_confusion
from scripts.onek1k.smoke_test.plot_smoke_representations import GRID, INK, PANEL, plot_classifier_scores, plot_scree
from scripts.HIHA.full_frozen.prepare_atlas import CONFIG, load_config, output_dirs


def matrix_figure(matrices: dict, labels: list[str], counts: list[str], study: str) -> plt.Figure:
    if len(labels) <= 29:
        colors = {name: COLORS["PCA"] if name.startswith("PCA") else COLORS[name] for name in matrices}
        return plot_confusion(matrices, labels, counts, study=study, colors=colors, compact_counts=len(labels) > 14)
    # Fine-label panels have 5,041 entries each. Use color for recall and share a single scale.
    figure, axes = plt.subplots(1, len(matrices), figsize=(24, 11), layout="constrained")
    figure.suptitle(f"{study} · Held-out confusion matrices", fontsize=16, weight="bold", color=INK)
    for index, (axis, (name, matrix)) in enumerate(zip(axes, matrices.items())):
        support = matrix.sum(axis=1, keepdims=True)
        values = np.divide(matrix, support, out=np.zeros(matrix.shape, dtype=float), where=support > 0)
        image = axis.imshow(values, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(name, loc="left", weight="bold", color=INK)
        axis.set_xticks(np.arange(len(labels)), labels, rotation=90, fontsize=6.5)
        axis.set_yticks(np.arange(len(labels)), counts if index == 0 else [], fontsize=6.5)
        axis.tick_params(length=0)
        axis.set_xlabel("Predicted cell type")
    axes[0].set_ylabel("True cell type")
    figure.colorbar(image, ax=axes, format=PercentFormatter(1), label="Share of true class", shrink=.72, pad=.015)
    return figure


def classification(cfg: dict, size: str) -> None:
    data, metrics, figures = output_dirs(cfg, size)
    combined = []
    for level in cfg["levels"]:
        source = metrics / level
        dest = figures / level
        dest.mkdir(exist_ok=True)
        scores = pd.read_csv(source / "classifier_scores.csv")
        validation_selected = scores.selected_pca | scores.representation.ne("PCA")
        combined.append(scores.loc[validation_selected & scores.split.eq("test")].assign(level=level))
        best = int(scores.loc[scores.selected_pca, "dimensions"].unique().item())
        study = f"HIHA · {level}"
        display = {"PCA": f"PCA · {best} PCs", **{name: name for name in METHODS.values() if name != "PCA"}}
        pca_scores = scores.loc[scores.representation.eq("PCA")].copy()
        pca_scores["n_pcs"] = pca_scores.n_pcs.astype(int)
        save(plot_classifier_scores(pca_scores, scores.loc[scores.representation.ne("PCA")], study=study),
             dest / "pca_checkpoint_comparison.png")
        cases = pd.read_csv(source / "per_class_scores.csv")
        support = cases.loc[cases.representation.eq("PCA")].set_index("cell_type").test_cells.sort_index()
        support = support.sort_values(ascending=False, kind="stable")
        labels = support.index.tolist()
        tick_labels = [f"{label} ({count:,})" for label, count in support.items()]
        per_class = cases.pivot(index="cell_type", columns="representation", values="f1").loc[labels]
        save(plot_class_f1(per_class, tick_labels, display, study), dest / "per_class_f1.png")
        with np.load(source / "confusion_counts.npz", allow_pickle=False) as saved:
            order = pd.Index(saved["classes"]).get_indexer(labels)
            matrices = {display[name]: saved[key][np.ix_(order, order)] for key, name in METHODS.items()}
        save(matrix_figure(matrices, labels, tick_labels, study), dest / "confusion_matrices.png")
        if size == "full":
            per_donor = pd.read_csv(data / f"donor_scores_{level}.csv", dtype={"donor_id": str})
            donor_arrays = {key: frame.sort_values("donor_id")[["macro_f1", "accuracy"]].to_numpy()
                            for key, name in METHODS.items() for frame in [per_donor.loc[per_donor.representation.eq(name)]]}
            intervals = pd.read_csv(source / "paired_donor_bootstrap.csv")
            save(plot_differences(donor_arrays, intervals, study), dest / "donor_paired_differences.png")

    results = pd.concat(combined, ignore_index=True)
    figure, axis = plt.subplots(figsize=(7.6, 4.1), layout="constrained")
    levels = cfg["levels"]
    for name, marker in zip(METHODS.values(), ("o", "D", "s")):
        series = results.loc[results.representation.eq(name)].set_index("level").loc[levels, "macro_f1"]
        axis.plot(levels, series, marker=marker, color=COLORS[name], label=name, lw=2)
    axis.set(title="HIHA · Classification across annotation resolutions", ylabel="Held-out macro-F1")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=GRID)
    figure.legend(loc="outside lower center", ncols=3, frameon=False)
    save(figure, figures / "annotation_resolution_comparison.png")
    pca = ad.read_h5ad(data / "pca.h5ad", backed="r")
    try:
        save(plot_scree(pca, study="HIHA", marks=(512,), linear_head=50), figures / "pca_scree.png")
    finally:
        pca.file.close()


def stratified_rows(obs: pd.DataFrame, split: str, level: str, n: int, rng: np.random.Generator) -> np.ndarray:
    eligible = np.flatnonzero(obs.split.eq(split))
    if len(eligible) <= n:
        return eligible
    labels = obs[level].to_numpy()
    # Reserve points for fine labels so even the rarest class can be seen in the UMAPs.
    protected = []
    for label in np.unique(labels[eligible]):
        rows = eligible[labels[eligible] == label]
        protected.extend(rng.choice(rows, min(len(rows), 8), replace=False))
    remainder = rng.choice(np.setdiff1d(eligible, protected), n - len(protected), replace=False)
    return np.sort(np.concatenate((np.asarray(protected, dtype=int), remainder)))


def umaps(cfg: dict, size: str) -> None:
    from umap import UMAP

    data, _, figures = output_dirs(cfg, size)
    source = ad.read_h5ad(data / "pca.h5ad", backed="r")
    try:
        obs = source.obs
        rng = np.random.default_rng(cfg["seed"])
        train = stratified_rows(obs, "train", cfg["levels"][-1], 8000, rng)
        test = stratified_rows(obs, "test", cfg["levels"][-1], 12500, rng)
    finally:
        source.file.close()
    layouts = {}
    for key, name in METHODS.items():
        print(f"Fitting training UMAP for {name}", flush=True)
        source = ad.read_h5ad(data / f"{key}.h5ad", backed="r")
        try:
            pd.testing.assert_index_equal(source.obs_names, obs.index)
            matrix = source.X
            reducer = UMAP(n_neighbors=30, min_dist=.3, metric="euclidean", n_jobs=1,
                           random_state=cfg["seed"], transform_seed=cfg["seed"])
            reducer.fit(pick_rows(matrix, train, 512))
            layouts[name] = reducer.transform(pick_rows(matrix, test, 512))
            if not np.isfinite(layouts[name]).all():
                raise ValueError(f"Nonfinite test UMAP coordinates for {name}.")
        finally:
            source.file.close()
    for level in cfg["levels"]:
        dest = figures / level
        dest.mkdir(exist_ok=True)
        labels = obs[level].to_numpy()[test]
        names = np.unique(labels)
        palette = plt.get_cmap("turbo")(np.linspace(.03, .96, len(names)))
        rng = np.random.default_rng(cfg["seed"])
        colors = dict(zip(names, palette[rng.permutation(len(names))]))
        figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.6 + .26 * ceil(len(names) / 6)), layout="constrained")
        for axis, (name, coords) in zip(axes, layouts.items()):
            for cell_type, mask in sorted(((label, labels == label) for label in names), key=lambda item: -item[1].sum()):
                axis.scatter(*coords[mask].T, c=[colors[cell_type]], s=4.5, alpha=.85, linewidths=0)
            # Square limits keep equal coordinate scaling and the same panel size for every layout.
            lower, upper = coords.min(axis=0), coords.max(axis=0)
            center = (lower + upper) / 2
            radius = max(float((upper - lower).max()) * .54, .5)
            axis.set(title=f"{name} · 512 PCs" if name == "PCA" else name, aspect="equal",
                     xlim=(center[0] - radius, center[0] + radius), ylim=(center[1] - radius, center[1] + radius),
                     xticks=[], yticks=[])
            axis.set_facecolor(PANEL)
            for spine in axis.spines.values():
                spine.set_edgecolor(GRID)
        handles = [Line2D([], [], ls="none", marker="o", markersize=3.5, color=colors[label], label=label) for label in names]
        figure.suptitle(f"HIHA · {level} · {len(test):,} held-out cells", fontsize=15, weight="bold", color=INK)
        figure.legend(handles=handles, loc="outside lower center", ncols=6, fontsize=8, frameon=False)
        save(figure, dest / "representation_umaps.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("classification", "umap"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--size", choices=("full", "smoke_test"), default="full")
    args = parser.parse_args()
    (classification if args.stage == "classification" else umaps)(load_config(args.config), args.size)


if __name__ == "__main__":
    main()
