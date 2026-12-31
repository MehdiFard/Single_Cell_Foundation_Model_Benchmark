"""Plot PCA variance, held-out UMAPs, or classifier scores for the OneK1K smoke test."""

import argparse
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator, PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd


FIGURES = {
    "scree": "onek1k_smoke_pca_scree.png",
    "umap": "onek1k_smoke_representation_umap.png",
    "checkpoint-umap": "onek1k_smoke_checkpoint_umap.png",
    "comparison": "onek1k_smoke_pca_checkpoint_comparison.png",
}
SEED = 2026
INK = "#233548"
MUTED = "#596D7E"
GRID = "#DCE5EB"
PANEL = "#F8FAFC"
PCA_COLOR = "#285F8F"
CHECKPOINT_STYLES = {
    "scGPT whole-human": ("#287B6D", (0, (6, 3))),
    "scGPT_CP": ("#B34D28", (0, (2, 2))),
}
CELL_TYPE_COLORS = {
    "B_IN": "#365DA8",
    "B_MEM": "#E39126",
    "CD4_ET": "#237C55",
    "CD4_NC": "#C34859",
    "CD4_Sox4": "#7851AC",
    "CD8_ET": "#A06044",
    "CD8_NC": "#CF72AB",
    "CD8_S100B": "#616E82",
    "DC": "#A08C1C",
    "Mono_C": "#0B8D9D",
    "Mono_NC": "#6BADD1",
    "NK": "#7DA948",
    "NK_R": "#A78CC9",
    "Plasma": "#EA9991",
}


def plot_scree(
    pca: ad.AnnData, *, study: str = "OneK1K smoke test", marks: tuple[int, ...] = (50, 512),
    linear_head: int = 0,
) -> plt.Figure:
    # Explained-variance ratios come from the training fit and use its total gene variance.
    variance = pca.var["explained_variance_ratio"].to_numpy()
    components = np.arange(1, len(variance) + 1)
    cumulative = variance.cumsum()
    panel_count = 3 if linear_head else 2
    figure, axes = plt.subplots(1, panel_count, figsize=(14.3 if linear_head else 11.6, 4.5), layout="constrained")
    scree, total = axes[-2:]
    figure.suptitle(f"{study} · PCA variance in training cells", fontsize=14, weight="bold")
    if linear_head:
        first = slice(0, linear_head)
        axes[0].plot(components[first], variance[first], color=PCA_COLOR, lw=1.5, marker="o", ms=2.6)
        axes[0].set(title=f"First {linear_head} PCs", xlabel="Principal component",
                    ylabel="Training variance per PC", ylim=(0, None))
        axes[0].yaxis.set_major_formatter(PercentFormatter(1))

    # A log scale makes the contribution of later PCs visible next to the large early components.
    scree.plot(components, variance, color="#285F8F", lw=1.7)
    scree.set(yscale="log", xlabel="Principal component", ylabel="Training variance per PC")
    scree.set_title("Scree plot", loc="left")
    scree.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))

    total.plot(components, cumulative, color="#285F8F", lw=1.9)
    total.set(xlabel="Number of PCs retained", ylabel="Cumulative training variance", ylim=(0, 1.04))
    total.set_title("Cumulative variance", loc="left")
    total.yaxis.set_major_formatter(PercentFormatter(1))

    # Mark the two dimensions used by the classification diagnostic.
    for n_pcs in marks:
        value = cumulative[n_pcs - 1]
        scree.axvline(n_pcs, lw=1, color="#A4AEB8", linestyle="--")
        total.axvline(n_pcs, lw=1, color="#A4AEB8", linestyle="--")
        total.scatter(n_pcs, value, s=35, color="#B34D28", zorder=3)
        offset = (9, -15) if n_pcs < max(marks) else (-11, -17)
        total.annotate(
            f"{n_pcs} PCs · {value:.1%}", (n_pcs, value), offset,
            textcoords="offset points", ha="left" if n_pcs < max(marks) else "right", color="#8C391E",
        )
        print(f"First {n_pcs} PCs explain {value:.2%} of training variance.")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#E4E9ED")
        axis.set_axisbelow(True)
    return figure


def plot_umaps(
    representations: tuple[tuple[str, np.ndarray], ...],
    obs: pd.DataFrame,
    *,
    study: str = "OneK1K smoke test",
    train_limit: int | None = None,
    point_size: float = 13,
) -> plt.Figure:
    from umap import UMAP

    train = obs["split"].eq("train").to_numpy()
    test = obs["split"].eq("test").to_numpy()
    train_rows = np.flatnonzero(train)
    if train_limit is not None and train_limit < len(train_rows):
        # Use one fixed training-cell sample for all visualization layouts.
        train_rows = np.sort(np.random.default_rng(SEED).choice(train_rows, train_limit, replace=False))
    labels = obs.loc[test, "cell_type_2"].to_numpy()
    cell_types, cell_counts = np.unique(labels, return_counts=True)
    draw_order = cell_types[np.argsort(-cell_counts, kind="stable")]
    fallback_colors = plt.get_cmap("tab20").colors
    colors = {
        name: CELL_TYPE_COLORS.get(name, fallback_colors[index % len(fallback_colors)])
        for index, name in enumerate(cell_types)
    }

    # The bottom row holds one shared legend. Test labels are used only to color points.
    panels = len(representations)
    figure = plt.figure(figsize=(4.55 * panels + 0.15, 5.4), layout="constrained")
    grid = figure.add_gridspec(2, panels, height_ratios=(1, 0.18))
    legend_axis = figure.add_subplot(grid[1, :])
    legend_axis.set_axis_off()
    axes = [figure.add_subplot(grid[0, column]) for column in range(panels)]
    figure.suptitle(
        f"{study} · UMAPs of {test.sum():,} held-out cells",
        fontsize=15, weight="bold", color=INK,
    )

    # Fit separate layouts on training donors and transform the same test cells in each layout.
    for axis, (name, matrix) in zip(axes, representations):
        print(f"Fitting UMAP on training cells for {name}.", flush=True)
        reducer = UMAP(
            n_neighbors=30, min_dist=0.3, metric="euclidean",
            random_state=SEED, transform_seed=SEED, n_jobs=1,
        )
        reducer.fit(matrix[train_rows])
        test_coordinates = reducer.transform(matrix[test])
        if test_coordinates.shape != (test.sum(), 2) or not np.isfinite(test_coordinates).all():
            raise RuntimeError(f"Unexpected test coordinates for {name}.")

        # Draw rarer labels last so their points remain visible in crowded regions.
        for cell_type in draw_order:
            axis.scatter(
                *test_coordinates[labels == cell_type].T,
                label=cell_type, color=colors[cell_type], s=point_size, alpha=0.9,
                edgecolors="white", linewidths=0.25,
            )
        # Square limits preserve each layout's aspect ratio and leave space at the edges.
        center = (test_coordinates.min(axis=0) + test_coordinates.max(axis=0)) / 2
        radius = max(0.5, np.ptp(test_coordinates, axis=0).max() * 0.55)
        axis.set_xlim(center[0] - radius, center[0] + radius)
        axis.set_ylim(center[1] - radius, center[1] + radius)
        axis.set_title(name, loc="left", fontsize=11, color=INK, weight="bold", pad=9)
        axis.set_facecolor(PANEL)
        axis.set_aspect("equal", adjustable="box")
        axis.set(xticks=[], yticks=[])
        for spine in axis.spines.values():
            spine.set_edgecolor(GRID)

    handles, names = axes[0].get_legend_handles_labels()
    by_type = dict(zip(names, handles))
    legend_axis.legend(
        [by_type[cell_type] for cell_type in cell_types], cell_types,
        loc="center", ncols=min(7, len(cell_types)), frameon=False,
        fontsize=8.5, markerscale=1.5, handletextpad=0.3, columnspacing=1.4,
        labelcolor=INK,
    )
    return figure


def plot_classifier_scores(
    pca_scores: pd.DataFrame, checkpoint_scores: pd.DataFrame, *, study: str = "OneK1K smoke test"
) -> plt.Figure:
    # PCA varies with the number of PCs. Each checkpoint has one score and is drawn as a reference.
    pca_test = pca_scores.loc[pca_scores["split"].eq("test")].sort_values("n_pcs")
    pc_counts = pca_test["n_pcs"].to_numpy()
    checkpoint_test = checkpoint_scores.loc[checkpoint_scores["split"].eq("test")]
    checkpoint_test = checkpoint_test.set_index("representation").loc[list(CHECKPOINT_STYLES)]

    figure = plt.figure(figsize=(11.1, 5.0), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.09, h_pad=0.075)
    grid = figure.add_gridspec(2, 2, height_ratios=(1, 0.12))
    axes = (figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]))
    legend_axis = figure.add_subplot(grid[1, :])
    figure.suptitle(
        f"{study} · held-out classification by representation",
        fontsize=15, weight="bold", color=INK,
    )
    for axis, column, title in zip(axes, ("macro_f1", "accuracy"), ("Macro-F1", "Accuracy")):
        scores = pca_test[column].to_numpy()
        references = checkpoint_test[column]
        value_format = ".4f" if column == "macro_f1" else ".1%"
        axis.set_facecolor(PANEL)
        axis.plot(
            pc_counts, scores, label="PCA sweep", color=PCA_COLOR, lw=2.4,
            marker="o", markersize=6.5, markeredgecolor="white", markeredgewidth=0.9, zorder=3,
        )
        for name, (color, pattern) in CHECKPOINT_STYLES.items():
            axis.axhline(references[name], label=name, color=color, ls=pattern, lw=1.8)
        # Label the lower reference below its line and the upper one above its line.
        for side, (name, value) in zip((-1, 1), references.sort_values(kind="stable").items()):
            axis.annotate(
                format(value, value_format), (1, value), (-7, side * 6),
                xycoords=("axes fraction", "data"), textcoords="offset points",
                ha="right", va="bottom" if side > 0 else "top",
                fontsize=9, color=CHECKPOINT_STYLES[name][0], weight="bold", zorder=5,
                bbox={"facecolor": PANEL, "edgecolor": "none", "pad": 1},
            )
        for count, value in zip(pc_counts, scores):
            axis.annotate(
                format(value, value_format), (count, value), (0, 9), textcoords="offset points",
                ha="center", fontsize=9, color=PCA_COLOR, zorder=4,
                bbox={"facecolor": PANEL, "edgecolor": "none", "pad": 1},
            )
        scores_with_references = np.r_[scores, references.to_numpy()]
        span = max(np.ptp(scores_with_references), 0.01)
        axis.set_ylim(
            max(0, scores_with_references.min() - span * 0.18),
            min(1.04, scores_with_references.max() + span * 0.27),
        )
        axis.set_xscale("log", base=2)
        # Leave room at the right edge for the checkpoint labels.
        axis.set_xlim(pc_counts[0] / 1.25, pc_counts[-1] * 1.7)
        axis.set_xticks(pc_counts, [str(count) for count in pc_counts])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.set_title(title, loc="left", fontsize=12, color=INK, weight="bold", pad=8)
        axis.set_xlabel("Number of PCs (log scale)", color=MUTED)
        axis.grid(axis="y", color=GRID)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color(GRID)
        axis.tick_params(colors=MUTED, length=0)
    axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))

    # One key applies to both metrics and distinguishes the solid sweep from checkpoint references.
    legend_axis.set_axis_off()
    handles, names = axes[0].get_legend_handles_labels()
    legend_axis.legend(
        handles, names, loc="center", ncols=3, frameon=False,
        labelcolor=INK, fontsize=10, handlelength=3.0, columnspacing=2.0,
    )
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=FIGURES, default="scree")
    parser.add_argument(
        "--pca", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_pca512.h5ad")
    )
    parser.add_argument(
        "--scgpt-cp", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_scgpt.h5ad")
    )
    parser.add_argument(
        "--whole-human", type=Path,
        default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_scgpt_whole_human.h5ad"),
    )
    parser.add_argument(
        "--pca-scores", type=Path, default=Path("results/metrics/onek1k/smoke_test/onek1k_smoke_pca_sweep.csv")
    )
    parser.add_argument(
        "--checkpoint-scores", type=Path,
        default=Path("results/metrics/onek1k/smoke_test/onek1k_smoke_checkpoint_comparison.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures/onek1k/smoke_test"))
    args = parser.parse_args()

    path = args.output_dir / FIGURES[args.figure]
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{path} already exists. Choose a new --output-dir.")

    if args.figure == "comparison":
        figure = plot_classifier_scores(pd.read_csv(args.pca_scores), pd.read_csv(args.checkpoint_scores))
    elif args.figure == "checkpoint-umap":
        cp, whole = ad.read_h5ad(args.scgpt_cp), ad.read_h5ad(args.whole_human)
        pd.testing.assert_frame_equal(cp.obs, whole.obs, check_categorical=False)
        figure = plot_umaps(
            (("scGPT whole-human · 512 dimensions", whole.X), ("scGPT_CP · 512 dimensions", cp.X)),
            cp.obs,
        )
    else:
        pca = ad.read_h5ad(args.pca)
        if pca.n_vars < 512:
            raise ValueError("The PCA file must contain at least 512 components.")
        if args.figure == "scree":
            figure = plot_scree(pca)
        else:
            cp = ad.read_h5ad(args.scgpt_cp)
            pd.testing.assert_frame_equal(pca.obs, cp.obs, check_categorical=False)
            figure = plot_umaps(
                (("PCA · 50 PCs", pca.X[:, :50]), ("PCA · 512 PCs", pca.X[:, :512]),
                 ("scGPT_CP · 512 dimensions", cp.X)),
                pca.obs,
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=200)
    plt.close(figure)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
