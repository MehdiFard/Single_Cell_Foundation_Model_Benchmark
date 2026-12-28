"""Plot the training PCA spectrum or held-out UMAPs for the OneK1K smoke test."""

import argparse
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


FIGURES = {
    "scree": "onek1k_smoke_pca_scree.png",
    "umap": "onek1k_smoke_representation_umap.png",
}
SEED = 2026
COLORS = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 5, 9, 13, 17, 19, 3, 7, 11, 15)


def plot_scree(pca: ad.AnnData) -> plt.Figure:
    # Explained-variance ratios come from the training fit and use its total gene variance.
    variance = pca.var["explained_variance_ratio"].to_numpy()
    components = np.arange(1, len(variance) + 1)
    cumulative = variance.cumsum()
    figure, (scree, total) = plt.subplots(1, 2, figsize=(11.6, 4.5), layout="constrained")
    figure.suptitle("OneK1K smoke test · PCA variance in training cells", fontsize=14, weight="bold")

    # A log scale makes the contribution of later PCs visible next to the large early components.
    scree.plot(components, variance, color="#285F8F", lw=1.7)
    scree.set(yscale="log", xlabel="Principal component", ylabel="Training variance per PC")
    scree.set_title("Scree plot", loc="left")
    scree.yaxis.set_major_formatter(PercentFormatter(1, decimals=None))

    total.plot(components, cumulative, color="#285F8F", lw=1.9)
    total.set(xlabel="Number of PCs retained", ylabel="Cumulative training variance", ylim=(0, 1.04))
    total.set_title("Cumulative variance", loc="left")
    total.yaxis.set_major_formatter(PercentFormatter(1))

    # Mark the two dimensions used by the classification diagnostic.
    for n_pcs in (50, 512):
        value = cumulative[n_pcs - 1]
        scree.axvline(n_pcs, lw=1, color="#A4AEB8", linestyle="--")
        total.axvline(n_pcs, lw=1, color="#A4AEB8", linestyle="--")
        total.scatter(n_pcs, value, s=35, color="#B34D28", zorder=3)
        offset = (9, -15) if n_pcs == 50 else (-11, -17)
        total.annotate(
            f"{n_pcs} PCs · {value:.1%}", (n_pcs, value), offset,
            textcoords="offset points", ha="left" if n_pcs == 50 else "right", color="#8C391E",
        )
        print(f"First {n_pcs} PCs explain {value:.2%} of training variance.")
    for axis in (scree, total):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#E4E9ED")
        axis.set_axisbelow(True)
    return figure


def plot_umaps(pca: ad.AnnData, scgpt_cp: ad.AnnData) -> plt.Figure:
    from umap import UMAP

    pd.testing.assert_frame_equal(pca.obs, scgpt_cp.obs, check_categorical=False)
    train = pca.obs["split"].eq("train").to_numpy()
    test = pca.obs["split"].eq("test").to_numpy()
    labels = pca.obs.loc[test, "cell_type_2"].to_numpy()
    cell_types = sorted(np.unique(labels))
    palette = plt.get_cmap("tab20").colors

    # The upper row holds one shared label legend. Test labels are used only to color points.
    figure = plt.figure(figsize=(13.6, 5.3), layout="constrained")
    grid = figure.add_gridspec(2, 3, height_ratios=(0.18, 1))
    legend_axis = figure.add_subplot(grid[0, :])
    legend_axis.set_axis_off()
    axes = [figure.add_subplot(grid[1, column]) for column in range(3)]
    figure.suptitle("OneK1K smoke test · UMAPs of held-out cells", fontsize=14, weight="bold")

    # Fit separate layouts on training donors and transform the same test cells in each layout.
    representations = (
        ("PCA · 50 PCs", pca.X[:, :50]),
        ("PCA · 512 PCs", pca.X[:, :512]),
        ("scGPT_CP · 512 dimensions", scgpt_cp.X),
    )
    for axis, (name, matrix) in zip(axes, representations):
        print(f"Fitting UMAP on training cells for {name}.", flush=True)
        reducer = UMAP(
            n_neighbors=30, min_dist=0.3, metric="euclidean",
            random_state=SEED, transform_seed=SEED, n_jobs=1,
        )
        reducer.fit(matrix[train])
        test_coordinates = reducer.transform(matrix[test])
        if test_coordinates.shape != (test.sum(), 2) or not np.isfinite(test_coordinates).all():
            raise RuntimeError(f"Unexpected test coordinates for {name}.")

        for i, cell_type in enumerate(cell_types):
            axis.scatter(
                *test_coordinates[labels == cell_type].T,
                label=cell_type, color=palette[COLORS[i]], s=11, alpha=0.85, linewidths=0,
            )
        axis.set_title(name, loc="left", fontsize=11)
        axis.set_aspect("equal", adjustable="datalim")
        axis.set(xticks=[], yticks=[])
        for spine in axis.spines.values():
            spine.set_edgecolor("#C9D3DB")

    handles, names = axes[0].get_legend_handles_labels()
    legend_axis.legend(handles, names, loc="center", ncols=7, frameon=False, fontsize=8, markerscale=1.35)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=FIGURES, default="scree")
    parser.add_argument(
        "--pca", type=Path, default=Path("data/processed/onek1k_smoke_pca512.h5ad")
    )
    parser.add_argument(
        "--scgpt-cp", type=Path, default=Path("data/processed/onek1k_smoke_scgpt.h5ad")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    path = args.output_dir / FIGURES[args.figure]
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{path} already exists. Choose a new --output-dir.")

    pca = ad.read_h5ad(args.pca)
    if pca.n_vars < 512:
        raise ValueError("The PCA file must contain at least 512 components.")
    figure = plot_scree(pca) if args.figure == "scree" else plot_umaps(pca, ad.read_h5ad(args.scgpt_cp))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=200)
    plt.close(figure)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
