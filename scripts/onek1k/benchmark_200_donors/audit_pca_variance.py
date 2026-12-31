"""Check saved PCA variance against the original training matrix and gene scaling."""

import argparse
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy.linalg import eigvalsh

from scripts.onek1k.smoke_test.evaluate_pca_dimensions import PCA_DIMENSIONS


def audit(counts: ad.AnnData, pca: ad.AnnData) -> pd.DataFrame:
    # Recreate the fitted input in the stored gene order, using only training cells.
    fit = pca.uns["pca_baseline"]
    pd.testing.assert_index_equal(counts.obs_names, pca.obs_names)
    pd.testing.assert_series_equal(counts.obs["split"], pca.obs["split"], check_categorical=False)
    training = counts[counts.obs["split"].eq("train")].copy()
    sc.pp.normalize_total(training, target_sum=fit["normalization_target"])
    sc.pp.log1p(training)
    x = training[:, fit["hvg_ensembl_ids"]].X.astype(np.float64).tocsr()
    x.eliminate_zeros()
    means = np.asarray(x.mean(axis=0)).ravel()
    np.testing.assert_allclose(means, fit["gene_means"], rtol=1e-4, atol=1e-6)

    # The covariance trace is the sum of sample variances across every input gene.
    # This sparse cross-product avoids densifying the full training expression matrix.
    covariance = ((x.T @ x).toarray() - x.shape[0] * np.outer(means, means)) / (x.shape[0] - 1)
    gene_variance = covariance.diagonal()
    total = gene_variance.sum()
    saved_variance = pca.var["explained_variance"].to_numpy(dtype=float)
    saved_ratio = pca.var["explained_variance_ratio"].to_numpy(dtype=float)
    np.testing.assert_allclose(saved_variance / total, saved_ratio, rtol=1e-4, atol=1e-9)

    # PCA on z-scored genes diagonalizes the correlation matrix. Drop constant genes before scaling.
    variable = gene_variance > 0
    gene_sd = np.sqrt(gene_variance[variable])
    correlation = covariance[np.ix_(variable, variable)] / gene_sd[:, None] / gene_sd[None, :]
    scaled_variance = eigvalsh(correlation)[::-1][:pca.n_vars]
    scaled_ratio = scaled_variance / correlation.trace()

    print(f"PCA input shape: {x.shape}")
    print(f"PCA components shape: {fit['loadings'].shape}")
    print(f"Input variance: {total:.6f}; variance retained: {saved_variance.sum():.6f}")
    print("First 10 PCs (%):", np.round(saved_ratio[:10] * 100, 4))
    print(f"PC {len(saved_ratio)} (%): {saved_ratio[-1] * 100:.6f}")
    print("Gene variance percentiles (10th, 50th, 90th):", np.percentile(gene_variance, [10, 50, 90]))
    print("Gene detection percentiles (10th, 50th, 90th; number of cells):",
          np.percentile(x.getnnz(axis=0), [10, 50, 90]))
    print("Centered-only variance in the 100 highest-variance genes:",
          f"{np.sort(gene_variance)[-100:].sum() / total:.2%}")

    spectrum = pd.DataFrame({
        "pc": np.arange(1, pca.n_vars + 1),
        "centered_only_percent": saved_ratio * 100,
        "unit_variance_genes_percent": scaled_ratio * 100,
        "centered_only_cumulative_percent": np.cumsum(saved_ratio) * 100,
        "unit_variance_genes_cumulative_percent": np.cumsum(scaled_ratio) * 100,
    })
    print(spectrum.loc[spectrum.pc.isin(PCA_DIMENSIONS), [
        "pc", "centered_only_cumulative_percent", "unit_variance_genes_cumulative_percent",
    ]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return spectrum


def plot_spectrum(spectrum: pd.DataFrame, study: str) -> plt.Figure:
    # The linear view shows the steepest changes. The log view preserves the small tail values.
    figure, (linear, log, cumulative) = plt.subplots(1, 3, figsize=(13.8, 4.5), layout="constrained")
    figure.suptitle(f"{study} · Explained variance on training cells", weight="bold", fontsize=15)
    first = spectrum.head(50)
    for key, color, label in (
        ("centered_only", "#285F8F", "Centered genes"),
        ("unit_variance_genes", "#B34D28", "Centered and scaled genes"),
    ):
        linear.plot(first.pc, first[f"{key}_percent"], color=color, lw=1.5, marker="o", ms=2.8, label=label)
        log.plot(spectrum.pc, spectrum[f"{key}_percent"], color=color, lw=1.7)
        cumulative.plot(spectrum.pc, spectrum[f"{key}_cumulative_percent"], color=color, lw=1.7)
        marks = spectrum.loc[spectrum.pc.isin(PCA_DIMENSIONS)]
        cumulative.scatter(marks.pc, marks[f"{key}_cumulative_percent"], color=color, s=17, zorder=3)

    linear.set(title="First 50 PCs", xlabel="Principal component", ylabel="Variance per PC", ylim=(0, None))
    log.set(title="All retained PCs", xlabel="Principal component", ylabel="Variance per PC", yscale="log")
    cumulative.set(title="Cumulative variance", xlabel="PCs retained", ylabel="Total variance explained",
                   ylim=(0, 103))
    cumulative.set_xticks([k for k in PCA_DIMENSIONS if k != 25 and k <= spectrum.pc.iloc[-1]])
    for axis in (linear, log, cumulative):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#DCE5EB")
        axis.set_axisbelow(True)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    log.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--pca", type=Path, required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.figure, args.metrics):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    spectrum = audit(ad.read_h5ad(args.counts), ad.read_h5ad(args.pca))
    figure = plot_spectrum(spectrum, args.study)
    with args.metrics.open("x", encoding="utf-8", newline="") as output:
        spectrum.to_csv(output, index=False)
    with args.figure.open("xb") as output:
        figure.savefig(output, format="png", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    main()
