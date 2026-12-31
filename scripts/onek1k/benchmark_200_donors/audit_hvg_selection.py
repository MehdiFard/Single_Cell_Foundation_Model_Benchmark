"""Reproduce the OneK1K HVG ranking and describe the selected genes' training variance."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc


def audit(counts: ad.AnnData, pca: ad.AnnData) -> pd.DataFrame:
    # Recover the original training genes, preserving both cell and gene order.
    fit = pca.uns["pca_baseline"]
    pd.testing.assert_index_equal(counts.obs_names, pca.obs_names)
    pd.testing.assert_series_equal(counts.obs["split"], pca.obs["split"], check_categorical=False)
    training = counts[counts.obs["split"].eq("train")].copy()
    detections = np.asarray((training.X > 0).sum(axis=0)).ravel()
    sc.pp.normalize_total(training, target_sum=fit["normalization_target"])
    sc.pp.log1p(training)
    sc.pp.highly_variable_genes(training, flavor=fit["hvg_flavor"], n_top_genes=fit["hvg_requested"])
    selected = training.var["highly_variable"].to_numpy()
    pd.testing.assert_index_equal(training.var_names[selected], pd.Index(fit["hvg_ensembl_ids"]), check_names=False)

    # Express each gene's sample variance as a fraction of the total across the selected genes.
    expression = training.X[:, selected].astype(np.float64)
    means = np.asarray(expression.mean(axis=0)).ravel()
    mean_squares = np.asarray(expression.power(2).mean(axis=0)).ravel()
    variance = (mean_squares - means ** 2) * training.n_obs / (training.n_obs - 1)
    genes = training.var.loc[selected, ["feature_name", "dispersions_norm"]].rename_axis("ensembl_id").reset_index()
    genes = genes.assign(
        detected_training_cells=detections[selected],
        detection_percent=100 * detections[selected] / training.n_obs,
        mean_log_normalized_expression=means,
        sample_variance=variance,
        percent_of_total_hvg_variance=100 * variance / variance.sum(),
    ).sort_values("sample_variance", ascending=False, kind="stable", ignore_index=True)
    genes.insert(0, "variance_rank", np.arange(1, len(genes) + 1))

    # Document how many candidate genes pass each cutoff before selecting any new HVGs.
    print(f"Reproduced all {len(genes):,} HVGs among {training.n_vars:,} genes across {training.n_obs:,} training cells.")
    for minimum in (1, 2, 10, 25, 250):
        print(f"Detected in <{minimum:,} cells: {(detections[selected] < minimum).sum():,} selected HVGs. "
              f"Detected in ≥{minimum:,} cells: {(detections >= minimum).sum():,} candidate genes.")
    print(f"Median selected detections: {np.median(detections[selected]):g}")
    print(f"Top 100 share of variance: {genes.head(100)['percent_of_total_hvg_variance'].sum():.2f}%")
    print(genes.head(12).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return genes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=Path("data/processed/onek1k/benchmark_200_donors/counts.h5ad"))
    parser.add_argument("--pca", type=Path, default=Path("data/processed/onek1k/benchmark_200_donors/pca.h5ad"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/metrics/onek1k/benchmark_200_donors"))
    args = parser.parse_args()
    tables = (args.output_dir / "hvg_variance_ranking.csv", args.output_dir / "hvg_top_100_by_variance.csv")
    for path in tables:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)

    genes = audit(ad.read_h5ad(args.counts), ad.read_h5ad(args.pca))
    for path, table in zip(tables, (genes, genes.head(100))):
        with path.open("x", encoding="utf-8", newline="") as output:
            table.to_csv(output, index=False)


if __name__ == "__main__":
    main()
