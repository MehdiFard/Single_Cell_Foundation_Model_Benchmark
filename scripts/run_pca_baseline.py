"""Fit a training-donor PCA baseline and project every OneK1K smoke-test cell."""

import argparse
from pathlib import Path

import anndata as ad
from anndata.experimental import write_elem
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse
from sklearn.decomposition import PCA


# Use a fixed library-size target and Seurat-style dispersion to rank genes.
TARGET_SUM = 10_000
HVG_FLAVOR = "seurat"


def select_hvgs(training: ad.AnnData, n_hvg: int, eligible: np.ndarray | None = None) -> np.ndarray:
    # Rank dispersion using training cells and, when specified, only eligible genes.
    candidates = training if eligible is None else training[:, eligible].copy()
    sc.pp.highly_variable_genes(candidates, flavor=HVG_FLAVOR, n_top_genes=n_hvg)
    ranked = candidates.var["highly_variable"].to_numpy()
    if eligible is None:
        return ranked
    selected = np.zeros(training.n_vars, dtype=bool)
    selected[eligible] = ranked
    return selected


def project_pca(
    counts: ad.AnnData, train: np.ndarray, selected: np.ndarray, n_components: int,
    svd_solver: str, seed: int, *, scale_genes: bool = False,
) -> tuple[PCA, np.ndarray]:
    if int(selected.sum()) < n_components:
        raise ValueError(f"Only {selected.sum()} variable genes were found for {n_components} PCs.")

    # Optionally divide each gene by its training standard deviation. PCA fits the centering.
    expression = counts.X[:, selected]
    if issparse(expression):
        expression = expression.toarray()
    if scale_genes:
        gene_sd = expression[train].std(axis=0, ddof=1, dtype=np.float64)
        if np.any(~np.isfinite(gene_sd) | (gene_sd <= 0)):
            raise ValueError("Unit-variance PCA requires nonconstant training genes.")
        np.divide(expression, gene_sd, out=expression)
    pca = PCA(n_components=n_components, svd_solver=svd_solver, random_state=seed)
    pca.fit(expression[train])
    scores = pca.transform(expression)
    if not np.isfinite(scores).all():
        raise RuntimeError("PCA returned a non-finite score.")
    return pca, scores


def fit_pca(
    counts: ad.AnnData, train: np.ndarray, n_hvg: int, n_components: int, svd_solver: str, seed: int,
    *, min_detected_cells: int = 0,
) -> tuple[PCA, np.ndarray, np.ndarray]:
    training = counts[train].copy()
    eligible = None
    if min_detected_cells:
        detections = np.asarray((training.X > 0).sum(axis=0)).ravel()
        eligible = detections >= min_detected_cells
    selected = select_hvgs(training, n_hvg, eligible)
    pca, scores = project_pca(counts, train, selected, n_components, svd_solver, seed)
    return pca, selected, scores


def main() -> None:
    # Read the count H5AD and set the baseline dimensions. Defaults are 2,000 genes and 50 PCs.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--h5ad", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_counts.h5ad")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_pca.h5ad")
    )
    parser.add_argument("--n-hvg", type=int, default=2000)
    parser.add_argument("--n-components", type=int, default=50)
    parser.add_argument("--svd-solver", choices=("randomized", "full"), default="randomized")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    # Check the requested dimensions and protect an existing PCA output.
    if args.n_hvg < 1 or args.n_components < 1:
        parser.error("--n-hvg and --n-components must be positive.")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"{args.output} already exists. Choose a new --output path.")

    # Recover the donor assignments from obs and check that each donor has one split.
    counts = ad.read_h5ad(args.h5ad)
    train = counts.obs["split"].eq("train").to_numpy()
    n_train = int(train.sum())
    if not counts.obs_names.is_unique or not counts.var_names.is_unique:
        raise ValueError("Expected unique cell barcodes and gene IDs.")
    if counts.obs.groupby("donor_id", observed=True)["split"].nunique().gt(1).any():
        raise ValueError("A donor appears in more than one split.")
    if n_train < args.n_components or args.n_hvg > counts.n_vars:
        raise ValueError("Requested too many PCA components or variable genes for this input.")

    # The fixed target normalizes each cell independently of the other cells.
    sc.pp.normalize_total(counts, target_sum=TARGET_SUM)
    # log1p means log(1 + x). It compresses large counts and keeps zeros at zero.
    sc.pp.log1p(counts)

    pca, selected, scores = fit_pca(counts, train, args.n_hvg, args.n_components, args.svd_solver, args.seed)
    n_hvg = int(selected.sum())

    # Output X holds cell-by-PC scores. Store each PC's training variance in var.
    components = pd.DataFrame(
        {
            "explained_variance": pca.explained_variance_,
            "explained_variance_ratio": pca.explained_variance_ratio_,
        },
        index=[f"PC{i}" for i in range(1, args.n_components + 1)],
    )
    # Preserve cell labels and save the gene order, means, and loadings needed to repeat projection.
    result = ad.AnnData(
        X=scores,
        obs=counts.obs.copy(),
        var=components,
        uns={
            "pca_baseline": {
                "input": str(args.h5ad),
                "training_cells": n_train,
                "training_donors": counts.obs.loc[train, "donor_id"].nunique(),
                "normalization_target": TARGET_SUM,
                "transformation": "log1p",
                "hvg_flavor": HVG_FLAVOR,
                "hvg_requested": args.n_hvg,
                "hvg_ensembl_ids": counts.var_names[selected].to_numpy(),
                "hvg_feature_names": counts.var.loc[selected, "feature_name"].to_numpy(),
                "gene_means": pca.mean_,
                "loadings": pca.components_,
                "svd_solver": pca.svd_solver,
                "seed": args.seed,
            }
        },
    )
    # Compress the H5AD and use exclusive creation to protect prior runs.
    result.strings_to_categoricals()
    with h5py.File(args.output, "x") as stream:
        write_elem(stream, "/", result, dataset_kwargs={"compression": "gzip"})

    # Report the fitted sample size and how much training variation the retained PCs capture.
    print(f"Fitted PCA on {n_train:,} training cells using {n_hvg:,} variable genes.")
    print(f"Training variance explained by {result.n_vars} PCs: {pca.explained_variance_ratio_.sum():.2%}")
    print(f"Saved {result.n_obs:,} cells x {result.n_vars} PCA scores to {args.output}")


if __name__ == "__main__":
    main()
