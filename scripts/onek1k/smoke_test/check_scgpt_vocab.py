"""Measure how much of the OneK1K input maps to the scGPT_CP checkpoint vocabulary."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np


def main() -> None:
    # Use the same count file and checkpoint directory as the inference script.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--h5ad", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_counts.h5ad")
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models/scGPT_CP"))
    args = parser.parse_args()

    # The vocabulary maps feature names to the token IDs scGPT recognizes.
    vocab = json.loads((args.model_dir / "vocab.json").read_text(encoding="utf-8"))
    adata = ad.read_h5ad(args.h5ad)
    genes = adata.var["feature_name"]
    matched = genes.isin(vocab).to_numpy()
    # A feature is expressed in this subset if its count is positive in at least one cell.
    observed = np.asarray(adata.X.sum(axis=0)).ravel() > 0
    total_counts = adata.X.sum()
    if not np.any(observed):
        raise ValueError(f"{args.h5ad} contains no expressed features.")

    # Keep the match step identical to scGPT: compare feature_name to vocabulary keys.
    # Select matching gene columns and count the cells and features they cover.
    matched_counts = adata.X[:, matched]
    cells_with_matches = np.count_nonzero(
        np.asarray(matched_counts.sum(axis=1)).ravel()
    )
    matched_observed = np.count_nonzero(matched & observed)
    observed_genes = np.count_nonzero(observed)

    # Separate coverage of annotated genes, expressed genes, counts, and individual cells.
    print(f"Checkpoint vocabulary: {len(vocab):,} entries")
    print(f"Input: {adata.n_obs:,} cells x {adata.n_vars:,} features")
    print(f"Matching annotated features: {matched.sum():,}/{adata.n_vars:,} ({matched.mean():.2%})")
    print(
        f"Matching expressed features: {matched_observed:,}/{observed_genes:,} "
        f"({matched_observed / observed_genes:.2%})"
    )
    print(f"Counts retained by vocabulary matching: {matched_counts.sum() / total_counts:.2%}")
    print(f"Cells with matched expression: {cells_with_matches:,}/{adata.n_obs:,}")


if __name__ == "__main__":
    main()
