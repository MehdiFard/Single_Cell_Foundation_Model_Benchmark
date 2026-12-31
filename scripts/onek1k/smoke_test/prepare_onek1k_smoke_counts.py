"""Build a count-level AnnData object from the OneK1K smoke-test manifest."""

import argparse
from pathlib import Path

from anndata import AnnData
from anndata._core.sparse_dataset import SparseDataset
from anndata.experimental import read_elem, write_elem
import h5py
import numpy as np
import pandas as pd

from scripts.onek1k.smoke_test.make_onek1k_smoke_split import read_selected_rows


def prepare_counts(source_path: Path, manifest_path: Path) -> AnnData:
    # The manifest defines the cells and their order in the source matrix.
    # Sort the row positions before indexing the HDF5 file.
    obs = pd.read_csv(
        manifest_path,
        dtype={"barcode": str, "donor_id": str, "pool_number": str},
        keep_default_na=False,
    ).sort_values("row_index")
    rows = obs["row_index"].to_numpy(dtype=np.int64)
    if not len(rows) or rows[0] < 0 or np.any(rows[1:] == rows[:-1]):
        raise ValueError("The manifest must contain unique, nonnegative source row indices.")
    if not obs["barcode"].is_unique:
        raise ValueError("The selected cell barcodes must be unique.")

    # Confirm the row positions and barcodes before extracting counts from the read-only source.
    with h5py.File(source_path, "r") as source:
        source_x = SparseDataset(source["X"])
        if rows[-1] >= source_x.shape[0]:
            raise ValueError("The manifest contains a row outside the count matrix.")
        if not np.array_equal(read_selected_rows(source["obs/barcode"].asstr(), rows), obs["barcode"]):
            raise ValueError("Manifest barcodes do not match the indicated OneK1K rows.")

        # Backed CSR slicing reads the selected expression rows from disk.
        counts = source_x[rows, :].tocsr()
        expected_totals = read_selected_rows(source["obs/nCount_RNA"], rows)
        # The var index is the Ensembl ID. scGPT also needs the corresponding feature name.
        var = read_elem(source["var"])[["feature_name"]].copy()

    # Check for whole counts and confirm that each row sum agrees with the source cell metadata.
    values = counts.data
    if not np.all(np.isfinite(values) & (values >= 0) & (values == np.floor(values))):
        raise ValueError("Selected expression entries must be finite, nonnegative whole counts.")
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if not np.array_equal(totals, expected_totals):
        raise ValueError("Selected count totals disagree with the source nCount_RNA field.")
    if not var.index.is_unique or var["feature_name"].isna().any():
        raise ValueError("Expected unique Ensembl IDs and a feature name for each gene.")

    # Package one shared count input for both methods, with barcodes as the obs index.
    obs["nCount_RNA"] = expected_totals
    obs = obs.set_index("barcode", drop=False)
    return AnnData(
        X=counts,
        obs=obs,
        var=var,
        uns={"source_h5ad": str(source_path), "split_manifest": str(manifest_path)},
    )


def main() -> None:
    # Specify the full count file, the split manifest, and the smaller derived H5AD.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", type=Path, default=Path("data/raw/onek1k/eQTLAutoimmune.h5ad"))
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/onek1k/onek1k_smoke_test.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_counts.h5ad"))
    args = parser.parse_args()

    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"{args.output} already exists. Choose a new --output path.")

    # Save the sparse matrix and metadata in a new compressed file.
    adata = prepare_counts(args.h5ad, args.manifest)
    adata.strings_to_categoricals()
    with h5py.File(args.output, "x") as output:
        write_elem(output, "/", adata, dataset_kwargs={"compression": "gzip"})

    # Report the matrix dimensions and count checks before any model preprocessing.
    print(f"Saved {adata.n_obs:,} cells x {adata.n_vars:,} features to {args.output}")
    print(f"CSR expression matrix with {adata.X.nnz:,} stored entries")
    print("All selected row totals match source nCount_RNA.")
    print(f"Unique feature names: {adata.var['feature_name'].nunique():,}")


if __name__ == "__main__":
    main()
