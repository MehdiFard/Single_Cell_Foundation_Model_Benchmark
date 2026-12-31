"""Validate the donor folds and report their sizes without loading expression values."""
import argparse
import json
from pathlib import Path

import anndata as ad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", required=True)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--donors", type=int, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = ad.read_h5ad(args.counts, backed="r")
    try:
        obs = source.obs
        if source.n_obs != args.cells or not obs.index.is_unique:
            raise ValueError("The cell count or barcode uniqueness differs from the expected input.")
        if obs[["donor_id", "split"]].isna().any().any():
            raise ValueError("Missing donor or split metadata.")
        if obs.groupby("donor_id", observed=True).split.nunique().ne(1).any():
            raise ValueError("A donor occurs in multiple splits.")
        counts = obs.groupby("split", observed=True).donor_id.agg(cells="size", donors="nunique")
        folds = ["train", "validation", "test"]
        if set(counts.index) != set(folds) or counts.loc[folds, "donors"].tolist() != args.donors:
            raise ValueError(f"Unexpected donor split sizes:\n{counts}")
        args.output.write_text(json.dumps(counts.loc[folds].to_dict("index"), indent=2) + "\n")
        print(counts.loc[folds].to_string())
    finally:
        source.file.close()


if __name__ == "__main__":
    main()
