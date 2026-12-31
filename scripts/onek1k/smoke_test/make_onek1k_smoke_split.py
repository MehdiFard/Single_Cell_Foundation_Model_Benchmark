"""Select a donor-disjoint smoke-test split from the local OneK1K counts."""

import argparse
from pathlib import Path
import random

import h5py
import pandas as pd


# One CSV row is one cell. Donor IDs define the split and cell_type_2 supplies the label.
OBS_COLUMNS = ["barcode", "donor_id", "pool_number"]
LABEL = "cell_type_2"
SPLITS = ("train", "validation", "test")


def select_cells(
    metadata: pd.DataFrame,
    seed: int,
    split_donors: tuple[int, int, int] = (5, 2, 2),
    cells_per_donor: int = 500,
) -> tuple[pd.DataFrame, int]:
    # Keep the original CSV row index so it still addresses the corresponding X row.
    # Keep labeled cells and find donors with enough cells to meet the per-donor cap.
    labeled = metadata.loc[~metadata[LABEL].isin(["", "None"])]
    donors = labeled.groupby("donor_id").indices
    eligible = sorted(donor for donor, positions in donors.items()
                      if len(positions) >= cells_per_donor)
    split_slots = [split for split, count in zip(SPLITS, split_donors) for _ in range(count)]
    if len(eligible) < len(split_slots):
        raise ValueError(f"Too few donors with at least {cells_per_donor} labeled cells.")

    # Draw donors without replacement and sample the same number of cells from each.
    rng = random.Random(seed)
    expected_classes = labeled[LABEL].nunique()
    for draw in range(1, 101):
        selected = []
        for donor, split in zip(rng.sample(eligible, len(split_slots)), split_slots):
            positions = rng.sample(donors[donor].tolist(), cells_per_donor)
            selected.append(labeled.iloc[positions].assign(split=split))
        # Accept the first draw that exercises every label in each smoke-test split.
        cells = pd.concat(selected).sort_index()
        if cells.groupby("split")[LABEL].nunique().eq(expected_classes).all():
            return cells, draw

    raise ValueError("No draw included every cell type in each split after 100 attempts.")


def read_selected_rows(column, rows):
    # h5py point selection slows down for long index lists. Load only the metadata column then.
    return column[:][rows] if len(rows) > 10_000 else column[rows]


def verify_matrix_rows(h5ad: Path, metadata_size: int, cells: pd.DataFrame) -> tuple[int, int]:
    # Check that the CSV row positions refer to the same cells in the H5AD.
    # Only the matrix shape and selected obs fields are needed for this check.
    rows = cells.index.to_numpy()
    with h5py.File(h5ad, "r") as source:
        shape = tuple(int(size) for size in source["X"].attrs["shape"])
        if shape[0] != metadata_size:
            raise ValueError(f"Matrix has {shape[0]} cells, metadata has {metadata_size} rows.")

        # AnnData stores strings either directly or as categorical codes and categories.
        for column in OBS_COLUMNS:
            field = source["obs"][column]
            if isinstance(field, h5py.Group):
                codes = read_selected_rows(field["codes"], rows)
                if (codes < 0).any():
                    raise ValueError(f"Selected rows contain missing {column} values in the H5AD.")
                values = field["categories"].asstr()[:][codes]
            else:
                values = read_selected_rows(field.asstr(), rows)
            if not (values == cells[column].to_numpy()).all():
                raise ValueError(f"Selected {column} values disagree between the H5AD and metadata.")

    return shape


def main() -> None:
    # Take the aligned CSV and H5AD as inputs and write a manifest of selected rows.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/onek1k/metadata.csv"))
    parser.add_argument("--h5ad", type=Path, default=Path("data/raw/onek1k/eQTLAutoimmune.h5ad"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/onek1k/onek1k_smoke_test.csv"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--split-donors", type=int, nargs=3, metavar=("TRAIN", "VALIDATION", "TEST"),
        default=(5, 2, 2),
    )
    parser.add_argument("--cells-per-donor", type=int, default=500)
    parser.add_argument("--exclude-manifest", type=Path)
    args = parser.parse_args()
    if min(args.split_donors) < 1 or args.cells_per_donor < 1:
        parser.error("Donor and cell counts must be positive.")

    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"{args.output} already exists. Choose a new --output path.")

    # Read the identifiers as strings and keep the literal None label for filtering.
    columns = [*OBS_COLUMNS, LABEL]
    metadata = pd.read_csv(args.metadata, usecols=columns, dtype=str, keep_default_na=False)
    eligible_metadata = metadata
    if args.exclude_manifest:
        excluded = pd.read_csv(args.exclude_manifest, usecols=["donor_id"], dtype=str)
        eligible_metadata = metadata.loc[~metadata["donor_id"].isin(excluded["donor_id"])]
    cells, draw = select_cells(
        eligible_metadata, args.seed, tuple(args.split_donors), args.cells_per_donor
    )
    shape = verify_matrix_rows(args.h5ad, len(metadata), cells)

    # Exclusive creation also protects the manifest if two runs try the same path.
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        cells.to_csv(stream, columns=[*columns, "split"], index_label="row_index")

    # Show donor, pool, and class coverage so rare cell types are visible in the summary.
    splits = ["train", "validation", "test"]
    summary = cells.groupby("split").agg(
        cells=(LABEL, "size"),
        donors=("donor_id", "nunique"),
        pools=("pool_number", "nunique"),
        cell_types=(LABEL, "nunique"),
    )
    print(f"Source matrix: {shape[0]:,} cells x {shape[1]:,} features")
    print(f"Seed {args.seed}, accepted draw {draw}; saved {args.output}")
    print(summary.reindex(splits).to_string())
    print(pd.crosstab(cells[LABEL], cells["split"]).reindex(columns=splits).to_string())


if __name__ == "__main__":
    main()
