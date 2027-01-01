"""Freeze the full donor split and copy labeled OneK1K counts in bounded CSR blocks."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import random
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import anndata as ad
from anndata._core.sparse_dataset import SparseDataset
from anndata.experimental import read_elem, write_elem
import h5py
import numpy as np
import pandas as pd

from scripts.onek1k.smoke_test.make_onek1k_smoke_split import LABEL, OBS_COLUMNS
from scripts.shared.protocol import setting


SEED = setting("seed", 2026)
DONORS = setting("full_donors", {"train": 491, "validation": 245, "test": 245})
CELLS = setting("full_cells", {"train": 608137, "validation": 295571, "test": 310126})
CHUNK_ROWS = 10000


def assign_splits(meta: pd.DataFrame, manifests: list[Path]) -> pd.DataFrame:
    eligible = meta.loc[~meta[LABEL].isin(("", "None")) & ~meta.donor_id.isin(("", "None"))].copy()
    previous = set()
    for path in manifests:
        previous.update(pd.read_csv(path, usecols=["donor_id"], dtype=str).donor_id.unique())
    available = set(eligible.donor_id)
    if len(previous) != setting("pilot_donors", 209) or not previous <= available or len(available) != sum(DONORS.values()):
        raise ValueError("The pilot donors or full OneK1K donor count differ from the planned split.")
    unseen = sorted(available - previous)
    random.Random(SEED).shuffle(unseen)
    n_add_train = DONORS["train"] - len(previous)
    train = previous | set(unseen[:n_add_train])
    validation = set(unseen[n_add_train:n_add_train + DONORS["validation"]])
    held_out = available - train - validation
    labels = {donor: split for split, donors in (("train", train), ("validation", validation),
                                                 ("test", held_out)) for donor in donors}
    eligible["split"] = eligible.donor_id.map(labels)
    assert eligible.groupby("split").size().to_dict() == CELLS
    assert eligible.groupby("split").donor_id.nunique().to_dict() == DONORS
    assert eligible.groupby("split")[LABEL].nunique().eq(14).all()
    assert eligible.barcode.is_unique
    return eligible


def copy_counts(source: h5py.File, output: h5py.File, cells: pd.DataFrame, metadata_rows: int) -> None:
    # Inspect and verify cell metadata independently of the expression matrix.
    raw = SparseDataset(source["X"])
    if raw.shape != (metadata_rows, 36571):
        raise ValueError(f"Unexpected count matrix dimensions {raw.shape}.")
    obs = cells.assign(row_index=cells.index).set_index("barcode", drop=False)
    positions = cells.index.to_numpy(dtype=np.int64)
    totals = source["obs/nCount_RNA"][:]
    obs["nCount_RNA"] = totals[positions]
    var = read_elem(source["var"])[["feature_name"]].copy()
    header = ad.AnnData(obs=obs, var=var, uns={"source_h5ad": source.filename, "split_seed": SEED})
    header.strings_to_categoricals()
    write_elem(output, "/", header)
    x = output.create_group("X")
    x.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": header.shape})
    data = x.create_dataset("data", shape=(0,), maxshape=(None,), dtype="f4", chunks=(262144,), compression="lzf")
    indices = x.create_dataset("indices", shape=(0,), maxshape=(None,), dtype="i4", chunks=(262144,), compression="lzf")
    indptr = x.create_dataset("indptr", shape=(len(cells) + 1,), dtype="i4", compression="lzf")
    cursor = 0
    for start in range(0, raw.shape[0], CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, raw.shape[0])
        lo, hi = positions.searchsorted([start, stop])
        rows = positions[lo:hi] - start
        for name in OBS_COLUMNS:
            field = source[f"obs/{name}"]
            if isinstance(field, h5py.Group):
                codes = field["codes"][start:stop][rows]
                if np.any(codes < 0):
                    raise ValueError(f"Missing {name} in source rows {start}:{stop}.")
                values = field["categories"].asstr()[:][codes]
            else:
                values = field.asstr()[start:stop][rows]
            if not np.array_equal(values, cells[name].iloc[lo:hi]):
                raise ValueError(f"{name} differs from the metadata in rows {start}:{stop}.")
        chunk = raw[start:stop][rows].tocsr()
        if not np.array_equal(np.asarray(chunk.sum(axis=1)).ravel(), totals[positions[lo:hi]]):
            raise ValueError(f"Count totals differ from source metadata in rows {start}:{stop}.")
        end = cursor + chunk.nnz
        data.resize(end, axis=0)
        indices.resize(end, axis=0)
        data[cursor:end] = chunk.data
        indices[cursor:end] = chunk.indices
        indptr[lo + 1:hi + 1] = chunk.indptr[1:].astype(np.int64) + cursor
        cursor = end
        if start % 100000 == 0:
            print(f"Wrote {hi:,} labeled cells through source row {stop:,}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/onek1k"))
    parser.add_argument("--h5ad", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/onek1k/full"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/onek1k/full"))
    parser.add_argument("--manifests", type=Path, nargs=2, default=[Path("data/splits/onek1k/onek1k_smoke_test.csv"),
                                                                    Path("data/splits/onek1k/onek1k_benchmark_200_donors.csv")])
    args = parser.parse_args()
    start = perf_counter()
    targets = (args.data_dir / "counts.h5ad", args.data_dir / "donor_split.csv", args.metrics_dir / "split_coverage.csv")
    for target in targets:
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    meta = pd.read_csv(args.metadata or args.raw_dir / "metadata.csv", usecols=[*OBS_COLUMNS, LABEL], dtype=str, keep_default_na=False)
    cells = assign_splits(meta, args.manifests)
    with ExitStack() as stack:
        source = stack.enter_context(h5py.File(args.h5ad or args.raw_dir / "eQTLAutoimmune.h5ad", "r"))
        output = stack.enter_context(h5py.File(targets[0], "x"))
        copy_counts(source, output, cells, len(meta))
    donors = cells.groupby(["donor_id", "split"], sort=True).size().rename("labeled_cells").reset_index()
    coverage = cells.groupby(["split", LABEL], sort=True).agg(cells=(LABEL, "size"), donors=("donor_id", "nunique")).reset_index()
    for target, table in zip(targets[1:], (donors, coverage)):
        with target.open("x", encoding="utf-8", newline="") as stream:
            table.to_csv(stream, index=False)
    print(f"PROFILE counts rows={len(cells)} elapsed_s={perf_counter() - start:.3f} "
          f"rss_kib={getrusage(RUSAGE_SELF).ru_maxrss}", flush=True)


if __name__ == "__main__":
    main()
