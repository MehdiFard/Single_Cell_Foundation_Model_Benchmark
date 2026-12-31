"""Combine scGPT H5AD slices in source row order with bounded memory use."""

import argparse
from pathlib import Path

import anndata as ad
from anndata.experimental import write_elem
import h5py
import numpy as np


SETTINGS = ("checkpoint", "model_dir", "batch_size", "max_length", "scgpt_version", "torch_version")
BLOCK_ROWS = 2048


def inspect_shards(paths: list[Path], source: ad.AnnData):
    entries = []
    settings = None
    dimensions = None
    for path in paths:
        shard = ad.read_h5ad(path, backed="r")
        try:
            run = shard.uns["scgpt_inference"]
            start, stop = int(run["row_start"]), int(run["row_stop"])
            if not 0 <= start < stop <= source.n_obs or not shard.obs_names.equals(source.obs_names[start:stop]):
                raise ValueError(f"{path} does not match its source row interval.")
            if settings is None:
                settings = run
                dimensions = shard.var.copy()
            if any(run[key] != settings[key] for key in SETTINGS) or not shard.var_names.equals(dimensions.index):
                raise ValueError(f"{path} uses different checkpoint settings or embedding dimensions.")
            entries.append((start, stop, path, int(run["seed"]), float(run["elapsed_seconds"])))
        finally:
            shard.file.close()

    entries.sort()
    cursor = 0
    for start, stop, path, _, _ in entries:
        if start != cursor:
            raise ValueError(f"Missing or overlapping source rows before {path} at row {cursor}.")
        cursor = stop
    if cursor != source.n_obs:
        raise ValueError(f"Shards cover {cursor:,} of {source.n_obs:,} source rows.")
    return entries, settings, dimensions


def assemble(source: ad.AnnData, paths: list[Path], output: Path) -> None:
    entries, settings, dimensions = inspect_shards(paths, source)
    run = {key: settings[key] for key in SETTINGS}
    run.update(input=str(source.filename), row_start=0, row_stop=source.n_obs,
               elapsed_seconds=sum(entry[4] for entry in entries),
               shard_row_starts=[entry[0] for entry in entries],
               shard_row_stops=[entry[1] for entry in entries], shard_seeds=[entry[3] for entry in entries])
    if len(entries) == 1:
        run["seed"] = entries[0][3]
    metadata = ad.AnnData(obs=source.obs.copy(), var=dimensions, uns={"scgpt_inference": run})
    metadata.strings_to_categoricals()
    with h5py.File(output, "x") as stream:
        write_elem(stream, "/", metadata)
        embeddings = stream.create_dataset("X", shape=metadata.shape, dtype="float32",
                                           chunks=(min(BLOCK_ROWS, source.n_obs), metadata.n_vars),
                                           compression="gzip")
        embeddings.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})
        for start, stop, path, _, _ in entries:
            shard = ad.read_h5ad(path, backed="r")
            try:
                for row in range(0, stop - start, BLOCK_ROWS):
                    end = min(row + BLOCK_ROWS, stop - start)
                    block = shard.X[row:end]
                    if not np.allclose(np.linalg.norm(block, axis=1), 1, atol=1e-5):
                        raise ValueError(f"Unnormalized embedding in {path} at row {row}.")
                    embeddings[start + row:start + end] = block
            finally:
                shard.file.close()
    print(f"Assembled {source.n_obs:,} cells × {metadata.n_vars} dimensions from {len(entries)} shards into {output}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    source = ad.read_h5ad(args.input, backed="r")
    try:
        assemble(source, args.shards, args.output)
    finally:
        source.file.close()


if __name__ == "__main__":
    main()
