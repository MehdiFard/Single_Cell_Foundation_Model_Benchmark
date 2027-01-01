"""Audit an atlas H5AD and prepare disjoint smoke and full donor splits from raw counts."""

import argparse
import json
import os
from pathlib import Path

import anndata as ad
from anndata._core.sparse_dataset import SparseDataset
from anndata.experimental import read_elem, write_elem
import h5py
import numpy as np
import pandas as pd

from scripts.onek1k.smoke_test.make_onek1k_smoke_split import SPLITS
from scripts.shared.protocol import minimum_detection


CONFIG = Path("config/hiha.json")
MODELS = {"cp": Path("models/scGPT_CP"), "whole-human": Path("models/scGPT_whole_human")}


def load_config(path: Path) -> dict:
    return json.loads(path.read_text())


def atlas_paths(cfg: dict, size: str) -> tuple[Path, Path, Path]:
    directory = cfg.get("full_run", "full") if size == "full" else size
    return tuple(Path(cfg[key]) / directory for key in ("processed", "metrics", "figures"))


def output_dirs(cfg: dict, size: str) -> tuple[Path, Path, Path]:
    directories = atlas_paths(cfg, size)
    for path in directories:
        path.mkdir(parents=True, exist_ok=True)
    return directories


def save_table(frame: pd.DataFrame, path: Path) -> None:
    with path.open("x", encoding="utf-8") as stream:
        frame.to_csv(stream, index=False)


def donor_split(obs: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, int]:
    rng = np.random.default_rng(cfg["seed"])
    donors = np.unique(obs.donor_id)
    sizes = cfg["donor_counts"]
    if len(donors) != sum(sizes):
        raise ValueError(f"Expected {sum(sizes)} donors, found {len(donors)}.")
    support = [pd.crosstab(obs.donor_id, obs[level]).reindex(donors).to_numpy() > 0 for level in cfg.get("split_levels", cfg["levels"])]
    for attempt in range(1, 2001):
        order = rng.permutation(len(donors))
        groups = np.split(order, np.cumsum(sizes)[:-1])
        # Choose the first seeded split with representation from at least five donors per class and fold.
        if all((table[group].sum(axis=0) >= 5).all() for table in support for group in groups):
            mapping = {donor: split for split, group in zip(SPLITS, groups) for donor in donors[group]}
            return obs.assign(split=obs.donor_id.map(mapping)), attempt
    raise ValueError("No candidate met the class-by-donor coverage rule.")


def smoke_subset(obs: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    # Technical smoke validation and test donors come entirely from the full training fold.
    rng = np.random.default_rng(seed + 1)
    training = obs.split.eq("train").to_numpy()
    ids = obs.donor_id.to_numpy()
    donors = rng.choice(np.unique(ids[training]), 12, replace=False)
    groups = dict(zip(donors, ["train"] * 8 + ["validation"] * 2 + ["test"] * 2))
    rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(ids == donor), 400, replace=False) for donor in donors]))
    smoke = obs.iloc[rows].copy()
    smoke["split"] = smoke.donor_id.map(groups)
    return smoke, rows


def audit(obs: pd.DataFrame, var: pd.DataFrame, cfg: dict, metrics: Path, attempt: int) -> None:
    frames = []
    for level in cfg["levels"]:
        coverage = obs.groupby(["split", level], observed=True).agg(cells=(level, "size"), donors=("donor_id", "nunique"))
        frames.append(coverage.reset_index().rename(columns={level: "cell_type"}).assign(level=level))
    save_table(pd.concat(frames, ignore_index=True), metrics / "split_label_coverage.csv")
    summary = obs.groupby("split", observed=True).agg(cells=("split", "size"), donors=("donor_id", "nunique"),
                                                        batches=("batch_id", "nunique")).reset_index()
    save_table(summary.assign(split_attempt=attempt, seed=cfg["seed"]), metrics / "split_summary.csv")
    batch = obs.groupby(["batch_id", "split"], observed=True).agg(cells=("split", "size"), donors=("donor_id", "nunique"))
    save_table(batch.reset_index(), metrics / "batch_coverage.csv")
    gene_counts = var.get("total_counts", pd.Series(np.nan, index=var.index))
    detected = var.get("n_cells_by_counts", pd.Series(np.nan, index=var.index)).gt(0)
    rows = []
    for key, path in cfg.get("checkpoints", MODELS).items():
        vocab = json.loads((Path(path) / "vocab.json").read_text())
        matched = var.index.isin(vocab)
        rows.append(dict(checkpoint=key, raw_genes=len(var), matched_genes=int(matched.sum()),
                         detected_genes=int(detected.sum()), matched_detected_genes=int((matched & detected).sum()),
                         fraction_raw_umis_matched=gene_counts[matched].sum() / gene_counts.sum()))
    save_table(pd.DataFrame(rows), metrics / "vocabulary_coverage.csv")
    print(summary.to_string(index=False), flush=True)


def prepare(config_path: Path, *, include_smoke: bool = True) -> None:
    cfg = load_config(config_path)
    source = Path(cfg["raw"]).resolve(strict=True)
    full_data, full_metrics, _ = output_dirs(cfg, "full")
    levels = list(dict.fromkeys([*cfg.get("split_levels", []), *cfg["levels"]]))
    barcode_fields = [cfg["donor_column"], cfg["batch_column"], *levels]
    with h5py.File(source, "r") as raw:
        group = raw["obs"]
        counts = raw["raw/X"]
        var = read_elem(raw["raw/var"])
        barcodes = read_elem(group[group.attrs["_index"]])
        obs = pd.DataFrame({name: read_elem(group[name]) for name in barcode_fields}, index=pd.Index(barcodes, name="barcode"))
        obs = obs.rename(columns={cfg["donor_column"]: "donor_id", cfg["batch_column"]: "batch_id"})
        if not obs.index.is_unique or not var.index.is_unique or obs.isna().any().any():
            raise ValueError("Expected unique cell and gene identifiers and populated split metadata.")
        if counts.attrs["encoding-type"] != "csr_matrix" or tuple(counts.attrs["shape"]) != (len(obs), len(var)):
            raise ValueError("The raw counts do not match the cell and gene metadata.")
        if not np.issubdtype(counts["data"].dtype, np.unsignedinteger):
            raise ValueError("Expected unsigned integer raw UMI counts.")
        obs, attempt = donor_split(obs, cfg)
        genes = pd.DataFrame({"feature_name": var.index.to_numpy()}, index=var.index)
        with h5py.File(full_data / "counts.h5ad", "x") as output:
            header = ad.AnnData(obs=obs, var=genes.copy(), uns={"raw_source": str(source), "raw_field": "raw/X"})
            header.strings_to_categoricals()
            write_elem(output, "/", header)
            # Keep 64-bit source offsets and avoid copying the atlas count arrays.
            output["X"] = h5py.ExternalLink(os.path.relpath(source, full_data.resolve()), "/raw/X")
        if include_smoke:
            smoke_data, _, _ = output_dirs(cfg, "smoke_test")
            smoke, rows = smoke_subset(obs, cfg["seed"])
            sampled_counts = SparseDataset(counts)[rows, :].astype(np.float32)
            with h5py.File(smoke_data / "counts.h5ad", "x") as output:
                smoke_header = ad.AnnData(X=sampled_counts, obs=smoke, var=genes)
                smoke_header.strings_to_categoricals()
                write_elem(output, "/", smoke_header, dataset_kwargs={"compression": "lzf"})
    audit(obs, var, cfg, full_metrics, attempt)
    manifest = obs.groupby(["donor_id", "split"], observed=True).size().rename("labeled_cells").reset_index()
    save_table(manifest, full_data / "donor_split.csv")
    meta = dict(cells=len(obs), raw_genes=len(var), input_bytes=source.stat().st_size,
                level_classes={level: obs[level].nunique() for level in cfg["levels"]},
                minimum_training_detection=minimum_detection(int(obs.split.eq("train").sum()), cfg.get("detection_fraction", .01)))
    if include_smoke:
        meta["smoke_cells"] = len(smoke)
    with (full_metrics / "dataset.json").open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--full-only", action="store_true", help="Prepare only the production donor split and counts.")
    args = parser.parse_args()
    prepare(args.config, include_smoke=not args.full_only)
