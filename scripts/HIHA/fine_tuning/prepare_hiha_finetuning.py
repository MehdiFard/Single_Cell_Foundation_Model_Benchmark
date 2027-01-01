"""Cache deterministic, vocabulary-matched scGPT tokens from backed HIHA raw counts."""

import argparse
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import anndata as ad
import numpy as np

from scripts.HIHA.full_frozen.evaluate_atlas import encode, masks
from scripts.shared.onek1k_csr import CSRRows
from scripts.HIHA.full_frozen.prepare_atlas import atlas_paths, load_config


CONFIG = Path("config/hiha_finetune.json")
SPLITS = ("train", "validation", "test")


def locations(cfg, size):
    atlas = load_config(Path(cfg["atlas_config"]))
    base = Path(cfg["output_subdir"]) / size
    data, metrics, figures = (Path(atlas[key]) / base for key in ("processed", "metrics", "figures"))
    models = Path(cfg.get("models_root", "models/HIHA")) / base
    frozen_data, _, _ = atlas_paths(atlas, "full")
    counts = frozen_data / "counts.h5ad"
    return counts, data, metrics, figures, models


def save_json(path, values):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(values, handle, indent=2, allow_nan=False)
        handle.write("\n")


def save_array(path, values):
    with path.open("xb") as handle:
        np.save(handle, values, allow_pickle=False)


def split_rows(obs, cfg, size):
    atlas = load_config(Path(cfg["atlas_config"]))
    train, val, test = masks(obs)
    donors = obs.donor_id.astype(str).to_numpy()
    ordering = np.random.default_rng(atlas["seed"] + cfg["training_draw"]).permutation(np.unique(donors[train]))
    chosen = ordering[:cfg["training_donors"]]
    classes, labels = encode(obs[cfg["level"]])
    rows = {name: np.flatnonzero(mask) for name, mask in zip(SPLITS, (train & np.isin(donors, chosen), val, test))}
    if (len(classes), *(len(rows[split]) for split in SPLITS)) != (71, cfg.get("training_cells", 174141),
            cfg.get("validation_cells", 359183), cfg.get("test_cells", 366958)):
        raise ValueError("Unexpected HIHA class coverage or audited split size.")
    if size == "smoke_test":
        rng = np.random.default_rng(cfg["seed"])
        for name in ("train", "validation"):
            pool = rows[name]
            # Include every class so the small technical run exercises the full classification head.
            protected = [rng.choice(pool[labels[pool] == index]) for index in range(len(classes))]
            extra = rng.choice(np.setdiff1d(pool, protected), cfg[f"smoke_{name}_cells"] - len(protected), replace=False)
            rows[name] = np.sort(np.concatenate((protected, extra)))
        del rows["test"]
    return rows, classes, labels


def bin_expressions(counts, bins, rng):
    boundaries = np.quantile(counts, np.linspace(0, 1, bins - 1))
    # Match scGPT's random tie handling for repeated quantile boundaries.
    left = np.searchsorted(boundaries, counts, side="right")
    right = np.searchsorted(boundaries, counts, side="left")
    return np.maximum(1, np.ceil(left + rng.random(len(counts)) * (right - left))).astype(np.int8)


def prepare(cfg, size):
    source, data, metrics, _, _ = locations(cfg, size)
    target = data / "tokens"
    target.mkdir(parents=True)
    metrics.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(cfg["checkpoint"])
    vocab = json.loads((checkpoint / "vocab.json").read_text())
    model_cfg = json.loads((checkpoint / "args.json").read_text())
    pad, cls, pad_value = vocab["<pad>"], vocab["<cls>"], model_cfg["pad_value"]
    width = cfg["max_length"]
    if max(vocab.values()) > np.iinfo(np.uint16).max or cfg["bins"] > 127 or not 2 <= width <= model_cfg["max_seq_len"]:
        raise ValueError("Token storage or sequence length is incompatible with the checkpoint.")
    source_data = ad.read_h5ad(source, backed="r")
    start = perf_counter()
    try:
        rows, classes, labels = split_rows(source_data.obs, cfg, size)
        lookup = np.array([vocab.get(gene, -1) for gene in source_data.var.feature_name], dtype=np.int32)
        splits = {}
        generators = {}
        for i, (name, indices) in enumerate(rows.items()):
            folder = target / name
            folder.mkdir()
            save_array(folder / "rows.npy", indices)
            save_array(folder / "labels.npy", labels[indices].astype(np.uint16))
            splits[name] = tuple(np.lib.format.open_memmap(folder / f"{key}.npy", mode="w+", dtype=dtype, shape=shape)
                                 for key, dtype, shape in (("genes", np.uint16, (len(indices), width)),
                                                          ("values", np.int8, (len(indices), width)),
                                                          ("lengths", np.uint16, (len(indices),))))
            generators[name] = np.random.default_rng(cfg["seed"] + i)
        raw = CSRRows(source_data.X.group)
        on_limit = dict.fromkeys(rows, 0)
        empty = dict.fromkeys(rows, 0)
        chunk_rows = 2048 if size == "smoke_test" else 10000
        for lo in range(0, raw.shape[0], chunk_rows):
            hi = min(lo + chunk_rows, raw.shape[0])
            local = {name: np.searchsorted(indices, [lo, hi]) for name, indices in rows.items()}
            if not any(end > begin for begin, end in local.values()):
                continue
            block = raw[lo:hi]
            for name, (begin, end) in local.items():
                genes, values, lengths = splits[name]
                rng = generators[name]
                for j, cell in enumerate(rows[name][begin:end] - lo, start=begin):
                    cell_start, cell_stop = block.indptr[cell:cell + 2]
                    token = lookup[block.indices[cell_start:cell_stop]]
                    counts = block.data[cell_start:cell_stop]
                    usable = (token >= 0) & (counts > 0)
                    token, counts = token[usable], counts[usable]
                    expression = bin_expressions(counts, cfg["bins"], rng) if len(token) else np.empty(0, dtype=np.int8)
                    if len(token) >= width:
                        retained = rng.choice(len(token), width - 1, replace=False)
                        token, expression = token[retained], expression[retained]
                        on_limit[name] += 1
                    length = 1 + len(token)
                    empty[name] += int(length == 1)
                    genes[j, 0], values[j, 0] = cls, pad_value
                    genes[j, 1:length], values[j, 1:length] = token, expression
                    genes[j, length:], values[j, length:] = pad, pad_value
                    lengths[j] = length
            if lo % (10 * chunk_rows) == 0:
                print(f"Scanned backed rows {hi:,} / {raw.shape[0]:,}", flush=True)
        for arrays in splits.values():
            for array in arrays:
                array.flush()
        elapsed = perf_counter() - start
        manifest = dict(classes=classes.tolist(), splits={name: len(indices) for name, indices in rows.items()},
                        training_counts=np.bincount(labels[rows["train"]], minlength=len(classes)).tolist(),
                        pad_token=pad, cls_token=cls, pad_value=pad_value, max_length=width, bins=cfg["bins"],
                        drawn_training_donors=cfg["training_donors"], draw=cfg["training_draw"] + 1,
                        vocab_matched_genes=int((lookup >= 0).sum()), vocabulary=len(vocab),
                        randomly_truncated=on_limit, no_matched_counts=empty, token_seed=cfg["seed"],
                        elapsed_seconds=elapsed, peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)
        save_json(metrics / "tokenization.json", manifest)
        save_json(target / "manifest.json", manifest)
        print(f"Prepared {manifest['splits']} from sparse raw counts in {elapsed:.1f}s.", flush=True)
    finally:
        source_data.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--size", choices=("smoke_test", "full"), required=True)
    args = parser.parse_args()
    prepare(json.loads(args.config.read_text()), args.size)
