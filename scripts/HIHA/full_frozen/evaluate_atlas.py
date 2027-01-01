"""Tune donor-held-out linear probes across annotation levels of a backed atlas."""

import argparse
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import anndata as ad
import numpy as np
import pandas as pd

from scripts.onek1k.full.analyze_onek1k_donors import paired_bootstrap, scores as donor_scores
from scripts.onek1k.full.evaluate_onek1k_full import METHODS, fit_probe
from scripts.onek1k.smoke_test.make_onek1k_smoke_split import SPLITS
from scripts.HIHA.full_frozen.prepare_atlas import CONFIG, load_config, output_dirs, save_table
from scripts.shared.run_cell_type_classification import score


def masks(obs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not obs.index.is_unique or obs.groupby("donor_id", observed=True).split.nunique().gt(1).any():
        raise ValueError("A barcode is duplicated or a donor spans multiple splits.")
    split = tuple(obs.split.eq(name).to_numpy() for name in SPLITS)
    if any(not mask.any() for mask in split) or sum(mask.sum() for mask in split) != len(obs):
        raise ValueError("Every cell needs one of the three donor split assignments.")
    return split


def encode(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    return np.unique(series.astype(str).to_numpy(), return_inverse=True)


def fit_method(cfg: dict, size: str, key: str, target_level: str | None, dimensions: int | None = None) -> None:
    data, metrics, _ = output_dirs(cfg, size)
    source = ad.read_h5ad(data / f"{key}.h5ad", backed="r")
    try:
        train, validation, test = masks(source.obs)
        probe_files = metrics / "probe_fits"
        probe_files.mkdir(exist_ok=True)
        dims = cfg["pca_dimensions"] if key == "pca" and size == "full" else [512]
        matrix = source.X
        if dimensions is not None:
            if dimensions not in dims:
                raise ValueError(f"Unexpected {key} dimensions: {dimensions}")
            dims = [dimensions]
        for level in [target_level] if target_level else cfg["levels"]:
            _, labels = encode(source.obs[level])
            for n in dims:
                path = probe_files / f"{level}_{key}_{n}.csv"
                predictions = data / f"test_{level}_{key}_{n}.npy"
                if path.exists() and predictions.exists():
                    continue
                if path.exists() or predictions.exists():
                    raise FileExistsError(f"Incomplete output pair for {level}/{key}/{n}.")
                start = perf_counter()
                print(f"Fitting {level}, {METHODS[key]}, {n} dimensions on {train.sum():,} cells.", flush=True)
                rows, pred = fit_probe(lambda block: matrix[block, :n], n, labels, train, validation, test,
                                       warm_start=True, split_labels=True)
                with predictions.open("xb") as output:
                    np.save(output, pred.astype(np.uint16), allow_pickle=False)
                save_table(pd.DataFrame(rows).assign(level=level, representation=METHODS[key], dimensions=n,
                                                     n_pcs=n if key == "pca" else None), path)
                print(f"PROFILE probe level={level} method={key} dimensions={n} elapsed_s={perf_counter() - start:.3f} "
                      f"rss_kib={getrusage(RUSAGE_SELF).ru_maxrss} macro_f1={rows[-1]['macro_f1']:.6f}", flush=True)
    finally:
        source.file.close()


def check_alignment(data: Path) -> pd.DataFrame:
    result = None
    protocol = None
    for key in METHODS:
        source = ad.read_h5ad(data / f"{key}.h5ad", backed="r")
        try:
            if source.n_vars != 512:
                raise ValueError(f"Expected 512 representation dimensions for {key}.")
            if result is None:
                result = source.obs
            else:
                pd.testing.assert_frame_equal(result, source.obs, check_categorical=False)
            if key != "pca":
                metadata = source.uns["scgpt_inference"]
                settings = ("input", "batch_size", "max_length", "scgpt_version", "torch_version",
                            "shard_row_starts", "shard_row_stops", "shard_seeds")
                if protocol is None:
                    protocol = metadata
                else:
                    for field in settings:
                        np.testing.assert_array_equal(protocol[field], metadata[field])
        finally:
            source.file.close()
    return result


def summarize_level(cfg: dict, size: str, level: str, obs: pd.DataFrame, data: Path, metrics: Path) -> None:
    train, validation, test = masks(obs)
    classes, labels = encode(obs[level])
    n_classes = len(classes)
    supported = np.unique(labels[train])
    truth = labels[test]
    donors, donor_codes = np.unique(obs.donor_id[test], return_inverse=True)
    matrices, donor_metrics, cells, records, cases, per_donor, support_scores = {}, {}, {}, [], [], [], []
    dims = cfg["pca_dimensions"] if size == "full" else [512]
    fit_dir = metrics / "probe_fits"
    pca_fits = pd.concat([pd.read_csv(fit_dir / f"{level}_pca_{n}.csv") for n in dims], ignore_index=True)
    valid = pca_fits.loc[pca_fits.split.eq("validation") & pca_fits.selected]
    best = int(valid.loc[valid.macro_f1.idxmax(), "dimensions"])
    for key in METHODS:
        n = best if key == "pca" else 512
        raw_scores = pca_fits if key == "pca" else pd.read_csv(fit_dir / f"{level}_{key}_{n}.csv")
        records.append(raw_scores.assign(selected_pca=raw_scores.dimensions.eq(best) & raw_scores.representation.eq("PCA")))
        predicted = np.load(data / f"test_{level}_{key}_{n}.npy", allow_pickle=False).astype(np.int64)
        if predicted.shape != truth.shape or not np.isin(predicted, supported).all():
            raise ValueError(f"Invalid predictions for {level}/{key}.")
        flattened = (donor_codes * n_classes + truth) * n_classes + predicted
        tensor = np.bincount(flattened, minlength=len(donors) * n_classes ** 2).reshape(-1, n_classes, n_classes)
        matrices[key] = tensor
        donor_metrics[key] = donor_scores(tensor)
        if size == "full":
            values = donor_metrics[key]
            per_donor.append(pd.DataFrame(dict(donor_id=donors, representation=METHODS[key],
                                               macro_f1=values[:, 0], accuracy=values[:, 1],
                                               cells=tensor.sum((1, 2)), true_classes=(tensor.sum(2) > 0).sum(1))))
        cm = tensor.sum(axis=0)
        cells[key] = cm
        tp = cm.diagonal()
        support = cm.sum(axis=1)
        called = cm.sum(axis=0)
        divide = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)
        cases.append(pd.DataFrame(dict(level=level, representation=METHODS[key], cell_type=classes,
                                        train_cells=np.bincount(labels[train], minlength=n_classes),
                                        validation_cells=np.bincount(labels[validation], minlength=n_classes),
                                        test_cells=support, test_donors=(tensor.sum(axis=2) > 0).sum(axis=0),
                                        train_supported=np.isin(np.arange(n_classes), supported),
                                        precision=divide(tp, called), recall=divide(tp, support),
                                        f1=divide(2 * tp, support + called))))
        known = np.isin(truth, supported)
        overall = score(truth, predicted, np.unique(truth))
        for scope, included in (("all_test_cells", np.ones(len(truth), dtype=bool)), ("training_supported_labels", known)):
            labels_here = np.unique(truth[included])
            if included.any():
                support_scores.append(dict(level=level, representation=METHODS[key], scope=scope,
                                           test_cells=int(included.sum()), test_labels=len(labels_here),
                                           **score(truth[included], predicted[included], labels_here)))
        expected = raw_scores.loc[raw_scores.dimensions.eq(n) & raw_scores.split.eq("test")].iloc[0]
        np.testing.assert_allclose([overall[k] for k in overall], [expected[k] for k in overall])
        print(f"{level}/{key} test macro-F1 {overall['macro_f1']:.5f}; train-unsupported cells {(~known).sum():,}", flush=True)

    out = metrics / level
    out.mkdir(exist_ok=True)
    save_table(pd.concat(records, ignore_index=True), out / "classifier_scores.csv")
    by_class = pd.concat(cases, ignore_index=True)
    save_table(by_class, out / "per_class_scores.csv")
    save_table(by_class.loc[by_class.test_cells.between(1, 100)], out / "rare_classes.csv")
    save_table(by_class.loc[~by_class.train_supported & by_class.test_cells.gt(0)], out / "unsupported_classes.csv")
    save_table(pd.DataFrame(support_scores), out / "class_support_scores.csv")
    save_table(paired_bootstrap(matrices, donor_metrics, cfg["bootstrap_draws"]), out / "paired_donor_bootstrap.csv")
    if per_donor:
        save_table(pd.concat(per_donor, ignore_index=True), data / f"donor_scores_{level}.csv")
    with (out / "confusion_counts.npz").open("xb") as stream:
        np.savez_compressed(stream, classes=classes.astype(str), **cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--size", choices=("full", "smoke_test"), default="full")
    parser.add_argument("stage", choices=(*METHODS, "summary"))
    parser.add_argument("--level")
    parser.add_argument("--dimensions", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.level is not None and args.level not in cfg["levels"]:
        parser.error("Choose a label level defined in the atlas configuration.")
    if args.stage == "summary":
        data, metrics, _ = output_dirs(cfg, args.size)
        obs = check_alignment(data)
        for level in cfg["levels"]:
            summarize_level(cfg, args.size, level, obs, data, metrics)
    else:
        fit_method(cfg, args.size, args.stage, args.level, args.dimensions)


if __name__ == "__main__":
    main()
