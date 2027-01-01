"""Fit and evaluate the full OneK1K linear probes with backed feature reads."""

import argparse
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from tempfile import TemporaryDirectory
from time import perf_counter

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from scripts.onek1k.benchmark_200_donors.evaluate_benchmark_200 import CP, WHOLE, paired_intervals
from scripts.onek1k.smoke_test.evaluate_pca_dimensions import PCA_DIMENSIONS
from scripts.onek1k.full.prepare_onek1k_full import CELLS, DONORS
from scripts.shared.run_cell_type_classification import C_VALUES, LABEL, SPLITS, make_classifier, score


METHODS = {"pca": "PCA", "whole-human": WHOLE, "cp": CP}
BLOCK_ROWS = 10000


def blocks(n_rows: int):
    for start in range(0, n_rows, BLOCK_ROWS):
        yield slice(start, min(start + BLOCK_ROWS, n_rows))


def split_masks(obs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not obs.index.is_unique or obs.groupby("donor_id", observed=True)["split"].nunique().gt(1).any():
        raise ValueError("Expected unique barcodes and a single split for each donor.")
    for column, expected in (("barcode", CELLS), ("donor_id", DONORS)):
        if obs.groupby("split", observed=True)[column].nunique().to_dict() != expected:
            raise ValueError(f"Unexpected full-cohort {column} counts.")
    return tuple(obs["split"].eq(split).to_numpy() for split in SPLITS)


@contextmanager
def cached_probe_features(get_features: Callable[[slice], np.ndarray], dimensions: int,
                          train: np.ndarray, validation: np.ndarray):
    # Cache only the current model's training and validation arrays on local scratch.
    # The feature scaler learns moments from training blocks and applies them in place.
    with TemporaryDirectory(prefix="onek1k-probe-") as directory:
        scratch = Path(directory)
        matrices = [np.lib.format.open_memmap(scratch / f"{name}.npy", mode="w+", dtype=np.float64,
                                             shape=(int(mask.sum()), dimensions))
                    for name, mask in (("train", train), ("validation", validation))]
        offsets = [0, 0]
        scaler = StandardScaler(copy=False)
        for rows in blocks(len(train)):
            train_rows, val_rows = train[rows], validation[rows]
            if not (train_rows.any() or val_rows.any()):
                continue
            features = get_features(rows)
            for index, mask in enumerate((train_rows, val_rows)):
                if not mask.any():
                    continue
                values = features[mask]
                if index == 0:
                    scaler.partial_fit(values)
                end = offsets[index] + len(values)
                matrices[index][offsets[index]:end] = values
                offsets[index] = end
        for matrix, offset in zip(matrices, offsets):
            if offset != len(matrix):
                raise ValueError("Feature cache row count disagrees with the split.")
            for rows in blocks(len(matrix)):
                scaler.transform(matrix[rows])
            matrix.flush()
        yield matrices[0], matrices[1], scaler


def fit_probe(get_features: Callable[[slice], np.ndarray], dimensions: int, labels: np.ndarray,
              train: np.ndarray, validation: np.ndarray, test: np.ndarray, *,
              warm_start: bool = False, split_labels: bool = False) -> tuple[list[dict], np.ndarray]:
    classes = np.unique(labels)
    with cached_probe_features(get_features, dimensions, train, validation) as (train_x, val_x, scaler):
        train_y, val_y = labels[train], labels[validation]

        # Fit the same class-balanced L-BFGS probe and choose C using only validation macro-F1.
        best = None
        previous = None
        valid_scores = []
        for c_value in C_VALUES:
            start = perf_counter()
            model = make_classifier(c_value)
            if warm_start and previous is not None:
                # Initialize the same multinomial objective from the adjacent regularization fit.
                model.set_params(warm_start=True)
                model.coef_, model.intercept_ = previous.coef_.copy(), previous.intercept_.copy()
            model.fit(train_x, train_y)
            previous = model
            predicted = np.concatenate([model.predict(val_x[rows]) for rows in blocks(len(val_x))])
            metrics = score(val_y, predicted, np.unique(val_y) if split_labels else classes)
            metrics["converged"] = bool(model.n_iter_.max() < model.max_iter)
            valid_scores.append(dict(C=c_value, split="validation", **metrics))
            if best is None or metrics["macro_f1"] > best[0]:
                best = (metrics["macro_f1"], model)
            print(f"  C={c_value:g} validation macro-F1={metrics['macro_f1']:.5f} "
                  f"iterations={model.n_iter_.max()} seconds={perf_counter() - start:.1f}", flush=True)

        model = best[1]
        for record in valid_scores:
            record["selected"] = record["C"] == model.C
        all_test = []
        for rows in blocks(len(labels)):
            if test[rows].any():
                features = get_features(rows)[test[rows]].astype(np.float64, copy=False)
                all_test.append(model.predict(scaler.transform(features)))
        predicted = np.concatenate(all_test)
        test_classes = np.unique(labels[test]) if split_labels else classes
        valid_scores.append(dict(C=model.C, split="test", selected=True,
                                 converged=bool(model.n_iter_.max() < model.max_iter),
                                 **score(labels[test], predicted, test_classes)))
    return valid_scores, predicted


def save_csv(frame: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=index)


def fit_method(data: Path, metrics: Path, key: str, dimension: int | None = None) -> None:
    features = ad.read_h5ad(data / f"{key}.h5ad", backed="r")
    try:
        train, validation, test = split_masks(features.obs)
        classes, labels = np.unique(features.obs[LABEL], return_inverse=True)
        if len(classes) != 14 or any(len(np.unique(labels[mask])) != 14 for mask in (train, validation, test)):
            raise ValueError("Expected 14 cell types in each split.")
        fit_dir = metrics / "probe_fits"
        fit_dir.mkdir(exist_ok=True)
        dims = PCA_DIMENSIONS if key == "pca" else (512,)
        if dimension is not None and dimension not in dims:
            raise ValueError(f"Unexpected {key} dimensions: {dimension}")
        for dimensions in (dimension,) if dimension is not None else dims:
            metrics_path = fit_dir / f"{key}_{dimensions}.csv"
            preds_path = data / f"test_{key}_{dimensions}.npy"
            if metrics_path.exists() and preds_path.exists():
                continue
            if metrics_path.exists() or preds_path.exists():
                raise FileExistsError(f"Incomplete artifacts for {key}/{dimensions}.")
            start = perf_counter()
            print(f"Fitting {METHODS[key]} with {dimensions} dimensions on {train.sum():,} cells.", flush=True)
            matrix = features.X
            rows, predicted = fit_probe(lambda block: matrix[block, :dimensions], dimensions,
                                        labels, train, validation, test)
            frame = pd.DataFrame(rows).assign(representation=METHODS[key], dimensions=dimensions,
                                              n_pcs=dimensions if key == "pca" else None,
                                              selected_pca=key == "pca" and dimensions == 512)
            with preds_path.open("xb") as output:
                np.save(output, classes[predicted].astype(str), allow_pickle=False)
            save_csv(frame, metrics_path)
            print(f"PROFILE probe method={key} dimensions={dimensions} test_macro_f1={rows[-1]['macro_f1']:.6f} "
                  f"elapsed_s={perf_counter() - start:.3f} rss_kib={getrusage(RUSAGE_SELF).ru_maxrss}", flush=True)
    finally:
        features.file.close()


def summarize(data: Path, metrics: Path) -> None:
    obs_by_method = {}
    protocols = {}
    for key in METHODS:
        representation = ad.read_h5ad(data / f"{key}.h5ad", backed="r")
        try:
            if representation.n_vars != 512:
                raise ValueError(f"Expected 512 dimensions for {key}.")
            obs_by_method[key] = representation.obs
            if key != "pca":
                protocols[key] = representation.uns["scgpt_inference"]
        finally:
            representation.file.close()
    obs = obs_by_method["pca"]
    for key in ("whole-human", "cp"):
        pd.testing.assert_frame_equal(obs_by_method[key], obs, check_categorical=False)
    for key in ("input", "batch_size", "max_length", "scgpt_version", "torch_version",
                "shard_row_starts", "shard_row_stops", "shard_seeds"):
        np.testing.assert_array_equal(protocols["cp"][key], protocols["whole-human"][key])
    _, _, test = split_masks(obs)
    classes = np.unique(obs[LABEL])
    test_obs = obs.loc[test, ["donor_id", LABEL]].copy()
    y = test_obs[LABEL].to_numpy()
    support = test_obs.groupby(LABEL, observed=True).donor_id.nunique().reindex(classes)
    preds, frames = {}, []
    for key, column in (("pca", "pca_prediction"), ("whole-human", "whole_human_prediction"),
                        ("cp", "scgpt_cp_prediction")):
        pred = np.load(data / f"test_{key}_512.npy", allow_pickle=False)
        test_obs[column] = preds[METHODS[key]] = pred
        precision, recall, f1, cells = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
        frames.append(pd.DataFrame(dict(representation=METHODS[key], cell_type=classes, precision=precision,
                                        recall=recall, f1=f1, test_cells=cells, test_donors=support.to_numpy())))
    scores = pd.concat([pd.read_csv(metrics / "probe_fits" / f"{key}_{dim}.csv")
                        for key in METHODS for dim in (PCA_DIMENSIONS if key == "pca" else (512,))], ignore_index=True)
    intervals = paired_intervals(y, preds, test_obs.donor_id.to_numpy(), classes)
    save_csv(scores, metrics / "classifier_scores.csv")
    save_csv(pd.concat(frames, ignore_index=True), metrics / "per_class_scores.csv")
    save_csv(intervals, metrics / "paired_macro_f1.csv")
    save_csv(test_obs, data / "test_predictions.csv", index=True)
    print(scores.loc[scores.split.eq("test")].to_string(index=False), flush=True)
    print(intervals.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*METHODS, "summary"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/onek1k/full"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/onek1k/full"))
    parser.add_argument("--dimensions", type=int)
    args = parser.parse_args()
    if args.stage == "summary":
        summarize(args.data_dir, args.metrics_dir)
    else:
        fit_method(args.data_dir, args.metrics_dir, args.stage, args.dimensions)


if __name__ == "__main__":
    main()
