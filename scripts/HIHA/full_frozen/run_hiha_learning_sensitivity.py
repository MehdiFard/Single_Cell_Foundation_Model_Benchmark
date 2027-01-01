"""Run the HIHA L1/L2 learning-curve sensitivity analysis on draw 1 and the full training fold."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from warnings import catch_warnings, simplefilter

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix

from scripts.HIHA.full_frozen.evaluate_atlas import encode, masks
from scripts.onek1k.full.evaluate_onek1k_full import METHODS, blocks, cached_probe_features
from scripts.shared.onek1k_csr import CSRRows
from scripts.HIHA.full_frozen.prepare_atlas import CONFIG, load_config, output_dirs, save_table
from scripts.shared.run_cell_type_classification import C_VALUES, make_classifier, score
from scripts.shared.protocol import minimum_detection, setting



LEVELS = tuple(setting("sensitivity_levels", ("AIFI_L1", "AIFI_L2")))
KEYS = ("pca", "whole-human")
BUDGETS = (10, 64)
DRAW = 0
DIMS = 512
SUBDIRECTORY = "learning_sensitivity"
EXTENDED_GRID = (*setting("sensitivity_stronger_c", (0.0001, 0.001)), *C_VALUES)
WEIGHTS = tuple(setting("sensitivity_weights", ("balanced", "unweighted")))
TIGHT_TOL = 1e-6
TIGHT_MAX_ITER = 4000


def training_masks(obs, cfg, budget):
    train, validation, test = masks(obs)
    donor_ids = obs.donor_id.to_numpy()
    donors = np.unique(donor_ids[train])
    if len(donors) != BUDGETS[-1]:
        raise ValueError("Expected 64 original training donors.")
    ordering = np.random.default_rng(cfg["seed"] + DRAW).permutation(donors)
    reference = train & np.isin(donor_ids, ordering[:BUDGETS[0]])
    return (reference if budget == BUDGETS[0] else train), validation, test, int(reference.sum())


def prepare(data, cfg):
    from scripts.shared.run_filtered_pca_backed import choose_hvgs, normalize, training_axes

    destination = data / SUBDIRECTORY / "pca_10.npy"
    if destination.exists():
        return
    with ExitStack() as stack:
        scratch = stack.enter_context(TemporaryDirectory(prefix="subset-pca-", dir=destination.parent))
        partial = Path(scratch) / destination.name
        counts = ad.read_h5ad(data / "counts.h5ad", backed="r")
        stack.callback(counts.file.close)
        train, validation, test, n_reference = training_masks(counts.obs, cfg, 10)
        chunk_rows = cfg["pca_chunk_rows"]
        threshold = minimum_detection(n_reference)
        selected = choose_hvgs(counts, train, chunk_rows, threshold)
        mean, axes, variance, ratio = training_axes(counts, train, selected, chunk_rows)
        center = mean @ axes.T
        raw = CSRRows(counts.X.group)
        with partial.open("xb"):
            pass
        features = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(train), len(axes)))
        useful = train | validation | test
        for rows in blocks(len(train)):
            included = useful[rows]
            if included.any():
                features[rows][included] = normalize(raw[rows][included])[:, selected] @ axes.T - center
        features.flush()
        del features
        with (data / SUBDIRECTORY / "pca_10_fit.npz").open("xb") as handle:
            np.savez(handle, genes=counts.var_names[selected].to_numpy(dtype=str), mean=mean, axes=axes,
                     variance=variance, explained_variance_ratio=ratio, n_train=n_reference, cutoff=threshold)
        destination.hardlink_to(partial)
        partial.unlink()
        print(f"Prepared 512 PCs on {n_reference:,} training cells with minimum detection {threshold:,}.", flush=True)


def fit_candidate(train_x, train_y, val_x, val_y, c, weight, previous=None, *, tight=False):
    model = make_classifier(c).set_params(class_weight=weight)
    init_c = None
    if tight:
        model.set_params(tol=TIGHT_TOL, max_iter=TIGHT_MAX_ITER)
    if previous is not None:
        init_c = previous.C
        model.set_params(warm_start=True)
        model.coef_, model.intercept_ = previous.coef_.copy(), previous.intercept_.copy()
    start = perf_counter()
    with catch_warnings(record=True) as caught:
        simplefilter("always", ConvergenceWarning)
        model.fit(train_x, train_y)
    predicted = np.concatenate([model.predict(val_x[rows]) for rows in blocks(len(val_y))])
    warning = " | ".join(str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning))
    iterations = int(model.n_iter_.max())
    metrics = score(val_y, predicted, np.unique(val_y))
    status = dict(C=c, initial_C=init_c, iterations=iterations, max_iter=model.max_iter, tolerance=model.tol,
                  convergence_warning=warning, converged=iterations < model.max_iter and not warning,
                  seconds=perf_counter() - start, **{f"validation_{key}": value for key, value in metrics.items()})
    print(f"  {weight or 'unweighted'} {'cold/tight' if tight else 'grid'} C={c:.9g} "
          f"val macro-F1={metrics['macro_f1']:.7f} iter={iterations} seconds={status['seconds']:.1f}", flush=True)
    return model, predicted.astype(np.uint16), status


def test_prediction(model, get_features, scaler, test):
    records = []
    for rows in blocks(len(test)):
        mask = test[rows]
        if mask.any():
            values = get_features(rows)[mask].astype(np.float64, copy=False)
            records.append(model.predict(scaler.transform(values)))
    return np.concatenate(records).astype(np.uint16)


def per_class(classes, truth, predicted):
    matrix = confusion_matrix(truth, predicted, labels=np.arange(len(classes)))
    actual = matrix.sum(axis=1)
    called = matrix.sum(axis=0)
    tp = matrix.diagonal()

    def divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros(len(classes)), where=denominator > 0)

    return pd.DataFrame(dict(cell_type=classes, true_cells=actual, predicted_cells=called, true_positives=tp,
                             precision=divide(tp, called), recall=divide(tp, actual), f1=divide(2 * tp, actual + called)))


def verify_optimization(warm, cold, warm_val, cold_val, warm_test, cold_test):
    delta = cold.coef_ - warm.coef_
    bias = cold.intercept_ - warm.intercept_
    norm = np.linalg.norm(warm.coef_)
    return dict(coefficient_l2_delta=np.linalg.norm(delta), relative_coefficient_l2_delta=np.linalg.norm(delta) / norm,
                coefficient_max_abs_delta=np.abs(delta).max(), intercept_l2_delta=np.linalg.norm(bias),
                validation_predictions_changed=int(np.count_nonzero(warm_val != cold_val)),
                test_predictions_changed=int(np.count_nonzero(warm_test != cold_test)))


def run_probes(data, metrics, cfg, budget, key, level):
    name = f"{level}_{key}_{budget}"
    out = metrics / SUBDIRECTORY / name
    artifacts = data / SUBDIRECTORY / name
    out.mkdir()
    artifacts.mkdir()
    with ExitStack() as stack:
        source = ad.read_h5ad(data / f"{key}.h5ad", backed="r")
        stack.callback(source.file.close)
        train, validation, test, n_reference = training_masks(source.obs, cfg, budget)
        n_train = int(train.sum())
        classes, labels = encode(source.obs[level])
        if any(len(np.unique(labels[split])) != len(classes) for split in (train, validation, test)):
            raise ValueError("Class coverage differs from the audited HIHA design.")
        matrix = source.X if (budget, key) != (10, "pca") else np.load(data / SUBDIRECTORY / "pca_10.npy", mmap_mode="r")
        if matrix.shape != (len(labels), DIMS):
            raise ValueError(f"Unexpected feature shape {matrix.shape}.")
        metadata = dict(level=level, representation=METHODS[key], training_donors=budget, training_cells=n_train)
        print(f"{name}: {n_train:,} training cells and reference size {n_reference:,}", flush=True)
        scale = n_reference / n_train
        grids = {"fixed_original": C_VALUES, "fixed_extended": EXTENDED_GRID,
                 "adjusted_original": tuple(c * scale for c in C_VALUES),
                 "adjusted_extended": tuple(c * scale for c in EXTENDED_GRID)}
        train_x, val_x, scaler = stack.enter_context(cached_probe_features(lambda rows: matrix[rows], DIMS, train, validation))
        train_y, val_y, test_y = labels[train], labels[validation], labels[test]
        trials, selected, classes_table, comparisons = [], [], [], []
        for weight_name in WEIGHTS:
            weight = None if weight_name == "unweighted" else weight_name
            candidates = {}
            previous = None
            # Reproduce the original path before adding candidates. Added values never initialize an original trial.
            for c in C_VALUES:
                candidate = fit_candidate(train_x, train_y, val_x, val_y, c, weight, previous)
                candidates[c] = candidate
                previous = candidate[0]
            extra = sorted(set().union(*grids.values()) - candidates.keys())
            for c in extra:
                lower_c = max((value for value in candidates if value < c), default=None)
                previous = None if lower_c is None else candidates[lower_c][0]
                candidates[c] = fit_candidate(train_x, train_y, val_x, val_y, c, weight, previous)
            winners = {grid: max(values, key=lambda c: (candidates[c][2]["validation_macro_f1"], -c))
                       for grid, values in grids.items()}
            for c, (_, _, statistics) in candidates.items():
                trials.append(dict(**metadata, weight=weight_name, run="warm_grid", effective_l2=1 / (c * n_train),
                                   eligible_grids="|".join(grid for grid, values in grids.items() if c in values),
                                   selected_grids="|".join(grid for grid, value in winners.items() if value == c), **statistics))

            for index, c in enumerate(sorted(set(winners.values()))):
                winning_grids = [grid for grid, value in winners.items() if value == c]
                warm, warm_val, warm_stats = candidates[c]
                cold, cold_val, cold_stats = fit_candidate(train_x, train_y, val_x, val_y, c, weight, tight=True)
                comparison = {}
                test_predictions = {}
                for optimization, model, pred_val, stats in (("warm_grid", warm, warm_val, warm_stats),
                                                              ("cold_tight", cold, cold_val, cold_stats)):
                    pred_test = test_prediction(model, lambda rows: matrix[rows], scaler, test)
                    test_predictions[optimization] = pred_test
                    scores = {f"test_{metric}": value for metric, value in score(test_y, pred_test, np.unique(test_y)).items()}
                    if optimization == "cold_tight":
                        trials.append(dict(**metadata, weight=weight_name, run=optimization, effective_l2=1 / (c * n_train),
                                           eligible_grids="", selected_grids="|".join(winning_grids), **stats))
                    for grid in winning_grids:
                        condition = dict(**metadata, weight=weight_name, grid=grid, optimization=optimization,
                                         effective_l2=1 / (c * n_train))
                        selected.append(dict(**condition, **stats, **scores))
                        for split, target, prediction in (("validation", val_y, pred_val), ("test", test_y, pred_test)):
                            classes_table.append(per_class(classes, target, prediction).assign(
                                **condition, C=c, split=split, training_class_cells=np.bincount(train_y, minlength=len(classes))))
                    comparison.update({f"{optimization}_{k}": value for k, value in {**stats, **scores}.items() if k != "C"})
                warm_test, cold_test = (test_predictions[version] for version in ("warm_grid", "cold_tight"))
                comparisons.append(dict(**metadata, weight=weight_name, C=c, grids="|".join(winning_grids),
                                        **comparison, **verify_optimization(warm, cold, warm_val, cold_val, warm_test, cold_test)))
                with (artifacts / f"{weight_name}_{index}.npz").open("xb") as handle:
                    np.savez_compressed(handle, classes=classes.astype(str), C=c, warm_coef=warm.coef_, cold_coef=cold.coef_,
                                        warm_intercept=warm.intercept_, cold_intercept=cold.intercept_,
                                        warm_val=warm_val, cold_val=cold_val, warm_test=warm_test, cold_test=cold_test)
        with (artifacts / "scaler.npz").open("xb") as handle:
            np.savez(handle, mean=scaler.mean_, scale=scaler.scale_)
    for filename, table in (("trials.csv", pd.DataFrame(trials)), ("selected.csv", pd.DataFrame(selected)),
                            ("per_class.csv", pd.concat(classes_table, ignore_index=True)),
                            ("optimization.csv", pd.DataFrame(comparisons))):
        save_table(table, out / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--budget", type=int, choices=BUDGETS)
    parser.add_argument("--representation", choices=KEYS)
    parser.add_argument("--level", choices=LEVELS)
    args = parser.parse_args()
    cfg = load_config(args.config)
    data, metrics, _ = output_dirs(cfg, "full")
    for path in (data, metrics):
        (path / SUBDIRECTORY).mkdir(exist_ok=True)
    if args.stage == "prepare":
        prepare(data, cfg)
    else:
        if None in (args.budget, args.representation, args.level):
            parser.error("fit requires --budget, --representation, and --level")
        run_probes(data, metrics, cfg, args.budget, args.representation, args.level)


if __name__ == "__main__":
    main()
