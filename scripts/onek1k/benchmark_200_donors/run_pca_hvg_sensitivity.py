"""Compare HVG detection filters and gene scaling at 512 PCs on the fixed donor split."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from scripts.shared.run_cell_type_classification import LABEL, SPLITS, score, tune_classifier
from scripts.shared.protocol import setting



MINIMUMS = tuple(setting("sensitivity_minimums", (0, 25, 250)))


def run(data: Path, minimum: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    import scanpy as sc

    from scripts.shared.run_pca_baseline import project_pca, select_hvgs

    counts = ad.read_h5ad(data / "counts.h5ad")
    baseline = ad.read_h5ad(data / "pca.h5ad")
    pd.testing.assert_frame_equal(counts.obs, baseline.obs, check_categorical=False)
    fit = baseline.uns["pca_baseline"]
    train, validation, test = (counts.obs["split"].eq(split).to_numpy() for split in SPLITS)
    if (train.sum(), validation.sum(), test.sum(), baseline.n_vars) != (*(n * setting("benchmark_cells_per_donor", 250) for n in setting("benchmark_donors", (100, 50, 50))), 512):
        raise ValueError("Expected the fixed 200-donor benchmark and 512-PC fit.")

    # Normalize with all genes in the library total. Restrict only HVG ranking and PCA to eligible genes.
    sc.pp.normalize_total(counts, target_sum=fit["normalization_target"])
    sc.pp.log1p(counts)
    training = counts[train].copy()
    detection = np.asarray((training.X > 0).sum(axis=0)).ravel()
    eligible = detection >= minimum
    original = counts.var_names.isin(fit["hvg_ensembl_ids"])
    if minimum:
        selected = select_hvgs(training, fit["hvg_requested"], eligible)
        configurations = (("C", False), ("D", True))
    else:
        # Use the exact original gene set for B so gene scaling is the only change from A.
        selected = original
        configurations = (("B", True),)
    if int(selected.sum()) != fit["hvg_requested"] or not eligible[selected].all():
        raise ValueError("Expected exactly 2,000 eligible selected genes.")

    labels = counts.obs[LABEL].to_numpy()
    classes = np.unique(labels[train])
    records, per_class = [], []
    for name, scaled in configurations:
        print(f"Fitting {name}: minimum {minimum} training cells; scale genes={scaled}", flush=True)
        pca, features = project_pca(counts, train, selected, baseline.n_vars, fit["svd_solver"],
                                    fit["seed"], scale_genes=scaled)
        model, scaler, validation_scores = tune_classifier(features, labels, train, validation, classes)
        validation_f1 = next(row["macro_f1"] for row in validation_scores if row["selected"])
        predicted = model.predict(scaler.transform(features[test]))
        metrics = score(labels[test], predicted, classes)
        records.append(dict(
            configuration=name, min_detected_cells=minimum, scale_genes=scaled,
            eligible_genes=int(eligible.sum()), original_hvgs_retained=int((selected & original).sum()),
            median_hvg_detection_cells=np.median(detection[selected]),
            variance_explained=pca.explained_variance_ratio_.astype(float).sum(),
            C=model.C, validation_macro_f1=validation_f1, **metrics,
        ))
        precision, recall, f1, support = precision_recall_fscore_support(
            labels[test], predicted, labels=classes, zero_division=0,
        )
        per_class.append(pd.DataFrame(dict(
            configuration=name, min_detected_cells=minimum, cell_type=classes,
            precision=precision, recall=recall, f1=f1, test_cells=support,
        )))
        print(f"  Validation macro-F1 {validation_f1:.4f}; test macro-F1 {metrics['macro_f1']:.4f}", flush=True)
    return pd.DataFrame(records), pd.concat(per_class, ignore_index=True)


def write_table(table: pd.DataFrame, path: Path) -> None:
    with path.open("x", encoding="utf-8", newline="") as output:
        table.to_csv(output, index=False)


def summarize(data: Path, metrics: Path, parts: Path) -> None:
    # Reuse A from the completed benchmark and check its class labels against the new fits.
    new_scores = [pd.read_csv(parts / f"scores_min_{minimum}.csv") for minimum in MINIMUMS]
    new_classes = [pd.read_csv(parts / f"per_class_min_{minimum}.csv") for minimum in MINIMUMS]
    # A and B use the same unfiltered gene set. Reuse B's detection counts for A.
    unfiltered, = new_scores[MINIMUMS.index(0)].itertuples(index=False)
    pca = ad.read_h5ad(data / "pca.h5ad", backed="r")
    observed = pd.read_csv(metrics / "classifier_scores.csv")
    val, test = (observed.loc[observed.selected_pca & observed.selected & observed.split.eq(split)].iloc[0]
                 for split in ("validation", "test"))
    baseline_classes = pd.read_csv(metrics / "per_class_scores.csv").query("representation == 'PCA'")
    baseline = pd.DataFrame([dict(
        configuration="A", min_detected_cells=0, scale_genes=False,
        eligible_genes=unfiltered.eligible_genes, original_hvgs_retained=unfiltered.original_hvgs_retained,
        median_hvg_detection_cells=unfiltered.median_hvg_detection_cells,
        variance_explained=pca.var.explained_variance_ratio.astype(float).sum(),
        C=test.C, validation_macro_f1=val.macro_f1, macro_f1=test.macro_f1,
        balanced_accuracy=test.balanced_accuracy, accuracy=test.accuracy,
    )])
    pca.file.close()
    baseline_classes = baseline_classes[["cell_type", "precision", "recall", "f1", "test_cells"]].assign(
        configuration="A", min_detected_cells=0,
    )
    scores = pd.concat([baseline, *new_scores], ignore_index=True)
    classes = pd.concat([baseline_classes, *new_classes], ignore_index=True)
    keys = ["configuration", "min_detected_cells"]
    support = classes.pivot(index="cell_type", columns=keys, values="test_cells")
    if support.isna().any().any() or not support.nunique(axis=1).eq(1).all():
        raise ValueError("Test class counts differ across configurations.")
    f1_from_classes = classes.groupby(keys).f1.mean().reindex(scores.set_index(keys).index)
    np.testing.assert_allclose(scores.macro_f1, f1_from_classes)
    scores["selected_by_validation"] = scores.index == scores.validation_macro_f1.idxmax()
    write_table(scores, parts / "configuration_scores.csv")
    write_table(classes, parts / "per_class_scores.csv")
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--min-detected-cells", type=int, choices=MINIMUMS)
    stage.add_argument("--summarize", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/onek1k/benchmark_200_donors"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/onek1k/benchmark_200_donors"))
    args = parser.parse_args()
    parts = args.metrics_dir / "pca_hvg_sensitivity"
    parts.mkdir(exist_ok=True)
    if args.summarize:
        paths = [parts / "configuration_scores.csv", parts / "per_class_scores.csv"]
    else:
        minimum = args.min_detected_cells
        paths = [parts / f"scores_min_{minimum}.csv", parts / f"per_class_min_{minimum}.csv"]
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    if args.summarize:
        summarize(args.data_dir, args.metrics_dir, parts)
    else:
        for table, path in zip(run(args.data_dir, args.min_detected_cells), paths):
            write_table(table, path)


if __name__ == "__main__":
    main()
