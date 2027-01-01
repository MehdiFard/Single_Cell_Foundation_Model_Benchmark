"""Compare PCA and frozen scGPT_CP embeddings with a donor-held-out linear classifier."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from scripts.shared.protocol import setting

C_VALUES = tuple(setting("probe_c", (0.01, 0.1, 1.0, 10.0, 100.0)))
SPLITS = ("train", "validation", "test")
LABEL = "cell_type_2"


def make_classifier(c_value: float) -> LogisticRegression:
    return LogisticRegression(
        C=c_value, solver="lbfgs", multi_class="multinomial",
        class_weight=setting("probe_class_weight", "balanced"), max_iter=2000,
    )


def score(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    # Macro-F1 gives every cell type equal weight. Balanced accuracy averages recall.
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def tune_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
    classes: np.ndarray,
) -> tuple[LogisticRegression, StandardScaler, list[dict]]:
    # Learn column means and scales from the training features, then apply them to validation.
    scaler = StandardScaler()
    train_x = scaler.fit_transform(features[train])
    val_x = scaler.transform(features[validation])
    models = []
    validation_scores = []

    # C controls inverse regularization strength. Balanced class weights give rarer
    # training labels more influence in the multinomial logistic loss.
    for c_value in C_VALUES:
        model = make_classifier(c_value)
        model.fit(train_x, labels[train])
        models.append(model)
        metrics = score(labels[validation], model.predict(val_x), classes)
        validation_scores.append({"C": c_value, **metrics})

    # Select by validation macro-F1. Ties go to the first C, which has stronger regularization.
    best = int(np.argmax([row["macro_f1"] for row in validation_scores]))
    for index, row in enumerate(validation_scores):
        row["selected"] = index == best
    return models[best], scaler, validation_scores


def main() -> None:
    # Read both representations and reserve new paths for scores and held-out predictions.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pca", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_pca.h5ad"))
    parser.add_argument("--scgpt", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_scgpt.h5ad"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/onek1k/smoke_test"))
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_test_predictions.csv"),
    )
    args = parser.parse_args()

    scores_path = args.metrics_dir / "onek1k_smoke_classifier_scores.csv"
    classes_path = args.metrics_dir / "onek1k_smoke_classifier_per_class.csv"
    outputs = (scores_path, classes_path, args.predictions)
    if len({output.resolve() for output in outputs}) != len(outputs):
        parser.error("Choose distinct paths for the three outputs.")
    for output in outputs:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"{output} already exists. Choose a new output path.")
        if not output.parent.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {output.parent}")

    # Check that PCA and scGPT_CP describe the same cells in the same order.
    inputs = {"PCA": ad.read_h5ad(args.pca), "scGPT_CP": ad.read_h5ad(args.scgpt)}
    obs = inputs["PCA"].obs
    pd.testing.assert_frame_equal(obs, inputs["scGPT_CP"].obs, check_categorical=False)
    if not obs.index.is_unique or obs.groupby("donor_id", observed=True)["split"].nunique().gt(1).any():
        raise ValueError("Expected unique barcodes and one split per donor.")

    # Build masks from the original donor split. The training labels define the class list.
    masks = {split: obs["split"].eq(split).to_numpy() for split in SPLITS}
    if not all(mask.any() for mask in masks.values()) or sum(mask.sum() for mask in masks.values()) != len(obs):
        raise ValueError("Every cell must have a train, validation, or test assignment, with all three represented.")
    train, validation, test = (masks[split] for split in SPLITS)
    labels = obs[LABEL].to_numpy()
    classes = np.unique(labels[train])
    if len(classes) < 2 or not np.isin(labels, classes).all():
        raise ValueError("The training split must contain at least two classes and cover every input label.")

    # Fix both classifiers using training and validation data before making any test predictions.
    fitted = {}
    for name, adata in inputs.items():
        print(f"Tuning {name} on {train.sum():,} training and {validation.sum():,} validation cells.")
        fitted[name] = tune_classifier(adata.X, labels, train, validation, classes)

    test_obs = obs.loc[test, ["donor_id", LABEL]]
    predictions = test_obs.copy()
    donor_support = test_obs.groupby(LABEL, observed=True)["donor_id"].nunique()
    all_scores = []
    class_scores = []

    # Compare on the two held-out donors and retain predictions for confusion matrices.
    for name, (model, scaler, validation_scores) in fitted.items():
        test_predictions = model.predict(scaler.transform(inputs[name].X[test]))
        predictions[f"{name.lower()}_prediction"] = test_predictions
        all_scores.extend({"representation": name, "split": "validation", **row} for row in validation_scores)
        all_scores.append(
            {
                "representation": name, "split": "test", "C": model.C, "selected": True,
                **score(labels[test], test_predictions, classes),
            }
        )

        # Support counts show how many test cells and independent donors inform each F1.
        precision, recall, f1, support = precision_recall_fscore_support(
            labels[test], test_predictions, labels=classes, zero_division=0,
        )
        class_scores.append(
            pd.DataFrame(
                {
                    "representation": name, "cell_type": classes,
                    "precision": precision, "recall": recall, "f1": f1,
                    "test_cells": support,
                    "test_donors": donor_support.reindex(classes, fill_value=0).to_numpy(),
                }
            )
        )

    # Store aggregate and class-level metrics separately from individual cell predictions.
    scores = pd.DataFrame(all_scores)
    for frame, output, include_index in (
        (scores, scores_path, False),
        (pd.concat(class_scores, ignore_index=True), classes_path, False),
        (predictions, args.predictions, True),
    ):
        with output.open("x", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=include_index)
        print(f"Saved {output}")

    print(scores.loc[scores["selected"]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
