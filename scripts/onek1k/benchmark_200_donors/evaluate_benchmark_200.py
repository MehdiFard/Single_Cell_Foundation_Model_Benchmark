"""Tune and compare PCA and frozen scGPT checkpoints on 200 OneK1K donors."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from scripts.onek1k.smoke_test.evaluate_pca_dimensions import PCA_DIMENSIONS
from scripts.shared.run_cell_type_classification import LABEL, SPLITS, score, tune_classifier
from scripts.shared.protocol import setting


CP = "scGPT_CP"
WHOLE = "scGPT whole-human"


def paired_intervals(y_true, predictions, donors, classes) -> pd.DataFrame:
    # Resample whole test donors, keeping each draw paired across all three methods.
    unique_donors = np.unique(donors)
    rng = np.random.default_rng(setting("seed", 2026))
    draws = rng.multinomial(
        len(unique_donors), np.full(len(unique_donors), 1 / len(unique_donors)), size=setting("bootstrap_draws", 2000)
    )
    bootstrapped = {}
    observed = {}
    for name, values in predictions.items():
        matrices = []
        for donor in unique_donors:
            in_donor = donors == donor
            matrices.append(confusion_matrix(y_true[in_donor], values[in_donor], labels=classes))
        matrices = np.stack(matrices)
        aggregate = np.einsum("bd,dij->bij", draws, matrices)
        denominator = aggregate.sum(axis=1) + aggregate.sum(axis=2)
        numerator = 2 * np.diagonal(aggregate, axis1=1, axis2=2)
        f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                       where=denominator != 0)
        bootstrapped[name] = f1.mean(axis=1)
        observed[name] = score(y_true, values, classes)["macro_f1"]

    rows = []
    for left, right in ((CP, "PCA"), (WHOLE, "PCA"), (CP, WHOLE)):
        low, high = np.quantile(bootstrapped[left] - bootstrapped[right], [0.025, 0.975])
        rows.append({
            "representation": left, "reference": right,
            "macro_f1_difference": observed[left] - observed[right],
            "ci_low": low, "ci_high": high, "test_donors": len(unique_donors),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/onek1k/benchmark_200_donors"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/onek1k/benchmark_200_donors"))
    args = parser.parse_args()
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "scores": args.metrics_dir / "classifier_scores.csv",
        "classes": args.metrics_dir / "per_class_scores.csv",
        "coverage": args.metrics_dir / "cell_type_coverage.csv",
        "intervals": args.metrics_dir / "paired_macro_f1.csv",
        "predictions": args.data_dir / "test_predictions.csv",
    }
    for path in outputs.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)

    # All representations must describe the same cells in the same order.
    pca = ad.read_h5ad(args.data_dir / "pca.h5ad")
    cp = ad.read_h5ad(args.data_dir / "cp.h5ad")
    whole = ad.read_h5ad(args.data_dir / "whole-human.h5ad")
    for checkpoint in (cp, whole):
        pd.testing.assert_frame_equal(pca.obs, checkpoint.obs, check_categorical=False)
    if pca.n_vars != max(PCA_DIMENSIONS) or cp.n_vars != 512 or whole.n_vars != 512:
        raise ValueError("Expected 512 dimensions in the PCA and both checkpoint files.")
    for key in ("input", "batch_size", "max_length", "seed", "scgpt_version", "torch_version"):
        if cp.uns["scgpt_inference"][key] != whole.uns["scgpt_inference"][key]:
            raise ValueError(f"Checkpoint inference settings differ for {key}.")

    obs = pca.obs
    if len(obs) != setting("evaluation_cells", 50_000) or not obs.index.is_unique:
        raise ValueError("Unexpected OneK1K cell count or duplicate barcodes.")
    if obs.groupby("donor_id", observed=True)["split"].nunique().gt(1).any():
        raise ValueError("A donor appears in more than one split.")
    donor_counts = obs.groupby("split", observed=True)["donor_id"].nunique()
    if donor_counts.to_dict() != dict(zip(SPLITS, setting("evaluation_donors", (100, 50, 50)))):
        raise ValueError(f"Unexpected split sizes: {donor_counts.to_dict()}")
    train, validation, test = (obs["split"].eq(split).to_numpy() for split in SPLITS)
    y = obs[LABEL].to_numpy()
    classes = np.unique(y[train])
    if len(classes) != 14 or any(set(y[mask]) != set(classes) for mask in (validation, test)):
        raise ValueError("Expected all 14 cell types in each split.")

    # Each PC count is a prefix of one training fit. Reuse the same probe for both checkpoints.
    inputs = {("PCA", n): pca.X[:, :n] for n in PCA_DIMENSIONS}
    inputs[(WHOLE, 512)] = whole.X
    inputs[(CP, 512)] = cp.X
    fitted = {}
    for (name, dimensions), features in inputs.items():
        print(f"Tuning {name}, {dimensions} dimensions", flush=True)
        fitted[name, dimensions] = tune_classifier(features, y, train, validation, classes)

    # Freeze the best PCA size using validation macro-F1 before looking at any test scores.
    selected_pcs = max(
        PCA_DIMENSIONS,
        key=lambda n: max(row["macro_f1"] for row in fitted["PCA", n][2]),
    )
    print(f"Selected {selected_pcs} PCs by validation macro-F1.", flush=True)
    score_rows = []
    selected_predictions = {}
    for (name, dimensions), (model, scaler, validation_scores) in fitted.items():
        attributes = {
            "representation": name, "dimensions": dimensions,
            "n_pcs": dimensions if name == "PCA" else None,
            "selected_pca": name == "PCA" and dimensions == selected_pcs,
        }
        score_rows.extend({**attributes, "split": "validation", **row} for row in validation_scores)
        predicted = model.predict(scaler.transform(inputs[name, dimensions][test]))
        score_rows.append({
            **attributes, "split": "test", "C": model.C, "selected": True,
            **score(y[test], predicted, classes),
        })
        if attributes["selected_pca"] or name != "PCA":
            selected_predictions[name] = predicted

    # Save class support by donor and keep individual predictions under data/.
    test_obs = obs.loc[test, ["donor_id", LABEL]].copy()
    support = test_obs.groupby(LABEL, observed=True)["donor_id"].nunique().reindex(classes)
    class_frames = []
    for name, predicted in selected_predictions.items():
        column = {"PCA": "pca_prediction", WHOLE: "whole_human_prediction", CP: "scgpt_cp_prediction"}[name]
        test_obs[column] = predicted
        precision, recall, f1, cells = precision_recall_fscore_support(
            y[test], predicted, labels=classes, zero_division=0
        )
        class_frames.append(pd.DataFrame({
            "representation": name, "cell_type": classes, "precision": precision,
            "recall": recall, "f1": f1, "test_cells": cells, "test_donors": support.to_numpy(),
        }))
    coverage = obs.groupby(["split", LABEL], observed=True).agg(
        cells=(LABEL, "size"), donors=("donor_id", "nunique")
    ).reset_index()
    scores = pd.DataFrame(score_rows)
    intervals = paired_intervals(y[test], selected_predictions, test_obs["donor_id"].to_numpy(), classes)
    frames = {
        "scores": scores, "classes": pd.concat(class_frames, ignore_index=True),
        "coverage": coverage, "intervals": intervals, "predictions": test_obs,
    }
    for name, frame in frames.items():
        with outputs[name].open("x", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=name == "predictions")
        print(f"Saved {outputs[name]}", flush=True)
    print(scores.loc[scores["split"].eq("test")].to_string(index=False))
    print(intervals.to_string(index=False))


if __name__ == "__main__":
    main()
