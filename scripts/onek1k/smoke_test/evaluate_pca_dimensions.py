"""Compare several PC counts using prefixes of the same training-only PCA fit."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scripts.shared.run_cell_type_classification import LABEL, score, tune_classifier
from scripts.shared.protocol import setting


PCA_DIMENSIONS = tuple(setting("pca_dimensions", (25, 50, 100, 256, 512)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pca", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_pca512_full.h5ad")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/metrics/onek1k/smoke_test/onek1k_smoke_pca_sweep.csv")
    )
    args = parser.parse_args()

    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"{args.output} already exists. Choose a new --output path.")

    # Use nested prefixes to isolate the effect of adding PCs while sharing the early axes.
    pca = ad.read_h5ad(args.pca)
    if pca.n_vars < max(PCA_DIMENSIONS):
        raise ValueError("The PCA file must contain at least 512 components.")
    train, validation, test = (
        pca.obs["split"].eq(split).to_numpy()
        for split in ("train", "validation", "test")
    )
    labels = pca.obs[LABEL].to_numpy()
    classes = np.unique(labels[train])

    # Reuse the same train-only standardization, class weights, and validation C grid.
    fitted = {}
    for n_pcs in PCA_DIMENSIONS:
        print(f"Tuning the {n_pcs}-PC classifier.", flush=True)
        features = pca.X[:, :n_pcs]
        fitted[n_pcs] = tune_classifier(features, labels, train, validation, classes)

    # Summarize the selected validation score and evaluate both fixed models on the same test cells.
    rows = []
    variance = pca.var["explained_variance_ratio"].to_numpy()
    for n_pcs, (model, scaler, validation_scores) in fitted.items():
        settings = {"n_pcs": n_pcs, "training_variance_explained": variance[:n_pcs].sum()}
        selected = next(row for row in validation_scores if row["selected"])
        rows.append({**settings, "split": "validation", **selected})
        predicted = model.predict(scaler.transform(pca.X[test, :n_pcs]))
        rows.append(
            {
                **settings, "split": "test", "C": model.C, "selected": True,
                **score(labels[test], predicted, classes),
            }
        )

    scores = pd.DataFrame(rows).drop(columns="selected")
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        scores.to_csv(stream, index=False)
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
