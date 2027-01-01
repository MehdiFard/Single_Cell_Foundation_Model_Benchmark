"""Compare the direct and nested randomized 50-PC baselines at matched C values."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scripts.shared.run_cell_type_classification import LABEL, make_classifier, score, tune_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_pca.h5ad"))
    parser.add_argument("--nested", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_pca512.h5ad"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/metrics/onek1k/smoke_test/onek1k_smoke_pca50_audit.csv")
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"{args.output} already exists. Choose a new --output path.")

    direct, nested = ad.read_h5ad(args.direct), ad.read_h5ad(args.nested)
    if direct.n_vars != 50 or nested.n_vars != 512:
        raise ValueError("Expected a direct 50-PC fit and a separate 512-PC fit.")
    pd.testing.assert_frame_equal(direct.obs, nested.obs, check_categorical=False)
    fits = [item.uns["pca_baseline"] for item in (direct, nested)]
    for key in ("hvg_ensembl_ids", "gene_means"):
        np.testing.assert_array_equal(fits[0][key], fits[1][key])
    for key in ("svd_solver", "seed", "normalization_target", "transformation", "hvg_flavor"):
        if fits[0][key] != fits[1][key]:
            raise ValueError(f"The original PCA inputs differ in {key}.")

    # Singular values of the cross-product are cosines of the angles between the two subspaces.
    overlaps = np.linalg.svd(fits[0]["loadings"] @ fits[1]["loadings"][:50].T, compute_uv=False)
    angle = np.degrees(np.arccos(np.clip(overlaps[-1], -1, 1)))
    print(f"Matched genes, means, preprocessing, split, and solver. Largest subspace angle: {angle:.1f}°.")

    train, validation, test = (
        direct.obs["split"].eq(split).to_numpy()
        for split in ("train", "validation", "test")
    )
    labels = direct.obs[LABEL].to_numpy()
    classes = np.unique(labels[train])
    bases = {"Direct 50": direct.X, "First 50 of 512": nested.X[:, :50]}

    # Tune each representation using the same train-only scaling and validation grid.
    fitted = {
        name: tune_classifier(features, labels, train, validation, classes)
        for name, features in bases.items()
    }
    c_values = sorted({model.C for model, _, _ in fitted.values()})

    # Evaluate both bases at both selected C values to separate the basis and tuning effects.
    rows = []
    for name, (selected, scaler, validation_scores) in fitted.items():
        rows.extend({"basis": name, "split": "validation", **row} for row in validation_scores)
        train_x = scaler.transform(bases[name][train])
        test_x = scaler.transform(bases[name][test])
        for c_value in c_values:
            classifier = make_classifier(c_value).fit(train_x, labels[train])
            rows.append(
                {
                    "basis": name, "split": "test", "C": c_value,
                    **score(labels[test], classifier.predict(test_x), classes),
                    "selected": c_value == selected.C,
                }
            )

    frame = pd.DataFrame(rows)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False)
    print(frame.loc[frame["split"].eq("test")].to_string(index=False, float_format=lambda n: f"{n:.4f}"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
