"""Compare two frozen scGPT checkpoints using the same OneK1K donor split."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scripts.shared.run_cell_type_classification import LABEL, score, tune_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cp", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_scgpt.h5ad"))
    parser.add_argument(
        "--whole-human", type=Path,
        default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_scgpt_whole_human.h5ad"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/metrics/onek1k/smoke_test/onek1k_smoke_checkpoint_comparison.csv")
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"{args.output} already exists. Choose a new --output path.")

    # Check that both checkpoints describe the same cells using comparable inference settings.
    cp, whole = ad.read_h5ad(args.cp), ad.read_h5ad(args.whole_human)
    pd.testing.assert_frame_equal(cp.obs, whole.obs, check_categorical=False)
    if cp.n_vars != 512 or whole.n_vars != 512:
        raise ValueError("Both checkpoint files must contain 512-dimensional embeddings.")
    for key in ("input", "max_length", "batch_size", "seed", "scgpt_version", "torch_version"):
        if cp.uns["scgpt_inference"][key] != whole.uns["scgpt_inference"][key]:
            raise ValueError(f"Checkpoint inference settings differ for {key}.")
    if Path(cp.uns["scgpt_inference"]["model_dir"]).resolve() == Path(
        whole.uns["scgpt_inference"]["model_dir"]
    ).resolve():
        raise ValueError("Expected embeddings from two separate checkpoint directories.")

    # Use the same scaler, loss, class weights, and C grid as the PCA probe.
    train, validation, test = (
        cp.obs["split"].eq(split).to_numpy()
        for split in ("train", "validation", "test")
    )
    labels = cp.obs[LABEL].to_numpy()
    classes = np.unique(labels[train])
    inputs = {"scGPT whole-human": whole.X, "scGPT_CP": cp.X}
    fitted = {
        name: tune_classifier(features, labels, train, validation, classes)
        for name, features in inputs.items()
    }

    # Evaluate both tuned models once and retain the validation grid in the same table.
    rows = []
    for name, (model, scaler, validation_scores) in fitted.items():
        rows.extend({"representation": name, "split": "validation", **row} for row in validation_scores)
        predicted = model.predict(scaler.transform(inputs[name][test]))
        rows.append(
            {
                "representation": name, "split": "test", "C": model.C,
                **score(labels[test], predicted, classes), "selected": True,
            }
        )
    frame = pd.DataFrame(rows)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False)
    print(frame.loc[frame["selected"]].to_string(index=False, float_format=lambda n: f"{n:.4f}"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
