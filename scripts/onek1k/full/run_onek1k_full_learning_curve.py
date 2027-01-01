"""Evaluate nested training-donor budgets on the full OneK1K fixed held-out splits."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import anndata as ad
import numpy as np
import pandas as pd

from scripts.onek1k.full.evaluate_onek1k_full import METHODS, fit_probe, save_csv, split_masks
from scripts.shared.onek1k_csr import CSRRows
from scripts.onek1k.full.prepare_onek1k_full import CELLS, DONORS
from scripts.shared.run_cell_type_classification import LABEL
from scripts.onek1k.benchmark_200_donors.run_donor_learning_curve import REPLICATES, SEED, summarize
from scripts.shared.protocol import minimum_detection, setting



SIZES = tuple(setting("learning_budgets", (10, 25, 50, 100)))
CHUNK = setting("pca_chunk_rows", 10000)
DIMENSIONS = 512


def run_draw(data: Path, output: Path, replicate: int, budget: int | None = None) -> None:
    from scripts.shared.run_filtered_pca_backed import choose_hvgs, normalize, training_axes

    with ExitStack() as stack:
        counts = ad.read_h5ad(data / "counts.h5ad", backed="r")
        stack.callback(counts.file.close)
        obs = counts.obs
        train, validation, test = split_masks(obs)
        raw = CSRRows(counts.X.group)
        embeddings = {}
        for key in ("whole-human", "cp"):
            checkpoint = ad.read_h5ad(data / f"{key}.h5ad", backed="r")
            stack.callback(checkpoint.file.close)
            pd.testing.assert_frame_equal(obs, checkpoint.obs, check_categorical=False)
            embeddings[key] = checkpoint.X
        _, labels = np.unique(obs[LABEL], return_inverse=True)
        donors = obs.donor_id.to_numpy()
        ordered = np.random.default_rng(SEED + replicate).permutation(np.unique(donors[train]))
        for size in (budget,) if budget is not None else SIZES:
            destination = output / f"draw_{replicate + 1}_{size}.csv"
            if destination.exists():
                continue
            start = perf_counter()
            subset = train & np.isin(donors, ordered[:size])
            n_train = int(subset.sum())
            if len(np.unique(labels[subset])) != 14:
                raise ValueError(f"Draw {replicate + 1} with {size} donors misses a cell type.")
            minimum = minimum_detection(n_train)
            print(f"Draw {replicate + 1} · {size} donors · {n_train:,} training cells · cutoff {minimum}", flush=True)
            selected = choose_hvgs(counts, subset, CHUNK, minimum)
            mean, axes, _, _ = training_axes(counts, subset, selected, CHUNK)
            center = mean @ axes.T

            def pca_features(rows: slice) -> np.ndarray:
                return normalize(raw[rows])[:, selected] @ axes.T - center

            readers = {"pca": pca_features,
                       **{key: (lambda rows, matrix=matrix: matrix[rows]) for key, matrix in embeddings.items()}}
            results = []
            for key, read in readers.items():
                print(f"  Fitting {METHODS[key]} on draw {replicate + 1} at {size} donors", flush=True)
                rows, _ = fit_probe(read, DIMENSIONS, labels, subset, validation, test)
                chosen = next(row for row in rows if row["split"] == "validation" and row["selected"])
                final = {name: value for name, value in rows[-1].items() if name not in ("split", "selected")}
                results.append(dict(replicate=replicate, training_donors=size, training_cells=n_train,
                                    representation=METHODS[key], validation_macro_f1=chosen["macro_f1"], **final))
            save_csv(pd.DataFrame(results), destination)
            print(f"PROFILE learning draw={replicate + 1} donors={size} rows={n_train} "
                  f"elapsed_s={perf_counter() - start:.3f} rss_kib={getrusage(RUSAGE_SELF).ru_maxrss}", flush=True)


def summarize_draws(metrics: Path, output: Path, figure: Path) -> None:
    results = [pd.read_csv(output / f"draw_{draw + 1}_{size}.csv") for draw in REPLICATES for size in SIZES]
    scores = pd.read_csv(metrics / "classifier_scores.csv")
    scores = scores.loc[scores.dimensions.eq(DIMENSIONS) & scores.selected]
    full = scores.loc[scores.split.eq("test"), ["representation", "C", "macro_f1", "balanced_accuracy", "accuracy"]].copy()
    validation = scores.loc[scores.split.eq("validation")].set_index("representation").macro_f1
    full["validation_macro_f1"] = full.representation.map(validation)
    full = full.assign(replicate=-1, training_donors=DONORS["train"], training_cells=CELLS["train"])
    summarize(output, pd.concat([*results, full], ignore_index=True), "PCA · 512 PCs, 1% cutoff",
              figure, training_sizes=SIZES, endpoint=DONORS["train"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--replicate", type=int, choices=REPLICATES)
    stage.add_argument("--summarize", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/onek1k/full"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/onek1k/full"))
    parser.add_argument("--figure", type=Path, default=Path("results/figures/onek1k/full/donor_learning_curve.png"))
    parser.add_argument("--budget", type=int, choices=SIZES)
    args = parser.parse_args()
    output = args.metrics_dir / "learning_curve"
    output.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        for path in (output / "scores.csv", output / "summary.csv", args.figure):
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
        summarize_draws(args.metrics_dir, output, args.figure)
    else:
        run_draw(args.data_dir, output, args.replicate, args.budget)


if __name__ == "__main__":
    main()
