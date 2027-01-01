"""Measure atlas learning curves with nested training donors and fixed holdouts."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import anndata as ad
import numpy as np
import pandas as pd

from scripts.HIHA.full_frozen.evaluate_atlas import encode, masks
from scripts.onek1k.full.evaluate_onek1k_full import METHODS, blocks, fit_probe
from scripts.shared.onek1k_csr import CSRRows
from scripts.HIHA.full_frozen.prepare_atlas import CONFIG, load_config, output_dirs, save_table
from scripts.onek1k.benchmark_200_donors.run_donor_learning_curve import summarize


def fit_draw(cfg: dict, size: str, draw: int, budget: int) -> None:
    data, metrics, _ = output_dirs(cfg, size)
    output = metrics / "learning_curve"
    output.mkdir(exist_ok=True)
    destination = output / f"draw_{draw + 1}_{budget}.csv"
    if destination.exists():
        return

    from scripts.shared.protocol import minimum_detection
    from scripts.shared.run_filtered_pca_backed import choose_hvgs, normalize, training_axes

    with ExitStack() as stack:
        counts = ad.read_h5ad(data / "counts.h5ad", backed="r")
        stack.callback(counts.file.close)
        obs = counts.obs
        train, validation, test = masks(obs)
        raw = CSRRows(counts.X.group)
        raw_embeddings = {}
        for key in ("whole-human", "cp"):
            checkpoint = ad.read_h5ad(data / f"{key}.h5ad", backed="r")
            stack.callback(checkpoint.file.close)
            pd.testing.assert_frame_equal(obs, checkpoint.obs, check_categorical=False)
            raw_embeddings[key] = checkpoint.X
        donors = obs.donor_id.to_numpy()
        ordering = np.random.default_rng(cfg["seed"] + draw).permutation(np.unique(donors[train]))
        annotations = {level: encode(obs[level])[1] for level in cfg["levels"]}
        if budget >= len(ordering):
            raise ValueError(f"Learning-curve budget {budget} must be smaller than the full training fold.")
        start = perf_counter()
        subset = train & np.isin(donors, ordering[:budget])
        n_train = int(subset.sum())
        minimum = minimum_detection(n_train)
        print(f"Draw {draw + 1} with {budget} donors, {n_train:,} cells, minimum detection {minimum}", flush=True)
        selected = choose_hvgs(counts, subset, cfg["pca_chunk_rows"], minimum)
        mean, axes, _, _ = training_axes(counts, subset, selected, cfg["pca_chunk_rows"])
        center = mean @ axes.T
        with TemporaryDirectory(prefix="atlas-learning-") as scratch:
            features = np.lib.format.open_memmap(Path(scratch) / "pca.npy", mode="w+", dtype=np.float32,
                                                shape=(len(obs), len(axes)))
            # Cache one subset-specific projection on disk and reuse it across all three label resolutions.
            required = subset | validation | test
            for rows in blocks(len(obs)):
                included = required[rows]
                if included.any():
                    z = normalize(raw[rows][included])[:, selected]
                    features[rows][included] = z @ axes.T - center
            features.flush()
            matrices = {"pca": features, **raw_embeddings}
            results = []
            for level, labels in annotations.items():
                missing = test & ~np.isin(labels, np.unique(labels[subset]))
                for key, matrix in matrices.items():
                    print(f"  {level}/{key}", flush=True)
                    trials, _ = fit_probe(lambda rows: matrix[rows], len(axes), labels, subset, validation, test,
                                          warm_start=True, split_labels=True)
                    validation_row, = (row for row in trials if row["split"] == "validation" and row["selected"])
                    test_row, = (row for row in trials if row["split"] == "test" and row["selected"])
                    if test_row["C"] != validation_row["C"]:
                        raise ValueError("The test result must use the validation-selected C.")
                    final = {name: value for name, value in test_row.items() if name not in ("split", "selected")}
                    results.append(dict(level=level, replicate=draw, training_donors=budget, training_cells=n_train,
                                        representation=METHODS[key], validation_macro_f1=validation_row["macro_f1"],
                                        test_unsupported_cells=int(missing.sum()), **final))
        save_table(pd.DataFrame(results), destination)
        print(f"PROFILE learning draw={draw + 1} donors={budget} elapsed_s={perf_counter() - start:.3f} "
              f"rss_kib={getrusage(RUSAGE_SELF).ru_maxrss}", flush=True)


def summary(cfg: dict, size: str) -> None:
    _, metrics, figures = output_dirs(cfg, size)
    path = metrics / "learning_curve"
    budgets = cfg["learning_donor_sizes"]
    repeat = cfg["learning_draws"]
    rows = pd.concat([pd.read_csv(path / f"draw_{draw + 1}_{budget}.csv")
                      for draw in range(repeat) for budget in budgets], ignore_index=True)
    training = pd.read_csv(metrics / "split_summary.csv").set_index("split").loc["train"]
    for level in cfg["levels"]:
        level_metrics = metrics / level
        full = pd.read_csv(level_metrics / "classifier_scores.csv").query("dimensions == 512 and selected")
        endpoint = full.loc[full.split.eq("test"), ["representation", "C", "macro_f1", "accuracy", "balanced_accuracy"]].copy()
        endpoint["validation_macro_f1"] = endpoint.representation.map(
            full.loc[full.split.eq("validation")].set_index("representation").macro_f1)
        endpoint = endpoint.assign(replicate=-1, training_donors=int(training.donors), training_cells=int(training.cells))
        folder = level_metrics / "learning_curve"
        folder.mkdir(exist_ok=True)
        scores = pd.concat([rows.loc[rows.level.eq(level)], endpoint], ignore_index=True)
        summarize(folder, scores, "PCA · 512 PCs, 1% cutoff", figures / level / "donor_learning_curve.png",
                  training_sizes=tuple(budgets), endpoint=int(training.donors), n_draws=repeat, study=f"HIHA · {level}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--draw", type=int)
    stage.add_argument("--summary", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--size", default="full")
    parser.add_argument("--budget", type=int, help="Run a single configured budget for the selected draw.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.summary:
        if args.budget is not None:
            parser.error("--budget requires --draw.")
        summary(cfg, args.size)
    else:
        if not 0 <= args.draw < cfg["learning_draws"]:
            parser.error("Draw index is outside the configured range.")
        if args.budget is None:
            # Reclaim allocator arenas and release scratch mappings after each independent fit.
            for budget in cfg["learning_donor_sizes"]:
                run([sys.executable, "-u", "-m", "scripts.HIHA.full_frozen.run_atlas_learning",
                     "--config", str(args.config), "--size", args.size,
                     "--draw", str(args.draw), "--budget", str(budget)], check=True)
        else:
            if args.budget not in cfg["learning_donor_sizes"]:
                parser.error("Budget is outside the configured training donor sizes.")
            fit_draw(cfg, args.size, args.draw, args.budget)


if __name__ == "__main__":
    main()
