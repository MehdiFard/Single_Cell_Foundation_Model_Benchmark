"""Compare label efficiency using nested training-donor subsets and fixed held-out donors."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scripts.onek1k.benchmark_200_donors.evaluate_benchmark_200 import CP, WHOLE
from scripts.shared.run_cell_type_classification import LABEL, SPLITS, score, tune_classifier
from scripts.shared.protocol import minimum_detection, setting



TRAINING_SIZES = tuple(setting("learning_budgets", (10, 25, 50)))
REPLICATES = tuple(range(setting("learning_draws", 5)))
SEED = setting("seed", 2026)
N_HVG = setting("n_hvg", 2000)
FOLD_DONORS = setting("benchmark_donors", (100, 50, 50))
CELLS_PER_DONOR = setting("benchmark_cells_per_donor", 250)
PCA_NAME = "PCA"
REPRESENTATIONS = (PCA_NAME, WHOLE, CP)


def run_repeat(data: Path, replicate: int, selected_pcs: int, *, filter_hvgs: bool) -> pd.DataFrame:
    import scanpy as sc

    from scripts.shared.run_pca_baseline import TARGET_SUM, fit_pca

    counts = ad.read_h5ad(data / "counts.h5ad")
    obs = counts.obs
    embeddings = {}
    # The filtered PCA rerun reuses the original scores for the scGPT checkpoints.
    if not filter_hvgs:
        for key, path in ((WHOLE, "whole-human.h5ad"), (CP, "cp.h5ad")):
            adata = ad.read_h5ad(data / path)
            pd.testing.assert_frame_equal(obs, adata.obs, check_categorical=False)
            embeddings[key] = adata.X

    # The 100 training donors are permuted once per draw. Each budget is a prefix of that order.
    train, validation, test = (obs["split"].eq(split).to_numpy() for split in SPLITS)
    donor_ids = obs["donor_id"].to_numpy()
    donors = np.unique(donor_ids[train])
    if (train.sum(), validation.sum(), test.sum(), len(donors)) != (*(n * CELLS_PER_DONOR for n in FOLD_DONORS), FOLD_DONORS[0]):
        raise ValueError("Expected the final 200-donor benchmark split.")
    ordered = np.random.default_rng(SEED + replicate).permutation(donors)
    labels = obs[LABEL].to_numpy()
    classes = np.unique(labels[train])

    # Library normalization is per cell. HVG selection, PCA, and classifier scaling are fit per subset.
    sc.pp.normalize_total(counts, target_sum=TARGET_SUM)
    sc.pp.log1p(counts)
    rows = []
    for size in TRAINING_SIZES:
        subset = train & np.isin(donor_ids, ordered[:size])
        n_cells = int(subset.sum())
        if n_cells != size * 250 or not np.array_equal(np.unique(labels[subset]), classes):
            raise ValueError(f"Unexpected class or cell coverage for {size} training donors.")
        # Round up to require detection in at least 1% of each draw's own training cells.
        minimum = minimum_detection(n_cells) if filter_hvgs else 0
        print(f"Draw {replicate + 1}: fitting PCA on {size} donors; minimum detections {minimum}", flush=True)
        _, selected, pca_scores = fit_pca(
            counts, subset, N_HVG, selected_pcs, "full", SEED, min_detected_cells=minimum,
        )
        if filter_hvgs and selected.sum() != N_HVG:
            raise ValueError(f"Expected 2,000 eligible HVGs for {size} training donors.")
        inputs = {PCA_NAME: pca_scores, **embeddings}
        for name, features in inputs.items():
            # Tune each probe on identical validation donors and score the same test cells.
            clf, scaler, scores = tune_classifier(features, labels, subset, validation, classes)
            validation_score = next(row["macro_f1"] for row in scores if row["selected"])
            test_metrics = score(labels[test], clf.predict(scaler.transform(features[test])), classes)
            rows.append(dict(replicate=replicate, training_donors=size, training_cells=n_cells,
                             representation=name, C=clf.C, validation_macro_f1=validation_score, **test_metrics))
            print(f"  {name}: test macro-F1 {test_metrics['macro_f1']:.4f}", flush=True)
    return pd.DataFrame(rows)


def summarize(metrics: Path, results: pd.DataFrame, pca_label: str, figure_path: Path,
              *, training_sizes: tuple[int, ...] = TRAINING_SIZES, endpoint: int = 100,
              n_draws: int = len(REPLICATES), study: str = "OneK1K") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from scripts.onek1k.smoke_test.plot_smoke_representations import CHECKPOINT_STYLES, GRID, PCA_COLOR

    if results.duplicated(["replicate", "training_donors", "representation"]).any():
        raise ValueError("Duplicate learning-curve score.")
    summary = results.groupby(["training_donors", "representation"], sort=True).agg(
        draws=("macro_f1", "size"), macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean"),
    ).reset_index()
    if len(summary) != len(REPRESENTATIONS) * (len(training_sizes) + 1) or not summary.draws.eq(
        np.where(summary.training_donors.eq(endpoint), 1, n_draws)
    ).all():
        raise ValueError("Missing learning-curve scores.")

    # The shaded spread describes variation across training draws on this same fixed test set.
    fig, axis = plt.subplots(figsize=(8.4, 5.0), layout="constrained")
    fig.suptitle(f"{study} · Cell-type classification by training donor count", weight="bold", fontsize=14)
    colors = {PCA_NAME: PCA_COLOR, **{name: CHECKPOINT_STYLES[name][0] for name in (WHOLE, CP)}}
    for name, marker in zip(REPRESENTATIONS, ("o", "D", "s")):
        frame = summary.loc[summary.representation.eq(name)]
        draws_only = frame.loc[frame.draws.gt(1)]
        mean, sd = draws_only.macro_f1_mean, draws_only.macro_f1_sd
        axis.fill_between(draws_only.training_donors, mean - sd, mean + sd, color=colors[name], alpha=0.12)
        label = pca_label if name == PCA_NAME else name
        axis.plot(frame.training_donors, frame.macro_f1_mean, color=colors[name], marker=marker,
                  lw=1.8, label=label)
    axis.set_title("Fixed test set · shading is ±1 SD across training draws", loc="left", fontsize=10)
    axis.set(xlabel="Training donors", ylabel="Test macro-F1", xticks=(*training_sizes, endpoint))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=GRID)
    axis.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncols=3, frameon=False)

    for path, table in ((metrics / "scores.csv", results), (metrics / "summary.csv", summary)):
        with path.open("x", encoding="utf-8", newline="") as output:
            table.to_csv(output, index=False)
    with figure_path.open("xb") as output:
        fig.savefig(output, format="png", dpi=200)
    plt.close(fig)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def collect_scores(root: Path, metrics: Path, benchmark: pd.DataFrame, *, filter_hvgs: bool) -> pd.DataFrame:
    draws = [pd.read_csv(metrics / f"draw_{replicate + 1}.csv") for replicate in REPLICATES]
    columns = ["C", "macro_f1", "balanced_accuracy", "accuracy"]
    if filter_hvgs:
        # The 100-donor endpoint is the centered 1% filter fit from the sensitivity analysis.
        sensitivity = pd.read_csv(root / "pca_hvg_sensitivity" / "configuration_scores.csv")
        full = sensitivity.loc[
            sensitivity.configuration.eq("C") & sensitivity.min_detected_cells.eq(minimum_detection(FOLD_DONORS[0] * CELLS_PER_DONOR)),
            [*columns, "validation_macro_f1"],
        ].assign(representation=PCA_NAME)
        original = pd.read_csv(root / "learning_curve" / "scores.csv")
        draws.append(original.loc[original.representation.isin((WHOLE, CP))])
    else:
        anchor = benchmark.loc[benchmark.selected & (benchmark.selected_pca | benchmark.representation.ne(PCA_NAME))]
        full = anchor.loc[anchor.split.eq("test"), ["representation", *columns]].copy()
        full["validation_macro_f1"] = full.representation.map(
            anchor.loc[anchor.split.eq("validation")].set_index("representation")["macro_f1"]
        )
    full = full.assign(replicate=-1, training_donors=FOLD_DONORS[0], training_cells=FOLD_DONORS[0] * CELLS_PER_DONOR)
    return pd.concat([*draws, full], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--replicate", type=int, choices=REPLICATES)
    stage.add_argument("--summarize", action="store_true")
    parser.add_argument("--filter-hvgs", action="store_true", help="Apply a 1%% training-cell detection cutoff for PCA.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/onek1k/benchmark_200_donors"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/onek1k/benchmark_200_donors"))
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()

    benchmark = pd.read_csv(args.metrics_dir / "classifier_scores.csv")
    selected_pcs = int(benchmark.loc[benchmark.selected_pca, "dimensions"].unique().item())
    suffix = "_hvg_1pct" if args.filter_hvgs else ""
    metrics = args.metrics_dir / f"learning_curve{suffix}"
    metrics.mkdir(exist_ok=True)
    if args.summarize:
        figure = args.figure or Path(f"results/figures/onek1k/benchmark_200_donors/donor_learning_curve{suffix}.png")
        for path in (metrics / "scores.csv", metrics / "summary.csv", figure):
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
        results = collect_scores(args.metrics_dir, metrics, benchmark, filter_hvgs=args.filter_hvgs)
        pca_label = f"PCA · {selected_pcs} PCs"
        if args.filter_hvgs:
            pca_label += ", 1% cutoff"
        summarize(metrics, results, pca_label, figure)
        return

    output_path = metrics / f"draw_{args.replicate + 1}.csv"
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    results = run_repeat(args.data_dir, args.replicate, selected_pcs, filter_hvgs=args.filter_hvgs)
    with output_path.open("x", encoding="utf-8", newline="") as output:
        results.to_csv(output, index=False)


if __name__ == "__main__":
    main()
