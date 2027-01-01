"""Measure paired donor performance and resource use from the saved full-cohort benchmark."""

import argparse
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

from scripts.onek1k.full.evaluate_onek1k_full import METHODS, save_csv
from scripts.onek1k.benchmark_200_donors.plot_benchmark_200 import save
from scripts.onek1k.smoke_test.plot_smoke_representations import CHECKPOINT_STYLES, GRID, INK
from scripts.onek1k.full.prepare_onek1k_full import CELLS, DONORS, LABEL
from scripts.shared.protocol import setting


PREDICTIONS = {"pca": "pca_prediction", "whole-human": "whole_human_prediction", "cp": "scgpt_cp_prediction"}
CHECKPOINTS = ("whole-human", "cp")
MEASURES = ("macro_f1", "accuracy")

SEED = setting("seed", 2026)


def confusion_by_donor(data: Path, manifest: Path | None = None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    # Build one compact confusion matrix per donor and method from aligned cell predictions.
    rows = pd.read_csv(data / "test_predictions.csv", dtype={"donor_id": str})
    splits = pd.read_csv(manifest or data / "donor_split.csv", dtype={"donor_id": str})
    if manifest is not None:
        splits = splits.groupby(["donor_id", "split"]).size().rename("labeled_cells").reset_index()
    expected = splits.loc[splits.split.eq("test")].set_index("donor_id").labeled_cells.sort_index()
    observed = rows.groupby("donor_id").size().sort_index()
    pd.testing.assert_series_equal(observed, expected, check_names=False)
    full_mismatch = manifest is None and (len(expected) != DONORS["test"] or len(rows) != CELLS["test"])
    if full_mismatch or not rows.barcode.is_unique:
        raise ValueError("The prediction file does not describe the full held-out split.")
    classes, truth = np.unique(rows[LABEL], return_inverse=True)
    if len(classes) != 14:
        raise ValueError("Expected all 14 test labels.")
    donors, donor_index = np.unique(rows.donor_id, return_inverse=True)
    n_classes = len(classes)
    offset = (donor_index * n_classes + truth) * n_classes
    matrices = {}
    for key, column in PREDICTIONS.items():
        predictions = pd.Categorical(rows[column], categories=classes).codes
        if np.any(predictions < 0):
            raise ValueError(f"Missing or unknown prediction in {column}.")
        matrices[key] = np.bincount(offset + predictions, minlength=len(donors) * n_classes ** 2).reshape(
            len(donors), n_classes, n_classes,
        )
    return donors, matrices


def scores(matrices: np.ndarray) -> np.ndarray:
    true_support = matrices.sum(axis=-1)
    predicted_support = matrices.sum(axis=-2)
    correct = np.diagonal(matrices, axis1=-2, axis2=-1)
    present = true_support > 0
    # Within a donor, macro-F1 averages only over labels with observed true cells in that donor.
    f1 = np.divide(2 * correct, true_support + predicted_support,
                   out=np.zeros(correct.shape, dtype=float), where=present)
    return np.stack((f1.sum(axis=-1) / present.sum(axis=-1),
                     correct.sum(axis=-1) / true_support.sum(axis=-1)), axis=-1)


def paired_bootstrap(matrices: dict[str, np.ndarray], per_donor: dict[str, np.ndarray], iterations: int) -> pd.DataFrame:
    # The same donor multiplicities are applied jointly to every method on each draw.
    n_donors = len(matrices["pca"])
    weights = np.random.default_rng(SEED).multinomial(n_donors, np.full(n_donors, 1 / n_donors), size=iterations)
    observed = {"donor_mean": {key: value.mean(axis=0) for key, value in per_donor.items()},
                "pooled_cells": {key: scores(value.sum(axis=0)) for key, value in matrices.items()}}
    draws = {"donor_mean": {key: weights @ value / n_donors for key, value in per_donor.items()},
             "pooled_cells": {key: scores(np.einsum("bd,dij->bij", weights, value))
                              for key, value in matrices.items()}}
    rows = []
    for estimand, point in observed.items():
        for checkpoint in CHECKPOINTS:
            differences = draws[estimand]["pca"] - draws[estimand][checkpoint]
            limits = np.quantile(differences, (0.025, 0.975), axis=0)
            for index, measure in enumerate(MEASURES):
                pca_score, checkpoint_score = point["pca"][index], point[checkpoint][index]
                rows.append(dict(estimand=estimand, metric=measure, comparison=f"PCA − {METHODS[checkpoint]}",
                                 checkpoint=METHODS[checkpoint], pca_score=pca_score, checkpoint_score=checkpoint_score,
                                 difference=pca_score - checkpoint_score, ci_low=limits[0, index], ci_high=limits[1, index],
                                 test_donors=n_donors, bootstrap_iterations=iterations))
    return pd.DataFrame(rows)


def plot_differences(per_donor: dict[str, np.ndarray], intervals: pd.DataFrame, study: str = "OneK1K") -> plt.Figure:
    figure, axes = plt.subplots(1, 2, figsize=(11.7, 4.0), sharey=True, layout="constrained")
    figure.suptitle(f"{study} · Paired differences on {len(per_donor['pca'])} held-out donors",
                    fontsize=15, weight="bold", color=INK)
    jitter = np.random.default_rng(SEED).uniform(-0.17, 0.17, len(per_donor["pca"]))
    means = intervals.loc[intervals.estimand.eq("donor_mean")]
    for index, (axis, measure, title) in enumerate(zip(axes, MEASURES, ("Macro-F1", "Accuracy"))):
        axis.axvline(0, color="#687987", lw=1.15, ls="--", zorder=1)
        for y, key in zip((1, 0), CHECKPOINTS):
            name = METHODS[key]
            color = CHECKPOINT_STYLES[name][0]
            difference = 100 * (per_donor["pca"][:, index] - per_donor[key][:, index])
            stats = means.loc[means.metric.eq(measure) & means.checkpoint.eq(name)].iloc[0]
            axis.scatter(difference, y + jitter, s=12, color=color, alpha=0.34, linewidths=0, zorder=2)
            axis.hlines(y, 100 * stats.ci_low, 100 * stats.ci_high, color=INK, lw=2.5, zorder=3)
            axis.scatter(100 * stats.difference, y, marker="D", s=55, color=INK,
                         edgecolor="white", linewidth=0.9, zorder=4)
        axis.set(title=title, xlabel="PCA − checkpoint (percentage points)", ylim=(-0.42, 1.42))
        axis.set_yticks((1, 0), [METHODS[key] for key in CHECKPOINTS])
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", color=GRID)
        axis.set_axisbelow(True)
    legend = [Line2D([], [], color="#6D8597", marker="o", linestyle="none", markersize=4, label="One donor"),
              Line2D([], [], color=INK, marker="D", markersize=5, label="Donor mean and paired 95% CI")]
    figure.legend(handles=legend, loc="outside lower center", frameon=False, ncols=2)
    return figure


def efficiency(data: Path, metrics: Path, models: Path, logs: Path) -> pd.DataFrame:
    use = pd.read_csv(metrics / "resource_profile_main.csv").set_index("stage")
    telemetry = pd.read_csv(metrics / "inference_profile_full.csv").set_index("checkpoint")
    stages = {"pca": ("pca", None, "probe_pca"), "whole-human": ("scgpt_whole", "assemble_whole", "probe_whole"),
              "cp": ("scgpt_cp", "assemble_cp", "probe_cp")}
    checkpoints = {"cp": "scGPT_CP", "whole-human": "scGPT_whole_human"}
    rows = []
    for key, (compute_stage, assemble_stage, probe_stage) in stages.items():
        compute = use.loc[compute_stage]
        assemble_s = use.loc[assemble_stage, "job_elapsed_seconds"] if assemble_stage else 0
        assemble_rss = use.loc[assemble_stage, "peak_host_rss_kib"] if assemble_stage else 0
        probe_job = use.loc[probe_stage, "slurm_job_id"]
        probe_log = (logs / f"onek1k-full-probe-{key}-{probe_job}.log").read_text()
        pattern = r"^PROFILE probe method=\S+ dimensions=512 .* elapsed_s=([\d.]+) rss_kib=(\d+)"
        probe_s, probe_rss = re.search(pattern, probe_log, flags=re.MULTILINE).groups()
        gpu = "None (CPU)"
        inference_s = None
        shard_bytes = 0
        parameter_bytes = (data / "pca_fit.npz").stat().st_size
        if assemble_stage:
            job_id = int(compute.slurm_job_id)
            gpu_log = (logs / f"onek1k-full-{compute_stage.replace('_', '-')}-{job_id}.log").read_text()
            gpu = re.search(r"^Embedding .* cells on (.+?) with ", gpu_log, flags=re.MULTILINE).group(1)
            inference_s = telemetry.loc[METHODS[key], "inference_seconds"]
            shard_paths = sorted((data / "shards" / key).glob("rows_*.h5ad"))
            if len(shard_paths) != telemetry.loc[METHODS[key], "shards"]:
                raise ValueError(f"Missing retained shards for {key}.")
            shard_bytes = sum(path.stat().st_size for path in shard_paths)
            parameter_bytes = sum((models / checkpoints[key] / name).stat().st_size
                                  for name in ("best_model.pt", "args.json", "vocab.json"))
        final_bytes = (data / f"{key}.h5ad").stat().st_size
        rows.append(dict(representation=METHODS[key], cells=sum(CELLS.values()), dimensions=512,
                         representation_wall_seconds=compute.job_elapsed_seconds + assemble_s,
                         compute_job_wall_seconds=compute.job_elapsed_seconds, assembly_wall_seconds=assemble_s,
                         inference_seconds=inference_s,
                         representation_peak_host_rss_gib=max(compute.peak_host_rss_kib, assemble_rss) / 2**20,
                         representation_compute_cpus=int(compute.allocated_cpus), gpu_count=int(assemble_stage is not None),
                         gpu_used=gpu, peak_gpu_mib=compute.peak_gpu_memory_mib,
                         probe_512_seconds=float(probe_s), probe_512_peak_python_rss_gib=int(probe_rss) / 2**20,
                         final_h5ad_gib=final_bytes / 2**30, retained_shards_gib=shard_bytes / 2**30,
                         separate_parameters_gib=parameter_bytes / 2**30,
                         total_representation_storage_gib=(final_bytes + shard_bytes + parameter_bytes) / 2**30))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/onek1k/full"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/onek1k/full"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures/onek1k/full"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/onek1k"))
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--cell-manifest", type=Path)
    parser.add_argument("--skip-efficiency", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_iterations < 1:
        parser.error("--bootstrap-iterations must be positive.")

    private = args.data_dir / "donor_analysis"
    paths = (private / "donor_scores.csv", private / "donor_paired_differences.csv",
             args.metrics_dir / "paired_donor_bootstrap.csv",
             args.figures_dir / "donor_paired_differences.png")
    if not args.skip_efficiency:
        paths += (args.metrics_dir / "efficiency_by_representation.csv",)
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    donors, matrices = confusion_by_donor(args.data_dir, args.cell_manifest)
    per_donor = {key: scores(value) for key, value in matrices.items()}
    truth = matrices["pca"].sum(axis=-1)
    donor_meta = dict(donor_id=donors, test_cells=truth.sum(axis=-1), cell_types_present=(truth > 0).sum(axis=-1))
    donor_scores = pd.concat([pd.DataFrame(dict(**donor_meta, representation=METHODS[key],
                                               macro_f1=value[:, 0], accuracy=value[:, 1]))
                              for key, value in per_donor.items()], ignore_index=True)
    differences = pd.concat([pd.DataFrame(dict(**donor_meta, checkpoint=METHODS[key],
                                               macro_f1_difference=per_donor["pca"][:, 0] - per_donor[key][:, 0],
                                               accuracy_difference=per_donor["pca"][:, 1] - per_donor[key][:, 1]))
                             for key in CHECKPOINTS], ignore_index=True)
    intervals = paired_bootstrap(matrices, per_donor, args.bootstrap_iterations)
    private.mkdir(exist_ok=True)
    if not args.skip_efficiency:
        save_csv(efficiency(args.data_dir, args.metrics_dir, args.models_dir, args.logs_dir), paths[-1])
    for table, path in zip((donor_scores, differences, intervals), paths):
        save_csv(table, path)
    save(plot_differences(per_donor, intervals), paths[3])
    print(intervals.to_string(index=False, float_format=lambda value: f"{value:.5f}"))


if __name__ == "__main__":
    main()
