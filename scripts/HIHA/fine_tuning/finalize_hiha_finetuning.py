"""Finalize the HIHA fine-tuning benchmark from saved predictions and accounting."""

import argparse
from itertools import combinations
import json
from os.path import relpath
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.onek1k.full.analyze_onek1k_donors import scores as donor_scores
from scripts.HIHA.fine_tuning.evaluate_hiha_finetuning import COLORS, REPRESENTATIONS, verified_split
from scripts.onek1k.smoke_test.plot_smoke_representations import GRID, INK
from scripts.HIHA.full_frozen.prepare_atlas import load_config, save_table
from scripts.HIHA.fine_tuning.prepare_hiha_finetuning import CONFIG, locations
from scripts.HIHA.fine_tuning.profile_hiha_finetuning import profiling
from scripts.shared.protocol import setting


MEASURES = {"macro_f1": "Macro-F1", "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy"}
ORDER = ("tuned", "head", "pca", "frozen")
COMPARATORS = ("pca", "frozen")
MARKERS = ("o", "D", "s", "^")
SELECTED_CLASSES = ("Proliferating NK cell", "Proliferating T cell", "ILC", "Activated memory B cell")

SEED = setting("seed", 2026)
DRAWS = setting("bootstrap_draws", 2000)


def confusion_by_donor(counts, data, metrics, cfg):
    source = ad.read_h5ad(counts, backed="r")
    try:
        rows, classes, labels, _ = verified_split(source.obs, data, cfg)
        donors, code, counts_by_donor = np.unique(source.obs.donor_id.iloc[rows["test"]].astype(str),
                                                 return_inverse=True, return_counts=True)
    finally:
        source.file.close()
    manifest = pd.read_csv(counts.parent / "donor_split.csv", dtype={"donor_id": str}).set_index("donor_id")
    expected = manifest.loc[manifest.split.eq("test"), "labeled_cells"].sort_index()
    np.testing.assert_array_equal(donors, expected.index)
    np.testing.assert_array_equal(counts_by_donor, expected.to_numpy())
    n = len(classes)
    offset = (code * n + labels[rows["test"]]) * n
    matrices = {}
    with np.load(metrics / "confusion_counts.npz", allow_pickle=False) as original:
        np.testing.assert_array_equal(classes, original["classes"])
        for key in REPRESENTATIONS:
            path = data / ("embeddings/test_head.npy" if key == "head" else f"{key}_probe_test.npy")
            prediction = np.load(path, allow_pickle=False)
            if prediction.shape != code.shape or not np.isin(prediction, np.arange(n)).all():
                raise ValueError(f"Invalid held-out predictions for {key}.")
            matrix = np.bincount(offset + prediction, minlength=len(donors) * n ** 2).reshape(-1, n, n)
            np.testing.assert_array_equal(matrix.sum(axis=0), original[key])
            matrices[key] = matrix
    return donors, matrices


def scores(confusion):
    support = confusion.sum(axis=-1)
    present = support > 0
    tp = np.diagonal(confusion, axis1=-2, axis2=-1)
    recall = np.divide(tp, support, out=np.zeros_like(tp, dtype=float), where=present)
    return np.concatenate((donor_scores(confusion), (recall.sum(axis=-1) / present.sum(axis=-1))[..., None]), axis=-1)


def paired_inference(donors, matrices):
    n = len(donors)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS)
    donor = {key: scores(matrix) for key, matrix in matrices.items()}
    pooled = {key: scores(matrix.sum(axis=0)) for key, matrix in matrices.items()}
    boot = {"donor_mean": {key: weights @ value / n for key, value in donor.items()},
            "pooled_cells": {key: scores(np.einsum("bd,dij->bij", weights, matrix)) for key, matrix in matrices.items()}}
    observed = {"donor_mean": {key: value.mean(axis=0) for key, value in donor.items()}, "pooled_cells": pooled}
    rows, differences = [], []
    for left, right in combinations(ORDER, 2):
        paired = donor[left] - donor[right]
        first, second = REPRESENTATIONS[left], REPRESENTATIONS[right]
        frame = pd.DataFrame(paired, columns=list(MEASURES)).assign(donor_id=donors, method=first, comparator=second)
        differences.append(frame)
        for estimand, point in observed.items():
            observed_delta = point[left] - point[right]
            bound = np.quantile(boot[estimand][left] - boot[estimand][right], (0.025, .975), axis=0)
            for i, metric in enumerate(MEASURES):
                wins = int((paired[:, i] > 1e-12).sum())
                losses = int((paired[:, i] < -1e-12).sum())
                rows.append(dict(estimand=estimand, method_key=left, comparator_key=right, method=first,
                                 comparator=second, metric=metric, method_score=point[left][i], comparator_score=point[right][i],
                                 difference=observed_delta[i], ci_low=bound[0, i], ci_high=bound[1, i],
                                 donors_favor_method=wins, donors_favor_comparator=losses, tied_donors=n-wins-losses,
                                 test_donors=n, bootstrap_draws=DRAWS, seed=SEED))
    support = matrices["pca"].sum(axis=-1)
    by_donor = pd.concat([pd.DataFrame(value, columns=list(MEASURES)).assign(
        donor_id=donors, key=key, representation=REPRESENTATIONS[key], test_cells=support.sum(axis=1),
        true_cell_types=(support > 0).sum(axis=1)) for key, value in donor.items()], ignore_index=True)
    return donor, pooled, by_donor, pd.concat(differences, ignore_index=True), pd.DataFrame(rows)


def export(figure, output, name):
    for suffix, dpi in (("png", 240), ("pdf", None)):
        with (output / f"{name}.{suffix}").open("xb") as stream:
            figure.savefig(stream, format=suffix, dpi=dpi)
    plt.close(figure)


def axis_style(axis, direction):
    axis.grid(axis=direction, color=GRID)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)


def donor_plot(donor, intervals):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8), sharey=True, layout="constrained")
    fig.suptitle("HIHA · Paired performance on held-out donors", weight="bold", color=INK, fontsize=15)
    jitter = np.random.default_rng(SEED).uniform(-.18, .18, len(donor["tuned"]))
    means = intervals.loc[intervals.estimand.eq("donor_mean") & intervals.method_key.eq("tuned")]
    for i, (axis, (metric, title)) in enumerate(zip(axes, MEASURES.items())):
        axis.axvline(0, color="#788C98", lw=1, ls="--")
        for y, key in zip((1, 0), COMPARATORS):
            row = means.loc[means.metric.eq(metric) & means.comparator_key.eq(key)].iloc[0]
            axis.scatter(100 * (donor["tuned"][:, i] - donor[key][:, i]), y + jitter, color=COLORS[key], s=23, alpha=.45)
            axis.hlines(y, 100 * row.ci_low, 100 * row.ci_high, color=INK, lw=2.4)
            axis.scatter(100 * row.difference, y, marker="D", color=INK, edgecolors="white", s=56, zorder=4)
        axis.set(title=title, xlabel="Fine-tuned probe gain (pp)", yticks=(1, 0),
                 yticklabels=[REPRESENTATIONS[k] for k in COMPARATORS], ylim=(-.43, 1.43))
        axis_style(axis, "x")
    fig.legend(handles=[Line2D([], [], color="#708694", marker="o", ls="none", label="One test donor"),
                        Line2D([], [], color=INK, marker="D", label="Donor mean and paired 95% CI")],
               loc="outside lower center", ncols=2, frameon=False)
    return fig


def type_results(metrics, matrices):
    cases = pd.read_csv(metrics / "per_class_scores.csv")
    mapping = {value: key for key, value in REPRESENTATIONS.items()}
    cases["key"] = cases.representation.map(mapping)
    wide = cases.pivot(index="cell_type", columns="key", values="f1")
    support = cases.loc[cases.key.eq("pca"), ["cell_type", "test_cells", "training_cells"]].set_index("cell_type").sort_index()
    support["test_donors"] = (matrices["pca"].sum(axis=2) > 0).sum(axis=0)
    if len(wide) != 71 or wide.isna().any().any():
        raise ValueError("Per-cell-type scores must cover all four approaches and 71 classes.")
    joined = support.join(wide).sort_values(["test_cells", "cell_type"], ascending=[False, True])
    deltas, correlations, abundance = [], [], []
    parts = cases.set_index(["key", "cell_type"])
    for key in COMPARATORS:
        change = support.join(parts.loc["tuned", ["precision", "recall", "f1", "predicted_cells"]].add_suffix("_tuned"))
        change = change.join(parts.loc[key, ["precision", "recall", "f1", "predicted_cells"]].add_suffix("_baseline"))
        for measure in ("precision", "recall", "f1", "predicted_cells"):
            change[f"delta_{measure}"] = change[f"{measure}_tuned"] - change[f"{measure}_baseline"]
        change["comparator"] = key
        change["test_support_band"] = pd.cut(change.test_cells, [0, 100, 1000, np.inf], labels=["1–100", "101–1,000", ">1,000"])
        deltas.append(change.reset_index())
        rho, p = spearmanr(change.test_cells, change.delta_f1)
        correlations.append(dict(comparator=key, cell_types=len(change), spearman_rho=rho, nominal_p=p))
        bands = change.groupby("test_support_band", observed=True).delta_f1.agg(
            cell_types="size", mean_delta="mean", median_delta="median",
            improved=lambda values: (values > 1e-12).sum()).reset_index()
        abundance.append(bands.assign(comparator=key))
    return cases, joined, pd.concat(deltas, ignore_index=True), pd.DataFrame(correlations), pd.concat(abundance, ignore_index=True)


def all_types_plot(table):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 12.4), layout="constrained")
    fig.suptitle("HIHA · F1 across 71 held-out cell types", weight="bold", color=INK, fontsize=16)
    for axis, frame in zip(axes, (table.iloc[:36], table.iloc[36:])):
        y = np.arange(len(frame))
        axis.hlines(y, frame[list(REPRESENTATIONS)].min(axis=1), frame[list(REPRESENTATIONS)].max(axis=1),
                    color="#BBC8D1", lw=1)
        for (key, name), marker, lift in zip(REPRESENTATIONS.items(), MARKERS, (-.2, -.067, .067, .2)):
            axis.scatter(frame[key], y + lift, s=22, color=COLORS[key], marker=marker, label=name, edgecolors="white", linewidths=.45)
        axis.set(xlim=(-.025, 1.025), xlabel="Test F1", yticks=y,
                 yticklabels=[f"{name}  ({int(record.test_cells):,})" for name, record in frame.iterrows()])
        axis.tick_params(axis="y", labelsize=7.4)
        axis.invert_yaxis()
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis_style(axis, "x")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncols=4,
               title="Cell types ordered by test support. Labels show true test-cell counts.")
    return fig


def extreme_plot(deltas):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.4), layout="constrained")
    fig.suptitle("HIHA · Largest per-cell-type F1 changes after fine-tuning", weight="bold", color=INK, fontsize=15)
    xlim = 100 * deltas.delta_f1.abs().max() * 1.12
    for axis, key in zip(axes, COMPARATORS):
        frame = deltas.loc[deltas.comparator.eq(key)]
        frame = pd.concat((frame.loc[frame.delta_f1.gt(0)].nlargest(5, "delta_f1"),
                           frame.loc[frame.delta_f1.lt(0)].nsmallest(5, "delta_f1").sort_values("delta_f1", ascending=False)))
        y = np.arange(len(frame))
        colors = np.where(frame.delta_f1.gt(0), COLORS["tuned"], "#476A8B")
        bars = axis.barh(y, frame.delta_f1 * 100, color=colors, height=.65)
        axis.bar_label(bars, labels=[f"{v:+.2f}" if abs(v) < .1 else f"{v:+.1f}" for v in frame.delta_f1 * 100], fontsize=8, padding=3)
        axis.axvline(0, color=INK, lw=.75)
        axis.set(title=f"Fine-tuned probe vs {REPRESENTATIONS[key]}", xlabel="Change in F1 (pp)", xlim=(-xlim, xlim),
                 yticks=y, yticklabels=[f"{row.cell_type} ({row.test_cells:,})" for row in frame.itertuples(index=False)])
        axis.tick_params(axis="y", labelsize=8)
        axis.invert_yaxis()
        axis_style(axis, "x")
    return fig


def abundance_plot(deltas, correlations):
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.4), sharey=True, layout="constrained")
    fig.suptitle("HIHA · F1 gains and cell-type abundance", weight="bold", color=INK, fontsize=15)
    for axis, key in zip(axes, COMPARATORS):
        frame = deltas.loc[deltas.comparator.eq(key)]
        rho = correlations.loc[correlations.comparator.eq(key), "spearman_rho"].item()
        axis.scatter(frame.test_cells, frame.delta_f1 * 100, color=COLORS[key], s=26, alpha=.75)
        axis.axhline(0, color="#788C98", ls="--", lw=1)
        axis.set(xscale="log", xlabel="True test cells per class (log scale)",
                 title=f"vs {REPRESENTATIONS[key]} · Spearman ρ = {rho:+.2f}")
        axis_style(axis, "y")
    axes[0].set_ylabel("Fine-tuned probe F1 gain (pp)")
    return fig


def write_report(out, plots, intervals, cases, deltas, correlations, abundance, stages, epochs, resource, storage):
    plot_dir = Path(relpath(plots, out))
    lines = ["# HIHA fine-tuning final evaluation", "",
             "This analysis uses the saved AIFI_L3 predictions on 366,958 cells from 22 held-out donors. "
             "The classifier protocol and selected checkpoints are those of the original 10-donor experiment.", "",
             "## Donor-level performance", "",
             "Macro-F1 and balanced accuracy average over the true labels present within each donor. "
             "Paired percentile intervals use 2,000 draws of 22 donors with replacement and seed 2026. "
             "The same multiplicities apply to all methods. Each donor has equal weight in the donor-mean estimand. "
             "The separate pooled-cell estimand combines donor confusion counts within each draw.", "",
             "| Fine-tuned probe minus | Metric | Mean difference (pp) | 95% CI (pp) | Donors favoring fine-tuned / comparator / tied |",
             "|---|---|---:|---:|---:|"]
    main = intervals.loc[intervals.estimand.eq("donor_mean") & intervals.method_key.eq("tuned") &
                         intervals.comparator_key.isin(COMPARATORS)]
    for row in main.itertuples(index=False):
        lines.append(f"| {row.comparator} | {MEASURES[row.metric]} | {100 * row.difference:+.2f} | "
                     f"{100 * row.ci_low:+.2f} to {100 * row.ci_high:+.2f} | "
                     f"{row.donors_favor_method} / {row.donors_favor_comparator} / {row.tied_donors} |")
    head = intervals.loc[intervals.estimand.eq("donor_mean") & intervals.method_key.eq("tuned") &
                         intervals.comparator_key.eq("head")].set_index("metric")
    lines.extend(["", f"Compared with the end-to-end head, the fine-tuned probe gained {100*head.loc['macro_f1', 'difference']:.2f} "
                  f"macro-F1 points. The head led by {-100*head.loc['balanced_accuracy', 'difference']:.2f} balanced accuracy points.", "",
                  "[All pairwise intervals and donor counts](paired_donor_bootstrap.csv) · "
                  f"[Paired differences figure]({plot_dir / 'donor_differences.pdf'})", "",
                  "## Compute and storage", ""])
    training = stages.set_index("stage").loc["supervised fine-tuning"]
    cp = storage.loc[storage.artifact.eq("Fine-tuning checkpoint including optimizer")]
    emb = storage.loc[storage.artifact.eq("Fine-tuned CLS embeddings")]
    if "slurm_step_peak_rss_gib" in stages:
        host_memory = (f"SLURM sampled {training.slurm_peak_gpu_mib/1024:.2f} GiB GPU memory "
                       f"and {training.slurm_step_peak_rss_gib:.2f} GiB host RSS.")
        accounting_link = " · [SLURM accounting](slurm_accounting.csv)"
        extraction_wall = f" They spanned {resource['extraction_array_elapsed_seconds']/60:.2f} scheduler wall minutes."
    else:
        host_memory = (f"Snakemake measured peak process-tree RSS of {training.benchmark_peak_host_rss_mib/1024:.2f} GiB. "
                       "SLURM task telemetry is unavailable for this report.")
        accounting_link = ""
        extraction_wall = ""
    lines += [f"The classifier had {resource['total_model_parameters']:,} parameters, all trainable. "
              f"This includes {resource['encoder_parameters']:,} encoder and {resource['classification_head_parameters']:,} head parameters. "
              f"Training used one {training.gpu_model} GPU for {training.job_wall_seconds/60:.2f} minutes. "
              f"The training passes took {epochs.train_seconds.min()/60:.2f}–{epochs.train_seconds.max()/60:.2f} minutes per epoch "
              f"and validation took {epochs.validation_seconds.mean()/60:.2f} minutes per epoch. PyTorch peak allocated and reserved GPU memory "
              f"were {training.torch_peak_allocated_mib/1024:.2f} and {training.torch_peak_reserved_mib/1024:.2f} GiB. "
              f"{host_memory}", "",
              f"The three extraction tasks used one GPU each for {resource['extraction_gpu_job_seconds']/60:.2f} summed job minutes."
              f"{extraction_wall} The application timer covers forward passes, normalization, and output writes. "
              "Isolated forward-only and head-only inference times are unavailable.", "",
              f"The selected checkpoint takes {cp.loc[cp.selected_checkpoint, 'gib'].item():.2f} GiB including optimizer state. "
              f"The {len(cp)} checkpoints occupy {cp.gib.sum():.2f} GiB. The three fine-tuned embedding files occupy {emb.gib.sum():.2f} GiB. "
              "The resource table reports the two reused representation builds and each linear probe.", "",
              "[Measured stages](resource_stages.csv) · [Per-epoch timing](epoch_resources.csv) · [File sizes](storage.csv)"
              + accounting_link, "", "## Cell-type performance", ""]
    for row in correlations.itertuples(index=False):
        changes = deltas.loc[deltas.comparator.eq(row.comparator)]
        bands = abundance.loc[abundance.comparator.eq(row.comparator)]
        gains = int(changes.delta_f1.gt(1e-12).sum())
        rare = bands.loc[bands.test_support_band.eq("1–100")].iloc[0]
        greatest, smallest = changes.loc[changes.delta_f1.idxmax()], changes.loc[changes.delta_f1.idxmin()]
        lines.extend([f"The fine-tuned probe improved F1 for {gains} of 71 classes versus {REPRESENTATIONS[row.comparator]}. "
                      f"The rank correlation between true test support and F1 gain was {row.spearman_rho:+.3f}. "
                      f"Among the {rare.cell_types} classes with at most 100 test cells, the mean gain was {100*rare.mean_delta:+.2f} points. "
                      f"The largest gain was {greatest.cell_type} ({100*greatest.delta_f1:+.2f} points), and the largest decline was "
                      f"{smallest.cell_type} ({100*smallest.delta_f1:+.2f} points).", ""])
    lines.extend(["Proliferating NK cells had 699 true test cells. The fine-tuned embedding probe improved both precision and recall "
                  "relative to both baselines while calling fewer cells as that class.", "",
                  "| Approach | Precision | Recall | F1 | Predicted cells |", "|---|---:|---:|---:|---:|"])
    for row in cases.loc[cases.cell_type.eq("Proliferating NK cell")].itertuples(index=False):
        lines.append(f"| {row.representation} | {row.precision:.2%} | {row.recall:.2%} | {row.f1:.4f} | {row.predicted_cells:,} |")
    lines.extend(["", f"[All 71 types]({plot_dir / 'all_type_f1.pdf'}) · [Largest gains and declines]({plot_dir / 'largest_f1_changes.pdf'}) · "
                  f"[Abundance association]({plot_dir / 'abundance_and_f1.pdf'}) · [Class changes](per_type_changes.csv) · "
                  "[Selected populations](selected_populations.csv)", "", "## Interpretation and limitations", "",
                  "The intervals quantify held-out donor variability conditional on this one fitted training draw and checkpoint. "
                  "The many class and pairwise comparisons are descriptive. Class support is measured on the test cohort, and several classes have "
                  "few cells. The abundance correlations are exploratory associations. The proliferating NK analysis "
                  "uses L3 annotations and cannot attribute changes to a class-weighting intervention. The cached token draws differ between the frozen "
                  "and fine-tuned representations.", ""])
    with (out / "final_report.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def finalize(cfg, accounting, subdir="final_evaluation", benchmarks=None):
    counts, data, metrics, figures, models = locations(cfg, "full")
    out, plots, private = (root / subdir for root in (metrics, figures, data))
    for path in (out, plots, private):
        path.mkdir()
    donors, matrices = confusion_by_donor(counts, data, metrics, cfg)
    donor, pooled, by_donor, paired, intervals = paired_inference(donors, matrices)
    original = pd.read_csv(metrics / "test_scores.csv").set_index("key")
    for key, value in pooled.items():
        np.testing.assert_allclose(value, original.loc[key, list(MEASURES)].to_numpy(dtype=float), rtol=0, atol=1e-12)
    save_table(by_donor, private / "donor_scores.csv")
    save_table(paired, private / "donor_differences.csv")
    save_table(intervals, out / "paired_donor_bootstrap.csv")
    cases, wide, deltas, correlations, abundance = type_results(metrics, matrices)
    save_table(wide.reset_index(), out / "all_type_f1.csv")
    save_table(deltas, out / "per_type_changes.csv")
    save_table(correlations, out / "abundance_correlation.csv")
    save_table(abundance, out / "abundance_bands.csv")
    selected_cases = cases.loc[cases.cell_type.isin(SELECTED_CLASSES)]
    save_table(selected_cases, out / "selected_populations.csv")
    atlas = load_config(Path(cfg["atlas_config"]))
    if benchmarks is None:
        stages, epochs, resource, storage = profiling(metrics, data, models, Path(cfg["checkpoint"]), accounting, out, atlas)
    else:
        from scripts.HIHA.fine_tuning.workflow_profile import profile_workflow

        stages, epochs, resource, storage = profile_workflow(metrics, data, models, Path(cfg["checkpoint"]), benchmarks, out, atlas)
    for figure, name in ((donor_plot(donor, intervals), "donor_differences"), (all_types_plot(wide), "all_type_f1"),
                         (extreme_plot(deltas), "largest_f1_changes"), (abundance_plot(deltas, correlations), "abundance_and_f1")):
        export(figure, plots, name)
    write_report(out, plots, intervals, cases, deltas, correlations, abundance, stages, epochs, resource, storage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    telemetry = parser.add_mutually_exclusive_group(required=True)
    telemetry.add_argument("--accounting", type=Path, help="Saved sacct records or exported accounting CSV.")
    telemetry.add_argument("--benchmarks", type=Path, help="Snakemake benchmarks directory.")
    parser.add_argument("--output-subdir", default="final_evaluation", help="New directory name under the full run's output roots.")
    args = parser.parse_args()
    if args.output_subdir in {"", ".", ".."} or Path(args.output_subdir).name != args.output_subdir:
        parser.error("--output-subdir must be a single directory name.")
    finalize(json.loads(args.config.read_text()), args.accounting, args.output_subdir, args.benchmarks)
