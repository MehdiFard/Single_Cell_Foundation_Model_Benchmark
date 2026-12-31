"""Verify atlas outputs and report classification results, resources, and storage."""

import argparse
import json
from os.path import relpath
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from PIL import Image

from scripts.onek1k.full.evaluate_onek1k_full import METHODS
from scripts.HIHA.full_frozen.prepare_atlas import CONFIG, MODELS, load_config, output_dirs, save_table
from scripts.onek1k.full.report_onek1k_full import load_accounting, summarize_resources


def collect(cfg: dict, data: Path, metrics: Path, figures: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    results, learning = [], []
    for level in cfg["levels"]:
        root = metrics / level
        table = pd.read_csv(root / "classifier_scores.csv")
        test = table.loc[table.split.eq("test")]
        if len(test) != len(cfg["pca_dimensions"]) + 2:
            raise ValueError(f"Missing test scores for {level}.")
        results.append(test.loc[test.selected_pca | test.representation.ne("PCA")])
        per_class = pd.read_csv(root / "per_class_scores.csv")
        split = pd.read_csv(metrics / "split_summary.csv").set_index("split")
        if not per_class.groupby("representation").test_cells.sum().eq(split.loc["test", "cells"]).all():
            raise ValueError(f"Test class totals differ from the manifest for {level}.")
        intervals = pd.read_csv(root / "paired_donor_bootstrap.csv")
        assert len(intervals) == 8 and intervals.bootstrap_iterations.eq(cfg["bootstrap_draws"]).all()
        assert len(pd.read_csv(data / f"donor_scores_{level}.csv")) == int(split.loc["test", "donors"]) * len(METHODS)
        curve = pd.read_csv(root / "learning_curve" / "summary.csv").assign(level=level)
        budgets = set(cfg["learning_donor_sizes"]) | {int(split.loc["train", "donors"])}
        assert set(curve.training_donors) == budgets and len(curve) == len(budgets) * len(METHODS)
        learning.append(curve)
        for name in ("pca_checkpoint_comparison", "per_class_f1", "confusion_matrices", "representation_umaps",
                     "donor_paired_differences", "donor_learning_curve"):
            with Image.open(figures / level / f"{name}.png") as plot:
                plot.verify()
    for name in ("annotation_resolution_comparison", "pca_scree"):
        with Image.open(figures / f"{name}.png") as plot:
            plot.verify()
    return pd.concat(results, ignore_index=True), pd.concat(learning, ignore_index=True)


def efficiency(data: Path, usage: pd.DataFrame) -> pd.DataFrame:
    by_stage = usage.set_index("stage")
    stages = {"pca": ("pca", None), "cp": ("cp", "assemble_cp"), "whole-human": ("whole", "assemble_whole")}
    rows = []
    pca = ad.read_h5ad(data / "pca.h5ad", backed="r")
    try:
        hvgs = pca.uns["pca_baseline"]["hvg_ensembl_ids"]
    finally:
        pca.file.close()
    for key, (job, assembly) in stages.items():
        work = by_stage.loc[job]
        glue = by_stage.loc[assembly] if assembly else None
        assembly_wall = 0 if glue is None else glue.job_elapsed_seconds
        files = (data / f"{key}.h5ad").stat().st_size
        shards = sum(file.stat().st_size for file in (data / "shards" / key).glob("rows_*.h5ad"))
        model = 0
        matched = None
        if key in MODELS:
            model = sum((MODELS[key] / name).stat().st_size for name in ("best_model.pt", "args.json", "vocab.json"))
            vocab = json.loads((MODELS[key] / "vocab.json").read_text())
            matched = sum(gene in vocab for gene in hvgs)
        else:
            model = (data / "pca_fit.npz").stat().st_size
        probe = by_stage.loc[{"pca": "probe_pca", "cp": "probe_cp", "whole-human": "probe_whole"}[key]]
        rows.append(dict(representation=METHODS[key], build_seconds=work.job_elapsed_seconds + assembly_wall,
                         compute_seconds=work.job_elapsed_seconds, assembly_seconds=assembly_wall,
                         peak_host_gib=max(work.max_rss_kib, 0 if glue is None else glue.max_rss_kib) / 2**20,
                         gpu_count=int(key != "pca"), peak_gpu_mib=work.max_gpu_mib,
                         all_level_probe_seconds=probe.job_elapsed_seconds, probe_peak_host_gib=probe.max_rss_kib / 2**20,
                         final_h5ad_gib=files / 2**30, retained_shards_gib=shards / 2**30,
                         checkpoint_or_fit_gib=model / 2**30, pca_hvgs_in_checkpoint_vocab=matched))
    return pd.DataFrame(rows)


def report(cfg: dict, size: str) -> None:
    data, metrics, figures = output_dirs(cfg, size)
    main, curves = collect(cfg, data, metrics, figures)
    jobs = pd.read_csv(metrics / "submitted_jobs.csv", dtype=str)
    jobs = jobs[jobs.stage.ne("report")]
    records = load_accounting(dict(zip(jobs.stage, jobs.slurm_job_id)))
    usage = summarize_resources(records)
    resources = efficiency(data, usage)
    save_table(records, metrics / "resource_steps.csv")
    save_table(usage, metrics / "resource_profile.csv")
    efficiency_path = metrics / "efficiency_by_representation.csv"
    if efficiency_path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(efficiency_path), resources, check_dtype=False)
    else:
        save_table(resources, efficiency_path)
    headline = metrics / "annotation_resolution_scores.csv"
    if headline.exists():
        pd.testing.assert_frame_equal(pd.read_csv(headline), main, check_dtype=False)
    else:
        save_table(main, headline)
    save_table(curves, metrics / "learning_curve_summary.csv")
    split = pd.read_csv(metrics / "split_summary.csv").set_index("split")
    lines = ["# Human Immune Health Atlas benchmark", "",
             f"The benchmark used {split.cells.sum():,} labeled cells from {split.donors.sum()} donors. "
             f"The test set contained {split.loc['test','cells']:,} cells from {split.loc['test','donors']} donors.", "",
             "## Held-out classification", "",
             "| Level | Representation | Dimensions | Macro-F1 | Accuracy | Balanced accuracy |",
             "|---|---|---:|---:|---:|---:|"]
    for row in main.itertuples(index=False):
        lines.append(f"| {row.level} | {row.representation} | {row.dimensions} | {row.macro_f1:.4f} | "
                     f"{row.accuracy:.2%} | {row.balanced_accuracy:.2%} |")
    lines.extend(["", "Each label level selects the PCA dimension and regularization on validation donors. "
                  "The learning curves hold representation dimension at 512 and refit PCA on each training subset.", "",
                  f"[Resolution comparison]({relpath(figures / 'annotation_resolution_comparison.png', metrics)}) · "
                  "[Learning curves](learning_curve_summary.csv) · [Pretraining provenance](../pretraining_provenance.md)", "",
                  "## Computational efficiency", "",
                  "| Representation | Build minutes | Peak host GiB | Final H5AD GiB | Retained shards GiB |",
                  "|---|---:|---:|---:|---:|"])
    for row in resources.itertuples(index=False):
        lines.append(f"| {row.representation} | {row.build_seconds/60:.1f} | {row.peak_host_gib:.2f} | "
                     f"{row.final_h5ad_gib:.2f} | {row.retained_shards_gib:.2f} |")
    lines.extend(["", "[Stage accounting](resource_profile.csv) · [Per-step accounting](resource_steps.csv) · "
                  "[Efficiency details](efficiency_by_representation.csv)", ""])
    with (metrics / "run_report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--size", default="full")
    args = parser.parse_args()
    report(load_config(args.config), args.size)
