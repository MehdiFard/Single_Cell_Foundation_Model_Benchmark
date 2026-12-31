"""Record full-run SLURM resources and summarize the completed OneK1K benchmark."""

import argparse
import io
from os.path import relpath
from pathlib import Path
import re
import subprocess
from time import sleep

import pandas as pd
from PIL import Image

from scripts.onek1k.full.evaluate_onek1k_full import save_csv


def elapsed_seconds(value: str) -> int:
    days, delimiter, remainder = value.partition("-")
    clock = remainder if delimiter else days
    seconds = 0
    for field in clock.split(":"):
        seconds = seconds * 60 + int(field)
    return seconds + (86400 * int(days) if delimiter else 0)


def as_kib(value: str) -> float:
    if not value:
        return float("nan")
    match = re.fullmatch(r"([\d.]+)([KMGT]?)", value)
    if match is None:
        raise ValueError(f"Unrecognized SLURM memory value {value!r}.")
    magnitude, unit = match.groups()
    return float(magnitude) * {"": 1 / 1024, "K": 1, "M": 1024, "G": 1024**2, "T": 1024**3}[unit]


def load_accounting(jobs: dict[str, str]) -> pd.DataFrame:
    options = ["sacct", "--jobs", ",".join(jobs.values()), "--parsable2",
               "--format=JobID%30,JobName%35,State,Elapsed,AllocCPUS,MaxRSS,TRESUsageInMax%200,ExitCode"]
    for attempt in range(10):
        raw = subprocess.check_output(options, text=True)
        records = pd.read_csv(io.StringIO(raw), sep="|", dtype=str, keep_default_na=False)
        parents = records.JobID.str.split(r"[_.]", n=1).str[0]
        if set(jobs.values()) <= set(parents) and records.State.eq("COMPLETED").all():
            break
        if attempt == 9:
            raise RuntimeError(f"SLURM did not account for all completed jobs:\n{records.to_string(index=False)}")
        sleep(6)
    records.insert(0, "stage", parents.map({job: stage for stage, job in jobs.items()}))
    records["elapsed_seconds"] = records.Elapsed.map(elapsed_seconds)
    records["max_rss_kib"] = records.MaxRSS.map(as_kib)
    gpu = records.TRESUsageInMax.str.extract(r"gres/gpumem=([\d.]+[KMGT]?)", expand=False).fillna("")
    records["max_gpu_mib"] = gpu.map(as_kib) / 1024
    return records


def summarize_resources(records: pd.DataFrame) -> pd.DataFrame:
    job_rows = records.loc[~records.JobID.str.contains(r"\.")]
    step_rows = records.loc[records.JobID.str.contains(r"\.\d+$")]
    step_usage = step_rows.groupby("stage", sort=False).agg(
        steps=("JobID", "size"), step_elapsed_seconds=("elapsed_seconds", "sum"),
        max_rss_kib=("max_rss_kib", "max"), max_gpu_mib=("max_gpu_mib", "max"),
    )
    job_usage = job_rows.groupby("stage", sort=False).agg(
        job_ids=("JobID", "|".join), job_elapsed_seconds=("elapsed_seconds", "sum"), alloc_cpus=("AllocCPUS", "max"),
    )
    return job_usage.join(step_usage).reset_index()


def write_report(metrics: Path, figures: Path, usage: pd.DataFrame) -> None:
    scores = pd.read_csv(metrics / "classifier_scores.csv")
    primary = scores.loc[scores.split.eq("test") & scores.dimensions.eq(512)].sort_values("macro_f1", ascending=False)
    pca_validation = scores.loc[scores.representation.eq("PCA") & scores.split.eq("validation") & scores.selected]
    best_dimension = int(pca_validation.loc[pca_validation.macro_f1.idxmax(), "dimensions"])
    learning = pd.read_csv(metrics / "learning_curve" / "summary.csv")
    lines = ["# OneK1K full-cohort benchmark", "",
             "The benchmark used 1,213,834 labeled cells from 981 donors. The train, validation, and test splits "
             "contained 491, 245, and 245 donors, respectively. All 14 cell types were scored on the held-out test donors.",
             "", "## Primary held-out comparison", "",
             "| Representation | Macro-F1 | Accuracy | Balanced accuracy |", "|---|---:|---:|---:|"]
    for row in primary.itertuples(index=False):
        lines.append(f"| {row.representation} | {row.macro_f1:.4f} | {row.accuracy:.2%} | {row.balanced_accuracy:.2%} |")
    lines.extend(["", f"The secondary PCA sweep selected {best_dimension} PCs by validation macro-F1. "
                  "The primary comparison fixes the representation size at 512 dimensions.", "",
                  "[Classifier scores](classifier_scores.csv) · [Per-class scores](per_class_scores.csv) · "
                  "[Paired donor-bootstrap intervals](paired_macro_f1.csv)", "",
                  "## Training-donor learning curve", "",
                  "| Training donors | PCA | scGPT whole-human | scGPT_CP |", "|---:|---:|---:|---:|"])
    curve = learning.pivot(index="training_donors", columns="representation", values="macro_f1_mean")
    for size, row in curve.iterrows():
        lines.append(f"| {size} | {row['PCA']:.4f} | {row['scGPT whole-human']:.4f} | {row['scGPT_CP']:.4f} |")
    lines.extend(["", "[Learning-curve scores](learning_curve/summary.csv) · "
                  f"[Figures]({relpath(figures, metrics)})", "", "## Resource use", "",
                  "| Stage | Job wall time in minutes | Peak task RSS in GiB |", "|---|---:|---:|"])
    for row in usage.itertuples(index=False):
        lines.append(f"| {row.stage.replace('_', ' ')} | {row.job_elapsed_seconds / 60:.1f} | {row.max_rss_kib / 2**20:.2f} |")
    lines.extend(["", "Array job wall times are summed across serial tasks. "
                  "[Stage accounting](resource_profile_full.csv) · [Step accounting](resource_steps_full.csv) · "
                  "[50,000-cell pilot](resource_profile_50k_pilot.csv)", ""])
    with (metrics / "run_report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


def verify_results(metrics: Path, figures: Path) -> None:
    scores = pd.read_csv(metrics / "classifier_scores.csv")
    tests = scores.loc[scores.split.eq("test")]
    if len(tests) != 7 or tests.macro_f1.isna().any():
        raise ValueError("Expected held-out scores for five PCA dimensions and two checkpoints.")
    cases = pd.read_csv(metrics / "per_class_scores.csv")
    if len(cases) != 42 or not cases.groupby("representation").test_cells.sum().eq(310126).all():
        raise ValueError("Per-class results do not cover the complete test split.")
    curve = pd.read_csv(metrics / "learning_curve" / "summary.csv")
    if len(curve) != 15 or set(curve.training_donors) != {10, 25, 50, 100, 491}:
        raise ValueError("The full training-donor learning curve is incomplete.")
    for name in ("pca_checkpoint_comparison.png", "pca_scree.png", "per_class_f1.png",
                 "confusion_matrices.png", "representation_umaps.png", "donor_learning_curve.png"):
        with Image.open(figures / name) as image:
            image.verify()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/onek1k/full"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures/onek1k/full"))
    parser.add_argument("jobs", nargs="+", metavar="STAGE=JOB_ID")
    args = parser.parse_args()
    jobs = dict(value.split("=", 1) for value in args.jobs)
    submitted_path = args.metrics_dir / "submitted_jobs.csv"
    if submitted_path.exists():
        submitted = pd.read_csv(submitted_path, dtype=str).query("stage != 'report'")
        jobs.update(dict(zip(submitted.stage, submitted.slurm_job_id)))
    retry_path = args.metrics_dir / "job_retries.csv"
    if retry_path.exists():
        retries = pd.read_csv(retry_path, dtype=str)
        jobs.update(dict(zip(retries.stage, retries.replacement_job_id)))
    verify_results(args.metrics_dir, args.figures_dir)
    records = load_accounting(jobs)
    usage = summarize_resources(records)
    save_csv(records, args.metrics_dir / "resource_steps_full.csv")
    save_csv(usage, args.metrics_dir / "resource_profile_full.csv")
    write_report(args.metrics_dir, args.figures_dir, usage)
    print(usage.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
