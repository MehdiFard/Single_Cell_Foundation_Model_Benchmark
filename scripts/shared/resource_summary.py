"""Summarize elapsed job time, measured memory, and representation storage."""
import argparse
from pathlib import Path
import re

import pandas as pd


PROFILE = re.compile(r"(\w+)=([\d.]+)")


def max_or_missing(records, key):
    values = [entry[key] for entry in records if key in entry]
    return max(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--benchmarks", nargs="+", type=Path, required=True)
    parser.add_argument("--representations", nargs=3, type=Path, required=True)
    parser.add_argument("--checkpoints", nargs=2, type=Path, required=True)
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--pca-fit", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    rows, summaries = [], []
    for file in args.benchmarks:
        stage = str(file.relative_to(args.root / "benchmarks").with_suffix(""))
        samples = pd.read_table(file)
        if len(samples) != 1:
            raise ValueError(f"Expected one benchmark record in {file}")
        benchmark = samples.iloc[0].to_dict()
        logfile = args.root / "logs" / (stage + ".log")
        records = []
        if logfile.is_file():
            records = [{key: float(value) for key, value in PROFILE.findall(line)}
                       for line in logfile.read_text().splitlines() if line.startswith("PROFILE ")]
        rows.append(dict(stage=stage, **benchmark,
                         peak_python_rss_kib=max_or_missing(records, "rss_kib"),
                         peak_torch_gpu_allocated_mib=max_or_missing(records, "gpu_alloc_mib"),
                         application_inference_seconds=sum(entry["compute_s"] for entry in records
                                                           if "compute_s" in entry)
                         if any("compute_s" in entry for entry in records) else None))
    usage = pd.DataFrame(rows).sort_values("stage")
    usage.to_csv(args.jobs, index=False, na_rep="NA")
    weights = dict(zip(("cp", "whole-human"), args.checkpoints))
    shard_bytes = {method: sum(shard.stat().st_size for shard in args.shards if shard.parent.name == method)
                   for method in weights}
    for path in args.representations:
        method = path.stem
        stages = usage.stage
        compute = usage.loc[stages.isin(["fit_pca", "project_pca"]) if method == "pca" else
                            stages.str.startswith(f"frozen/{method}/") | stages.eq(f"assemble_{method}")]
        probes = usage.loc[stages.str.match(rf"probe/(?:AIFI_L[123]_)?{method}_\d+$")]
        checkpoint_bytes = weights[method].stat().st_size if method in weights else 0
        fit_bytes = args.pca_fit.stat().st_size if method == "pca" and args.pca_fit is not None else 0
        derived_bytes = path.stat().st_size
        retained_bytes = shard_bytes.get(method, 0)
        summaries.append(dict(representation=method, jobs=len(compute),
                              sum_job_wall_seconds=compute.s.sum(), benchmark_peak_host_rss_mib=compute.max_rss.max(),
                              peak_torch_gpu_allocated_mib=compute.peak_torch_gpu_allocated_mib.max(),
                              application_inference_seconds=compute.application_inference_seconds.sum(min_count=1),
                              gpus_per_inference_job=int(args.device == "cuda") if method != "pca" else 0,
                              sum_probe_job_seconds=probes.s.sum(min_count=1),
                              peak_probe_host_rss_mib=probes.max_rss.max(),
                              representation_bytes=derived_bytes, retained_shard_bytes=retained_bytes,
                              separate_pca_fit_bytes=fit_bytes, checkpoint_bytes=checkpoint_bytes,
                              total_artifact_bytes=derived_bytes + retained_bytes + fit_bytes + checkpoint_bytes))
    pd.DataFrame(summaries).to_csv(args.summary, index=False, na_rep="NA")


if __name__ == "__main__":
    main()
