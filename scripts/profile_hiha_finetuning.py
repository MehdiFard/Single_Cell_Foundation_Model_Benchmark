"""Summarize measured resources and stored artifacts of the completed HIHA run."""

import json
from pathlib import Path
import re

import pandas as pd
import torch

from prepare_atlas import save_table
from prepare_hiha_finetuning import save_json
from report_onek1k_full import as_kib, elapsed_seconds


def profiling(metrics, data, models, checkpoint, accounting, output):
    jobs = pd.read_csv(metrics / "submitted_jobs.csv", dtype=str).set_index("stage").slurm_job_id
    atlas = metrics.parents[1] / "full"
    atlas_jobs = pd.read_csv(atlas / "submitted_jobs.csv", dtype=str).set_index("stage").slurm_job_id
    pca_job = pd.read_csv(atlas / "learning_sensitivity/submitted_jobs.csv", dtype=str).set_index("stage").slurm_job_id["prepare"]
    telemetry = pd.read_csv(accounting, sep="," if accounting.suffix == ".csv" else "|", dtype=str, keep_default_na=False)
    save_table(telemetry, output / "slurm_accounting.csv")
    history = pd.read_csv(metrics / "epoch_history.csv")
    cfg = json.loads((metrics / "training_configuration.json").read_text())
    selected = json.loads((metrics / "model_selection.json").read_text())
    token = json.loads((metrics / "tokenization.json").read_text())
    extraction = pd.read_csv(metrics / "embedding_extraction.csv").set_index("split")
    frozen = pd.read_csv(atlas / "inference_profile.csv").set_index("checkpoint").loc["scGPT whole-human"]
    atlas_data = data.parents[1] / "full"

    epochs = history[["epoch", "train_batches", "train_seconds", "validation_seconds", "train_gpu_peak_allocated_mib",
                      "train_gpu_peak_reserved_mib", "validation_gpu_peak_allocated_mib", "validation_gpu_peak_reserved_mib"]].copy()
    epochs["train_plus_validation_seconds"] = epochs.train_seconds + epochs.validation_seconds
    save_table(epochs, output / "epoch_resources.csv")
    rows = []

    def measure(stage, job, cells, scope, *, seconds=None, rss=None, allocated=None, reserved=None, gpu_model=None):
        parent, = telemetry.loc[telemetry.JobID.eq(job)].itertuples(index=False)
        steps = telemetry.loc[telemetry.JobID.str.fullmatch(re.escape(job) + r"\.\d+")]
        if parent.State != "COMPLETED" or steps.empty:
            raise ValueError(f"Missing completed accounting for {stage} ({job}).")
        gpu = steps.TRESUsageInMax.str.extract(r"gres/gpumem=([\d.]+[KMGT]?)", expand=False).fillna("").map(as_kib)
        count = re.search(r"(?:^|,)gres/gpu=(\d+)", parent.AllocTRES)
        rows.append(dict(stage=stage, job_id=job, cells=cells, gpus=int(count[1]) if count else 0, gpu_model=gpu_model,
                         allocated_cpus=int(parent.AllocCPUS), job_wall_seconds=elapsed_seconds(parent.Elapsed),
                         application_seconds=seconds, application_timing_scope=scope,
                         python_peak_rss_gib=None if rss is None else rss / 2**20,
                         slurm_step_peak_rss_gib=steps.MaxRSS.map(as_kib).max() / 2**20,
                         torch_peak_allocated_mib=allocated, torch_peak_reserved_mib=reserved,
                         slurm_peak_gpu_mib=gpu.max() / 1024))
        return pd.Timestamp(parent.Start), pd.Timestamp(parent.End)

    measure("token cache", jobs.full_token, sum(token["splits"].values()),
            "Backed reads, tokenization and cache writes", seconds=token["elapsed_seconds"], rss=token["peak_rss_kib"])
    measure("supervised fine-tuning", jobs.full_train, token["splits"]["train"], "Five training and validation passes with checkpoint writes",
            seconds=selected["elapsed_seconds"], rss=selected["peak_host_rss_kib"], gpu_model=cfg["versions"]["gpu"],
            allocated=epochs[["train_gpu_peak_allocated_mib", "validation_gpu_peak_allocated_mib"]].max().max(),
            reserved=epochs[["train_gpu_peak_reserved_mib", "validation_gpu_peak_reserved_mib"]].max().max())
    intervals = []
    for i, split in enumerate(("train", "validation", "test")):
        profile = extraction.loc[split]
        intervals.append(measure(f"Fine-tuned extraction · {split}", f"{jobs.extract_parallel}_{i}", int(profile.cells),
                                  "Forward with CLS and head, normalization, transfer, and output writes",
                                  seconds=profile.seconds, rss=profile.peak_host_rss_kib, gpu_model=profile.device,
                                  allocated=profile.gpu_peak_allocated_mib, reserved=profile.gpu_peak_reserved_mib))
    measure("Reused 10-donor PCA build", pca_job, sum(token["splits"].values()),
            "SLURM wall covers PCA fitting and selective projection. No separate application timing.")
    frozen_log = Path("logs") / f"hiha-whole-{atlas_jobs['whole']}.log"
    if not frozen_log.is_file():
        frozen_log, = Path("logs").glob(f"hiha-*-{atlas_jobs['whole']}.log")
    device = re.search(r"Embedding [\d,]+ cells on (.+?) with", frozen_log.read_text())[1]
    measure("Reused full-cohort frozen scGPT", atlas_jobs["whole"], int(frozen.cells), "Sum of original embed_data calls across shards",
            seconds=frozen.inference_seconds, rss=frozen.max_python_rss_kib,
            allocated=frozen.max_torch_gpu_allocated_mib, gpu_model=device)
    measure("Reused frozen embedding assembly", atlas_jobs.assemble_whole, int(frozen.cells),
            "SLURM wall for assembling frozen shards. No separate application timing.")
    for i, key in enumerate(("pca", "frozen", "tuned")):
        job = f"{jobs.baselines}_{i}" if i < 2 else f"{jobs.tuned_probe}_2"
        profile = json.loads((metrics / f"{key}_probe_resources.json").read_text())
        measure(f"{key} linear probe", job, sum(token["splits"].values()), "Read, scale, select C, and score test predictions",
                seconds=profile["seconds"], rss=profile["peak_rss_kib"])
    stages = pd.DataFrame(rows)
    save_table(stages, output / "resource_stages.csv")

    state = torch.load(selected["checkpoint"], map_location="cpu", weights_only=True, mmap=True)["model"]
    parameters = sum(p.numel() for p in state.values())
    if parameters != cfg["trainable_parameters"]:
        raise ValueError("Selected checkpoint tensor count disagrees with logged trainable parameters.")
    summary = dict(total_model_parameters=parameters, trainable_parameters=cfg["trainable_parameters"],
                   encoder_parameters=cfg["encoder_parameters"], classification_head_parameters=cfg["classification_head_parameters"],
                   model_tensor_bytes=sum(p.numel() * p.element_size() for p in state.values()),
                   selected_epoch=selected["best_epoch"], training_gpus=1, extraction_gpus_per_task=1,
                   extraction_array_elapsed_seconds=(max(end for _, end in intervals) - min(start for start, _ in intervals)).total_seconds(),
                   extraction_gpu_job_seconds=int(stages.loc[stages.stage.str.startswith("Fine-tuned extraction"), "job_wall_seconds"].sum()),
                   isolated_forward_seconds=None, isolated_head_inference_seconds=None)
    save_json(output / "resource_summary.json", summary)

    storage_paths = {"Fine-tuning checkpoint including optimizer": list(models.glob("epoch_*.pt")),
                     "Fine-tuned CLS embeddings": [data / "embeddings" / f"{split}.npy" for split in extraction.index],
                     "Fine-tuned direct-head predictions": list((data / "embeddings").glob("*_head.npy")),
                     "Token cache": list((data / "tokens").rglob("*.npy")),
                     "Original pretrained checkpoint": [checkpoint / "best_model.pt"],
                     "Reused 10-donor PCA": [atlas_data / "learning_sensitivity/pca_10.npy", atlas_data / "learning_sensitivity/pca_10_fit.npz"],
                     "Reused frozen embeddings (full HIHA)": [atlas_data / "whole-human.h5ad"]}
    storage = pd.DataFrame([dict(artifact=label, path=str(path), bytes=path.stat().st_size,
                                 gib=path.stat().st_size / 2**30, allocated_bytes=path.stat().st_blocks * 512,
                                 selected_checkpoint=path == Path(selected["checkpoint"]))
                            for label, paths in storage_paths.items() for path in sorted(paths)])
    save_table(storage, output / "storage.csv")
    return stages, epochs, summary, storage
