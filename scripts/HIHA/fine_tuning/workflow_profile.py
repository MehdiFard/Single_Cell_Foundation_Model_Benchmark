"""Build the fine-tuning resource tables from workflow benchmarks and application telemetry."""

import json
from pathlib import Path
import re

import h5py
import pandas as pd
import torch

from scripts.HIHA.full_frozen.prepare_atlas import atlas_paths, save_table
from scripts.HIHA.fine_tuning.prepare_hiha_finetuning import save_json


def profile_workflow(metrics, data, models, checkpoint, benchmarks, output, atlas_config):
    atlas_data, _, _ = atlas_paths(atlas_config, "full")
    cfg = json.loads((metrics / "training_configuration.json").read_text())
    selected = json.loads((metrics / "model_selection.json").read_text())
    token = json.loads((metrics / "tokenization.json").read_text())
    extraction = pd.read_csv(metrics / "embedding_extraction.csv").set_index("split")
    epochs = pd.read_csv(metrics / "epoch_history.csv").filter(regex="^epoch$|batches$|seconds$|gpu_peak")
    epochs["train_plus_validation_seconds"] = epochs.train_seconds + epochs.validation_seconds
    save_table(epochs, output / "epoch_resources.csv")
    rows = []

    def measure(name, files, *, cells, gpus=0, device=None, seconds=None, rss=None, allocated=None, reserved=None):
        timing = pd.concat([pd.read_table(file) for file in files], ignore_index=True)
        rows.append(dict(stage=name, cells=cells, gpus_per_task=gpus, gpu_model=device,
                         jobs=len(timing), job_wall_seconds=timing.s.sum(), application_seconds=seconds,
                         benchmark_peak_host_rss_mib=timing.max_rss.max(), python_peak_rss_gib=None if rss is None else rss / 2**20,
                         torch_peak_allocated_mib=allocated, torch_peak_reserved_mib=reserved))

    def fine_tune_timing(stage):
        return [benchmarks / "fine_tuning" / f"{stage}.tsv"]

    total_cells = sum(token["splits"].values())
    measure("token cache", fine_tune_timing("tokenize"), cells=total_cells,
            seconds=token["elapsed_seconds"], rss=token["peak_rss_kib"])
    measure("supervised fine-tuning", fine_tune_timing("train"), cells=token["splits"]["train"],
            gpus=1, device=cfg["versions"]["gpu"], seconds=selected["elapsed_seconds"], rss=selected["peak_host_rss_kib"],
            allocated=epochs[["train_gpu_peak_allocated_mib", "validation_gpu_peak_allocated_mib"]].max().max(),
            reserved=epochs[["train_gpu_peak_reserved_mib", "validation_gpu_peak_reserved_mib"]].max().max())
    for split, profile in extraction.iterrows():
        measure(f"Fine-tuned extraction · {split}", fine_tune_timing(f"extract_{split}"), cells=profile.cells,
                gpus=1, device=profile.device, seconds=profile.seconds, rss=profile.peak_host_rss_kib,
                allocated=profile.gpu_peak_allocated_mib, reserved=profile.gpu_peak_reserved_mib)
    measure("Reused 10-donor PCA build", [benchmarks / "subset_pca.tsv"], cells=total_cells)
    shards = sorted((benchmarks / "frozen/whole-human").glob("*.tsv"))
    if not shards:
        raise ValueError("Frozen scGPT shard benchmarks are missing.")
    with h5py.File(atlas_data / "whole-human.h5ad", "r") as store:
        full_cells = store["X"].shape[0]
        frozen_compute = float(store["uns/scgpt_inference/elapsed_seconds"][()])
    profile_logs = benchmarks.parent / "logs/frozen/whole-human"
    log_text = "\n".join(path.read_text() for path in sorted(profile_logs.glob("*.log")))
    devices = set(re.findall(r"^Embedding [\d,]+ cells on (.+?) with ", log_text, re.MULTILINE))
    gpu_values = [float(value) for value in re.findall(r"gpu_alloc_mib=([\d.]+)", log_text)]
    measure("Reused full-cohort frozen scGPT", shards, cells=full_cells, gpus=1,
            device=" / ".join(sorted(devices)) or None, seconds=frozen_compute, allocated=max(gpu_values, default=None))
    measure("Reused frozen embedding assembly", [benchmarks / "assemble_whole-human.tsv"], cells=full_cells)
    for key in ("pca", "frozen", "tuned"):
        profile = json.loads((metrics / f"{key}_probe_resources.json").read_text())
        measure(f"{key} linear probe", fine_tune_timing(f"probe_{key}"), cells=total_cells,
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
                   extraction_array_elapsed_seconds=None,
                   extraction_gpu_job_seconds=float(stages.loc[stages.stage.str.startswith("Fine-tuned extraction"),
                                                                 "job_wall_seconds"].sum()),
                   isolated_forward_seconds=None, isolated_head_inference_seconds=None)
    save_json(output / "resource_summary.json", summary)
    storage_paths = {
        "Fine-tuning checkpoint including optimizer": list(models.glob("epoch_*.pt")),
        "Fine-tuned CLS embeddings": [data / "embeddings" / f"{split}.npy" for split in extraction.index],
        "Fine-tuned direct-head predictions": list((data / "embeddings").glob("*_head.npy")),
        "Token cache": list((data / "tokens").rglob("*.npy")),
        "Original pretrained checkpoint": [checkpoint / "best_model.pt"],
        "Reused 10-donor PCA": [atlas_data / "learning_sensitivity/pca_10.npy", atlas_data / "learning_sensitivity/pca_10_fit.npz"],
        "Reused frozen embeddings (full HIHA)": [atlas_data / "whole-human.h5ad"],
    }
    selected_path = Path(selected["checkpoint"])
    storage = pd.DataFrame([dict(artifact=label, path=str(path), bytes=path.stat().st_size,
                                 gib=path.stat().st_size / 2**30, allocated_bytes=path.stat().st_blocks * 512,
                                 selected_checkpoint=path == selected_path)
                            for label, paths in storage_paths.items() for path in sorted(paths)])
    save_table(storage, output / "storage.csv")
    return stages, epochs, summary, storage
