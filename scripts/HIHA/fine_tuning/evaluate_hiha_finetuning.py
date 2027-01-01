"""Evaluate the selected HIHA fine-tuned model and matched linear probes."""

import argparse
import json
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from warnings import catch_warnings, simplefilter

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from scripts.onek1k.full.evaluate_onek1k_full import fit_probe
from scripts.onek1k.benchmark_200_donors.plot_benchmark_200 import save
from scripts.onek1k.smoke_test.plot_smoke_representations import GRID, INK
from scripts.HIHA.full_frozen.prepare_atlas import atlas_paths, load_config, save_table
from scripts.HIHA.fine_tuning.prepare_hiha_finetuning import CONFIG, locations, save_array, save_json, split_rows
from scripts.shared.run_cell_type_classification import score


REPRESENTATIONS = {"pca": "PCA", "frozen": "Frozen scGPT", "tuned": "Fine-tuned scGPT", "head": "Fine-tuned head"}
COLORS = {"pca": "#296291", "frozen": "#287A69", "tuned": "#B84A27", "head": "#76538E"}


def verified_split(obs, data, cfg):
    rows, classes, labels = split_rows(obs, cfg, "full")
    manifest = json.loads((data / "tokens/manifest.json").read_text())
    if manifest["classes"] != classes.tolist():
        raise ValueError("Token class codes disagree with HIHA observations.")
    masks = []
    for split, indices in rows.items():
        cached = data / "tokens" / split
        np.testing.assert_array_equal(indices, np.load(cached / "rows.npy"))
        np.testing.assert_array_equal(labels[indices], np.load(cached / "labels.npy"))
        mask = np.zeros(len(labels), dtype=bool)
        mask[indices] = True
        masks.append(mask)
    return rows, classes, labels, masks


def tuned_features(data, rows, dimensions):
    matrices = {split: np.load(data / "embeddings" / f"{split}.npy", mmap_mode="r") for split in rows}
    for split, indices in rows.items():
        if matrices[split].shape != (len(indices), dimensions):
            raise ValueError(f"Unexpected {split} embedding dimensions.")

    def get_features(block):
        values = np.zeros((block.stop - block.start, dimensions), dtype=np.float32)
        for split, indices in rows.items():
            lo, hi = np.searchsorted(indices, [block.start, block.stop])
            values[indices[lo:hi] - block.start] = matrices[split][lo:hi]
        return values

    return get_features


def probe(cfg, key):
    counts, data, metrics, _, _ = locations(cfg, "full")
    start = perf_counter()
    with ExitStack() as stack:
        source = ad.read_h5ad(counts, backed="r")
        stack.callback(source.file.close)
        rows, classes, labels, masks = verified_split(source.obs, data, cfg)
        dims = 512
        if key == "pca":
            original = counts.parent / "learning_sensitivity"
            with np.load(original / "pca_10_fit.npz", allow_pickle=False) as pca:
                if pca["n_train"].item() != len(rows["train"]) or pca["axes"].shape[0] != dims:
                    raise ValueError("The existing 10-donor PCA fit is incompatible.")
            matrix = np.load(original / "pca_10.npy", mmap_mode="r")
            get_features = matrix.__getitem__
        elif key == "frozen":
            frozen = ad.read_h5ad(counts.parent / "whole-human.h5ad", backed="r")
            stack.callback(frozen.file.close)
            pd.testing.assert_index_equal(source.obs_names, frozen.obs_names)
            get_features = frozen.X.__getitem__
        else:
            get_features = tuned_features(data, rows, dims)
        with catch_warnings(record=True) as caught:
            simplefilter("always", ConvergenceWarning)
            trials, predicted = fit_probe(get_features, dims, labels, *masks, warm_start=True, split_labels=True)
        warnings = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    selected, = (row for row in trials if row["split"] == "test" and row["selected"])
    if key in {"pca", "frozen"}:
        _, frozen_metrics, _ = atlas_paths(load_config(Path(cfg["atlas_config"])), "full")
        reference = frozen_metrics / "learning_curve" / f"draw_{cfg['training_draw'] + 1}_{cfg['training_donors']}.csv"
        table = pd.read_csv(reference)
        name = "PCA" if key == "pca" else "scGPT whole-human"
        old = table.loc[table.level.eq(cfg["level"]) & table.representation.eq(name)].iloc[0]
        print(f"{key} reproduction macro-F1 difference: {selected['macro_f1'] - old.macro_f1:+.9f}", flush=True)
    save_array(data / f"{key}_probe_test.npy", predicted.astype(np.uint16))
    save_table(pd.DataFrame(trials), metrics / f"{key}_probe_scores.csv")
    save_json(metrics / f"{key}_probe_resources.json", dict(seconds=perf_counter() - start,
              peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, convergence_warnings=warnings))


def comparison_plot(scores):
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.5), sharey=True, layout="constrained")
    fig.suptitle("HIHA · Fine cell-type classification on held-out donors", weight="bold", fontsize=15, color=INK)
    colors = [COLORS[key] for key in scores.key]
    labels = scores.representation.tolist()
    y = np.arange(len(labels))
    for axis, (name, title) in zip(axes, (("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"),
                                         ("balanced_accuracy", "Balanced accuracy"))):
        bars = axis.barh(y, scores[name], color=colors, height=.58)
        axis.bar_label(bars, labels=[f"{v:.1%}" for v in scores[name]], padding=4, fontsize=9)
        axis.set(title=title, xlim=(0, 1.08), yticks=y, yticklabels=labels)
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.grid(axis="x", color=GRID)
        axis.set_axisbelow(True)
    axes[0].invert_yaxis()
    return fig


def plot_losses(history, selected_epoch):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    fig.suptitle("HIHA · scGPT fine-tuning", weight="bold", fontsize=14, color=INK)
    for split, color in (("train", COLORS["pca"]), ("validation", COLORS["frozen"])):
        axes[0].plot(history.epoch, history[f"{split}_loss"], marker="o", color=color, label=split.capitalize())
    axes[0].set(ylabel="Weighted cross-entropy")
    axes[0].legend(frameon=False)
    axes[1].plot(history.epoch, history.validation_macro_f1, marker="o", color=COLORS["tuned"])
    axes[1].axvline(selected_epoch, linestyle="--", color="#687B87", label=f"Selected epoch {selected_epoch}")
    axes[1].set(ylabel="Validation macro-F1")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.set(xlabel="Epoch", xticks=history.epoch)
        axis.grid(axis="y", color=GRID)
        axis.spines[["top", "right"]].set_visible(False)
    return fig


def plot_confusions(matrices, classes, counts):
    order = np.argsort(-counts, kind="stable")
    display = classes[order]
    fig, axes = plt.subplots(2, 2, figsize=(19, 19), layout="constrained")
    fig.suptitle("HIHA · L3 confusion matrices on held-out donors", fontsize=16, color=INK, weight="bold")
    for axis, (key, matrix) in zip(axes.flat, matrices.items()):
        matrix = matrix[np.ix_(order, order)]
        row_share = np.divide(matrix, counts[order, None], out=np.zeros(matrix.shape, dtype=float), where=counts[order, None] > 0)
        image = axis.imshow(row_share, cmap="Blues", interpolation="nearest", vmin=0, vmax=1)
        axis.set_title(REPRESENTATIONS[key], loc="left", weight="bold")
        axis.set_xticks(np.arange(len(classes)), display, rotation=90, fontsize=5.7)
        axis.set_yticks(np.arange(len(classes)), [f"{name} ({n:,})" for name, n in zip(display, counts[order])], fontsize=5.7)
        axis.set_xlabel("Predicted cell type")
        axis.set_ylabel("True cell type")
        axis.tick_params(length=0)
    fig.colorbar(image, ax=axes, format=PercentFormatter(1), label="Share within true cell type", shrink=.76)
    return fig


def report(cfg):
    _, data, metrics, figures, _ = locations(cfg, "full")
    figures.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data / "tokens/manifest.json").read_text())
    classes = np.asarray(manifest["classes"])
    truth = np.load(data / "tokens/test/labels.npy")
    weights = json.loads((metrics / "training_configuration.json").read_text())
    model = json.loads((metrics / "model_selection.json").read_text())
    history = pd.read_csv(metrics / "epoch_history.csv")
    extract = pd.DataFrame([json.loads((metrics / f"embedding_extraction_{split}.json").read_text())
                            for split in manifest["splits"]])
    save_table(extract, metrics / "embedding_extraction.csv")
    if int(history.loc[history.validation_macro_f1.idxmax(), "epoch"]) != model["best_epoch"]:
        raise ValueError("The checkpoint was not selected by maximum validation macro-F1.")
    records, by_class, matrices = [], [], {}
    label_codes = np.arange(len(classes))
    for key, name in REPRESENTATIONS.items():
        path = data / ("embeddings/test_head.npy" if key == "head" else f"{key}_probe_test.npy")
        predicted = np.load(path, allow_pickle=False)
        if predicted.shape != truth.shape or not np.isin(predicted, label_codes).all():
            raise ValueError(f"Misaligned predictions for {key}.")
        value = score(truth, predicted, label_codes)
        trial = {}
        if key != "head":
            scores = pd.read_csv(metrics / f"{key}_probe_scores.csv")
            row = scores.loc[scores.split.eq("test") & scores.selected].iloc[0]
            np.testing.assert_allclose([row[m] for m in value], list(value.values()), rtol=0, atol=1e-12)
            trial = dict(C=row.C, probe_reported_converged=bool(row.converged))
        row = dict(key=key, representation=name, evaluation="End-to-end head" if key == "head" else "512D linear probe",
                   **value, **trial)
        records.append(row)
        matrix = confusion_matrix(truth, predicted, labels=label_codes)
        matrices[key] = matrix
        precision, recall, f1, support = precision_recall_fscore_support(truth, predicted, labels=label_codes, zero_division=0)
        by_class.append(pd.DataFrame(dict(representation=name, evaluation=row["evaluation"], cell_type=classes,
                                          precision=precision, recall=recall, f1=f1, test_cells=support,
                                          predicted_cells=matrix.sum(axis=0), training_cells=manifest["training_counts"])))
    results = pd.DataFrame(records)
    save_table(results, metrics / "test_scores.csv")
    save_table(pd.concat(by_class, ignore_index=True), metrics / "per_class_scores.csv")
    with (metrics / "confusion_counts.npz").open("xb") as stream:
        np.savez_compressed(stream, classes=classes, **matrices)
    save(comparison_plot(results), figures / "test_performance.png")
    save(plot_losses(history, model["best_epoch"]), figures / "training_curves.png")
    save(plot_confusions(matrices, classes, np.bincount(truth, minlength=len(classes))), figures / "confusion_matrices.png")
    run = [dict(stage="tokenization", seconds=manifest["elapsed_seconds"], peak_host_gib=manifest["peak_rss_kib"] / 2**20),
           dict(stage="fine-tuning", seconds=model["elapsed_seconds"], peak_host_gib=model["peak_host_rss_kib"] / 2**20,
                peak_gpu_allocated_mib=history[["train_gpu_peak_allocated_mib", "validation_gpu_peak_allocated_mib"]].max().max()),
           dict(stage="embedding extraction (sum of tasks)", seconds=extract.seconds.sum(),
                peak_host_gib=extract.peak_host_rss_kib.max() / 2**20,
                peak_gpu_allocated_mib=extract.gpu_peak_allocated_mib.max())]
    for key in ("pca", "frozen", "tuned"):
        profile = json.loads((metrics / f"{key}_probe_resources.json").read_text())
        run.append(dict(stage=f"{key} linear probe", seconds=profile["seconds"], peak_host_gib=profile["peak_rss_kib"] / 2**20))
    runtime = pd.DataFrame(run)
    save_table(runtime, metrics / "runtime_and_memory.csv")
    selection = f"Epoch {model['best_epoch']} of {model['epochs_run']} was selected by validation macro-F1 "
    lines = ["# HIHA supervised scGPT fine-tuning", "",
             "HIHA AIFI_L3 has 71 labels. The first 10-donor draw contributed 174,141 training cells. "
             "The fixed 22 validation donors and 22 test donors contributed 359,183 and 366,958 cells.", "",
             selection + f"({model['best_validation_macro_f1']:.4f}). "
             f"AdamW updated {weights['encoder_parameters']:,} encoding parameters and "
             f"{weights['classification_head_parameters']:,} classification head parameters, "
             f"for {weights['trainable_parameters']:,} trainable parameters in total.", "",
             "| Representation | Evaluation | Macro-F1 | Accuracy | Balanced accuracy |",
             "|---|---|---:|---:|---:|"]
    for row in results.itertuples(index=False):
        lines.append(f"| {row.representation} | {row.evaluation} | {row.macro_f1:.4f} | "
                     f"{row.accuracy:.2%} | {row.balanced_accuracy:.2%} |")
    lines.extend(["", "The token cache uses backed raw counts, 51 per-cell bins, the original checkpoint vocabulary, "
                  "and an input limit of 1,200 tokens including CLS. Gene sampling is seeded and fixed across training epochs. "
                  "The frozen comparator uses previously saved embeddings with its own seeded token draws. The fine-tuned "
                  "probe uses unit-normalized 512-dimensional CLS embeddings, consistent with the frozen representation. "
                  "Probe scaling and training use the training cells. Validation macro-F1 selects regularization.", "",
                  f"The training seed was {cfg['seed']}. The run used {weights['versions']['gpu']}, {weights['versions']['amp']}, "
                  f"scGPT {weights['versions']['scgpt']}, PyTorch {weights['versions']['torch']}, and scikit-learn "
                  f"{version('scikit-learn')}. This is a single-draw, single-checkpoint demonstration. ", "",
                  "[Epoch scores](epoch_history.csv) · [Runtime and memory](runtime_and_memory.csv) · "
                  "[Per-class scores](per_class_scores.csv) · [Configuration and software](training_configuration.json)", ""])
    with (metrics / "run_report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "report"))
    parser.add_argument("--representation", choices=("pca", "frozen", "tuned"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    configuration = json.loads(args.config.read_text())
    if args.stage == "probe":
        if args.representation is None:
            parser.error("Choose a representation for the probe.")
        probe(configuration, args.representation)
    else:
        report(configuration)
