"""Train and extract embeddings from the full scGPT encoder on the HIHA 10-donor split."""

import argparse
import json
import random
import sys
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np
import pandas as pd
import scgpt
import torch
from scgpt.model import TransformerModel
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from scripts.HIHA.fine_tuning.prepare_hiha_finetuning import CONFIG, locations, save_array, save_json
from scripts.HIHA.full_frozen.prepare_atlas import save_table
from scripts.shared.run_cell_type_classification import score


class TokenRows(Dataset):
    """Read compact memory maps in worker processes and pad only to the current batch width."""

    def __init__(self, path):
        self.path = path
        self.labels = np.load(path / "labels.npy", mmap_mode="r")
        self.arrays = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return index

    def collate(self, indices):
        if self.arrays is None:
            self.arrays = tuple(np.load(self.path / f"{name}.npy", mmap_mode="r") for name in ("genes", "values", "lengths"))
        genes, expr, lengths = self.arrays
        indices = np.asarray(indices)
        width = min(genes.shape[1], ((int(lengths[indices].max()) + 7) // 8) * 8)
        return (torch.from_numpy(genes[indices, :width].astype(np.int64)),
                torch.from_numpy(expr[indices, :width].astype(np.float32)),
                torch.from_numpy(self.labels[indices].astype(np.int64)))


def loader(tokens, name, cfg, *, shuffle=False):
    dataset = TokenRows(tokens / name)
    workers = cfg["loader_workers"]
    return DataLoader(dataset, batch_size=cfg["batch_size" if shuffle else "evaluation_batch_size"],
                      shuffle=shuffle, generator=torch.Generator().manual_seed(cfg["seed"]),
                      num_workers=workers, collate_fn=dataset.collate, pin_memory=True, persistent_workers=workers > 0)


class CellClassifier(TransformerModel):
    def __init__(self, cfg, vocab, n_classes):
        super().__init__(ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"], d_hid=cfg["d_hid"],
                         nlayers=cfg["nlayers"], nlayers_cls=cfg["n_layers_cls"], n_cls=n_classes, vocab=vocab,
                         dropout=cfg["dropout"], pad_token=cfg["pad_token"], pad_value=cfg["pad_value"],
                         input_emb_style=cfg["input_emb_style"], do_mvc=False, use_fast_transformer=False)
        # Supervised annotation uses the encoder and CLS head only.
        del self.decoder
        self.pad_id = vocab[cfg["pad_token"]]
        self.transformer_encoder.use_nested_tensor = False

    def forward(self, genes, values):
        encoded = self._encode(genes, values, src_key_padding_mask=genes.eq(self.pad_id))
        cell = self._get_cell_emb_from_layer(encoded)
        return self.cls_decoder(cell), cell


def model_and_vocabulary(cfg, n_classes, *, pretrained):
    folder = Path(cfg["checkpoint"])
    settings = json.loads((folder / "args.json").read_text())
    vocab = json.loads((folder / "vocab.json").read_text())
    model = CellClassifier(settings, vocab, n_classes)
    if pretrained:
        source = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=True)
        prefixes = ("encoder.", "value_encoder.", "transformer_encoder.")
        encoder = {key.replace("Wqkv.", "in_proj_"): value for key, value in source.items() if key.startswith(prefixes)}
        expected = {key for key in model.state_dict() if key.startswith(prefixes)}
        if set(encoder) != expected:
            raise ValueError(f"Checkpoint encoder keys differ: missing={expected - set(encoder)}, extra={set(encoder) - expected}.")
        missing, unexpected = model.load_state_dict(encoder, strict=False)
        if unexpected or any(not name.startswith("cls_decoder.") for name in missing):
            raise ValueError(f"Could not load the complete pretrained encoder: {missing}, {unexpected}.")
        print(f"Loaded all {len(encoder)} pretrained encoding tensors and initialized the {n_classes}-class head.", flush=True)
    return model, settings


def initialize_cuda(seed):
    if not torch.cuda.is_available():
        raise RuntimeError("This stage needs a CUDA GPU allocation.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def gradient_snapshot(model, genes):
    parameters = dict(model.named_parameters())
    names = ["encoder.embedding.weight", "value_encoder.linear2.weight"]
    names += [f"transformer_encoder.layers.{i}.self_attn.in_proj_weight" for i in range(len(model.transformer_encoder.layers))]
    names += [name for name in parameters if name.startswith("cls_decoder.") and name.endswith("weight")]
    records = []
    for name in names:
        param = parameters[name]
        row = int(genes[0, 1].item()) if name == "encoder.embedding.weight" else slice(None)
        if param.grad is None:
            raise RuntimeError(f"No gradient reached {name}.")
        norm = float(torch.linalg.vector_norm(param.grad[row].float()).item())
        if not np.isfinite(norm) or norm <= 0:
            raise RuntimeError(f"Invalid smoke-test gradient in {name}: {norm}.")
        records.append((name, param, row, param[row].detach().clone(), norm))
    return records


def process_epoch(model, batches, weights, dtype, *, optimizer=None, scaler=None, clip=None, smoke=False):
    training = optimizer is not None
    model.train(training)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    timed = start
    loss_sum = torch.zeros((), device="cuda")
    weight_sum = torch.zeros((), device="cuda")
    observed, predicted = [], []
    gradient_checks = []
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(batches, start=1):
            genes, expr, labels = (tensor.to("cuda", non_blocking=True) for tensor in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                logits, _ = model(genes, expr)
                numerator = F.cross_entropy(logits, labels, weight=weights, reduction="sum")
                denominator = weights[labels].sum()
                loss = numerator / denominator
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                snapshot = gradient_snapshot(model, genes) if smoke and step == 1 else []
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=not scaler.is_enabled())
                scaler.step(optimizer)
                scaler.update()
                for name, param, row, previous, norm in snapshot:
                    delta = float((param[row].detach() - previous).abs().max().item())
                    if not np.isfinite(delta) or delta <= 0:
                        raise RuntimeError(f"Smoke-test optimizer did not update {name}.")
                    gradient_checks.append(dict(parameter=name, gradient_l2=norm, weight_max_abs_update=delta))
            loss_sum += numerator.detach()
            weight_sum += denominator.detach()
            observed.append(labels.detach())
            predicted.append(logits.detach().argmax(dim=1))
            if step == 5 or step % 250 == 0:
                torch.cuda.synchronize()
                print(f"  {'train' if training else 'validation'} {step}/{len(batches)} "
                      f"weighted loss={(loss_sum / weight_sum).item():.5f} elapsed={perf_counter() - start:.1f}s", flush=True)
                if step == 5:
                    timed = perf_counter()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    truth, prediction = (torch.cat(arrays).cpu().numpy() for arrays in (observed, predicted))
    value = (loss_sum / weight_sum).item()
    if not np.isfinite(value):
        raise ValueError("Weighted cross-entropy is nonfinite.")
    metrics = dict(loss=value, **score(truth, prediction, np.unique(truth)), seconds=elapsed,
                   gpu_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                   gpu_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20, cells=len(truth), batches=len(batches),
                   steady_seconds_per_batch=(perf_counter() - timed) / max(1, len(batches) - 5))
    return metrics, gradient_checks


def write_checkpoint(path, model, optimizer, scaler, cfg, classes, epoch):
    temporary = path.with_suffix(".partial.pt")
    with temporary.open("xb") as handle:
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        training_config=cfg, classes=classes, epoch=epoch), handle)
    path.hardlink_to(temporary)
    temporary.unlink()


def train(cfg, size):
    _, data, metrics, _, checkpoints = locations(cfg, size)
    checkpoints.mkdir(parents=True)
    tokens = data / "tokens"
    manifest = json.loads((tokens / "manifest.json").read_text())
    classes, counts = manifest["classes"], np.array(manifest["training_counts"], dtype=np.float32)
    if (counts <= 0).any():
        raise ValueError("All 71 classes must have training examples for balanced cross-entropy.")
    dtype = initialize_cuda(cfg["seed"])
    weights = torch.tensor(counts.sum() / (len(counts) * counts), device="cuda")
    model, settings = model_and_vocabulary(cfg, len(classes), pretrained=True)
    model.cuda()
    groups = [[], []]
    for name, parameter in model.named_parameters():
        groups[int(name.startswith("cls_decoder."))].append(parameter)
    optimizer = torch.optim.AdamW([dict(params=groups[0], lr=cfg["encoder_lr"]), dict(params=groups[1], lr=cfg["head_lr"])],
                                  weight_decay=cfg["weight_decay"], fused=True)
    scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)
    train_batches = loader(tokens, "train", cfg, shuffle=True)
    val_batches = loader(tokens, "validation", cfg)
    smoke = size == "smoke_test"
    versions = dict(python=sys.version.split()[0], torch=str(torch.__version__), scgpt=scgpt.__version__,
                    cuda=torch.version.cuda, numpy=np.__version__, gpu=torch.cuda.get_device_name(), amp=str(dtype))
    run = dict(config=cfg, checkpoint_args=settings, versions=versions, encoder_parameters=sum(p.numel() for p in groups[0]),
               classification_head_parameters=sum(p.numel() for p in groups[1]),
               trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               train_class_counts=counts.astype(int).tolist(), train_class_weights=weights.cpu().tolist())
    save_json(metrics / "training_configuration.json", run)
    print(f"GPU {versions['gpu']}; {dtype}; trainable parameters {run['trainable_parameters']:,}.", flush=True)
    epoch_metrics = checkpoints / cfg["epoch_metric_subdir"] if "epoch_metric_subdir" in cfg else metrics
    epoch_metrics.mkdir(exist_ok=True)
    best_score, best_epoch = -1.0, 0
    history = []
    kickoff = perf_counter()
    for epoch in range(1, (1 if smoke else cfg["max_epochs"]) + 1):
        print(f"Epoch {epoch}", flush=True)
        training, gradients = process_epoch(model, train_batches, weights, dtype, optimizer=optimizer, scaler=scaler,
                                            clip=cfg["gradient_clip"], smoke=smoke)
        validation, _ = process_epoch(model, val_batches, weights, dtype)
        gain = validation["macro_f1"] - best_score
        if gain > 0:
            best_score, best_epoch = validation["macro_f1"], epoch
        row = dict(epoch=epoch, **{f"train_{key}": value for key, value in training.items()},
                   **{f"validation_{key}": value for key, value in validation.items()})
        checkpoint = checkpoints / f"epoch_{epoch}.pt"
        write_checkpoint(checkpoint, model, optimizer, scaler, cfg, classes, epoch)
        save_json(epoch_metrics / f"epoch_{epoch}.json", row)
        history.append(row)
        print(f"Epoch {epoch} validation macro-F1={validation['macro_f1']:.6f}, accuracy={validation['accuracy']:.6f}, "
              f"balanced accuracy={validation['balanced_accuracy']:.6f}; best epoch {best_epoch}.", flush=True)
        if smoke:
            genes, expr, _ = (tensor.to("cuda") for tensor in next(iter(val_batches)))
            with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
                before, _ = model(genes, expr)
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                restored, _ = model_and_vocabulary(cfg, len(classes), pretrained=False)
                restored.load_state_dict(saved["model"], strict=True)
                restored.cuda().eval()
                after, _ = restored(genes, expr)
                torch.testing.assert_close(before, after, atol=0, rtol=0)
            save_table(pd.DataFrame(gradients), metrics / "smoke_gradient_checks.csv")
            save_json(metrics / "smoke_verification.json", dict(logits_exactly_match=True, gradient_checks=len(gradients)))
        elif epoch >= cfg["initial_epochs"] and gain < cfg["extension_min_gain"]:
            break
    save_table(pd.DataFrame(history), metrics / "epoch_history.csv")
    save_json(metrics / "model_selection.json", dict(best_epoch=best_epoch, best_validation_macro_f1=best_score,
              checkpoint=str(checkpoints / f"epoch_{best_epoch}.pt"), epochs_run=len(history),
              elapsed_seconds=perf_counter() - kickoff, peak_host_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss))


def extract(cfg, selected_split=None):
    _, data, metrics, _, _ = locations(cfg, "full")
    target = data / "embeddings"
    target.mkdir(exist_ok=True)
    selected = json.loads((metrics / "model_selection.json").read_text())
    saved = torch.load(selected["checkpoint"], map_location="cpu", weights_only=True)
    dtype = initialize_cuda(cfg["seed"])
    classes = saved["classes"]
    model, settings = model_and_vocabulary(cfg, len(classes), pretrained=False)
    model.load_state_dict(saved["model"], strict=True)
    del saved
    model.cuda().eval()
    manifest = json.loads((data / "tokens/manifest.json").read_text())
    if manifest["classes"] != classes:
        raise ValueError("Class order differs between the checkpoint and token cache.")
    splits = manifest["splits"] if selected_split is None else {selected_split: manifest["splits"][selected_split]}
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        for split, count in splits.items():
            start = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            path = target / f"{split}.npy"
            with path.open("xb"):
                pass
            features = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(count, settings["embsize"]))
            prediction = np.empty(count, dtype=np.uint16)
            offset = 0
            for step, (genes, expr, labels) in enumerate(loader(data / "tokens", split, cfg), start=1):
                logits, cell = model(genes.cuda(non_blocking=True), expr.cuda(non_blocking=True))
                end = offset + len(labels)
                features[offset:end] = F.normalize(cell.float(), dim=1).cpu().numpy()
                prediction[offset:end] = logits.argmax(dim=1).cpu().numpy()
                offset = end
                if step % 1000 == 0:
                    print(f"Extracted {offset:,}/{count:,} {split} cells.", flush=True)
            if offset != count:
                raise ValueError(f"Incomplete {split} embeddings.")
            features.flush()
            save_array(target / f"{split}_head.npy", prediction)
            save_json(metrics / f"embedding_extraction_{split}.json", dict(
                split=split, cells=count, seconds=perf_counter() - start, device=torch.cuda.get_device_name(),
                gpu_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                gpu_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                peak_host_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "extract"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--size", choices=("smoke_test", "full"), required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.stage == "train":
        if args.split is not None:
            parser.error("--split is only used for extraction.")
        train(config, args.size)
    elif args.size == "full":
        extract(config, args.split)
    else:
        parser.error("Embedding extraction uses the selected full-training checkpoint.")
