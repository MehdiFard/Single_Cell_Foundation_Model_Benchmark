"""Generate zero-shot embeddings with the pretrained scGPT_CP checkpoint."""

import argparse
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import anndata as ad
from anndata.experimental import write_elem
import h5py
import numpy as np
import torch
from scgpt import __version__ as scgpt_version
from scgpt.tasks import embed_data
from scgpt.utils import set_seed

from scripts.shared.onek1k_csr import CSRRows


def main() -> None:
    # Set the inputs and inference settings. The sequence budget includes the cell-summary token.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--h5ad", type=Path, default=Path("data/processed/onek1k/smoke_test/onek1k_smoke_counts.h5ad")
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models/scGPT_CP"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, help="Embed only the first N cells for a quick check.")
    parser.add_argument("--row-start", type=int, help="First row of a backed input slice, inclusive.")
    parser.add_argument("--row-stop", type=int, help="Last row of a backed input slice, exclusive.")
    args = parser.parse_args()

    # Keep short checks in a separate output and protect any existing embedding file.
    if args.batch_size < 1 or args.max_length < 2:
        parser.error("--batch-size must be positive and --max-length must be at least 2.")
    if args.limit is not None and (args.limit < 1 or args.output is None):
        parser.error("--limit must be positive and requires an explicit --output path.")
    slice_input = args.row_start is not None or args.row_stop is not None
    if slice_input and (
        args.row_start is None or args.row_stop is None or args.row_start < 0
        or args.row_stop <= args.row_start or args.limit is not None or args.output is None
    ):
        parser.error("Supply --row-start, --row-stop and --output together, with 0 <= start < stop.")
    output = args.output or Path("data/processed/onek1k/smoke_test/onek1k_smoke_scgpt.h5ad")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"{output} already exists. Choose a new --output path.")

    # Use an explicit device so a missing GPU fails visibly instead of falling back to CPU.
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run the GPU step in a SLURM GPU allocation.")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    config = json.loads((args.model_dir / "args.json").read_text(encoding="utf-8"))
    embedding_size = config["embsize"]

    # Copy only the requested CSR rows into RAM before scGPT densifies its vocabulary-matched input.
    start_read = perf_counter()
    if slice_input or args.limit is not None:
        source = ad.read_h5ad(args.h5ad, backed="r")
        try:
            row_start = args.row_start if slice_input else 0
            row_stop = args.row_stop if slice_input else min(args.limit, source.n_obs)
            if row_stop > source.n_obs:
                raise ValueError(f"Requested row {row_stop} from an input with {source.n_obs} rows.")
            rows = slice(row_start, row_stop)
            x = source.X
            matrix = CSRRows(x.group)[rows] if getattr(x, "format_str", None) == "csr" else x[rows]
            counts = ad.AnnData(X=matrix.astype(np.float32, copy=False), obs=source.obs.iloc[rows].copy(), var=source.var.copy())
        finally:
            source.file.close()
    else:
        counts = ad.read_h5ad(args.h5ad)
        row_start, row_stop = 0, counts.n_obs
    read_seconds = perf_counter() - start_read
    if counts.n_obs == 0 or not counts.obs_names.is_unique:
        raise ValueError("Expected a nonempty input with one unique barcode per cell.")

    print(
        f"Embedding {counts.n_obs:,} cells on {device_name} with {args.model_dir.name} "
        f"(scgpt package {scgpt_version})"
    )
    print(f"Batch size {args.batch_size}; max sequence length {args.max_length}; seed {args.seed}")

    # The model receives the count matrix and gene names. obs_to_save copies
    # labels and split assignments to the result for later evaluation.
    # scGPT matches genes, bins expression, and embeds the cell-summary token with frozen weights.
    # The seed controls gene sampling for cells that exceed the token budget.
    set_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    result = embed_data(
        counts,
        model_dir=args.model_dir,
        gene_col="feature_name",
        max_length=args.max_length,
        batch_size=args.batch_size,
        obs_to_save=counts.obs.columns.tolist(),
        device=device,
        use_fast_transformer=False,
        return_new_adata=True,
    )
    elapsed = perf_counter() - start

    # Verify one correctly ordered, finite, unit-length embedding per input cell.
    if result.shape != (counts.n_obs, embedding_size) or not result.obs_names.equals(counts.obs_names):
        raise RuntimeError("Embedding dimensions or cell order do not match the input.")
    if not np.isfinite(result.X).all():
        raise RuntimeError("scGPT returned a non-finite embedding value.")
    norms = np.linalg.norm(result.X, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise RuntimeError("Expected unit-length embeddings from scGPT.")

    # Output X contains embedding dimensions. Record the run settings and runtime in uns.
    result.var_names = [f"scgpt_{i:03d}" for i in range(embedding_size)]
    result.uns["scgpt_inference"] = {
        "input": str(args.h5ad),
        "model_dir": str(args.model_dir),
        "checkpoint": args.model_dir.name,
        "device": args.device,
        "device_name": device_name,
        "scgpt_version": scgpt_version,
        "torch_version": str(torch.__version__),
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "seed": args.seed,
        "row_start": row_start,
        "row_stop": row_stop,
        "elapsed_seconds": elapsed,
    }
    # Write a separate compressed H5AD with the original cell metadata.
    result.strings_to_categoricals()
    start_write = perf_counter()
    with h5py.File(output, "x") as stream:
        write_elem(stream, "/", result, dataset_kwargs={"compression": "gzip"})
    write_seconds = perf_counter() - start_write

    print(f"Saved {result.n_obs:,} x {result.n_vars} embeddings to {output} in {elapsed:.1f}s of inference.")
    gpu_mib = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
    print(f"PROFILE scgpt rows={result.n_obs} read_s={read_seconds:.3f} compute_s={elapsed:.3f} "
          f"write_s={write_seconds:.3f} rss_kib={getrusage(RUSAGE_SELF).ru_maxrss} gpu_alloc_mib={gpu_mib:.1f}")


if __name__ == "__main__":
    main()
