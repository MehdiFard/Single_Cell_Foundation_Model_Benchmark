"""Fit 1%-filtered, centered PCA with bounded reads from a split-annotated count H5AD."""

import argparse
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import anndata as ad
from anndata.experimental import write_elem
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scanpy.preprocessing._highly_variable_genes import _get_disp_stats, _get_mean_bins, _nth_highest
from scanpy.preprocessing._normalization import _normalize_data
from scipy.linalg import eigh

from scripts.shared.onek1k_csr import CSRRows
from scripts.shared.protocol import minimum_detection, setting
from scripts.shared.run_pca_baseline import HVG_FLAVOR, TARGET_SUM, fit_pca


N_HVG = setting("n_hvg", 2000)
N_COMPONENTS = 512


def row_blocks(n_rows: int, chunk_rows: int):
    for start in range(0, n_rows, chunk_rows):
        yield slice(start, min(start + chunk_rows, n_rows))


def normalize(matrix):
    # Apply the same Scanpy operations directly to each CSR block, without building AnnData objects.
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    return sc.pp.log1p(_normalize_data(matrix, totals, after=TARGET_SUM))


def choose_hvgs(source: ad.AnnData, train: np.ndarray, chunk_rows: int, minimum: int) -> np.ndarray:
    # Sum nonzero detections and dispersion moments over all training rows before ranking any genes.
    detected = np.zeros(source.n_vars, dtype=np.int64)
    sums = np.zeros(source.n_vars)
    squares = np.zeros(source.n_vars)
    counts = CSRRows(source.X.group)
    for rows in row_blocks(source.n_obs, chunk_rows):
        if not train[rows].any():
            continue
        block = counts[rows][train[rows]]
        detected += np.bincount(block.indices[block.data > 0], minlength=source.n_vars)
        block = normalize(block)
        # Match Scanpy's Seurat method, which computes dispersion after reversing log1p.
        normalized = np.expm1(block.data)
        sums += np.bincount(block.indices, weights=normalized, minlength=source.n_vars)
        squares += np.bincount(block.indices, weights=normalized ** 2, minlength=source.n_vars)

    n_train = int(train.sum())
    eligible = np.flatnonzero(detected >= minimum)
    if len(eligible) < N_HVG:
        raise ValueError(f"Only {len(eligible)} genes passed the detection cutoff.")
    mean = sums[eligible] / n_train
    variance = (squares[eligible] / n_train - mean ** 2) * n_train / (n_train - 1)
    dispersion = variance / mean
    dispersion[dispersion <= 0] = np.nan
    genes = pd.DataFrame(dict(means=np.log1p(mean), dispersions=np.log(dispersion)))
    # Reuse the pinned Scanpy mean bins, bin statistics, and top-gene cutoff.
    genes["mean_bin"] = _get_mean_bins(genes.means, HVG_FLAVOR, n_bins=20)
    stats = _get_disp_stats(genes, HVG_FLAVOR)
    scores = ((genes.dispersions - stats.avg) / stats.dev).to_numpy()
    selected = eligible[np.nan_to_num(scores) >= _nth_highest(scores, N_HVG)]
    if len(selected) != N_HVG:
        raise ValueError(f"Expected exactly {N_HVG} HVGs, found {len(selected)}.")
    return selected


def training_axes(source: ad.AnnData, train: np.ndarray, selected: np.ndarray, chunk_rows: int):
    # One training covariance describes the complete training set. Dense blocks hold only HVGs.
    sums = np.zeros(N_HVG)
    cross_products = np.zeros((N_HVG, N_HVG))
    counts = CSRRows(source.X.group)
    for rows in row_blocks(source.n_obs, chunk_rows):
        if not train[rows].any():
            continue
        normalized = normalize(counts[rows][train[rows]])
        expression = normalized[:, selected].astype(np.float64).toarray()
        sums += expression.sum(axis=0)
        cross_products += expression.T @ expression
    n_train = int(train.sum())
    mean = sums / n_train
    covariance = (cross_products - np.outer(sums, mean)) / (n_train - 1)
    values, axes = eigh(covariance, subset_by_index=(N_HVG - N_COMPONENTS, N_HVG - 1))
    values = values[::-1]
    loadings = axes[:, ::-1].T.copy()
    # Orient each PC by its largest loading so chunk sizes have the same sign convention.
    max_loading = np.argmax(np.abs(loadings), axis=1)
    loadings *= np.sign(loadings[np.arange(N_COMPONENTS), max_loading])[:, None]
    return mean, loadings, values, values / np.trace(covariance)


def write_scores(output: Path, source: ad.AnnData, selected: np.ndarray, fit: tuple,
                 minimum: int, chunk_rows: int, reference_scores: np.ndarray | None) -> None:
    mean, loadings, variance, variance_ratio = fit
    pcs = pd.DataFrame(dict(explained_variance=variance, explained_variance_ratio=variance_ratio),
                       index=[f"PC{i}" for i in range(1, N_COMPONENTS + 1)])
    metadata = ad.AnnData(obs=source.obs.copy(), var=pcs, uns={"pca_baseline": dict(
        input=str(source.filename), normalization_target=TARGET_SUM, transformation="log1p",
        hvg_flavor=HVG_FLAVOR, hvg_requested=N_HVG, min_detected_cells=minimum,
        hvg_ensembl_ids=source.var_names[selected].to_numpy(), gene_means=mean, loadings=loadings,
        svd_solver="full" if reference_scores is not None else "covariance_eigh",
    )})
    metadata.strings_to_categoricals()
    counts = CSRRows(source.X.group)
    center = mean @ loadings.T
    with h5py.File(output, "x") as stream:
        write_elem(stream, "/", metadata)
        scores = stream.create_dataset("X", shape=(source.n_obs, N_COMPONENTS), dtype="float32",
                                       chunks=(min(2048, source.n_obs), N_COMPONENTS), compression="gzip")
        scores.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})
        for rows in row_blocks(source.n_obs, chunk_rows):
            if reference_scores is None:
                values = normalize(counts[rows])[:, selected] @ loadings.T - center
            else:
                values = reference_scores[rows]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite PC scores at row {rows.start}.")
            scores[rows] = values
            if rows.start % 100000 == 0:
                stream.flush()
                print(f"Projected {rows.stop:,}/{source.n_obs:,} cells; "
                      f"peak_rss_kib={getrusage(RUSAGE_SELF).ru_maxrss}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, required=True)
    parser.add_argument("--reference-svd", action="store_true", help="Eager full SVD reference for up to 50,000 cells.")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--fit-only", action="store_true", help="Write training parameters as an NPZ.")
    stage.add_argument("--from-fit", type=Path, help="Project cells using a previously saved training fit.")
    args = parser.parse_args()
    if args.chunk_rows < 1:
        parser.error("--chunk-rows must be positive.")
    if args.reference_svd and (args.fit_only or args.from_fit):
        parser.error("Separate fit and projection stages use the backed solver.")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)

    start = perf_counter()
    source = ad.read_h5ad(args.input, backed="r")
    try:
        if not source.obs_names.is_unique or not source.var_names.is_unique:
            raise ValueError("Expected unique input cell and gene identifiers.")
        train = source.obs["split"].eq("train").to_numpy()
        n_train = int(train.sum())
        if n_train < N_COMPONENTS:
            raise ValueError("Too few training cells for 512 PCs.")
        minimum = minimum_detection(n_train)
        reference_scores = None
        if args.from_fit:
            with np.load(args.from_fit, allow_pickle=False) as saved:
                if Path(saved["input"].item()).resolve() != args.input.resolve() or saved["n_train"].item() != n_train:
                    raise ValueError("The saved PCA fit describes a different training input.")
                selected = saved["selected"]
                fit = tuple(saved[name] for name in ("mean", "axes", "variance", "variance_ratio"))
        elif args.reference_svd:
            if source.n_obs > 50000:
                raise ValueError("The full-SVD reference is limited to the 50,000-cell pilot.")
            eager = ad.read_h5ad(args.input)
            eager.X = normalize(eager.X)
            pca, selected_mask, reference_scores = fit_pca(
                eager, train, N_HVG, N_COMPONENTS, "full", setting("seed", 2026), min_detected_cells=minimum,
            )
            selected = np.flatnonzero(selected_mask)
            fit = (pca.mean_, pca.components_, pca.explained_variance_, pca.explained_variance_ratio_)
        else:
            selected = choose_hvgs(source, train, args.chunk_rows, minimum)
            print(f"Selected {len(selected):,} HVGs on {n_train:,} training cells.", flush=True)
            fit = training_axes(source, train, selected, args.chunk_rows)
        fit_seconds = perf_counter() - start
        if args.fit_only:
            with args.output.open("xb") as output:
                np.savez(output, input=str(args.input.resolve()), n_train=n_train, selected=selected,
                         mean=fit[0], axes=fit[1], variance=fit[2], variance_ratio=fit[3])
            print(f"PROFILE pca_fit rows={n_train} elapsed_s={fit_seconds:.3f} "
                  f"rss_kib={getrusage(RUSAGE_SELF).ru_maxrss} variance_512={fit[-1].sum():.9f}", flush=True)
            return
        write_scores(args.output, source, selected, fit, minimum, args.chunk_rows, reference_scores)
        print(f"PROFILE pca rows={source.n_obs} train_rows={n_train} chunk_rows={args.chunk_rows} "
              f"reference={int(args.reference_svd)} fit_s={fit_seconds:.3f} "
              f"total_s={perf_counter() - start:.3f} rss_kib={getrusage(RUSAGE_SELF).ru_maxrss} "
              f"variance_512={fit[-1].sum():.9f}", flush=True)
    finally:
        source.file.close()


if __name__ == "__main__":
    main()
