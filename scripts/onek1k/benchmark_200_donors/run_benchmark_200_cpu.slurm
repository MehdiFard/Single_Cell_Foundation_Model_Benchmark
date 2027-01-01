#!/usr/bin/env bash
#SBATCH --job-name=onek1k-200-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/onek1k/onek1k-200-cpu-%j.log
#SBATCH --open-mode=append

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root.}"

data_dir=data/processed/onek1k/benchmark_200_donors
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export NUMBA_NUM_THREADS=1

# Each SLURM invocation runs one CPU stage using the same saved donor manifest.
case "${1:-}" in
    counts)
        task=(scripts.onek1k.smoke_test.prepare_onek1k_smoke_counts
              --manifest data/splits/onek1k/onek1k_benchmark_200_donors.csv
              --output "$data_dir/counts.h5ad")
        ;;
    pca)
        task=(scripts.shared.run_pca_baseline --h5ad "$data_dir/counts.h5ad"
              --svd-solver full --n-components 512 --output "$data_dir/pca.h5ad")
        ;;
    evaluate)
        task=(scripts.onek1k.benchmark_200_donors.evaluate_benchmark_200)
        ;;
    plots|umap)
        task=(scripts.onek1k.benchmark_200_donors.plot_benchmark_200 --stage "$1")
        ;;
    learning-curve)
        # Each array task fits one nested sequence of training-donor subsets.
        task=(scripts.onek1k.benchmark_200_donors.run_donor_learning_curve --replicate "${SLURM_ARRAY_TASK_ID:?Submit as --array=0-4.}" "${@:2}")
        ;;
    hvg-sensitivity)
        # Fit the centered and scaled versions of each filtered gene set in the same task.
        minimums=(0 25 250)
        task_id="${SLURM_ARRAY_TASK_ID:?Submit as --array=0-2.}"
        task=(scripts.onek1k.benchmark_200_donors.run_pca_hvg_sensitivity --min-detected-cells "${minimums[task_id]}")
        ;;
    *)
        printf 'Usage: sbatch scripts/onek1k/benchmark_200_donors/run_benchmark_200_cpu.slurm {counts|pca|evaluate|plots|umap|learning-curve|hvg-sensitivity}\n' >&2
        exit 2
        ;;
esac

srun --cpu-bind=cores conda run --no-capture-output -n scfm-benchmark python -u -m "${task[@]}"
