#!/usr/bin/env bash
#SBATCH --job-name=onek1k-backed-pilot
#SBATCH --account=gdml
#SBATCH --partition=cpu-gdml
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --acctg-freq=task=5
#SBATCH --output=logs/onek1k-backed-pilot-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root.}"

source_counts=data/processed/benchmark_200_donors/counts.h5ad
out="data/processed/onek1k_full/pilot/$SLURM_JOB_ID"
mkdir -p "$out"
export OMP_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1

run_step() {
    local name="$1"
    shift
    srun --job-name="$name" --cpu-bind=cores conda run --no-capture-output -n scfm-benchmark python -u "$@"
}

case "${1:-}" in
    pca)
        # The reference and both backed fits see the same 50,000 cells and use the same CPU allocation.
        run_step pca_reference scripts/run_filtered_pca_backed.py --input "$source_counts" \
            --reference-svd --chunk-rows 50000 --output "$out/pca_reference.h5ad"
        for chunk_rows in 10000 25000; do
            run_step "pca_$chunk_rows" scripts/run_filtered_pca_backed.py --input "$source_counts" \
                --chunk-rows "$chunk_rows" --output "$out/pca_$chunk_rows.h5ad"
        done
        ;;
    scgpt)
        export OPENBLAS_NUM_THREADS=1
        export MKL_NUM_THREADS=1
        # One GPU runs each source slice serially. Persist each slice in its own output file.
        for chunk_rows in 10000 25000; do
            for ((start = 0; start < 50000; start += chunk_rows)); do
                stop=$((start + chunk_rows))
                run_step "cp_${chunk_rows}_$start" scripts/run_scgpt_embeddings.py \
                    --h5ad "$source_counts" --model-dir models/scGPT_CP --device cuda \
                    --batch-size 16 --max-length 1200 --seed "$((2026 + start))" \
                    --row-start "$start" --row-stop "$stop" \
                    --output "$out/cp_${chunk_rows}_$start.h5ad"
            done
        done
        ;;
    *)
        printf 'Usage: sbatch scripts/run_onek1k_backed_pilot.slurm {pca|scgpt}\n' >&2
        exit 2
        ;;
esac
