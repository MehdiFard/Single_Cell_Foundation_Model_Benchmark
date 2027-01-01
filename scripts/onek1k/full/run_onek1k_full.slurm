#!/usr/bin/env bash
#SBATCH --job-name=onek1k-full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --acctg-freq=task=10
#SBATCH --output=logs/onek1k/onek1k-full-%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root.}"

data_dir=data/processed/onek1k/full
metrics_dir=results/metrics/onek1k/full
mkdir -p "$data_dir" "$metrics_dir"
export OMP_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1

run() {
    local name="$1"
    shift
    srun --job-name="$name" --cpu-bind=cores conda run --no-capture-output -n scfm-benchmark python -u -m "$@"
}

case "${1:-}" in
    counts)
        run counts scripts.onek1k.full.prepare_onek1k_full
        ;;
    pca)
        output="$data_dir/pca.h5ad"
        if [[ -e "$output" ]]; then exit 1; fi
        fit="$data_dir/pca_fit.npz"
        if [[ ! -e "$fit" ]]; then
            temporary_fit="$data_dir/.pca_fit.${SLURM_JOB_ID}.npz"
            run pca_fit scripts.shared.run_filtered_pca_backed --input "$data_dir/counts.h5ad" \
                --output "$temporary_fit" --chunk-rows 10000 --fit-only
            mv -n -- "$temporary_fit" "$fit"
        fi
        partial="$data_dir/.pca.${SLURM_JOB_ID}.h5ad"
        run pca_projection scripts.shared.run_filtered_pca_backed --input "$data_dir/counts.h5ad" \
            --output "$partial" --chunk-rows 10000 --from-fit "$fit"
        mv -n -- "$partial" "$output"
        ;;
    cp|whole-human)
        checkpoint="$1"
        model=models/scGPT_CP
        if [[ "$checkpoint" == whole-human ]]; then model=models/scGPT_whole_human; fi
        export OPENBLAS_NUM_THREADS=1
        export MKL_NUM_THREADS=1
        shard_dir="$data_dir/shards/$checkpoint"
        mkdir -p "$shard_dir"
        shards=()
        # Publish complete shards only. A retry skips files already published by a successful step.
        for ((start = 0; start < 1213834; start += 25000)); do
            stop=$((start + 25000 < 1213834 ? start + 25000 : 1213834))
            shard="$shard_dir/rows_${start}_${stop}.h5ad"
            shards+=("$shard")
            if [[ -e "$shard" ]]; then continue; fi
            partial="$shard_dir/.rows_${start}_${stop}.${SLURM_JOB_ID}.h5ad"
            run "rows_$start" scripts.shared.run_scgpt_embeddings --h5ad "$data_dir/counts.h5ad" \
                --row-start "$start" --row-stop "$stop" --seed "$((2026 + start))" \
                --model-dir "$model" --batch-size 16 --max-length 1200 --output "$partial"
            mv -n -- "$partial" "$shard"
        done
        # Assembly is a CPU stage so the accelerator is released once inference finishes.
        printf '%s\n' "${shards[@]}" > "$shard_dir/complete-${SLURM_JOB_ID}.txt"
        ;;
    assemble|assemble-cp)
        checkpoints=(cp whole-human)
        if [[ "$1" == assemble-cp ]]; then checkpoints=(cp); fi
        for checkpoint in "${checkpoints[@]}"; do
            final="$data_dir/$checkpoint.h5ad"
            if [[ -e "$final" ]]; then continue; fi
            partial="$data_dir/.$checkpoint.${SLURM_JOB_ID}.h5ad"
            run "assemble_$checkpoint" scripts.shared.assemble_scgpt_shards --input "$data_dir/counts.h5ad" \
                --output "$partial" "$data_dir/shards/$checkpoint"/rows_*.h5ad
            mv -n -- "$partial" "$final"
        done
        ;;
    probe-pca|probe-cp|probe-whole-human)
        run "$1" scripts.onek1k.full.evaluate_onek1k_full "${1#probe-}"
        ;;
    summarize)
        run summarize scripts.onek1k.full.evaluate_onek1k_full summary
        ;;
    plots|umap)
        run "$1" scripts.onek1k.benchmark_200_donors.plot_benchmark_200 --stage "$1" --data-dir "$data_dir" \
            --metrics-dir "$metrics_dir" --output-dir results/figures/onek1k/full \
            --study 'OneK1K · full 981-donor benchmark' --umap-test-cells 12500 --scree-linear-head 50
        ;;
    learning)
        run learning scripts.onek1k.full.run_onek1k_full_learning_curve --replicate "${SLURM_ARRAY_TASK_ID:?Submit as --array=0-4%1.}"
        ;;
    learning-summary)
        run learning_summary scripts.onek1k.full.run_onek1k_full_learning_curve --summarize
        ;;
    report)
        run report scripts.onek1k.full.report_onek1k_full "${@:2}"
        ;;
    *)
        printf 'Unknown OneK1K full-cohort stage: %s\n' "${1:-}"
        exit 2
        ;;
esac
