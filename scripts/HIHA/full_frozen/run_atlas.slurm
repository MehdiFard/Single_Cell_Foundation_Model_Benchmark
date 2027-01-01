#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --acctg-freq=task=10
#SBATCH --output=logs/HIHA/hiha-%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root.}"
stage=${1:?Specify a stage.}
size=${2:-full}
config=${3:-config/hiha.json}
read -r data metrics figures pca_rows gpu_rows batch max_length seed < <(
    python - "$config" "$size" <<'PY'
import json
import sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
directory = cfg.get("full_run", "full") if sys.argv[2] == "full" else sys.argv[2]
print(*(f"{cfg[k]}/{directory}" for k in ("processed", "metrics", "figures")),
      *(cfg[k] for k in ("pca_chunk_rows", "gpu_shard_rows", "scgpt_batch_size", "scgpt_max_length", "seed")))
PY
)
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

embed() {
    local key="$1" model="$2" stop start partial shard
    local shard_dir="$data/shards/$key"
    mkdir -p "$shard_dir"
    for ((start=0; start<n_cells; start+=gpu_rows)); do
        stop=$((start+gpu_rows<n_cells ? start+gpu_rows : n_cells))
        shard="$shard_dir/rows_${start}_${stop}.h5ad"
        if [[ -e "$shard" ]]; then continue; fi
        partial="$shard_dir/.rows_${start}_${stop}.${SLURM_JOB_ID}.h5ad"
        run "rows_$start" scripts.shared.run_scgpt_embeddings --h5ad "$data/counts.h5ad" \
            --row-start "$start" --row-stop "$stop" --seed "$((seed+start))" --model-dir "$model" \
            --batch-size "$batch" --max-length "$max_length" --output "$partial"
        mv -n -- "$partial" "$shard"
    done
}

case "$stage" in
    prepare)
        run prepare scripts.HIHA.full_frozen.prepare_atlas --config "$config"
        ;;
    pca)
        fit="$data/pca_fit.npz"
        if [[ ! -e "$fit" ]]; then
            partial="$data/.pca_fit.${SLURM_JOB_ID}.npz"
            run pca_fit scripts.shared.run_filtered_pca_backed --input "$data/counts.h5ad" --chunk-rows "$pca_rows" \
                --fit-only --output "$partial"
            mv -n -- "$partial" "$fit"
        fi
        partial="$data/.pca.${SLURM_JOB_ID}.h5ad"
        run pca_project scripts.shared.run_filtered_pca_backed --input "$data/counts.h5ad" --chunk-rows "$pca_rows" \
            --from-fit "$fit" --output "$partial"
        mv -n -- "$partial" "$data/pca.h5ad"
        ;;
    cp|whole-human|smoke-gpu)
        export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        n_cells=$(conda run --no-capture-output -n scfm-benchmark python -c \
            'import h5py,sys; f=h5py.File(sys.argv[1]); print(f["X"].attrs["shape"][0])' "$data/counts.h5ad")
        if [[ "$stage" == cp || "$stage" == smoke-gpu ]]; then embed cp models/scGPT_CP; fi
        if [[ "$stage" == whole-human || "$stage" == smoke-gpu ]]; then embed whole-human models/scGPT_whole_human; fi
        ;;
    assemble|assemble-cp|assemble-whole-human)
        keys=(cp whole-human)
        if [[ "$stage" != assemble ]]; then keys=("${stage#assemble-}"); fi
        for key in "${keys[@]}"; do
            if [[ -e "$data/$key.h5ad" ]]; then continue; fi
            partial="$data/.$key.${SLURM_JOB_ID}.h5ad"
            run "assemble_$key" scripts.shared.assemble_scgpt_shards --input "$data/counts.h5ad" \
                 --output "$partial" "$data/shards/$key"/rows_*.h5ad
            mv -n -- "$partial" "$data/$key.h5ad"
        done
        ;;
    smoke-probe)
        for key in pca cp whole-human summary; do
            run "$key" scripts.HIHA.full_frozen.evaluate_atlas --config "$config" --size "$size" "$key"
        done
        ;;
    probe-pca|probe-cp|probe-whole-human|summary)
        run "$stage" scripts.HIHA.full_frozen.evaluate_atlas --config "$config" --size "$size" "${stage#probe-}" "${@:4}"
        ;;
    plots|umap)
        plot_stage="$stage"
        if [[ "$stage" == plots ]]; then plot_stage=classification; fi
        run "$stage" scripts.HIHA.full_frozen.plot_atlas "$plot_stage" --config "$config" --size "$size"
        ;;
    learning)
        run learning scripts.HIHA.full_frozen.run_atlas_learning --config "$config" --size "$size" \
            --draw "${SLURM_ARRAY_TASK_ID:?Use the configured donor draw array.}"
        ;;
    learning-summary)
        run learning_summary scripts.HIHA.full_frozen.run_atlas_learning --config "$config" --size "$size" --summary
        ;;
    report)
        run report scripts.HIHA.full_frozen.report_atlas --config "$config" --size "$size"
        ;;
    *)
        printf 'Unknown atlas stage: %s\n' "$stage" >&2
        exit 2
        ;;
esac
