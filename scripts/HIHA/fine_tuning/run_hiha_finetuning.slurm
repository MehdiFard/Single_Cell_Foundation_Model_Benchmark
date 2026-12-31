#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --acctg-freq=task=10
#SBATCH --output=logs/HIHA/hiha-finetune-%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root.}"
stage=${1:?Specify a fine-tuning stage.}
size=${2:-full}
config=${3:-config/hiha_finetune.json}
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

case "$stage" in
    tokenize)
        args=(scripts.HIHA.fine_tuning.prepare_hiha_finetuning --size "$size")
        ;;
    train|extract)
        export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        args=(scripts.HIHA.fine_tuning.run_hiha_finetuning "$stage" --size "$size")
        if [[ "$stage" == extract && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
            splits=(train validation test)
            args+=(--split "${splits[SLURM_ARRAY_TASK_ID]}")
        fi
        ;;
    probe)
        representations=(pca frozen tuned)
        key=${representations[${SLURM_ARRAY_TASK_ID:?Use a three-task probe array.}]}
        args=(scripts.HIHA.fine_tuning.evaluate_hiha_finetuning probe --representation "$key")
        ;;
    report)
        args=(scripts.HIHA.fine_tuning.evaluate_hiha_finetuning report)
        ;;
    *)
        printf 'Unknown fine-tuning stage %s\n' "$stage" >&2
        exit 2
        ;;
esac
srun --cpu-bind=cores conda run --no-capture-output -n scfm-benchmark python -u -m "${args[@]}" --config "$config"
