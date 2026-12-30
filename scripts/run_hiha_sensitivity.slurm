#!/usr/bin/env bash
#SBATCH --account=gdml
#SBATCH --partition=cpu-gdml
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --acctg-freq=task=10
#SBATCH --output=logs/hiha-sensitivity-%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root.}"
stage=${1:?Specify prepare, fit, or report.}
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

case "$stage" in
    prepare)
        args=(scripts/run_hiha_learning_sensitivity.py prepare)
        ;;
    fit)
        task=${SLURM_ARRAY_TASK_ID:?Use the eight-fit job array.}
        budgets=(10 64)
        keys=(pca whole-human)
        levels=(AIFI_L1 AIFI_L2)
        args=(scripts/run_hiha_learning_sensitivity.py fit --budget "${budgets[task/4]}"
              --representation "${keys[task/2%2]}" --level "${levels[task%2]}")
        ;;
    report)
        args=(scripts/report_hiha_learning_sensitivity.py)
        ;;
    *)
        printf 'Unknown sensitivity stage %s\n' "$stage" >&2
        exit 2
        ;;
esac
srun --cpu-bind=cores conda run --no-capture-output -n scfm-benchmark python -u "${args[@]}"
