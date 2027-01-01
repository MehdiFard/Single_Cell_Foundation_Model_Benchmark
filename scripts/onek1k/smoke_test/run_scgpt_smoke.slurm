#!/usr/bin/env bash
# Request one GPU and its supporting CPU and memory resources for inference.
#SBATCH --job-name=scgpt-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
# Use the SLURM job ID in the log filename.
#SBATCH --output=logs/onek1k/scgpt-smoke-%j.log
#SBATCH --open-mode=append

# Stop on shell errors and run from the directory where sbatch was called.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root.}"

# Leave CPU capacity for scGPT's data-loader workers.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Launch Python inside the allocation and Conda environment. Forward any extra script options.
srun --cpu-bind=cores conda run --no-capture-output -n scfm-benchmark \
    python -u -m scripts.shared.run_scgpt_embeddings --device cuda "$@"
