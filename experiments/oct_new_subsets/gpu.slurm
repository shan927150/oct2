#!/bin/bash
#SBATCH --job-name=oct_new_subsets
#SBATCH --account=bgjy-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
# Arguments: package dir, script, then the script's options; --task is the array index.
set -euo pipefail
module reset
module load pytorch-conda/2.8
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
pkg="$1"; script="$2"; shift 2
srun python3 "$pkg/$script" "$@" --task "$SLURM_ARRAY_TASK_ID"
