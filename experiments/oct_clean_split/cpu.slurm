#!/bin/bash
#SBATCH --job-name=oct_clean_split
#SBATCH --account=bgjy-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# Arguments: package dir, then build_split.py options.
set -euo pipefail
module reset
module load pytorch-conda/2.8
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
pkg="$1"; shift
srun python3 "$pkg/build_split.py" "$@"
