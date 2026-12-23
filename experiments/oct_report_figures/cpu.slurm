#!/bin/bash
#SBATCH --job-name=oct_report_figs
#SBATCH --account=bgjy-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# Arguments: package dir, then make_figures.py options.
set -euo pipefail
module reset
module load pytorch-conda/2.8
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$TMPDIR"
pkg="$1"; shift
srun python3 "$pkg/make_figures.py" "$@"
