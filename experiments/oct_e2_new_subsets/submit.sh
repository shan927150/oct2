#!/bin/bash
# Usage: bash submit.sh [output_dir] [--nsub ROOT] [--boots N]
set -euo pipefail
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runs=${RUNS:-/u/yli103/oct2-pathway2-runs/A}
out=${1:-"$runs/e2_new_subsets"}
if (( $# )); then shift; fi
mkdir -p "$out/logs"
job=$(sbatch --parsable --output="$out/logs/e2-%j.out" "$pkg/cpu.slurm" "$pkg" --runs "$runs" --dest "$out" "$@")
job=${job%%;*}
printf '%s\n' "$job" > "$out/job.txt"
printf 'OUT=%s\nJOB=%s\n' "$out" "$job"
