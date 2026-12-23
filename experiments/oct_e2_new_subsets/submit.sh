#!/bin/bash
# Usage: [SCRIPT=additivity.py] bash submit.sh output_dir [--nsub ROOT] [--boots N]
set -euo pipefail
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runs=${RUNS:-/u/yli103/oct2-pathway2-runs/A}
script=${SCRIPT:-e2_new_subsets.py}
name=${script%.py}
out=$1
shift
mkdir -p "$out/logs"
job=$(sbatch --parsable --output="$out/logs/$name-%j.out" "$pkg/cpu.slurm" "$pkg/$script" --runs "$runs" --dest "$out" "$@")
job=${job%%;*}
printf '%s\n' "$job" > "$out/job.txt"
printf 'OUT=%s\nJOB=%s\n' "$out" "$job"
