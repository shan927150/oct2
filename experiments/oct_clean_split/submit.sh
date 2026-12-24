#!/bin/bash
# Usage: bash submit.sh output_dir [build_split.py options]
set -euo pipefail
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=$1
shift
mkdir -p "$out/logs"
job=$(sbatch --parsable --output="$out/logs/clean-%j.out" "$pkg/cpu.slurm" "$pkg" --dest "$out" "$@")
job=${job%%;*}
printf '%s\n' "$job" > "$out/job.txt"
printf 'OUT=%s\nJOB=%s\n' "$out" "$job"
