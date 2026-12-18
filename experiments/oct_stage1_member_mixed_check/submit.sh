#!/bin/bash
# Usage: bash submit.sh [output_dir]
set -euo pipefail
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runs=${RUNS:-/u/yli103/oct2-pathway2-runs/A}
out=${1:-"$runs/s1_member_mixed_$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir -p "$out/logs"
job=$(sbatch --parsable --output="$out/logs/s1mm-%j.out" "$pkg/cpu.slurm" "$pkg" --runs "$runs" --dest "$out")
printf 'OUT=%s\nJOB=%s\n' "$out" "${job%%;*}"
