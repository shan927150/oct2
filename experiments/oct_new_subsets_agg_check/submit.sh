#!/bin/bash
# Usage: bash submit.sh [output_root] [all|new|agg|analyze]
set -euo pipefail
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runs=${RUNS:-/u/yli103/oct2-pathway2-runs/A}
out=${1:-"$runs/nsub_agg_$(date -u +%Y%m%dT%H%M%SZ)"}
mode=${2:-all}
case "$mode" in all|new|agg|analyze) ;; *) echo 'Mode: all, new, agg or analyze' >&2; exit 2 ;; esac
module reset
module load pytorch-conda/2.8
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out/logs" "$out/agg" "$out/new"

submit() {
    local name=$1
    shift
    local job
    job=$(sbatch --parsable --job-name="$name" "$@")
    job=${job%%;*}
    printf '%s\t%s\n' "$name" "$job" >> "$out/jobs.tsv"
    printf '%s\n' "$job"
}

if [[ $mode == all || $mode == agg ]]; then
    submit oct_agg_check --output="$out/logs/agg-%j.out" \
        "$pkg/cpu.slurm" "$pkg" aggregation_check.py --runs "$runs" --dest "$out/agg"
fi

dependency=()
if [[ $mode == all || $mode == new ]]; then
    v3out="$runs/image_lds_v3_reviewed_20261010T033831362446826Z"
    ifout="$runs/interface_lds_v1r1_20261022T230209460267514Z"
    v3repo=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["repo"])' "$v3out/config.json")
    frozen=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["repo"])' "$ifout/config.json")
    python3 "$pkg/make_masks.py" --runs "$runs" --dest "$out/new"
    last=$(python3 -c 'import numpy as np,sys; n=len(np.load(sys.argv[1])["masks"]); print(3*((n+7)//8)-1)' "$out/new/masks.npz")
    j1=$(submit oct_new_s1 --partition=gpuA40x4 --time=00:45:00 --array="0-$last%12" \
        --output="$out/logs/s1-%A_%a.out" "$pkg/gpu.slurm" "$pkg" stage1.py \
        --v3-repo "$v3repo" --v3-out "$v3out" --masks "$out/new/masks.npz" --dest "$out/new/stage1")
    j2=$(submit oct_new_truth --dependency="afterok:$j1" --partition=gpuA100x4 --time=03:00:00 \
        --array=0-2 --output="$out/logs/truth-%A_%a.out" "$pkg/gpu.slurm" "$pkg" truth.py \
        --repo "$frozen" --runs "$runs" --stage1 "$out/new/stage1" \
        --masks "$out/new/masks.npz" --dest "$out/new/truth")
    dependency=(--dependency="afterok:$j2")
fi

if [[ $mode == all || $mode == new || $mode == analyze ]]; then
    submit oct_new_analyze "${dependency[@]}" --output="$out/logs/analyze-%j.out" \
        "$pkg/cpu.slurm" "$pkg" analyze.py --runs "$runs" --masks "$out/new/masks.npz" \
        --stage1 "$out/new/stage1" --truth "$out/new/truth" --dest "$out/new"
fi
printf 'OUT=%s\n' "$out"
cat "$out/jobs.tsv"
