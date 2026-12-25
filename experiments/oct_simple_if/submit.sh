#!/bin/bash
# bash submit.sh screen OUT
# bash submit.sh {lr|mlp|groups} OUT RES [LAM ...]   default: all five screened L2 values
set -euo pipefail
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
stage=$1
out=$2
shift 2
mkdir -p "$out/logs"
out=$(cd "$out" && pwd)
split=${SPLIT:-/u/yli103/oct2-pathway2-runs/A/clean_split_v1}
send() {
    sbatch --parsable --output="$out/logs/$1-%j.out" "${@:2}" | cut -d';' -f1
}
if [[ $stage == screen ]]; then
    job=$(send screen "$pkg/cpu.slurm" "$pkg" run.py --screen --split "$split" --out "$out" \
        --per-class "${PER_CLASS:-125}" --res 16 28 32 --width 0 --lam 1 .1 .01 .001 .0001)
    echo "$job" > "$out/screen_job.txt"
    echo "$job"
    exit
fi

worker=cpu
case "$stage" in
    lr)     args=(--width 0) ;;
    mlp)    worker=gpu; args=(--width 32 --scratch) ;;
    groups) args=(--width 0 --fractions .05 .20 .50 --n-subsets 200) ;;
    *) echo 'Stages: screen, lr, mlp, groups' >&2; exit 2 ;;
esac
if [[ $# -lt 1 || ! -f "$out/panel.npz" ]]; then
    echo 'Run screen first, then use: bash submit.sh STAGE OUT RES [LAM ...]' >&2
    exit 2
fi
res=$1
shift
[[ $# -gt 0 ]] || set -- 1 .1 .01 .001 .0001
base=$out/${stage}_r$res
dest=$base
run=1
while [[ -d "$dest" ]]; do
    run=$((run + 1))
    dest=${base}_$run
done
mkdir "$dest"
jobs=()
for lam in "$@"; do
    job=$(send "$stage" "$pkg/$worker.slurm" "$pkg" run.py --out "$dest" --split "$split" \
        --panel "$out/panel.npz" --res "$res" --lam "$lam" "${args[@]}")
    jobs+=("$job")
    echo "$stage L2=$lam job $job"
done
dep=$(IFS=:; echo "${jobs[*]}")
report=$(send report --dependency="afterany:$dep" "$pkg/cpu.slurm" "$pkg" analyze.py --run "$dest" --expected "$@")
printf '%s\n' "${jobs[@]}" "$report" > "$dest/jobs.txt"
echo "report job $report"
echo "$dest/report"
