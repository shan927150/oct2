# Deleted-row signal on new subsets: 64 random + 32 class-stratified masks

| script | step | resource |
|---|---|---|
| `design.py` | masks (`masks.npz`) | login node |
| `stage1.py` | half-data CNNs, v3 training code; task = seed x 8 subsets | A40, 36 tasks x ~20 min |
| `truth.py` | attack retraining (v6 attacks); task = seed | A100, 3 tasks x ~50 min |
| `analyze.py` | Row 1 (stored tau, all gammas), Row 2, deleted-row retrained term, count; random and stratified sets | CPU |

```bash
pkg="$HOME/oct_new_subsets"
frozen="$HOME/oct2-interface-lds-v1r1"
runs=/u/yli103/oct2-pathway2-runs/A
dest="$runs/new_subsets"
module load pytorch-conda/2.8
unzip -n "$HOME/oct_new_subsets.zip" -d "$HOME"
v3out="$runs/image_lds_v3_reviewed_20261010T033831362446826Z"
v3repo=$(python3 -c "import json; print(json.load(open('$v3out/config.json'))['repo'])")
mkdir -p "$dest/logs"
python3 "$pkg/design.py" --dest "$dest"
j1=$(sbatch --parsable --partition=gpuA40x4 --time=00:45:00 --array=0-35%12 --output="$dest/logs/s1-%A_%a.out" \
  "$pkg/gpu.slurm" "$pkg" stage1.py --v3-repo "$v3repo" --v3-out "$v3out" --masks "$dest/masks.npz" --dest "$dest/stage1")
j2=$(sbatch --parsable --dependency=afterok:$j1 --partition=gpuA100x4 --time=01:30:00 --array=0-2 --output="$dest/logs/tr-%A_%a.out" \
  "$pkg/gpu.slurm" "$pkg" truth.py --repo "$frozen" --stage1 "$dest/stage1" --masks "$dest/masks.npz" --dest "$dest/truth")
sbatch --dependency=afterok:$j2 --output="$dest/logs/an-%j.out" "$pkg/cpu.slurm" "$pkg" analyze.py \
  --masks "$dest/masks.npz" --stage1 "$dest/stage1" --truth "$dest/truth" --dest "$dest"
```
