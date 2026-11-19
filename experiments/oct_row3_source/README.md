# Where the Row 3 gain comes from (CPU, archived runs only)

| script | experiment | output |
|---|---|---|
| `group_truth.py` | E0 grouped two-stage truth from the v5 hybrid cells | `group_truth.csv`, `group_truth_paired.csv` |
| `row3_heldout.py` | E1 Rows 1-3 and class count with shared / held-out attack and Stage-1 seeds | `row3_heldout.csv`, `row3_heldout_truth_reliability.csv` |
| `deleted_estimates.py` | E2 deleted-row estimates (class, class x margin, image history, IF direction) in the bridge | `deleted_estimates_vectors.csv`, `deleted_estimates_bridge.csv` |
| `stage1_groups.py` | Task 2 Stage-1 group targets (CE, 1 - p_y) for nonmember / retained / deleted rows | `stage1_groups.csv` |

All read `--runs` (default `/u/yli103/oct2-pathway2-runs/A`): the v3, v5, v6 and interface runs and the
`removal_C_query_run_v4` cache (run names in `common.RUN`).

```bash
pkg="$HOME/oct_row3_source"
dest=/u/yli103/oct2-pathway2-runs/A/row3_source
unzip -n "$HOME/oct_row3_source.zip" -d "$HOME"
mkdir -p "$dest"
for s in group_truth row3_heldout deleted_estimates stage1_groups; do
  sbatch --output="$dest/$s-%j.out" "$pkg/cpu.slurm" "$pkg" "$s.py" --dest "$dest"
done
```
