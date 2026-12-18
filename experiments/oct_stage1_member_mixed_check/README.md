# Stage 1 member and mixed check

Use the 32 original shadow 3 subsets. One CPU job reads the existing Delta runs. No training, repository imports or GPU jobs.

## Run

On your Mac

```bash
scp ~/Downloads/oct_stage1_member_mixed_reviewed.zip yli103@login.delta.ncsa.illinois.edu:~/
```

On Delta

```bash
code=$(mktemp -d "$HOME/oct-s1mm-XXXXXX")
unzip -q "$HOME/oct_stage1_member_mixed_reviewed.zip" -d "$code"
pkg="$code/oct_stage1_member_mixed_check"
out=$(mktemp -d /u/yli103/oct2-pathway2-runs/A/s1_member_mixed_XXXXXX)
bash "$pkg/submit.sh" "$out"
```

The command prints OUT and JOB. After completion, run `tail -n 30 "$out"/logs/s1mm-*.out` in the same shell. Download from your Mac with the printed OUT path in place of OUT_PATH.

```bash
scp yli103@login.delta.ncsa.illinois.edu:OUT_PATH/stage1_member_mixed.csv ~/Downloads/
```

Within a checkout, put the folder under `experiments/` and run `bash experiments/oct_stage1_member_mixed_check/submit.sh`. Set RUNS to override the archive root. The Python entry point also accepts `--runs ROOT --dest OUT --boots 10000`.

## Data and output

The script uses the v3 masks and raw cells, the interface v1r1 matched logit IF at gamma 0.03 and v6 adjoints at the frozen attack gamma 0.3. Use full run directories. The small report archives omit the solver and adjoint arrays.

The log prints A. The CSV contains all comparisons. IF always uses Stage 1 seeds 42 to 44.

| Column or value | Meaning |
| --- | --- |
| one_minus_py, ce | Subset minus full loss on the true class, group mean per subset |
| v_combined, v_DME, v_DRUSEN | Sum of v dot change in probabilities. Average the six attack adjoints, then take the dot product within each Stage 1 seed. Combined uses the frozen query weights |
| mean, truth_seeds=3 | Same Stage 1 seeds on both sides. Use this comparison for the original weighted Row 1 vs Row 2 |
| mean, truth_seeds=8 | RT uses 42 to 49. Use this comparison to reproduce the nonmember meeting baseline. The weighted RT side also averages eight seed-specific adjoints |
| per_seed, truth_seeds=1 | Average three separate same-seed statistics |
| A | Spearman across the 32 group aggregates. sd_if and sd_rt give their population SDs for mean schemes |
| B | Mean of defined image correlations. Deleted and retained use only applicable subsets, at least five. rows counts valid images. For per_seed, see rows_42, rows_43 and rows_44 |
| A_minus_nonmember | Member or mixed A minus nonmember A for the same target and seed scheme |
| A_partial_counts | Diagnostic partial rank correlation controlling for deleted CNV, DME and DRUSEN counts |
| lo, hi | Paired 95% percentile intervals over resampled subsets for A and its contrasts or partial correlations. Seeds are held fixed |

Groups are nonmember (2298), member (2045), mixed (4343), deleted (1023) and retained (1022). Membership refers to the full shadow training set. Attack row labels stay fixed. The weighted RT reference uses the Stage 1 retraining change at fixed attack sensitivities. Actual two-stage attack loss changes are outside this comparison.
