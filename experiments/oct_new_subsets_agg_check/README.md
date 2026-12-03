# New subsets and aggregation check

## Submit on Delta

Upload this ZIP from your local terminal:

```bash
scp ~/Downloads/oct_new_subsets_agg_check.zip yli103@login.delta.ncsa.illinois.edu:~/
```

On Delta, extract into a fresh code directory and submit both jobs:

```bash
code=$(mktemp -d "$HOME/oct-nsub-agg-XXXXXX")
unzip -q "$HOME/oct_new_subsets_agg_check.zip" -d "$code"
pkg="$code/oct_new_subsets_agg_check"
bash "$pkg/submit.sh"
```

Save the printed `OUT` path. The aggregation CPU job and Stage 1 GPU array are submitted independently. Attack truth waits for Stage 1, then analysis waits for truth. Queue availability determines start times. Frozen code paths come from the archived configs.

```bash
out=/u/yli103/oct2-pathway2-runs/A/REPLACE_WITH_PRINTED_OUT
squeue -u "$USER" -o "%.20i %.24j %.10T %.10M %R"
sacct -j "$(cut -f2 "$out/jobs.tsv" | paste -sd, -)" -X -o JobID,JobName%24,State,ExitCode,Elapsed
```

After a failed job has ended, resume with the same output root. Existing masks, CNN outputs and completed attack subsets are reused. Do not resubmit while the old jobs are active.

```bash
bash "$pkg/submit.sh" "$out" new      # Stage 1, attack truth, analysis
bash "$pkg/submit.sh" "$out" agg      # aggregation only
bash "$pkg/submit.sh" "$out" analyze  # analysis only, after truth finishes
```

The default archived-data root is `/u/yli103/oct2-pathway2-runs/A`. Set `RUNS` to override it. The original v3 and interface worktrees and their upstream datasets must remain at the paths in their configs.

## Aggregation check

Use the original 32 subsets and fixed 2,298 nonmember images. IF uses gamma 0.03 and seeds 42, 43, 44. Truth uses either those three seeds or all eight seeds 42 to 49. Targets are `1 - p_y` and CE. Both sides average seeds before comparing subsets.

- Curve: fix the image support to columns nonconstant in IF and both truth panels. For k = 1 use every valid image exactly. For k = 3, 10, 30, 100, 300, 1000 draw 500 groups without replacement within each group. For k = all use the full valid set. Reuse groups across truth panels. Quantiles describe variation across image groups, not a confidence interval over subsets.
- Components: on that same support, split IF and truth separately into per-subset OCT class means and image residuals. Report class-mean correlations and mean per-image residual correlations. Raw and residual comparisons also share the same defined columns.
- Variance: first center each image over subsets. Project each seed's truth into class means c_s and residuals u_s. Estimate noise_c = mean Var_s(c_s) and noise_u = mean Var_s(u_s). Stable energies are mean(c_bar^2) - noise_c/8 and mean(u_bar^2) - noise_u/8. Estimates remain signed. Model-based residual reliability for m seeds is signal_u/(signal_u + noise_u/m), assuming additive independent seed errors. Images may be correlated. Also report actual noise of the image mean and the value implied by independent images.
- Amplitude: split valid images into quartiles of truth SD over subsets. Report A and B within each quartile and B weighted by amplitude. `noise_cross_image_corr` in the variance table is the mean off-diagonal seed noise covariance divided by the mean noise variance.
- Truth repeatability: 35 disjoint 4-vs-4 splits of eight seeds, and three 1-vs-1 pairs among seeds 42 to 44. Compute raw/residual rank correlations on the same valid images within each split. These empirical correlations are separate from model-based reliability estimates.

`agg_components.csv` retains all-image reference correlations. With eight-seed truth these should reproduce 0.537 for `1 - p_y` and 0.405 for CE. The matched-support curve endpoint can differ.

Inputs include all v3 full/subset `interface.npz` files and the interface run's `solve/seed42/interface.npz`, `seed43/interface.npz`, `seed44/interface.npz`. CPU reservation is 2 hours, with no new training.

Outputs: `agg/agg_curve.csv`, `agg_curve.png`, `agg_components.csv`, `agg_amplitude.csv`, `agg_variance.csv`, `agg_truth_reliability.csv`.

## New subsets

| Item | Fixed setting |
| --- | --- |
| Design seed | 20261119 |
| Training pool | 2,045 images, class counts 902 / 265 / 204 / 674 |
| Random subsets | 64, each keeps 1,022 and deletes 1,023 |
| Stratified subsets | 32, each deletes CNV 451, DME 133, DRUSEN 102, NORMAL 337 |
| Overlap rule | Exclude exact duplicates of the old 32 masks and new masks |
| Stage 1 | Seeds 42, 43, 44, 288 CNNs, original v3 recipe, 140 epochs, raw endpoint |
| Stage 2 | Original v6 fixed table and target queries, classes DME and DRUSEN, attack seeds 5101 to 5106 |
| Attack halves | A = 5101 to 5103, B = 5104 to 5106 |
| Stage 2 truth | Retrain the attack after replacing all shadow-3 probabilities, subtract the paired baseline query CE |

The masks change which images train the CNN. Attack membership labels and query rows stay fixed, as in the v6 value-pathway experiment. Stage 1 initialization and filtered epoch order follow v3. Within each Stage 1 seed, attack baseline and subset conditions use the same attack seed.

Stage 1 uses 36 array tasks, 8 CNNs each, at most 12 concurrent A40 tasks. Prior v3 cells took about 112 seconds, suggesting about 9 GPU-hours for 288 CNNs. Attack truth uses three A100 tasks with per-subset checkpoints. Each reserves 3 hours. The earlier approximately 50-minute estimate per task implies about 2.5 GPU-hours, not a measured timing for this run.

### Scores and comparisons

- `rt_deleted`: sum of v dot Delta p_RT over deleted rows. This uses retrained CNN outputs and is a diagnostic score. It is the deleted retraining term, not the complete Row 3.
- `row2`: sum of v dot Delta p_RT over every interface row.
- `row1_gamma*`: cached IF score, `((N/K) mask - 1) dot tau`, for the combined target and every stored gamma. Half A uses v5 tau. Half B uses `2*tau_v6 - tau_A`. The primary gamma is 0.03. All six stored gammas are reported without selecting the best on these subsets. Per-class Row 1 scores are not available in this cache.
- `count`: deleted target-class count. For the combined target it is DME plus DRUSEN count.

For every scheme compute A-score versus B-truth and B-score versus A-truth separately, then average the statistics. Inner products are computed within each Stage 1 seed before averaging.

| Scheme | Stage 1 seeds for score and truth |
| --- | --- |
| `attack_split` | Shared mean of 42, 43, 44, primary comparison |
| `stage1_shared1` | Same single seed, averaged over the three seeds |
| `stage1_split1` | Different single seeds, averaged over all six ordered pairs |

The single-seed schemes match the amount of seed averaging, so their difference measures seed sharing. `truth` rows report the corresponding truth agreement.

Random subsets report Spearman, rank-partial correlation given target count, and paired differences from `rt_deleted`. The combined target additionally controls DME and DRUSEN counts separately. Stratified subsets report Spearman and pairwise concordance, excluding tied pairs. Confidence intervals resample subsets jointly 10,000 times, conditional on the trained seeds.

DME and DRUSEN are the primary targets. Combined results provide continuity with the old experiment. The old combined Row 3 `attack_split` value was 0.659274. The new `rt_deleted` score has a narrower definition, so compare with the corresponding old deleted term as well.

Output: `new/new_subsets.csv`. GPU intermediates are in `new/stage1` and `new/truth`.

## Download the report files

On Delta after completion:

```bash
tar -C "$out" -czf "$out/results.tar.gz" agg new/new_subsets.csv jobs.tsv logs
```

On your local computer, using the printed output path:

```bash
scp yli103@login.delta.ncsa.illinois.edu:/u/yli103/oct2-pathway2-runs/A/REPLACE_WITH_PRINTED_OUT/results.tar.gz ~/Downloads/
```
