# E2 on 96 new deletion subsets

Does an image's deletion history add information beyond its class and full-model margin? Test DME and DRUSEN separately on the 32 subsets with fixed class counts. Report combined as a secondary target. Use the 64 random subsets for the count-adjusted analysis. These are new masks over the same training images.

## Delta

Run from the committed checkout. This CPU job reads the saved Stage 1 outputs and attack losses. It does no retraining.

```bash
out=/u/yli103/oct2-pathway2-runs/A/e2_new_subsets
bash experiments/oct_e2_new_subsets/submit.sh "$out" && git rev-parse HEAD > "$out/commit.txt"
job=$(cat "$out/job.txt")
squeue -j "$job"
sacct -j "$job" -X -o JobID,State,ExitCode,Elapsed
tail -n 42 "$out/logs/e2-$job.out"
```

The default RUNS directory is /u/yli103/oct2-pathway2-runs/A. The script reads the v3 designs and cells, v6 base adjoints and frozen weights, and oct1119_20261119T222837Z_BIFpwk/new under RUNS. The latter contains masks.npz, stage1/ (288 predictions) and truth/ (three truth_seed*.npz files). For a different new-subset location append `--nsub ROOT` to the submission command, where ROOT contains new/.

## Fit and score

Use deleted training rows of the old 32 masks and Stage 1 seeds 45 through 49. For image i, let n_i count old masks that delete it. Average the four-dimensional change in probabilities over the five seeds for each such mask. Add four times the class_margin prior to the sum of those n_i vectors, then divide by n_i + 4. This gives image_history. class_margin uses class-specific quartiles of the correct log probability minus the largest competing log probability. Fit the cutoffs on the five fit seeds and assign bins using each scoring seed's full model. class_mean uses the training class alone.

For each new mask, sum v_i dot q_i over deleted rows using the same scoring seed for v and q. The rt_deleted method uses the observed retrained change in place of q. It is a reference for the deleted term only. The full Row 3 and a rescaled IF require per-row IF on the new masks, which was not saved.

## Read e2_new_subsets.csv

- reference=two_stage compares scores with attack loss J10 minus J00. Cross attack seeds 5101 to 5103 with 5104 to 5106 in both directions. The attack_split scheme shares the mean over Stage 1 seeds 42 to 44.
- reference=rt_deleted compares scores with the retrained deleted term using all six attack seeds on both sides. The three-seed mean is called shared_mean3. A shared v can increase agreement.
- For both references, stage1_shared1 averages three matched single-seed comparisons. stage1_split1 averages the six ordered distinct-seed comparisons. Average statistics across directions after computing them. The truth method compares reference panels only when they differ.
- Report rho and pairwise concordance excluding ties on stratified masks. Each mask deletes 451 CNV, 133 DME, 102 DRUSEN and 337 NORMAL images. The count is constant. Random masks report rho, partial_count and, for combined, partial_two_counts controlling the two class counts separately.
- For image_history, minus_class_margin and minus_class_mean are paired differences in rho. The other differences include the metric name, e.g. concordance_minus_class_margin. Positive differences favor image_history. rt_deleted_minus is the rho of rt_deleted minus that of image_history against two_stage. Intervals use 10,000 paired bootstrap draws of subsets within each set, conditional on the seeds.
- e2_vectors.csv gives the relative L2 error and estimated-to-observed norm ratio pooled over deleted cells across both sets and scoring seeds, by image class. These unweighted errors and the v-weighted ranking measure different quantities.

## Reproduction checks

Use reference=two_stage and method=rt_deleted. Rounded values from the archived new_subsets.csv follow.

| Target | Random attack_split rho | Stratified attack_split concordance | Stratified stage1_split1 concordance |
| --- | ---: | ---: | ---: |
| DME | 0.844 | 0.766 | 0.636 |
| DRUSEN | 0.558 | 0.670 | 0.624 |
| combined | 0.484 | 0.629 | 0.584 |

## Additivity and error layers

`additivity.py` follows the deleted-row error from the four-vector to the subset score and splits the retrained deleted term into an image-mean part and a residual. Same inputs as E2, CPU only.

```bash
out=/u/yli103/oct2-pathway2-runs/A/e2_additivity
SCRIPT=additivity.py bash experiments/oct_e2_new_subsets/submit.sh "$out"
git rev-parse HEAD > "$out/commit.txt"
```

For scoring seed *s*, reference seed *t*, new mask *j* and deleted image *i*, *d*(*s*, *j*, *i*) is the retrained change and the score sums *v*(*s*, *i*) · *q*(*j*, *i*) over deleted images.

| Method | Source of *q* |
| --- | --- |
| class_margin, image_history | E2 fits on the 32 old masks, seeds 45 to 49 |
| additive_loo | image mean over the other new masks, seed *s* |
| additive_other | image mean over the other new masks, seed *u* ≠ *s*, *t* |
| fixed_other | image mean over the other mask block (random for stratified, stratified for random), seed *u* |
| additive_in | image mean over all 96 masks, seed *s* |
| residual_in, residual_loo | rt_deleted minus additive_in, minus additive_loo |

Seeds. stage1_split1 runs the six permutations (*s*, *t*, *u*) of 42 to 44. stage1_shared1 uses *s* = *t* and averages the two choices of *u*. additive_other and fixed_other are not scored in attack_split.

Output `additivity.csv`, filtered by `kind`.

| kind | Content |
| --- | --- |
| error | per target, block and layer, pooled over seeds. vector sqrt(Σ‖*q* − *d*‖² / Σ‖*d*‖²) over target-class images. weighted, the same on *v* · *q* and *v* · *d* with *v* the attack-seed mean. subset, sqrt(Σ Var_j of the summed error / Σ Var_j of rt_deleted) |
| variance_share | Var(additive_in), Var(residual_in), 2 Cov over Var(rt_deleted), after averaging seeds |
| corr | as in E2, plus `*_minus_history`, `*_minus_class_margin` and `*_rt_minus` paired differences. reference=residual_loo gives the split1 agreement of residual_loo between seeds |
