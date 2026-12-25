# Stage 1 OCT influence functions and leave-one-out retraining

How accurately does a raw influence function predict what changes after removing one training image? Compare members and nonmembers on the same deletions. Evaluate a member's own removal separately.

## Run order on Delta

Run from the repository root. The default input is the pool from job 25623207, commit `d447ffa`. Set `SPLIT` to use another directory with `manifest.csv` and `images_uint8.npy`.

### 1. Choose the resolution on CPU

```bash
out=/u/yli103/oct2-pathway2-runs/A/simple_if_l2
job=$(bash experiments/oct_simple_if/submit.sh screen "$out")
git rev-parse HEAD > "$out/commit.txt"
echo "$job"
sacct -j "$job" -X -o JobID,State,ExitCode,Elapsed
```

After completion, read `$out/screen.csv` and `$out/logs/screen-$job.out`. Check `converged`, `acc_val` and `ce_val`. The balanced four-class chance accuracy is 25%. Prefer the lowest resolution with clear validation performance above chance. At the selected resolution, record the converged penalty with lowest validation CE as a reference before inspecting LOO results. Run all five penalties on the same panel and report every result. `loss_auc_train_val` measures how well negative CE separates the 400 training images from the 100 validation images. It describes membership separability. L2 also changes the Hessian and the size of the deletion effect.

- Sample from all four classes of the 39,988-image pool. Exclude hashes with conflicting labels. Match IDs to class slots, use one image per ID, then randomly assign roles within class. A numeric ID can fill only one slot in the whole sample.
- The default is 125 members and 125 nonmembers per class. The log gives the maximum feasible count after exclusions. To use a smaller sample, set `PER_CLASS` for `screen` and use a fresh output directory.
- Save the sample indices and validation split in `panel.npz`. All subsequent stages reuse this file. Data, initialization and mask seeds default to 0.
- Fit softmax regression on 400 member images and validate on 100 other members. Each class contributes 100 and 25. Fit 16, 28 and 32 pixel square inputs at λ in {1, 0.1, 0.01, 0.001, 0.0001}. Use the training subset for pixel statistics. The 500 nonmembers are held for the final comparison.

### 2. Run one-image deletions on CPU

The following command illustrates 16 × 16 with all five penalties. Add λ values at the end to run only those.

```bash
bash experiments/oct_simple_if/submit.sh lr "$out" 16
```

Refit on all 500 members, then refit once per removed member. Evaluate all 1,000 images in every fit. Group membership refers to the full training set. Fix the resolution, penalty and full-training pixel statistics during deletion. This measures the effect of changing the training weights with preprocessing held fixed.

The launcher prints the job IDs and the output path. A CPU analysis job runs after the fits end. The first run writes to `$out/lr_r16`, with `jobs.txt` and `report/`. Repeat submissions use `lr_r16_2`, `lr_r16_3` and so on, keeping each report tied to one submission. Missing penalties are listed in the report log under `$out/logs`.

### 3. Optional follow-ups

Change one factor at a time. These commands use the same example values.

```bash
bash experiments/oct_simple_if/submit.sh mlp "$out" 16 0.1
bash experiments/oct_simple_if/submit.sh groups "$out" 16 0.1
```

- `mlp` uses one GPU and 32 tanh units. Compare warm refits to refits from the original initialization. The Hessian is dense and memory grows quadratically with parameter count. Start at the lowest selected resolution.
- `groups` keeps softmax regression and draws 200 balanced subsets per requested fraction. With 125 members per class the actual counts are 24, 100 and 248, giving 4.8%, 20% and 49.6%. `requested` and `fraction` record both values.
- Neither command trains an attack model. `loss_attack_auc` is a descriptive AUC using negative CE as a membership score.

## Objective and predicted change

Let $n$ be the original training size. Weight $w_i$ is 1 for retained images and 0 for removed images. Penalize every parameter, including biases. With $\lambda>0$ softmax regression has a unique minimizer.

$$
F_w(\theta)=\frac{1}{n}\sum_i w_i\,\ell_i(\theta)+\frac{\lambda}{2}\|\theta\|_2^2,
\qquad \ell_i=-\log p_\theta(y_i\mid x_i).
$$

Use $H=\nabla^2 F_{\mathbf 1}(\hat\theta)$ at the full solution. For removed set $D$ and query loss $f_z$,

$$
\widehat{\Delta\theta}_D=\frac{1}{n}H^{-1}\sum_{i\in D}\nabla\ell_i(\hat\theta),
\qquad
\widehat{\Delta f}_z=\nabla f_z(\hat\theta)^\top\widehat{\Delta\theta}_D.
$$

The sign is positive because deletion reduces a point's weight. The L2 term enters the Hessian once. The individual gradients contain only CE. Actual change is the refitted value minus the full value. The fixed $n$ objective is equivalent to a mean over the retained images with penalty $n\lambda/(n-|D|)$. This matters especially for group deletions.

Fits use float64 and full batches. The optimizer targets gradient norm $10^{-10}$. A reference fit must have finite gradient norm at most $10^{-8}$. A failed full fit skips that penalty. A failed deletion is counted in `fit.csv` and excluded from the plots, scores and intervals for that initialization. `valid_deletions` and `total_deletions` show the coverage. Compare warm and scratch on that basis. Failed downweighting fits are counted separately in `step_not_converged`. `IF` uses the full Hessian without damping or output rescaling. `IF_theta` evaluates the model at $\hat\theta+\widehat{\Delta\theta}_D$ to inspect the effect of linearizing the output. Use `IF` for the main results.

## How to read the results

1. **Check the derivative.** `report/fit.csv` gives the maximum refit gradient norm and relative errors for 1% and 0.1% downweighting on up to 20 images. Each comparison uses the measured change divided by the decrease in weight. `small_steps.csv` gives individual results. Decreasing error at smaller steps supports the local derivative calculation. A full deletion is a larger perturbation.
2. **Check agreement with the identity line.** In `fig_scatter_*` the horizontal axis is the measured change $a$ and the vertical axis is the predicted change $p$. Each plot shows up to 20,000 cells. `metrics.csv` uses all eligible cells. Look for small `rel_l2` $=\|p-a\|_2/\|a\|_2$ and `rmse`, and values near 1 for `ratio` $=\|p\|_2/\|a\|_2$ and `slope0` $=a^\top p/(a^\top a)$. Correlation measures association and can stay high under a large scale error.
3. **Compare membership.** In `paired.csv`, read `prediction=IF`, `truth=warm`. Pair each member with one same-class nonmember. Both see the same converged deletions, excluding the member's own deletion (499 if all converge). Positive `delta_rel_l2` means higher relative error for members. Negative `delta_B` means weaker member ranking. Check `member_self` separately in `metrics.csv`. Each image has one self-deletion, so use the available diagonal observations for a cross-image comparison. Per-image B is undefined there.
4. **Check confidence.** `by_p.csv` groups queries by their full-model true-class probability $p_0$. Compare amplitudes and errors in bins containing both groups. For a fixed query, $\Delta(1-p)=p_0(1-e^{-\Delta\mathrm{CE}})$ and $\widehat{\Delta(1-p)}=p_0\widehat{\Delta\mathrm{CE}}$ for raw IF. Both mappings preserve ordering in exact arithmetic. Thus B agrees between targets up to numerical ties. Pooled and group-sum scores can differ.

A is Spearman over deletions after summing eligible query changes for each deletion. B averages per-query Spearman over at least ten eligible deletions with nonconstant rankings. Pooled Pearson and Spearman use individual cells. The 95% bootstrap intervals use 1,000 draws. A resamples deletion cases, B resamples queries and paired differences resample query pairs within class. These intervals describe variation conditional on the selected panel and fitted models. `effects.npz` stores changes as [target, deletion, query] and `info.json` records the configuration.

Run `python3 experiments/oct_simple_if/test_solver.py` for synthetic checks of ID selection, Hessians, downweighting, deletion, rankings and error metrics.
