# Report figures

Figures for Experiments 1 to 4 of the progress report, drawn on Delta from the archived outputs. Each figure is saved as PDF (vector) and PNG (300 dpi) together with a CSV of the exact values it plots.

```bash
out=/u/yli103/oct2-pathway2-runs/A/report_figures
bash experiments/oct_report_figures/submit.sh "$out"
git rev-parse HEAD > "$out/commit.txt"
```

| Figure | Source | Content |
| --- | --- | --- |
| fig1_stage1_groups | stage1_member_mixed/stage1_member_mixed.csv | (a) A with 95% CI by row group for 1 − p(y) and CE, RT8. (b) attack-weighted A, RT3 and RT8. (c) SD over subsets of the group score, IF over RT, log scale |
| fig2_rescaling | archives (v3 cells, interface IF, v6 adjoints and two-stage truth) | Spearman with ΔJ as the IF deleted term is scaled by a_D, with Row 2, Row 3, SD-matched scales and the best fixed scales over a 141 × 141 log grid of (a_D, a_R). Row values are printed in the log and saved in fig2_rescaling_summary.csv |
| fig3_e2_estimators | e2_new_subsets/e2_new_subsets.csv | stratified concordance with ΔJ, shared seed and split seeds with 95% CI, ΔJ against itself across seeds as a band |
| fig4_additivity | e2_additivity/additivity.csv | (a, b) relative error at the vector, weighted and subset layers. (c) variance shares of rt_deleted. (d) Spearman with ΔJ and residual repeatability, split seeds, 95% CI |

Fig. 2 reuses `load` and `groups` from `../oct_stage1_member_mixed_check/stage1_member_mixed.py`. Its combined Row 1, Row 2 and Row 3 reproduce 0.262, 0.588 and 0.730.

Style: 6.75 in full width, 7 to 9 pt sans-serif, Okabe-Ito colours, no top or right spines, panel letters a to d.
