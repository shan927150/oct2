"""Compare four first-stage softmax predictions against the same warm refits.

Run after newton_step.py, using the existing oct_simple_if package.
    python3 newton_compare.py PACKAGE OUT lr_r16 groups_r16

For each stage, the files go under OUT/STAGE_newton/report.
    four_way.csv       pooled accuracy, A, B, and SD of group sums
    paired_change.csv  second minus first, using the same resampled deletions
    sum_parts.csv      SD and Pearson correlation of the two parts of each sum

The intervals condition on this panel and model. LOO draws are stratified by
deleted class. Groups use the original balanced masks as resampling units.
"""
from pathlib import Path
import json
import sys

import numpy as np

pkg, root, *stages = sys.argv[1:]
sys.path.insert(0, str(Path(pkg).resolve()))
import analyze as az

CONTRASTS = (
    ('IF_linear', 'Newton_linear'),
    ('IF_forward', 'Newton_forward'),
    ('IF_linear', 'IF_forward'),
    ('Newton_linear', 'Newton_forward'),
)


def compare(stage):
    src = Path(root) / stage
    dest = Path(root) / (stage + '_newton')
    report = dest / 'report'
    report.mkdir(exist_ok=True)
    metrics, changes, parts = [], [], []
    for path in sorted(src.glob('r*_w0_l*/effects.npz')):
        info = json.loads((path.parent / 'info.json').read_text())
        with np.load(path) as a, np.load(dest / path.parent.name / path.name) as b:
            assert np.array_equal(a['masks'], b['masks']) and np.array_equal(a['idx'], b['idx'])
            frac, masks, y, valid = a['frac'], a['masks'], a['y'], a['valid'][0]
            arrays = dict(RT=a['actual'], IF_linear=a['pred'], IF_forward=a['plug'],
                          Newton_linear=b['pred'], Newton_forward=b['plug'])
        for f in np.unique(frac[valid]):
            keep = (frac == f) & valid
            mask = masks[keep]
            loo = f == 0
            cells = az.groups(mask, loo)
            labels = y[mask.argmax(1)] if loo else np.zeros(len(mask))
            draw = az.draws(labels, np.random.default_rng(0), 1000)
            splits = {'member': ('member_self', 'member_other') if loo else
                      ('member_deleted', 'member_retained'), 'mixed': ('member', 'nonmember')}
            for t, target in enumerate(az.TARGETS):
                key = dict(res=info['res'], lam=info['lam'], target=target,
                           fraction='LOO' if loo else f, deleted=int(mask[0].sum()),
                           valid_deletions=len(mask), total_deletions=int((frac == f).sum()))
                values = {name: arr[t, keep] for name, arr in arrays.items()}
                truth = values['RT']
                sums = {name: {g: (p * c).sum(1) for g, c in cells.items()}
                        for name, p in values.items()}
                for name, scores in sums.items():
                    for group, (left, right) in splits.items():
                        x, z = scores[left], scores[right]
                        parts.append(dict(**key, method=name, group=group, left=left, right=right,
                                          sd_left=x.std(), sd_right=z.std(), sd_sum=scores[group].std(),
                                          pearson_parts=float(az.corr(x, z))))
                for group, c in cells.items():
                    ref = sums['RT'][group]
                    energy = (truth**2 * c).sum(1)
                    boot_energy = energy[draw].sum(1)
                    results = {}
                    for name, pred in values.items():
                        if name == 'RT':
                            continue
                        s = sums[name][group]
                        err = ((pred - truth)**2 * c).sum(1)
                        b = az.per_image(pred, truth, c)
                        ok = np.isfinite(b)
                        row = dict(**key, group=group, method=name,
                                   **az.agreement(pred[c], truth[c]),
                                   A=float(az.rho(s, ref)), B=b[ok].mean() if ok.any() else '',
                                   valid_B=int(ok.sum()), sd_sum_pred=s.std(), sd_sum_rt=ref.std())
                        metrics.append(row)
                        boot = dict(A=az.rho(s[draw], ref[draw]),
                                    rel_l2=np.sqrt(az.divide(err[draw].sum(1), boot_energy)))
                        results[name] = row, boot
                    for first, second in CONTRASTS:
                        old, bo = results[first]
                        new, bn = results[second]
                        change = dict(**key, group=group, first=first, second=second)
                        for stat in ('A', 'rel_l2'):
                            col = 'delta_' + stat
                            change[col] = new[stat] - old[stat]
                            change[col + '_low'], change[col + '_high'] = az.ci(bn[stat] - bo[stat])
                        changes.append(change)
    if not metrics:
        raise SystemExit(f'No valid softmax results in {src}')
    for filename, rows in [('four_way.csv', metrics), ('paired_change.csv', changes),
                           ('sum_parts.csv', parts)]:
        az.write(report / filename, rows)
        print(report / filename, len(rows), 'rows')


for stage in stages:
    compare(stage)
