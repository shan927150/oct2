"""Task 2: Stage-1 IF against retraining on the v3-style group targets (CE and 1 - p_y), all three row groups.

v3_matched: the stored v3 IF (gamma 0.03) for the nonmember mean, as a pipeline check.
Interface IF per row (gamma 0.03), evaluated as
  aggregate             per-subset group mean, Spearman over the 32 subsets
  class_k               group mean over rows of class k only
  fixed_class_mix       class means combined with fixed class weights (removes composition changes)
  partial_class_counts  aggregate, rank-partial given the group's class counts (deleted / retained)
  per_row               Spearman over the subsets in which the row is in the group, averaged over rows
Truth uses Stage-1 seeds 42-44 or all eight.
"""
import numpy as np

import common as C


def change(images, seed, key):
    """Full minus subset value of the true-class entry: CE change for log_raw, (1 - p_y) change for raw."""
    r = np.arange(len(images.y))
    base = images.load(seed, key=key)[r, images.y]
    return base - np.stack([images.load(seed, j, key)[r, images.y] for j in range(len(images.M))])


def group_mean(x, m):
    return (x * m).sum(1) / m.sum(1)


def main():
    a = C.parser(__doc__).parse_args()
    images = C.Images(a.runs)
    J, N = images.M.shape
    y, R = images.y, len(images.y)
    ix = C.draws(J, a.boots)
    comp = C.Comparison(ix)
    coef = N / images.M.sum(1)[:, None] * images.M - 1
    v3, pred = {'ce': [], 'one_minus_py': []}, {'ce': [], 'one_minus_py': []}
    for s in C.PANEL:
        for name, folder in (('ce', 'ce'), ('one_minus_py', 'oneminusp')):
            with np.load(images.root / f'score/seed{s}_{folder}/scores.npz') as z:
                v3[name].append(coef @ z['tau_gamma0.03'])
        dp, ce = C.interface_tangent(a.runs, images, s)
        pred['ce'].append(ce)
        pred['one_minus_py'].append(-dp[:, np.arange(R), y])
    truth = {s: {'ce': change(images, s, 'log_raw'), 'one_minus_py': change(images, s, 'raw')} for s in C.SEEDS}
    deleted = np.pad(~images.M, ((0, 0), (0, R - N)))
    retained = np.pad(images.M, ((0, 0), (0, R - N)))
    groups = {'nonmember': ~(deleted | retained), 'deleted': deleted, 'retained': retained}
    rows = []
    for name in pred:
        P = np.mean(pred[name], 0)
        for panel in (C.PANEL, C.SEEDS):
            T = np.mean([truth[s][name] for s in panel], 0)
            key = dict(target=name, truth_seeds=len(panel))
            rows.append(dict(key, group='nonmember', evaluation='v3_matched',
                             **C.ci(comp.corr(np.mean(v3[name], 0), T[:, N:].mean(1)))))
            for g, m in groups.items():
                ref = y[N:] if g == 'nonmember' else y[:N]
                w = np.bincount(ref, minlength=4) / len(ref)
                agg = group_mean(P, m), group_mean(T, m)
                rows.append(dict(key, group=g, evaluation='aggregate', **C.ci(comp.corr(*agg))))
                cls_means = [(group_mean(P, m & (y == c)), group_mean(T, m & (y == c))) for c in range(4)]
                for c, pair in enumerate(cls_means):
                    rows.append(dict(key, group=g, evaluation=f'class_{c}', **C.ci(comp.corr(*pair))))
                mix = [sum(w[c] * cls_means[c][i] for c in range(4)) for i in (0, 1)]
                rows.append(dict(key, group=g, evaluation='fixed_class_mix', **C.ci(comp.corr(*mix))))
                if g != 'nonmember':
                    adj = C.Comparison(ix, [(m & (y == c)).sum(1) for c in range(3)])
                    rows.append(dict(key, group=g, evaluation='partial_class_counts', **C.ci(adj.corr(*agg, True))))
                vals = []
                for i in np.flatnonzero(m.any(0)):
                    js = m[:, i]
                    if js.sum() >= 5 and np.ptp(P[js, i]) > 0 and np.ptp(T[js, i]) > 0:
                        vals.append(C.rho(P[js, i], T[js, i]))
                rows.append(dict(key, group=g, evaluation='per_row', value=np.mean(vals), rows=len(vals)))
    C.write(a.dest / 'stage1_groups.csv', rows)


if __name__ == '__main__':
    main()
