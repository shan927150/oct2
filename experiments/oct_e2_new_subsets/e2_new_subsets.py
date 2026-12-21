"""E2 on the 96 new subsets: estimate the deleted-row change without retraining on the scored subset.

Estimates of dp for a deleted training image i (4-vector), fitted on the 32 old subsets (v3 cells, Stage-1
seeds 45-49, deleted cells only). The new masks exclude the old ones, so no scored subset is used to fit:
  class_mean      mean over deleted cells of the same class
  class_margin    mean over the same class x full-model margin quartile
  image_history   the same image's mean over old subsets, shrunk to class_margin with 4 pseudo subsets
Bridge score of subset j, Stage-1 seed s, attack seed k, class c: sum_{i deleted in j} v_{s,k,c,i} . q_i.
rt_deleted uses the retrained new-subset change dp_RT instead of q (the deleted term of Row 3).
count is the number of deleted images of the target classes.

References: two_stage = J10 - J00 of the new-subset attack retraining (attack halves crossed); rt_deleted, the
retrained deleted term itself, to measure estimation accuracy (all six attack seeds, no attack retraining).
Schemes: attack_split (shared mean of seeds 42-44, called shared_mean3 for the all-six reference),
stage1_shared1, stage1_split1. Random subsets report Spearman and rank-partial given the count;
stratified subsets (equal per-class counts) report Spearman and pairwise concordance.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

V3 = 'image_lds_v3_reviewed_20261010T033831362446826Z'
V6 = 'cross_stage_lds_v6_20261015T214005434943087Z'
NSUB = 'oct1119_20261119T222837Z_BIFpwk'
PANEL = (42, 43, 44)
FIT = (45, 46, 47, 48, 49)
ATTACK = tuple(range(5101, 5107))
A, B = ATTACK[:3], ATTACK[3:]
CLASSES = (1, 2)
GAMMA_A = .3
PSEUDO = 4
SEED = 20261119
SCHEMES = {
    'attack_split': [(PANEL, PANEL)],
    'stage1_shared1': [((s,), (s,)) for s in PANEL],
    'stage1_split1': [((s,), (t,)) for s in PANEL for t in PANEL if s != t],
}
METHODS = ('class_mean', 'class_margin', 'image_history', 'rt_deleted')


def cell(root, seed, j=None, key='raw'):
    name = 'full' if j is None else f'img32_s{j:03d}'
    with np.load(root / f'cells/{name}_seed{seed}/interface.npz') as z:
        return z[key]


def margin(logp, y):
    other = logp.copy()
    other[np.arange(len(y)), y] = -np.inf
    return logp[np.arange(len(y)), y] - other.max(1)


def fit_estimates(root, keep_old, y):
    """Per application seed s: {method: [N, 4]} estimate of each training image's deleted-row change."""
    N = len(y)
    D = ~keep_old
    full = {s: cell(root, s)[:N] for s in FIT + PANEL}
    marg = {s: margin(cell(root, s, key='log_raw')[:N], y) for s in FIT + PANEL}
    bins = {s: np.empty(N, int) for s in FIT + PANEL}
    for c in range(4):
        sel = y == c
        edges = np.quantile(np.concatenate([marg[s][sel] for s in FIT]), [.25, .5, .75])
        for s in bins:
            bins[s][sel] = 4 * c + np.searchsorted(edges, marg[s][sel], side='right')
    jj, ii = np.nonzero(D)
    cells, rows, cbins = [], [], []
    for s in FIT:
        delta = np.stack([cell(root, s, j)[:N] for j in range(len(D))]) - full[s]
        cells.append(delta[jj, ii])
        rows.append(ii)
        cbins.append(bins[s][ii])
    cells, rows, cbins = map(np.concatenate, (cells, rows, cbins))

    def mean_by(g, n):
        out = np.zeros((n, 4))
        np.add.at(out, g, cells)
        return out / np.maximum(np.bincount(g, minlength=n), 1)[:, None]

    cls, binm = mean_by(y[rows], 4), mean_by(cbins, 16)
    image_sum = np.zeros((N, 4))
    np.add.at(image_sum, rows, cells)
    image_sum /= len(FIT)
    n = D.sum(0)[:, None]
    out = {}
    for s in PANEL:
        prior = binm[bins[s]]
        out[s] = dict(class_mean=cls[y], class_margin=prior,
                      image_history=(image_sum + PSEUDO * prior) / (n + PSEUDO))
    return out


def adjoints(runs, s, N):
    """[K, class, N, 4] attack sensitivities of the training rows."""
    with np.load(runs / V6 / f'base/seed{s}/v.npz') as z:
        ks = [list(z['attack_seeds']).index(k) for k in ATTACK]
        cs = [list(z['classes']).index(c) for c in CLASSES]
        gi = list(z['attack_gammas']).index(GAMMA_A)
        return z['v'][np.array(ks)[:, None], cs, gi][..., :N, :]


def average(x, stage, attack):
    return x[np.ix_([PANEL.index(s) for s in stage], [ATTACK.index(k) for k in attack])].mean((0, 1))


def unit(x):
    x = x - x.mean(-1, keepdims=True)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.full_like(x, np.nan), where=n > 1e-12)


class Comparison:
    """Spearman and rank-partial Spearman on joint subset draws."""
    def __init__(self, ix, controls=()):
        self.ix, self.basis = ix, []
        for c in controls:
            v = self.rank(c)
            for b in self.basis:
                v = v - (v * b).sum(-1, keepdims=True) * b
            self.basis.append(np.nan_to_num(unit(v)))

    def rank(self, x):
        return unit(rankdata(x[self.ix], axis=-1))

    def residual(self, r):
        x = r.copy()
        for b in self.basis:
            x -= (r * b).sum(-1, keepdims=True) * b
        return unit(x)


def concordance(x, y, multiplicity):
    # Pair (i,j) occurs n_i * n_j times in a draw. Both orders count equally. Skip ties.
    p = np.sign(x[:, None] - x) * np.sign(y[:, None] - y)
    num = ((multiplicity @ (p > 0)) * multiplicity).sum(1)
    den = ((multiplicity @ (p != 0)) * multiplicity).sum(1)
    return np.divide(num, den, out=np.full(den.shape, np.nan), where=den > 0)


def ci(v):
    lo, hi = np.nanquantile(v[1:], [.025, .975])
    return dict(value=v[0], lo=lo, hi=hi)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=Path('/u/yli103/oct2-pathway2-runs/A'))
    p.add_argument('--nsub', type=Path, default=None, help='new-subset output root (contains new/)')
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--boots', type=int, default=10000)
    a = p.parse_args()
    nsub = (a.nsub or a.runs / NSUB) / 'new'
    root = a.runs / V3
    keep_old = np.array(json.loads((root / 'designs.json').read_text())['design']['masks'], dtype=bool)
    N = keep_old.shape[1]
    y = cell(root, 42, key='classes')[:N]
    z = np.load(nsub / 'masks.npz')
    Dn, kind = ~z['masks'], z['kind'].astype(str)
    J = len(Dn)

    est = fit_estimates(root, keep_old, y)
    shape = (len(PANEL), len(ATTACK), J, len(CLASSES))
    scores = {m: np.zeros(shape) for m in METHODS}
    T = np.zeros(shape)
    acc = {}
    for si, s in enumerate(PANEL):
        V = adjoints(a.runs, s, N)
        dp = np.stack([np.load(nsub / f'stage1/s{j:03d}_seed{s}.npz')['raw'][:N] for j in range(J)]) - cell(root, s)[:N]
        scores['rt_deleted'][si] = np.einsum('jnd,kcnd->kjc', dp * Dn[..., None], V, optimize=True)
        jj, ii = np.nonzero(Dn)
        for m, q in est[s].items():
            scores[m][si] = np.einsum('jn,kcn->kjc', Dn.astype(float), np.einsum('nd,kcnd->kcn', q, V), optimize=True)
            for c in (0, 1, 2, 3):
                sel = y[ii] == c
                e, r = q[ii[sel]], dp[jj[sel], ii[sel]]
                acc.setdefault((m, c), np.zeros(3))[:] += [((e - r) ** 2).sum(), (r ** 2).sum(), (e ** 2).sum()]
        with np.load(nsub / f'truth/truth_seed{s}.npz') as t:
            T[si] = (t['J10'] - t['J00'][..., None]).transpose(1, 2, 0)
        print(f'Scored Stage-1 seed {s}', flush=True)

    omega = json.loads((a.runs / V6 / 'smoke/frozen.json').read_text())['omega']
    W = {'combined': np.array([omega['1'], omega['2']]), 'DME': np.array([1., 0.]), 'DRUSEN': np.array([0., 1.])}
    counts = np.column_stack([Dn[:, y == c].sum(1) for c in CLASSES])
    results = []
    for name, w in W.items():
        x_all = {m: v @ w for m, v in scores.items()}
        refs = {'two_stage': T @ w, 'rt_deleted': x_all['rt_deleted']}
        for set_name in ('random', 'stratified'):
            sel = np.flatnonzero(kind == set_name)
            ix = np.vstack([np.arange(len(sel)), np.random.default_rng(SEED).integers(len(sel), size=(a.boots, len(sel)))])
            if set_name == 'stratified':
                multiplicity = np.stack([np.bincount(row, minlength=len(sel)) for row in ix]).astype(float)
            count = counts[sel][:, w != 0].sum(1)
            comp = Comparison(ix, [count] if set_name == 'random' else [])
            two = Comparison(ix, counts[sel].T) if name == 'combined' and set_name == 'random' else None
            for ref_name, F in refs.items():
                for scheme, pairs in SCHEMES.items():
                    parts = []
                    for ss, ts in pairs:
                        for ka, kb in ((A, B), (B, A)) if ref_name == 'two_stage' else ((ATTACK, ATTACK),):
                            yv = average(F, ts, kb)[sel]
                            xs = {m: average(v, ss, ka)[sel] for m, v in x_all.items()
                                  if not (ref_name == 'rt_deleted' and m == 'rt_deleted')}
                            if ss != ts or ka != kb:
                                xs['truth'] = average(F, ss, ka)[sel]
                            if set_name == 'random':
                                xs['count'] = count
                            out = {}
                            ry = comp.rank(yv)
                            for m, v in xs.items():
                                rx = comp.rank(v)
                                out[m, 'rho'] = (rx * ry).sum(-1)
                                if set_name == 'random' and m != 'count':
                                    out[m, 'partial_count'] = (comp.residual(rx) * comp.residual(ry)).sum(-1)
                                    if two is not None:
                                        out[m, 'partial_two_counts'] = (two.residual(rx) * two.residual(ry)).sum(-1)
                                if set_name == 'stratified':
                                    out[m, 'concordance'] = concordance(v, yv, multiplicity)
                            # Subtract on the same subset draws before forming the interval.
                            for method, metric in list(out):
                                if method == 'image_history':
                                    prefix = '' if metric == 'rho' else metric + '_'
                                    for base in ('class_mean', 'class_margin'):
                                        out[method, prefix + 'minus_' + base] = out[method, metric] - out[base, metric]
                            if 'rt_deleted' in xs:
                                out['image_history', 'rt_deleted_minus'] = out['rt_deleted', 'rho'] - out['image_history', 'rho']
                            parts.append(out)
                    label = 'shared_mean3' if ref_name == 'rt_deleted' and scheme == 'attack_split' else scheme
                    for m, metric in parts[0]:
                        v = np.mean([pt[m, metric] for pt in parts], 0)
                        results.append(dict(target=name, set=set_name, reference=ref_name, scheme=label,
                                            method=m, metric=metric, **ci(v)))
    vectors = [dict(method=m, image_class=c, rel_l2=np.sqrt(v[0] / v[1]), norm_ratio=np.sqrt(v[2] / v[1]))
               for (m, c), v in acc.items()]

    a.dest.mkdir(parents=True, exist_ok=True)
    for fname, rows in (('e2_new_subsets.csv', results), ('e2_vectors.csv', vectors)):
        with (a.dest / fname).open('w', newline='') as f:
            wr = csv.DictWriter(f, dict.fromkeys(k for r in rows for k in r))
            wr.writeheader()
            wr.writerows(rows)

    print('\nreference two_stage, scheme attack_split. random: rho / partial_count, stratified: rho / concordance')
    for name in W:
        for m in ('count', 'class_mean', 'class_margin', 'image_history', 'rt_deleted', 'truth'):
            line = f'{name:9s} {m:14s}'
            for set_name, metric in (('random', 'partial_count'), ('stratified', 'concordance')):
                got = {r['metric']: r['value'] for r in results if r['target'] == name and r['set'] == set_name
                       and r['reference'] == 'two_stage' and r['scheme'] == 'attack_split' and r['method'] == m}
                if got:
                    extra = f"{got[metric]:+.3f}" if metric in got else '   n/a'
                    line += f"  {set_name} {got['rho']:+.3f} / {extra}"
            print(line)
    print('\nStratified vs two_stage: rt_deleted, image_history concordance, history - class_margin [95% CI]')
    for name in ('DME', 'DRUSEN'):
        for scheme in SCHEMES:
            rows = {(r['method'], r['metric']): r for r in results if r['target'] == name and r['set'] == 'stratified'
                    and r['reference'] == 'two_stage' and r['scheme'] == scheme}
            delta = rows['image_history', 'concordance_minus_class_margin']
            rt = rows['rt_deleted', 'concordance']['value']
            hist = rows['image_history', 'concordance']['value']
            print(f"{name:7s} {scheme:15s} {rt:.3f}  {hist:.3f}  "
                  f"{delta['value']:+.3f} [{delta['lo']:+.3f}, {delta['hi']:+.3f}]")
    print('\nvector relative L2 error on new-subset deleted cells (image class 1 = DME, 2 = DRUSEN)')
    for r in vectors:
        if r['image_class'] in CLASSES:
            print(f"{r['method']:14s} class {r['image_class']}  rel_l2 {r['rel_l2']:.3f}  norm_ratio {r['norm_ratio']:.3f}")
    print(a.dest / 'e2_new_subsets.csv')


if __name__ == '__main__':
    main()
