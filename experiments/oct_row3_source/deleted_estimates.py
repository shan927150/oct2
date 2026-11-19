"""E2: estimate the deleted-row change without retraining on the scored subset, then score the bridge.

Seeds: estimates are fitted on Stage-1 seeds 48-49, scored on 42-44 (each with its own sensitivities),
truth on 45-47 with the other attack half. Subsets are split into 4 folds; a fold's subsets are never used
to fit the estimates applied to them.
Estimates of dp for a deleted training row (4-vector):
  class_mean      mean over deleted cells of the same class
  class_margin    mean over the same class x full-model margin quartile
  image_history   the same image's mean over the training folds, shrunk to class_margin (4 pseudo cells)
  bin_direction   class_margin direction with the bin's mean change norm
  if_direction    IF direction (gamma 0.03) with the bin's mean change norm
The bridge replaces the retrained deleted-row term of Row 3 by the estimate (retained / nonmember rows keep
their IF terms).
"""
from collections import defaultdict

import numpy as np

import common as C
from row3_heldout import compare, mean_dirs

CALIBRATION = (48, 49)
TRUTH = (45, 46, 47)
PSEUDO = 4
METHODS = ('class_mean', 'class_margin', 'image_history', 'bin_direction', 'if_direction')


def margin(logp, y):
    other = logp.copy()
    other[np.arange(len(y)), y] = -np.inf
    return logp[np.arange(len(y)), y] - other.max(1)


def group_sum(groups, size, values):
    total = np.zeros((size,) + values.shape[1:])
    np.add.at(total, groups, values)
    return total


def group_mean(groups, size, values):
    n = np.maximum(np.bincount(groups, minlength=size), 1)
    return group_sum(groups, size, values) / n.reshape((-1,) + (1,) * (values.ndim - 1))


def fit(train, D, delta, y, bins):
    """Class, bin and image means from deleted cells of the training masks, calibration seeds only."""
    jj, ii = np.nonzero(D[train])
    cells = np.concatenate([delta[s][train[jj], ii] for s in CALIBRATION])
    row = np.tile(ii, len(CALIBRATION))
    b = np.concatenate([bins[s][ii] for s in CALIBRATION])
    nb = 4 * 4
    return dict(cls=group_mean(y[row], 4, cells), bin=group_mean(b, nb, cells),
                norm=group_mean(b, nb, np.linalg.norm(cells, axis=1)),
                image_sum=group_sum(row, len(y), cells) / len(CALIBRATION),
                n=D[train].sum(0))


def estimates(m, y, bins, dp_if):
    prior = m['bin'][bins]
    norm = m['norm'][bins][:, None]
    unit_prior = prior / np.maximum(np.linalg.norm(prior, axis=-1, keepdims=True), 1e-12)
    local = np.linalg.norm(dp_if, axis=-1, keepdims=True)
    unit_if = np.where(local > 1e-12, dp_if / np.maximum(local, 1e-12), unit_prior)
    return dict(class_mean=m['cls'][y], class_margin=prior,
                image_history=(m['image_sum'] + PSEUDO * prior) / (m['n'][:, None] + PSEUDO),
                bin_direction=norm * unit_prior, if_direction=norm * unit_if)


def adjoints(runs, s, N):
    """[K, class, N, 4] attack sensitivities of the training rows at gamma_A*."""
    with np.load(runs / C.RUN['v6'] / f'base/seed{s}/v.npz') as z:
        ks = [list(z['attack_seeds']).index(k) for k in C.ATTACK]
        cs = [list(z['classes']).index(c) for c in C.CLASSES]
        gi = list(z['attack_gammas']).index(C.GAMMA_A)
        return z['v'][ks][:, cs, gi, :N]


def contract(d, mask, v):
    """sum over deleted rows of v . d -> [K, J, class]"""
    return np.einsum('jic,kbic->kjb', d * mask[..., None], v, optimize=True)


def main():
    a = C.parser(__doc__).parse_args()
    images = C.Images(a.runs)
    D = ~images.M
    J, N = D.shape
    y = images.y[:N]
    stages = CALIBRATION + C.PANEL
    p0 = {s: images.load(s)[:N] for s in stages}
    marg = {s: margin(images.load(s, key='log_raw')[:N], y) for s in stages}
    bins = {s: np.empty(N, int) for s in stages}
    for c in range(4):
        sel = y == c
        edges = np.quantile(np.concatenate([marg[s][sel] for s in CALIBRATION]), [.25, .5, .75])
        for s in stages:
            bins[s][sel] = 4 * c + np.searchsorted(edges, marg[s][sel], side='right')
    delta = {s: np.stack([images.load(s, j)[:N] for j in range(J)]) - p0[s] for s in stages}
    dp_if = {s: C.interface_tangent(a.runs, images, s)[0][:, :N] for s in C.PANEL}
    V = {s: adjoints(a.runs, s, N) for s in C.PANEL}
    T, ref, W = C.reference(a.runs, J)

    shape = (len(C.PANEL), len(C.ATTACK), J, len(C.CLASSES))
    D_score = defaultdict(lambda: np.zeros(shape))
    acc = defaultdict(lambda: np.zeros(3))
    targets = {'combined': np.isin(y, C.CLASSES), 'DME': y == 1, 'DRUSEN': y == 2}
    folds = np.array_split(np.random.default_rng(C.RNG_SEED).permutation(J), 4)
    for test in folds:
        model = fit(np.setdiff1d(np.arange(J), test), D, delta, y, bins)
        mask = D[test]
        for si, s in enumerate(C.PANEL):
            rt = delta[s][test]
            D_score['oracle_D'][si][:, test] = contract(rt, mask, V[s])
            for m, q in estimates(model, y, bins[s], dp_if[s][test]).items():
                q = np.broadcast_to(q, rt.shape)
                D_score[m][si][:, test] = contract(q, mask, V[s])
                for t, rows in targets.items():
                    jj, ii = np.nonzero(mask & rows[None])
                    e, r = q[jj, ii], rt[jj, ii]
                    acc[m, t] += [((e - r) ** 2).sum(), (r ** 2).sum(), (e ** 2).sum()]
    vectors = [dict(method=m, target=t, rel_l2=np.sqrt(v[0] / v[1]), norm_ratio=np.sqrt(v[2] / v[1]))
               for (m, t), v in acc.items()]

    background = ref['row3'] - D_score['oracle_D']          # IF terms of retained and nonmember rows
    bridge = dict(ref, **{m: D_score[m] + background for m in METHODS})
    counts = images.counts()
    ix = C.draws(J, a.boots)
    results = []
    for name, w in W.items():
        F, count = T @ w, counts[:, w != 0].sum(1)
        one = C.Comparison(ix, [count])
        parts = []
        for ka, kb in ((C.A, C.B), (C.B, C.A)):
            x = {m: C.average(v @ w, C.PANEL, ka) for m, v in bridge.items()}
            x['count'] = count
            out = compare(x, C.average(F, TRUTH, kb), one, None)
            for m in METHODS:
                out[m, 'minus_row1'] = out[m, 'rho'] - out['row1', 'rho']
                out[m, 'minus_count'] = out[m, 'rho'] - out['count', 'rho']
            out['if_direction', 'minus_bin_direction'] = out['if_direction', 'rho'] - out['bin_direction', 'rho']
            parts.append(out)
        for (m, metric), v in mean_dirs(parts).items():
            results.append(dict(target=name, method=m, metric=metric, **C.ci(v)))
    C.write(a.dest / 'deleted_estimates_vectors.csv', vectors)
    C.write(a.dest / 'deleted_estimates_bridge.csv', results)


if __name__ == '__main__':
    main()
