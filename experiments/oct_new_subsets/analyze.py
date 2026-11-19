"""Rows 1-2, the deleted-row retrained term and the class count on the new subsets.

Row 1 (combined target, every stored gamma) = ((N / K_j) m_j - 1) . tau. Attack half A uses the v5 r1 tau
(5101-5103), half B uses 2 tau_v6 - tau_A. Row 2 = sum_r v . dp_RT. rt_deleted = sum over deleted rows of
v . dp_RT for every target (per-row IF on the new masks is not stored, so the full Row 3 is not available;
on the old 32 subsets rt_deleted and Row 3 give 0.7298 for the combined target).
random set: rho, rt_deleted minus each method, rank-partial given the count. stratified set: rho,
rt_deleted minus each method, pairwise concordance (counts equal by design). Directions: attack halves
A->B and B->A, Stage-1 seeds 42-44 for scores and truth.
"""
from pathlib import Path

import numpy as np

import common as C


def adjoints(runs, s):
    with np.load(runs / C.RUN['v6'] / f'base/seed{s}/v.npz') as z:
        ks = [list(z['attack_seeds']).index(k) for k in C.ATTACK]
        cs = [list(z['classes']).index(c) for c in C.CLASSES]
        gi = list(z['attack_gammas']).index(C.GAMMA_A)
        return z['v'][ks][:, cs, gi]                                   # [K, class, R, 4]


def concordance(x, y):
    sx = np.sign(x[..., :, None] - x[..., None, :])
    sy = np.sign(y[..., :, None] - y[..., None, :])
    iu = np.triu_indices(x.shape[-1], 1)
    p = (sx * sy)[..., iu[0], iu[1]]
    return (p > 0).sum(-1) / (p != 0).sum(-1)


def main():
    p = C.parser(__doc__)
    p.add_argument('--masks', required=True)
    p.add_argument('--stage1', type=Path, required=True)
    p.add_argument('--truth', type=Path, required=True)
    a = p.parse_args()
    images = C.Images(a.runs)
    z = np.load(a.masks)
    Mn, kind = z['masks'], z['kind'].astype(str)
    J, N = Mn.shape
    R = len(images.y)
    D = np.pad(~Mn, ((0, 0), (0, R - N)))
    W = C.weights(a.runs / C.RUN['v6'])
    gammas = C.read(a.runs / C.RUN['interface'] / 'config.json')['gammas']
    coef = N / Mn.sum(1)[:, None] * Mn - 1
    half = np.isin(C.ATTACK, C.A)
    shape = (len(C.PANEL), len(C.ATTACK), J, len(C.CLASSES))
    rows = {k: np.zeros(shape) for k in ('row2', 'rt_deleted')}
    row1 = {}
    T = np.zeros(shape)
    for si, s in enumerate(C.PANEL):
        dp = np.stack([np.load(a.stage1 / f's{j:03d}_seed{s}.npz')['raw'] for j in range(J)]) - images.load(s)
        V = adjoints(a.runs, s)
        rows['row2'][si] = np.einsum('jrc,kbrc->kjb', dp, V, optimize=True)
        rows['rt_deleted'][si] = np.einsum('jrc,kbrc->kjb', dp * D[..., None], V, optimize=True)
        with np.load(a.runs / C.RUN['v6'] / f'score/seed{s}/scores.npz') as z6, \
                np.load(a.runs / C.RUN['v5'] / f'score/seed{s}/scores.npz') as z5:
            for g in gammas:
                if f'full_tau_gamma{g:g}' in z6.files and f'tau_gamma{g:g}' in z5.files:
                    tA, t6 = z5[f'tau_gamma{g:g}'], z6[f'full_tau_gamma{g:g}']
                    r = row1.setdefault(f'row1_gamma{g:g}', np.zeros(shape[:3]))
                    r[si, half], r[si, ~half] = coef @ tA, coef @ (2 * t6 - tA)
        with np.load(a.truth / f'truth_seed{s}.npz') as t:
            T[si] = (t['J10'] - t['J00'][..., None]).transpose(1, 2, 0)
    counts = np.column_stack([(~Mn[:, images.y[:N] == c]).sum(1) for c in C.CLASSES])
    results = []
    for name, w in W.items():
        x_all = {m: v @ w for m, v in rows.items()}
        if name == 'combined':
            x_all.update(row1)
        F = T @ w
        for set_name in ('random', 'stratified'):
            sel = np.flatnonzero(kind == set_name)
            ix = C.draws(len(sel), a.boots)
            count = counts[sel][:, w != 0].sum(1)
            comp = C.Comparison(ix, [count])
            parts = []
            for ka, kb in ((C.A, C.B), (C.B, C.A)):
                y = C.average(F, C.PANEL, kb)[sel]
                x = {m: C.average(v, C.PANEL, ka)[sel] for m, v in x_all.items()}
                if set_name == 'random':
                    x['count'] = count
                out = {(m, 'rho'): comp.corr(v, y) for m, v in x.items()}
                for m, v in x.items():
                    if m != 'rt_deleted':
                        out[m, 'rt_deleted_minus'] = out['rt_deleted', 'rho'] - out[m, 'rho']
                    if set_name == 'random' and m != 'count':
                        out[m, 'partial_count'] = comp.corr(v, y, True)
                    if set_name == 'stratified':
                        out[m, 'concordance'] = concordance(v[ix], y[ix])
                parts.append(out)
            for (m, metric) in parts[0]:
                v = np.mean([pt[m, metric] for pt in parts], 0)
                results.append(dict(target=name, set=set_name, method=m, metric=metric, **C.ci(v)))
    C.write(a.dest / 'new_subsets.csv', results)


if __name__ == '__main__':
    main()
