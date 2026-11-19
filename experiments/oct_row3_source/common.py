"""Readers and paired subset statistics for the 32-mask OCT runs (v3, v5, v6, interface, C query cache)."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

RUN = {
    'v3': 'image_lds_v3_reviewed_20261010T033831362446826Z',
    'v5': 'cross_stage_lds_v5_20261015T022757824069027Z',
    'v6': 'cross_stage_lds_v6_20261015T214005434943087Z',
    'interface': 'interface_lds_v1r1_20261022T230209460267514Z',
    'cache': 'removal_C_query_run_v4',
}
PANEL = (42, 43, 44)
SEEDS = tuple(range(42, 50))
ATTACK = tuple(range(5101, 5107))
A, B = ATTACK[:3], ATTACK[3:]
CLASSES = (1, 2)
GAMMA_A = .3
RNG_SEED = 20261119


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--runs', type=Path, default=Path('/u/yli103/oct2-pathway2-runs/A'))
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--boots', type=int, default=10000)
    return p


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = dict.fromkeys(k for r in rows for k in r)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


class Images:
    """v3 cells: shadow-3 interface rows (first N are training rows), 32 masks."""
    def __init__(self, runs):
        self.root = runs / RUN['v3']
        self.M = np.array(read(self.root / 'designs.json')['design']['masks'], dtype=bool)
        self.N = self.M.shape[1]
        with np.load(self.root / 'cells/full_seed42/interface.npz') as z:
            self.ids, self.y = z['raw_index'], z['classes']

    def load(self, seed, subset=None, key='raw'):
        cell = 'full' if subset is None else f'img32_s{subset:03d}'
        with np.load(self.root / f'cells/{cell}_seed{seed}/interface.npz') as z:
            return z[key]

    def counts(self):
        """Deleted images per subset, columns DME, DRUSEN."""
        return np.column_stack([(~self.M[:, self.y[:self.N] == c]).sum(1) for c in CLASSES])


def cells(run, kind, ks, J):
    """{name: [Stage-1 seed, attack seed, subset, class]} from truth or hybrid result files.
    truth: F = J10 - J00. hybrid: <group> = J_group - J00 and L_<group> = first-order group score."""
    gamma = f'{GAMMA_A:g}'
    out = {}
    for path in (run / kind).glob('*/result.json'):
        obj = read(path)
        s, j = SEEDS.index(obj['cell']['seed']), obj['cell']['subset']
        for r in obj['rows']:
            if r['cls'] not in CLASSES:
                continue
            ix = s, ks.index(r['attack_seed']), j, CLASSES.index(r['cls'])
            if kind == 'truth':
                vals = {'F': r['J10'] - r['J00']}
            else:
                vals = {g: v - r['J00'] for g, v in r['J'].items()}
                vals.update({'L_' + g: v[gamma] for g, v in r['L1_by_group'].items()})
            for k, v in vals.items():
                out.setdefault(k, np.full((len(SEEDS), len(ks), J, len(CLASSES)), np.nan))[ix] = v
    return out


def weights(run):
    w = read(run / 'smoke/frozen.json')['omega']
    return {'combined': np.array([w[str(c)] for c in CLASSES]),
            'DME': np.array([1., 0.]), 'DRUSEN': np.array([0., 1.])}


def reference(runs, J):
    """v6 truth [8, 6, J, 2] and the cached bridge rows 1-3 [3, 6, J, 2] (Stage-1 seeds 42-44).
    Row 3 = retrained change on deleted rows + IF change on retained and nonmember rows."""
    run = runs / RUN['v6']
    T = cells(run, 'truth', ATTACK, J)['F']
    rows = {}
    for s in PANEL:
        with np.load(runs / RUN['cache'] / f'seed{s}.npz') as z:
            for key, field in (('row1', 'if'), ('row2', 'true'), ('row3', 'row3')):
                rows.setdefault(key, []).append(np.stack([z[f'c{c}_score_{field}'].mean(1) for c in CLASSES], -1))
    return T, {k: np.stack(v) for k, v in rows.items()}, weights(run)


def average(x, stage, attack):
    """Mean over the given Stage-1 seeds (axis 0) and attack seeds (axis 1). Axis 0 follows SEEDS; arrays
    holding only the panel use the same positions because PANEL = SEEDS[:3]."""
    return x[np.ix_([SEEDS.index(s) for s in stage], [ATTACK.index(k) for k in attack])].mean((0, 1))


def draws(J, n):
    """Row 0 is the original sample, rows 1..n joint subset bootstrap draws."""
    return np.vstack([np.arange(J), np.random.default_rng(RNG_SEED).integers(J, size=(n, J))])


def unit(x):
    x = x - x.mean(-1, keepdims=True)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.full_like(x, np.nan), where=n > 1e-12)


def ranks(x):
    return unit(rankdata(x, axis=-1))


def rho(x, y):
    return (ranks(x) * ranks(y)).sum(-1)


class Comparison:
    """Spearman and rank-partial Spearman (controls re-ranked on every draw) on joint subset draws."""
    def __init__(self, ix, controls=()):
        self.ix, self.basis = ix, []
        for c in controls:
            v = self.rank(c)
            for b in self.basis:
                v = v - (v * b).sum(-1, keepdims=True) * b
            self.basis.append(np.nan_to_num(unit(v)))

    def rank(self, x):
        return ranks(x[self.ix])

    def residual(self, r):
        x = r.copy()
        for b in self.basis:
            x -= (r * b).sum(-1, keepdims=True) * b
        return unit(x)

    def corr(self, x, y, partial=False):
        a, b = self.rank(x), self.rank(y)
        if partial:
            a, b = self.residual(a), self.residual(b)
        return (a * b).sum(-1)


def ci(v):
    lo, hi = np.nanquantile(v[1:], [.025, .975])
    return dict(value=v[0], lo=lo, hi=hi)


def interface_tangent(runs, images, seed, gamma=.03):
    """Matched IF change of the probabilities [J, R, 4] and first-order CE change of the true class [J, R]."""
    with np.load(runs / RUN['interface'] / f'solve/seed{seed}/interface.npz') as z:
        i = list(z['gammas']).index(gamma)
        p = z['p0']
        a = (images.N / images.M.sum(1))[:, None, None]
        dz = a * z['dz_if'][:, i] - (a - 1) * z['dz_gall'][i]
    centered = dz - (p * dz).sum(-1, keepdims=True)
    return p * centered, -centered[:, np.arange(len(images.y)), images.y]
