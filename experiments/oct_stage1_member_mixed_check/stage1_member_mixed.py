"""Compare Stage 1 IF and retraining on the original 32 subsets. No training."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

V3 = 'image_lds_v3_reviewed_20261010T033831362446826Z'
V6 = 'cross_stage_lds_v6_20261015T214005434943087Z'
INTERFACE = 'interface_lds_v1r1_20261022T230209460267514Z'
SEEDS = tuple(range(42, 50))
PANEL = SEEDS[:3]
GAMMA = 0.03


def read_cell(root, seed, j=None):
    name = 'full' if j is None else f'img32_s{j:03d}'
    with np.load(root / f'cells/{name}_seed{seed}/interface.npz') as z:
        return z['raw'], z['log_raw']


def tangent(root, seed, keep, y):
    """Logit IF for a retained-set mean, then probability and CE derivatives."""
    with np.load(root / f'solve/seed{seed}/interface.npz') as z:
        gi = list(z['gammas']).index(GAMMA)
        p = z['p0']
        a = (keep.shape[1] / keep.sum(1))[:, None, None]
        dz = a * z['dz_if'][:, gi] - (a - 1) * z['dz_gall'][gi]
    centered = dz - (p * dz).sum(-1, keepdims=True)
    return p * centered, -centered[:, np.arange(len(y)), y]


def adjoints(root, seed, frozen):
    with np.load(root / f'base/seed{seed}/v.npz') as z:
        gi = list(z['attack_gammas']).index(frozen['attack_gamma_star'])
        cs = [list(z['classes']).index(c) for c in (1, 2)]
        ks = [list(z['attack_seeds']).index(k) for k in frozen['attack_seeds']]
        dme, drusen = z['v'][np.array(ks)[:, None], cs, gi].mean(0)
    w = frozen['omega']
    return {'v_combined': w['1'] * dme + w['2'] * drusen, 'v_DME': dme, 'v_DRUSEN': drusen}


def targets(dp, ce, y, v):
    # Contract before averaging seeds. Each returned matrix is [subset, image].
    out = {'one_minus_py': -dp[:, np.arange(len(y)), y], 'ce': ce}
    for name, vector in v.items():
        out[name] = np.einsum('jrc,rc->jr', dp, vector)
    return out


def load(runs, keep, y):
    frozen = json.loads((runs / V6 / 'smoke/frozen.json').read_text())
    r = np.arange(len(y))
    pred, rt = [], []
    for s in SEEDS:
        v = adjoints(runs / V6, s, frozen)
        p0, log0 = read_cell(runs / V3, s)
        p, logp = map(np.stack, zip(*(read_cell(runs / V3, s, j) for j in range(len(keep)))))
        rt.append(targets(p - p0, log0[r, y] - logp[:, r, y], y, v))
        if s in PANEL:
            dp, ce = tangent(runs / INTERFACE, s, keep, y)
            pred.append(targets(dp, ce, y, v))
    return pred, rt


def groups(keep, nrows):
    pad = ((0, 0), (0, nrows - keep.shape[1]))
    deleted, retained = np.pad(~keep, pad), np.pad(keep, pad)
    member = deleted | retained
    return {'nonmember': ~member, 'member': member, 'mixed': np.ones_like(member),
            'deleted': deleted, 'retained': retained}


def cosine(x, y):
    a, b = np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1)
    return np.divide((x * y).sum(-1), a * b, out=np.full(a.shape, np.nan),
                     where=(a > 1e-12) & (b > 1e-12))


def per_row(p, t, mask):
    """B. For changing groups, rank only subsets where the image belongs to the group."""
    use = mask.sum(0) >= 5
    m = mask[:, use].T
    center = (m.sum(1, keepdims=True) + 1) / 2

    def centered(x):
        ranks = rankdata(np.where(m, x[:, use].T, np.nan), axis=1, nan_policy='omit')
        return np.where(m, ranks - center, 0.)

    rho = cosine(centered(p), centered(t))
    valid = rho[np.isfinite(rho)]
    return (valid.mean() if len(valid) else np.nan), len(valid)


def subset_ranks(x, draws):
    return rankdata(x[draws], axis=1) - (draws.shape[1] + 1) / 2


def evaluate(p, t, masks, weighted, draws, residual):
    result = {}
    for group, m in masks.items():
        denom = 1 if weighted else m.sum(1)
        x, y = (p * m).sum(1) / denom, (t * m).sum(1) / denom
        rx, ry = subset_ranks(x, draws), subset_ranks(y, draws)
        result[group] = dict(A=cosine(rx, ry), B=per_row(p, t, m),
                             A_partial_counts=cosine(residual(rx), residual(ry)),
                             sd_if=x.std(), sd_rt=y.std())
    return result


def analyze(pred, rt, keep, y, boots):
    masks = groups(keep, len(y))
    j = len(keep)
    rng = np.random.default_rng(20261119)
    draws = np.vstack([np.arange(j), rng.integers(j, size=(boots, j))])
    # Rank controls anew on each paired subset draw. NORMAL is omitted.
    counts = [(masks['deleted'] & (y == c)).sum(1) for c in range(3)]
    design = np.stack([subset_ranks(c, draws) for c in counts], axis=-1)
    inverse = np.linalg.pinv(design)

    def residual(r):
        fit = design @ (inverse @ r[..., None])
        return r - fit[..., 0]

    rows = []
    for name in pred[0]:
        p = np.stack([s[name] for s in pred])
        t = np.stack([s[name] for s in rt])
        for scheme, n in [('mean', 8), ('mean', 3), ('per_seed', 1)]:
            pairs = [(p.mean(0), t[:n].mean(0))] if scheme == 'mean' else zip(p, t[:len(PANEL)])
            stats = [evaluate(a, b, masks, name.startswith('v_'), draws, residual) for a, b in pairs]
            for group in masks:
                key = dict(target=name, group=group, scheme=scheme, truth_seeds=n)
                values = [stat[group] for stat in stats]
                metrics = {metric: np.mean([v[metric] for v in values], 0)
                           for metric in ('A', 'A_partial_counts')}
                if scheme == 'mean' and group in ('member', 'mixed'):
                    metrics['A_minus_nonmember'] = metrics['A'] - stats[0]['nonmember']['A']
                for metric, dist in metrics.items():
                    rec = dict(key, metric=metric, value=dist[0])
                    if boots:
                        rec['lo'], rec['hi'] = np.nanquantile(dist[1:], [.025, .975])
                    if metric == 'A' and scheme == 'mean':
                        rec.update(sd_if=values[0]['sd_if'], sd_rt=values[0]['sd_rt'])
                    rows.append(rec)
                b, counts_b = zip(*(v['B'] for v in values))
                sizes = {'rows': counts_b[0]} if scheme == 'mean' else dict(zip(
                    [f'rows_{s}' for s in PANEL], counts_b))
                rows.append(dict(key, metric='B', value=np.mean(b), **sizes))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('/u/yli103/oct2-pathway2-runs/A'))
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--boots', type=int, default=10000)
    a = parser.parse_args()
    root = a.runs / V3
    keep = np.array(json.loads((root / 'designs.json').read_text())['design']['masks'], dtype=bool)
    with np.load(root / 'cells/full_seed42/interface.npz') as z:
        y = z['classes']
    pred, rt = load(a.runs, keep, y)
    rows = analyze(pred, rt, keep, y, a.boots)
    a.dest.mkdir(exist_ok=True, parents=True)
    path = a.dest / 'stage1_member_mixed.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, dict.fromkeys(k for r in rows for k in r))
        writer.writeheader()
        writer.writerows(rows)

    print('A over 32 subsets, IF seeds 42-44. RT columns use 42-44 and 42-49.')
    print('target          group           RT3     RT8')
    scores = {(r['target'], r['group'], r['truth_seeds']): r['value']
              for r in rows if r['metric'] == 'A' and r['scheme'] == 'mean'}
    for name in pred[0]:
        for g in ('nonmember', 'member', 'mixed', 'deleted', 'retained'):
            print(f'{name:15} {g:12} {scores[name,g,3]:+7.3f} {scores[name,g,8]:+7.3f}')
    print(path)


if __name__ == '__main__':
    main()
