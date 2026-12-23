"""E2 deleted-row errors and image-mean diagnostics. See README for the seed rotations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import e2_new_subsets as E

BASE = ('class_margin', 'image_history', 'additive_loo')
OTHER = ('additive_other', 'fixed_other')
RT = 'rt_deleted'
HIST = 'image_history'
SETS = ('random', 'stratified')


def image_means(dp, deleted, kind):
    """dp [mask, image, probability] is zero outside deleted rows. All images occur in both blocks."""
    total, n = dp.sum(0), deleted.sum(0)[:, None]
    mask = deleted[..., None]
    mean_in = mask * (total / n)
    loo = mask * ((total - dp) / (n - mask))
    fixed = np.empty_like(dp)
    for block in SETS:
        test = kind == block
        mean = dp[~test].sum(0) / deleted[~test].sum(0)[:, None]
        fixed[test] = mask[test] * mean
    return mean_in, loo, fixed


def accumulate(acc, method, error, dp, projections, sets):
    """Pool squared errors and reference energies across seeds before taking the ratio."""
    vec = (error ** 2).sum(-1), (dp ** 2).sum(-1)
    for target, (images, v) in projections.items():
        ve, vd = (error * v).sum(-1), (dp * v).sum(-1)
        for block, sel in sets.items():
            def add(layer, num, den):
                acc.setdefault((method, target, block, layer), np.zeros(2))[:] += (num, den)
            add('vector', *(a[sel][:, images].sum() for a in vec))
            add('weighted', *((a[sel] ** 2).sum() for a in (ve, vd)))
            add('subset', *(a[sel].sum(1).var() for a in (ve, vd)))


def make_scores(dp, adj, fitted, deleted, kind, y, weights, sets):
    # Each seed's estimates are constructed before attaching a scoring seed's adjoint.
    means = {s: image_means(dp[s], deleted, kind) for s in E.PANEL}
    scores = {m: [] for m in BASE + ('additive_in', RT)}
    other = {m: {} for m in OTHER}
    acc = {}
    for s in E.PANEL:
        def contract(x):
            return np.einsum('jnd,kcnd->kjc', x, adj[s], optimize=True)

        vbar = adj[s].mean(0)
        projections = {name: (np.isin(y, np.array(E.CLASSES)[w != 0]), np.tensordot(w, vbar, 1))
                       for name, w in weights.items()}
        x_in, loo, _ = means[s]
        scores[RT].append(contract(dp[s]))
        scores['additive_in'].append(contract(x_in))
        for m in BASE:
            q = loo if m == 'additive_loo' else deleted[..., None] * fitted[s][m]
            scores[m].append(contract(q))
            accumulate(acc, m, q - dp[s], dp[s], projections, sets)
        for u in E.PANEL:
            if u != s:
                for m, q in zip(OTHER, means[u][1:]):
                    other[m][s, u] = contract(q)
                    accumulate(acc, m, q - dp[s], dp[s], projections, sets)
        print(f'Scored Stage-1 seed {s}', flush=True)
    scores = {m: np.stack(v) for m, v in scores.items()}
    scores['residual_in'] = scores[RT] - scores['additive_in']
    scores['residual_loo'] = scores[RT] - scores['additive_loo']
    rows = [dict(kind='error', method=m, layer=layer, target=t, set=b, scheme='pooled',
                 value=np.sqrt(num / den))
            for (m, t, b, layer), (num, den) in acc.items()]
    # Pooled vector and weighted errors retain the previous all-mask scale for comparison.
    for (m, t, b, layer), pair in acc.items():
        if b == 'random' and layer != 'subset':
            num, den = pair + acc[m, t, 'stratified', layer]
            rows.append(dict(kind='error', method=m, layer=layer, target=t, set='all', scheme='pooled',
                             value=np.sqrt(num / den)))
    return scores, other, rows


def variance_terms(x, target, block, sel):
    """Var(T) = Var(A) + Var(T-A) + 2 Cov(A,T-A), after averaging seeds."""
    a, r, t = (x[m].mean((0, 1))[sel] for m in ('additive_in', 'residual_in', RT))
    twice_cov = 2 * np.mean((a - a.mean()) * (r - r.mean()))
    return [dict(kind='variance_share', method=m, target=target, set=block, scheme='shared_mean3',
                 value=v / t.var())
            for m, v in (('additive_in', a.var()), ('residual_in', r.var()), ('two_cov', twice_cov))]


def fit_seeds(ss, ts):
    # With shared single seeds use each of the other two separately. Split1 has one unused seed.
    return [u for u in E.PANEL if u not in ss and u not in ts]


def comparisons(x, other, truth, target, block, sel, counts, boots):
    ix = np.vstack([np.arange(len(sel)), np.random.default_rng(E.SEED).integers(len(sel), size=(boots, len(sel)))])
    comp = E.Comparison(ix)
    controls = {}
    if block == 'random':
        controls['partial_count'] = E.Comparison(ix, [counts.sum(1)])
        if target == 'combined':
            controls['partial_two_counts'] = E.Comparison(ix, counts.T)
    else:
        mult = np.stack([np.bincount(row, minlength=len(sel)) for row in ix]).astype(float)

    def metrics(xv, yv, ry):
        rx = comp.rank(xv)
        out = {'rho': (rx * ry).sum(-1)}
        for key, ctrl in controls.items():
            out[key] = (ctrl.residual(rx) * ctrl.residual(ry)).sum(-1)
        if block == 'stratified':
            out['concordance'] = E.concordance(xv, yv, mult)
        return out

    for ref, F in [('two_stage', truth), (RT, x[RT]), ('residual_loo', x['residual_loo'])]:
        halves = ((E.A, E.B), (E.B, E.A)) if ref == 'two_stage' else ((E.ATTACK, E.ATTACK),)
        for scheme, pairs in E.SCHEMES.items():
            if ref == 'residual_loo' and scheme != 'stage1_split1':
                continue
            parts = []
            for ss, ts in pairs:
                for ka, kb in halves:
                    yv = E.average(F, ts, kb)[sel]
                    ry = comp.rank(yv)
                    if ref == 'residual_loo':
                        # Repeatability of the held-out residual score itself across Stage-1 seeds.
                        val = metrics(E.average(F, ss, ka)[sel], yv, ry)
                        parts.append({(ref, key): v for key, v in val.items()})
                        continue
                    stats = {m: metrics(E.average(v, ss, ka)[sel], yv, ry) for m, v in x.items()
                             if not (ref == RT and m == RT and ss == ts)}
                    sources = fit_seeds(ss, ts)
                    if sources:
                        ks = [E.ATTACK.index(k) for k in ka]
                        for m in OTHER:
                            trials = [metrics(other[m][ss[0], u][ks].mean(0)[sel], yv, ry) for u in sources]
                            stats[m] = {k: np.mean([v[k] for v in trials], 0) for k in trials[0]}
                    out = {(m, k): v for m, vals in stats.items() for k, v in vals.items()}
                    for k, hist in stats[HIST].items():
                        out[HIST, k + '_minus_class_margin'] = hist - stats['class_margin'][k]
                        for m in ('additive_loo',) + OTHER:
                            if m in stats:
                                out[m, k + '_minus_history'] = stats[m][k] - hist
                        if RT in stats:
                            for m in BASE + OTHER:
                                if m in stats:
                                    out[m, k + '_rt_minus'] = stats[RT][k] - stats[m][k]
                    parts.append(out)
            label = 'shared_mean3' if ref == RT and scheme == 'attack_split' else scheme
            for m, k in parts[0]:
                val = np.mean([pt[m, k] for pt in parts], 0)
                yield dict(kind='corr', target=target, set=block, reference=ref, scheme=label,
                           method=m, metric=k, **E.ci(val))


def summary(rows, weights):
    print('\nStratified errors by target, pooled within-seed energies. Lower is better.')
    print('target    method          vector   weighted   subset')
    for t in weights:
        for m in BASE + OTHER:
            g = {r['layer']: r['value'] for r in rows if r['kind'] == 'error' and r['target'] == t
                 and r['set'] == 'stratified' and r['method'] == m}
            print(f"{t:9} {m:15} {g['vector']:.3f}    {g['weighted']:.3f}      {g['subset']:.3f}")
    print('\nVariance ratios (mean3, descriptive): image mean, residual, twice covariance')
    for r in rows:
        if r['kind'] == 'variance_share' and r['method'] == 'additive_in':
            t, b = r['target'], r['set']
            vals = [v['value'] for v in rows if v['kind'] == 'variance_share' and v['target'] == t and v['set'] == b]
            print(f"{t:9} {b:11} " + '  '.join(f'{v:+.3f}' for v in vals))
    print('\nStratified vs two_stage: concordance shared1 / split1 and split1 method - history [conditional 95% CI]')
    for t in weights:
        g = {(r['method'], r['scheme'], r['metric']): r for r in rows if r['kind'] == 'corr'
             and r['target'] == t and r['set'] == 'stratified' and r['reference'] == 'two_stage'}
        for m in BASE + OTHER + ('residual_loo', RT):
            a, b = [g[m, s, 'concordance']['value'] for s in ('stage1_shared1', 'stage1_split1')]
            d = g.get((m, 'stage1_split1', 'concordance_minus_history'))
            extra = f"  {d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if d else ''
            print(f"{t:9} {m:15} {a:.3f}  {b:.3f}{extra}")
    print('\nStratified residual_loo repeatability, split1 Spearman [conditional 95% CI]')
    for r in rows:
        if r.get('reference') == 'residual_loo' and r['set'] == 'stratified' and r['metric'] == 'rho':
            print(f"{r['target']:9} {r['value']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=Path('/u/yli103/oct2-pathway2-runs/A'))
    p.add_argument('--nsub', type=Path, default=None)
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--boots', type=int, default=10000)
    a = p.parse_args()
    new = (a.nsub or a.runs / E.NSUB) / 'new'
    root = a.runs / E.V3
    old = np.array(json.loads((root / 'designs.json').read_text())['design']['masks'], dtype=bool)
    N = old.shape[1]
    y = E.cell(root, 42, key='classes')[:N]
    with np.load(new / 'masks.npz') as z:
        deleted, kind = ~z['masks'], z['kind'].astype(str)
    sets = {b: np.flatnonzero(kind == b) for b in SETS}
    omega = json.loads((a.runs / E.V6 / 'smoke/frozen.json').read_text())['omega']
    weights = {'DME': np.array([1., 0.]), 'DRUSEN': np.array([0., 1.]),
               'combined': np.array([omega['1'], omega['2']])}
    fitted = E.fit_estimates(root, old, y)
    dp, adj, truth = {}, {}, []
    for s in E.PANEL:
        adj[s] = E.adjoints(a.runs, s, N)
        raw = np.stack([np.load(new / f'stage1/s{j:03d}_seed{s}.npz')['raw'][:N] for j in range(len(kind))])
        dp[s] = (raw - E.cell(root, s)[:N]) * deleted[..., None]
        with np.load(new / f'truth/truth_seed{s}.npz') as t:
            truth.append((t['J10'] - t['J00'][..., None]).transpose(1, 2, 0))
    scores, other, rows = make_scores(dp, adj, fitted, deleted, kind, y, weights, sets)
    counts = np.column_stack([deleted[:, y == c].sum(1) for c in E.CLASSES])
    truth = np.stack(truth)
    for name, w in weights.items():
        x = {m: v @ w for m, v in scores.items()}
        cross = {m: {pair: val @ w for pair, val in v.items()} for m, v in other.items()}
        for block, sel in sets.items():
            rows.extend(variance_terms(x, name, block, sel))
            rows.extend(comparisons(x, cross, truth @ w, name, block, sel, counts[sel][:, w != 0], a.boots))
    a.dest.mkdir(parents=True, exist_ok=True)
    path = a.dest / 'additivity.csv'
    with path.open('w', newline='') as f:
        wr = csv.DictWriter(f, dict.fromkeys(k for r in rows for k in r))
        wr.writeheader()
        wr.writerows(rows)
    summary(rows, weights)
    print(path)


if __name__ == '__main__':
    main()
