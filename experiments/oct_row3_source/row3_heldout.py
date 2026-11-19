"""E1: bridge Rows 1-3 and the class count against the two-stage truth, with shared or held-out seeds.

Scores use Stage-1 seeds 42-44 (where the cached Row 3 exists); truth uses 42-44 or 45-49 and the same or
the other attack half. Every statistic is computed per direction and then averaged over directions.
"""
import numpy as np

import common as C

REST = C.SEEDS[3:]
CROSS = [(C.A, C.B), (C.B, C.A)]
SCHEMES = [('shared6', C.PANEL, C.PANEL, [(C.ATTACK, C.ATTACK)]),
           ('shared3', C.PANEL, C.PANEL, [(C.A, C.A), (C.B, C.B)]),
           ('attack_split', C.PANEL, C.PANEL, CROSS),
           ('stage1_split', C.PANEL, REST, [(C.ATTACK, C.ATTACK)]),
           ('both_split', C.PANEL, REST, CROSS)] + [(f'seed{s}_attack_split', (s,), (s,), CROSS) for s in C.PANEL]


def compare(x, y, one, two):
    """rho, rank-partial given the target's count (and given both counts), Row 3 minus each method."""
    ry = one.rank(y)
    out = {}
    for m, v in x.items():
        rx = one.rank(v)
        out[m, 'rho'] = (rx * ry).sum(-1)
        if m != 'count':
            out[m, 'partial_count'] = (one.residual(rx) * one.residual(ry)).sum(-1)
            if two is not None:
                out[m, 'partial_two_counts'] = (two.residual(rx) * two.residual(ry)).sum(-1)
    for m in x:
        if m != 'row3':
            out[m, 'row3_minus'] = out['row3', 'rho'] - out[m, 'rho']
    return out


def mean_dirs(parts):
    return {k: np.mean([p[k] for p in parts], 0) for k in parts[0]}


def main():
    a = C.parser(__doc__).parse_args()
    images = C.Images(a.runs)
    T, pred, W = C.reference(a.runs, len(images.M))
    counts = images.counts()
    ix = C.draws(len(images.M), a.boots)
    results, reliability = [], []
    for name, w in W.items():
        F, scores = T @ w, {m: v @ w for m, v in pred.items()}
        count = counts[:, w != 0].sum(1)
        one = C.Comparison(ix, [count])
        two = C.Comparison(ix, counts.T) if name == 'combined' else None
        means = {}
        for scheme, ss, ts, dirs in SCHEMES:
            parts, rel = [], []
            for ka, kb in dirs:
                x = {m: C.average(v, ss, ka) for m, v in scores.items()}
                x['count'] = count
                y = C.average(F, ts, kb)
                parts.append(compare(x, y, one, two))
                base = C.average(F, ss, ka)
                rel.append({('truth', 'rho'): one.corr(base, y), ('truth', 'partial_count'): one.corr(base, y, True)})
            means[scheme] = mean_dirs(parts)
            for (m, metric), v in means[scheme].items():
                results.append(dict(target=name, scheme=scheme, method=m, metric=metric, **C.ci(v)))
            if not scheme.startswith('shared'):
                for (m, metric), v in mean_dirs(rel).items():
                    reliability.append(dict(target=name, scheme=scheme, metric=metric, **C.ci(v)))
        for m in scores:
            gap = means['shared3'][m, 'rho'] - means['attack_split'][m, 'rho']
            results.append(dict(target=name, scheme='shared3_minus_attack_split', method=m, metric='rho', **C.ci(gap)))
    C.write(a.dest / 'row3_heldout.csv', results)
    C.write(a.dest / 'row3_heldout_truth_reliability.csv', reliability)


if __name__ == '__main__':
    main()
