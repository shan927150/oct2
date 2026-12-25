"""Compare predicted and retrained changes. Prediction is the vertical axis throughout."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

TARGETS = ('CE', '1-p')
COLORS = {
    'nonmember': '#0072B2',
    'member': '#942F64',
    'member_other': '#D55E00',
    'member_self': '#008365',
    'member_deleted': '#008365',
    'member_retained': '#D55E00',
    'mixed': '#555555',
}
P_EDGES = (0, 0.2, 0.4, 0.6, 0.8, 0.95, 1)


def divide(x, y):
    return np.divide(x, y, out=np.full(np.shape(x), np.nan), where=np.asarray(y) > 0)


def corr(x, y):
    a = x - x.mean(-1, keepdims=True)
    b = y - y.mean(-1, keepdims=True)
    return divide((a * b).sum(-1), np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def rho(x, y):
    return corr(rankdata(x, axis=-1), rankdata(y, axis=-1))


def agreement(p, a):
    """Pointwise distance to y=x. A unit slope and zero error are ideal."""
    size = np.linalg.norm(a)
    return {
        'cells': len(p),
        'pearson': float(corr(p, a)),
        'spearman': float(rho(p, a)),
        'ratio': float(divide(np.linalg.norm(p), size)),
        'rel_l2': float(divide(np.linalg.norm(p - a), size)),
        'slope0': float(divide(a @ p, size**2)),
        'rmse': np.sqrt(np.mean((p - a) ** 2)),
    }


def per_image(pred, actual, cells):
    """Spearman across deletions for each eligible evaluation image."""
    cols = np.flatnonzero(cells.sum(0) >= 10)
    scores = np.full(len(cells.T), np.nan)
    if len(cols):
        use = cells[:, cols].T

        def ranks(x):
            r = rankdata(np.where(use, x[:, cols].T, np.nan), axis=1, nan_policy='omit')
            return np.where(use, r - (use.sum(1, keepdims=True) + 1) / 2, 0.0)

        scores[cols] = corr(ranks(pred), ranks(actual))
    return scores


def groups(mask, loo):
    no = np.zeros_like(mask)
    member = np.concatenate([~no, no], 1)
    deleted = np.concatenate([mask, no], 1)
    a, b = ('member_self', 'member_other') if loo else ('member_deleted', 'member_retained')
    return {
        'nonmember': ~member,
        'member': member,
        a: deleted,
        b: member & ~deleted,
        'mixed': np.ones_like(member),
    }


def draws(labels, rng, reps):
    return np.hstack(
        [rng.choice(g, (reps, len(g))) for c in np.unique(labels) for g in [np.flatnonzero(labels == c)]]
    )


def ci(x):
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)


def paired(pred, actual, y, masks, rng, reps):
    """Both images in each pair see the same valid deletions, excluding self."""
    n = masks.shape[1]
    use = ~masks
    ix = draws(y[:n], rng, reps)
    counts = use.sum(0)
    result = {
        'pairs': n,
        'deletions_per_pair': counts[0] if counts.min() == counts.max() else '',
        'min_deletions': counts.min(),
        'max_deletions': counts.max(),
    }
    metrics = []
    for name, sl in [('member', slice(0, n)), ('nonmember', slice(n, None))]:
        p, a = pred[:, sl], actual[:, sl]
        b = per_image(p, a, use)
        err = ((p - a) ** 2 * use).sum(0)
        energy = (a**2 * use).sum(0)
        metrics.append((b, err, energy))
        result[name + '_rel_l2'] = float(np.sqrt(divide(err.sum(), energy.sum())))
    diff = metrics[0][0] - metrics[1][0]
    ok = np.isfinite(diff)
    result['valid_B_pairs'] = int(ok.sum())
    if ok.any():
        result['member_B'] = metrics[0][0][ok].mean()
        result['nonmember_B'] = metrics[1][0][ok].mean()
        result['delta_B'] = diff[ok].mean()
        boot = diff[ok][draws(y[:n][ok], rng, reps)].mean(1)
        result['delta_B_low'], result['delta_B_high'] = ci(boot)
    result['delta_rel_l2'] = result['member_rel_l2'] - result['nonmember_rel_l2']
    boot = [np.sqrt(divide(e[ix].sum(1), a[ix].sum(1))) for _, e, a in metrics]
    result['delta_rel_l2_low'], result['delta_rel_l2_high'] = ci(boot[0] - boot[1])
    return result


def table(e, info, reps):
    rows, pairs, bins = [], [], []
    y = e['y']
    n = len(y) // 2
    prob = np.exp(-e['base'][0])
    config = {k: info[k] for k in ('res', 'width', 'lam')}
    for f in np.unique(e['frac']):
        selected = e['frac'] == f
        loo = f == 0
        for truth, valid in zip(('actual', 'scratch'), e['valid']):
            which = selected & valid
            if not which.any():
                continue
            masks = e['masks'][which]
            masks_by_group = groups(masks, loo)
            labels = y[:n][masks.argmax(1)] if loo else np.zeros(len(masks))
            draw = draws(labels, np.random.default_rng(0), reps)
            for prediction in ('pred', 'plug'):
                for t, target in enumerate(TARGETS):
                    # Common resamples across targets, methods and retraining starts.
                    rng = np.random.default_rng(1)
                    key = dict(
                        **config,
                        target=target,
                        truth='warm' if truth == 'actual' else 'scratch',
                        prediction='IF' if prediction == 'pred' else 'IF_theta',
                        fraction='LOO' if loo else f,
                        deleted=int(masks[0].sum()),
                        valid_deletions=int(which.sum()),
                        total_deletions=int(selected.sum()),
                        requested='LOO' if loo else e['requested'][which][0],
                    )
                    pred, act = e[prediction][t, which], e[truth][t, which]
                    if loo:
                        pairs.append(dict(**key, **paired(pred, act, y, masks, rng, reps)))
                    for name, cells in masks_by_group.items():
                        row = dict(**key, group=name, **agreement(pred[cells], act[cells]))
                        sp, sa = (pred * cells).sum(1), (act * cells).sum(1)
                        row['A'] = float(rho(sp, sa))
                        boot = rho(sp[draw], sa[draw])
                        row['A_low'], row['A_high'] = ci(boot)
                        if name == 'nonmember':
                            ref, ref_boot = row['A'], boot
                        row['A_minus_nonmember'] = row['A'] - ref
                        row['A_delta_low'], row['A_delta_high'] = ci(boot - ref_boot)
                        b = per_image(pred, act, cells)
                        ok = np.isfinite(b)
                        row['valid_B'] = int(ok.sum())
                        if ok.any():
                            row['B'] = b[ok].mean()
                            strata = y + 4 * (np.arange(len(y)) >= n)
                            ix = draws(strata[ok], rng, reps)
                            row['B_low'], row['B_high'] = ci(b[ok][ix].mean(1))
                        rows.append(row)
                        if loo and name in ('nonmember', 'member_other', 'member_self'):
                            for lo, hi in itertools.pairwise(P_EDGES):
                                z = cells.any(0) & (prob <= hi) & ((prob > lo) | (lo == 0))
                                if z.any():
                                    c = cells & z
                                    bins.append(
                                        dict(
                                            **key,
                                            group=name,
                                            p_low=lo,
                                            p_high=hi,
                                            images=z.sum(),
                                            **agreement(pred[c], act[c]),
                                            valid_B=(ok & z).sum(),
                                            B=b[ok & z].mean() if (ok & z).any() else np.nan,
                                        )
                                    )
    return rows, pairs, bins


def scatter(e, info, path, truth, valid):
    loo = (e['frac'] == 0) & valid
    cells = groups(e['masks'][loo], True)
    names = ('nonmember', 'member_other', 'member_self')
    titles = ('Nonmember', 'Member, another image deleted', 'Member, own image deleted')
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.7), layout='constrained')
    rng = np.random.default_rng(0)
    for t, target in enumerate(TARGETS):
        for ax, name, title in zip(axes[t], names, titles):
            p, a = e['pred'][t, loo][cells[name]], e[truth][t, loo][cells[name]]
            ii = rng.permutation(len(p))[:20000]
            ax.scatter(a[ii], p[ii], s=5, alpha=0.38, color=COLORS[name], linewidths=0, rasterized=True)
            lim = [min(0.0, a.min(), p.min()), max(0.0, a.max(), p.max())]
            ax.plot(lim, lim, color='#343434', lw=0.8)
            ax.set_aspect('equal', adjustable='box')
            r = agreement(p, a)
            ax.text(
                0.035,
                0.965,
                f"Pearson {r['pearson']:.3f}\nRel. L2 {r['rel_l2']:.3f}",
                transform=ax.transAxes,
                va='top',
                fontsize=9,
                bbox={'facecolor': 'white', 'alpha': 0.8, 'edgecolor': 'none', 'pad': 1},
            )
            if t == 0:
                ax.set_title(title, fontsize=10)
            else:
                ax.set_xlabel('Actual change after retraining')
        axes[t, 0].set_ylabel('Predicted change in ' + ('CE' if t == 0 else '1 − p(y)'))
    fig.suptitle(
        f"LOO   /   {info['res']} × {info['res']}   /   width {info['width']}   /   λ = {info['lam']:g}   /   "
        + ('warm start' if truth == 'actual' else 'from initialization'),
        fontsize=12,
    )
    for ext in ('png', 'pdf'):
        fig.savefig(path.with_suffix('.' + ext), dpi=170)
    plt.close(fig)


def summary(rows, res, width, target, path):
    sel = [
        r
        for r in rows
        if (r['res'], r['width'], r['target'], r['truth'], r['prediction'])
        == (res, width, target, 'warm', 'IF')
    ]
    if not sel:
        return
    fractions = list(dict.fromkeys(r['fraction'] for r in sel))
    measures = [
        ('rel_l2', 'Relative L2 error', 0),
        ('B', 'Per-image Spearman (B)', 1),
        ('A', 'Group-sum Spearman (A)', 1),
        ('ratio', 'Size ratio', 1),
    ]
    if len(fractions) == 1 and len({r['lam'] for r in sel}) == 1:
        fig, axes = plt.subplots(2, 2, figsize=(10, 5.8), layout='constrained')
        for ax, (m, label, ideal) in zip(axes.ravel(), measures):
            z = [r for r in sel if np.isfinite(r.get(m, np.nan))]
            ax.axvline(ideal, color='#57606A', ls=':', lw=1)
            for i, r in enumerate(z):
                ax.scatter(r[m], i, s=34, color=COLORS[r['group']])
                ax.annotate(f'{r[m]:.3f}', (r[m], i), xytext=(7, 0), textcoords='offset points', va='center')
            ax.set_yticks(range(len(z)), [r['group'].replace('_', ' ') for r in z])
            ax.margins(x=0.25, y=0.15)
            ax.invert_yaxis()
            ax.set_title(label, loc='left', fontsize=11)
            ax.spines[['top', 'right']].set_visible(False)
        deletion = 'LOO' if fractions[0] == 'LOO' else f'{fractions[0]:.1%} deleted'
        fig.suptitle(
            f"{target}   /   {deletion}   /   {res} × {res}   /   width {width}   /   λ = {sel[0]['lam']:g}   /   warm start"
        )
        for ext in ('png', 'pdf'):
            fig.savefig(path.with_suffix('.' + ext), dpi=170)
        plt.close(fig)
        return
    one_lam = len({r['lam'] for r in sel}) == 1
    fig, axes = plt.subplots(
        4,
        len(fractions),
        figsize=(4 * len(fractions) + 1.8, 10),
        layout='constrained',
        sharex=True,
        sharey='row',
        squeeze=False,
    )
    for j, f in enumerate(fractions):
        block = [r for r in sel if r['fraction'] == f]
        for i, (m, label, ideal) in enumerate(measures):
            ax = axes[i, j]
            for pos, g in enumerate(dict.fromkeys(r['group'] for r in block)):
                z = sorted((r for r in block if r['group'] == g), key=lambda r: r['lam'])
                v = [r.get(m, np.nan) for r in z]
                if np.isfinite(v).any():
                    x = [pos] if one_lam else [r['lam'] for r in z]
                    ax.plot(x, v, marker='o', ms=4, color=COLORS[g], label=g)
            ax.axhline(ideal, color='#333333', lw=0.7, ls=':')
            if one_lam:
                ax.set_xticks(
                    range(len(block)),
                    [r['group'].replace('_', ' ') for r in block],
                    rotation=32,
                    ha='right',
                    fontsize=8,
                )
            else:
                ax.set_xscale('log')
            if j == 0:
                ax.set_ylabel(label)
        axes[0, j].set_title('Leave one out' if f == 'LOO' else f'{f:.1%} deleted')
        axes[-1, j].set_xlabel(f"λ = {block[0]['lam']:g}" if one_lam else 'L2 strength')
    axes[0, -1].legend(bbox_to_anchor=(1, 1), loc='upper left', fontsize=8, frameon=False)
    fig.suptitle(f"{target}    /    {res} × {res}    /    width {width}    /    warm start")
    for ext in ('png', 'pdf'):
        fig.savefig(path.with_suffix('.' + ext), dpi=170)
    plt.close(fig)


def write(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--reps', type=int, default=1000)
    parser.add_argument('--expected', type=float, nargs='+')
    a = parser.parse_args()
    out = a.run / 'report'
    out.mkdir(exist_ok=True)
    rows, bins, pairs, infos = [], [], [], []
    for path in sorted(a.run.glob('r*_w*_l*/info.json')):
        info = json.loads(path.read_text())
        infos.append(info)
        if not info['converged']:
            continue
        with np.load(path.parent / 'effects.npz') as f:
            e = dict(f)
        r, p, b = table(e, info, a.reps)
        rows += r
        pairs += p
        bins += b
        for truth, valid in zip(('actual', 'scratch'), e['valid']):
            if ((e['frac'] == 0) & valid).any():
                scatter(
                    e, info, out / f'fig_scatter_{path.parent.name.replace(".", "p")}_{truth}', truth, valid
                )
    write(out / 'fit.csv', [{k: v for k, v in i.items() if k != 'args'} for i in infos])
    missing = set(a.expected or []) - {r['lam'] for r in rows}
    if missing:
        print('No valid results for L2', sorted(missing))
    if not rows:
        raise SystemExit(f'No converged deletion results under {a.run}')
    write(out / 'metrics.csv', rows)
    write(out / 'paired.csv', pairs)
    write(out / 'by_p.csv', bins)
    for res, width in sorted({(i['res'], i['width']) for i in infos}):
        for target, name in zip(TARGETS, ('ce', 'p')):
            summary(rows, res, width, target, out / f'fig_summary_r{res}_w{width}_{name}')
    print('Raw IF vs warm retraining. Each row shows pooled agreement and two rankings.')
    print('config              target fraction  group             Pearson   ratio  rel.L2      B      A')
    for r in rows:
        if r['truth'] == 'warm' and r['prediction'] == 'IF':
            print(
                f"r{r['res']} w{r['width']} l{r['lam']:<9g} {r['target']:6} {r['fraction']!s:9} {r['group']:16}"
                f" {r['pearson']:8.3f} {r['ratio']:7.3f} {r['rel_l2']:7.3f} {r.get('B', np.nan):6.3f} {r['A']:6.3f}"
            )
    if pairs:
        print('Paired differences (member_other minus same-class nonmember, same deletions)')
    for r in pairs:
        if r['prediction'] == 'IF':
            print(
                f"{r['target']} w{r['width']} λ={r['lam']} {r['truth']}  Δrel.L2 {r['delta_rel_l2']:+.4f} "
                f"[{r['delta_rel_l2_low']:+.4f}, {r['delta_rel_l2_high']:+.4f}]  ΔB {r.get('delta_B', np.nan):+.4f}"
            )
    print(out)


if __name__ == '__main__':
    main()
