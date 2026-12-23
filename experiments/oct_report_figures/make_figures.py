"""Report figures for Experiments 1 to 4. Each figure is drawn from Delta outputs and saved with the data it plots.

Fig. 1  Stage 1 IF against retraining by row group (stage1_member_mixed.csv).
Fig. 2  Rescaling the IF bridge groups against the two-stage truth, recomputed from the archives.
Fig. 3  Deleted-row estimators on the stratified new subsets (e2_new_subsets.csv).
Fig. 4  Error layers and the image-mean / residual split (additivity.csv).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'oct_stage1_member_mixed_check'))
import stage1_member_mixed as S  # noqa: E402

RUNS = Path('/u/yli103/oct2-pathway2-runs/A')
FULL = 6.75
GREY, BLUE, ORANGE, GREEN, RED = '#8c8c8c', '#0072B2', '#E69F00', '#009E73', '#D55E00'
GROUPS = ('nonmember', 'mixed', 'member', 'deleted', 'retained')

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'lines.linewidth': 1.2,
    'errorbar.capsize': 2, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def pick(rows, **kw):
    out = [r for r in rows if all(r.get(k) == str(v) for k, v in kw.items())]
    return out[0] if len(out) == 1 else None


def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def save(fig, dest, name, rows):
    fig.savefig(dest / f'{name}.pdf')
    fig.savefig(dest / f'{name}.png', dpi=300)
    write(dest / f'{name}_data.csv', rows)
    plt.close(fig)


def label(ax, s):
    ax.text(-0.12, 1.04, s, transform=ax.transAxes, fontweight='bold', fontsize=9, va='bottom')


def fig1(path, dest):
    rows = read(path)
    data = []
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2), gridspec_kw={'width_ratios': [1.15, 1, 1]})
    x = np.arange(len(GROUPS))
    panels = [(axes[0], [('one_minus_py', 8, BLUE, '1 \u2212 p(y)'), ('ce', 8, ORANGE, 'CE')], 'A (Spearman over subsets)'),
              (axes[1], [('v_combined', 3, BLUE, 'RT3'), ('v_combined', 8, GREY, 'RT8')], 'A, attack-weighted target')]
    for ax, series, ylab in panels:
        for k, (target, ts, color, name) in enumerate(series):
            off = (k - (len(series) - 1) / 2) * 0.18
            for i, g in enumerate(GROUPS):
                r = pick(rows, target=target, group=g, scheme='mean', truth_seeds=ts, metric='A')
                v, lo, hi = float(r['value']), float(r['lo']), float(r['hi'])
                ax.errorbar(i + off, v, yerr=[[v - lo], [hi - v]], fmt='o', ms=3.5, color=color,
                            label=name if i == 0 else None, elinewidth=0.8)
                data.append(dict(panel=ylab, target=target, truth_seeds=ts, group=g, value=v, lo=lo, hi=hi))
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xticks(x, GROUPS, rotation=30, ha='right')
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.65, 1.0)
        ax.legend(loc='upper right', ncol=2)
    ax = axes[2]
    for k, (target, ts, color, name) in enumerate([('one_minus_py', 8, BLUE, '1 \u2212 p(y), RT8'),
                                                   ('v_combined', 3, GREY, 'attack-weighted, RT3')]):
        ratio = []
        for g in GROUPS:
            r = pick(rows, target=target, group=g, scheme='mean', truth_seeds=ts, metric='A')
            ratio.append(float(r['sd_if']) / float(r['sd_rt']))
            data.append(dict(panel='SD ratio', target=target, truth_seeds=ts, group=g, value=ratio[-1], lo='', hi=''))
        ax.plot(x + (k - 0.5) * 0.18, ratio, 'o', ms=3.5, color=color, label=name)
    ax.axhline(1, color='k', lw=0.5, ls='--')
    ax.set_yscale('log')
    ax.set_ylim(2e-4, 30)
    ax.set_xticks(x, GROUPS, rotation=30, ha='right')
    ax.set_ylabel('SD over subsets, IF / RT')
    ax.legend(loc='upper center')
    for ax, s in zip(axes, 'abc'):
        label(ax, s)
    fig.tight_layout(w_pad=1.5)
    save(fig, dest, 'fig1_stage1_groups', data)


def two_stage_truth(run, J):
    F = np.zeros((len(S.PANEL), 6, J, 2))
    attack = tuple(range(5101, 5107))
    for path in (run / 'truth').glob('*/result.json'):
        obj = json.loads(path.read_text())
        s, j = obj['cell']['seed'], obj['cell']['subset']
        if s in S.PANEL:
            for r in obj['rows']:
                if r['cls'] in (1, 2) and r['attack_seed'] in attack:
                    F[S.PANEL.index(s), attack.index(r['attack_seed']), j, r['cls'] - 1] = r['J10'] - r['J00']
    return F.mean((0, 1))


def rho(x, y):
    a, b = rankdata(x, axis=-1), rankdata(y)
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean()
    return (a * b).sum(-1) / np.sqrt((a ** 2).sum(-1) * (b ** 2).sum())


def fig2(runs, dest):
    root = runs / S.V3
    keep = np.array(json.loads((root / 'designs.json').read_text())['design']['masks'], dtype=bool)
    with np.load(root / 'cells/full_seed42/interface.npz') as z:
        y = z['classes']
    masks = S.groups(keep, len(y))
    pred, rt = S.load(runs, keep, y)
    names = ('deleted', 'retained', 'nonmember')

    def terms(seeds, cls):
        return np.array([np.mean([(d[f'v_{cls}'] * masks[g]).sum(1) for d in seeds], 0) for g in names])

    IF = np.stack([terms(pred, c) for c in ('DME', 'DRUSEN')])
    RT = np.stack([terms(rt[:len(S.PANEL)], c) for c in ('DME', 'DRUSEN')])
    F = two_stage_truth(runs / S.V6, len(keep))
    omega = json.loads((runs / S.V6 / 'smoke/frozen.json').read_text())['omega']
    weights = {'Combined': np.array([omega['1'], omega['2']]), 'DME': np.array([1., 0.]), 'DRUSEN': np.array([0., 1.])}
    sweep = np.logspace(0, 4, 81)
    grid = np.logspace(-2, 5, 141)
    data, summary = [], []
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.0), sharey=True)
    for ax, (name, w) in zip(axes, weights.items()):
        I, R, t = np.tensordot(w, IF, 1), np.tensordot(w, RT, 1), F @ w
        ref = {'Row 1': rho(I.sum(0), t), 'Row 2': rho(R.sum(0), t), 'Row 3': rho(R[0] + I[1] + I[2], t)}
        curve = rho(sweep[:, None] * I[0] + I[1] + I[2], t)
        a = R.std(1) / I.std(1)
        oracle = rho((a[:, None] * I).sum(0), t)
        aD, aR = np.meshgrid(grid, grid, indexing='ij')
        free = rho(aD.reshape(-1, 1) * I[0] + aR.reshape(-1, 1) * I[1] + I[2], t)
        ref.update({'SD-matched scales': oracle, 'Best fixed scales': free.max()})
        ax.plot(sweep, curve, color=BLUE, label='deleted term scaled by $a_D$')
        ax.plot(a[0] / a[2], oracle, 'D', ms=4, color=ORANGE, label='SD-matched scales')
        ax.axhline(ref['Row 2'], color=GREY, ls='--', lw=0.9, label='Row 2 (all retrained)')
        ax.axhline(ref['Row 3'], color='k', ls=':', lw=0.9, label='Row 3 (deleted retrained)')
        ax.axhline(free.max(), color=BLUE, ls='-.', lw=0.7, label='best fixed scales')
        ax.set_xscale('log')
        ax.set_xlim(0.7, 1.5e4)
        ax.set_title(name)
        ax.set_xlabel('$a_D$ ($a_R = a_N = 1$)')
        data += [dict(target=name, a_D=float(s), rho=float(v)) for s, v in zip(sweep, curve)]
        summary += [dict(target=name, score=k, rho=float(v)) for k, v in ref.items()]
        print(name, ' '.join(f'{k} {v:.3f}' for k, v in ref.items()), flush=True)
    axes[0].set_ylabel('Spearman with $\\Delta J$')
    axes[0].set_ylim(0, 0.85)
    axes[-1].legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
    for ax, s in zip(axes, 'abc'):
        label(ax, s)
    fig.tight_layout(w_pad=0.8)
    write(dest / 'fig2_rescaling_summary.csv', summary)
    save(fig, dest, 'fig2_rescaling', data)


def fig3(path, dest):
    rows = read(path)
    methods = ('class_mean', 'class_margin', 'image_history', 'rt_deleted')
    data = []
    fig, axes = plt.subplots(1, 2, figsize=(FULL * 0.75, 2.1), sharey=True)
    x = np.arange(len(methods))
    for ax, target in zip(axes, ('DME', 'DRUSEN')):
        base = dict(target=target, set='stratified', reference='two_stage', metric='concordance')
        t = pick(rows, method='truth', scheme='stage1_split1', **base)
        ax.axhspan(float(t['lo']), float(t['hi']), color=GREY, alpha=0.15, lw=0)
        ax.axhline(float(t['value']), color=GREY, lw=0.8, label='$\\Delta J$ vs $\\Delta J$, split seeds')
        ax.axhline(0.5, color='k', lw=0.5, ls=':')
        for i, m in enumerate(methods):
            sh = pick(rows, method=m, scheme='stage1_shared1', **base)
            sp = pick(rows, method=m, scheme='stage1_split1', **base)
            color = BLUE if m == 'rt_deleted' else 'k'
            ax.plot(i - 0.12, float(sh['value']), 'o', mfc='white', mec=color, ms=4, label='shared seed' if i == 0 else None)
            v, lo, hi = float(sp['value']), float(sp['lo']), float(sp['hi'])
            ax.errorbar(i + 0.12, v, yerr=[[v - lo], [hi - v]], fmt='o', ms=4, color=color, elinewidth=0.8,
                        label='split seeds (95% CI)' if i == 0 else None)
            data.append(dict(target=target, method=m, shared=float(sh['value']), split=v, split_lo=lo, split_hi=hi))
        data.append(dict(target=target, method='truth', shared='', split=float(t['value']), split_lo=float(t['lo']), split_hi=float(t['hi'])))
        ax.set_xticks(x, methods, rotation=25, ha='right')
        ax.set_title(target)
    axes[0].set_ylabel('Concordance with $\\Delta J$')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02))
    for ax, s in zip(axes, 'ab'):
        label(ax, s)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.1, 1, 1))
    save(fig, dest, 'fig3_e2_estimators', data)


def fig4(path, dest):
    rows = read(path)
    layers = ('vector', 'weighted', 'subset')
    methods = (('class_margin', GREY), ('image_history', BLUE), ('additive_loo', GREEN), ('fixed_other', ORANGE))
    data = []
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 4.0))
    for ax, target in zip(axes[0], ('DME', 'DRUSEN')):
        for m, color in methods:
            v = [float(pick(rows, kind='error', method=m, layer=l, target=target, set='stratified')['value']) for l in layers]
            ax.plot(layers, v, 'o-', ms=3.5, color=color, label=m)
            data += [dict(panel='error', target=target, method=m, layer=l, value=e) for l, e in zip(layers, v)]
        ax.set_title(f'{target}, stratified subsets')
        ax.set_ylabel('Relative error')
        ax.set_ylim(0.45, 0.95)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.03))
    ax = axes[1, 0]
    parts = (('additive_in', 'image mean', BLUE), ('residual_in', 'residual', ORANGE), ('two_cov', '2 cov', GREY))
    cells = [(t, b) for b in ('stratified', 'random') for t in ('DME', 'DRUSEN')]
    for k, (key, name, color) in enumerate(parts):
        v = [float(pick(rows, kind='variance_share', method=key, target=t, set=b)['value']) for t, b in cells]
        ax.bar(np.arange(len(cells)) + (k - 1) * 0.26, v, 0.26, color=color, label=name)
        data += [dict(panel='variance', target=t, set=b, method=key, value=e) for (t, b), e in zip(cells, v)]
    ax.set_xticks(np.arange(len(cells)), [f'{t}\n{b}' for t, b in cells])
    ax.set_ylabel('Share of Var(rt_deleted)')
    ax.set_ylim(0, 0.9)
    ax.legend(loc='upper center', ncol=3)
    ax = axes[1, 1]
    entries = [('image_history', 'two_stage', 'image_history\nvs $\\Delta J$', BLUE),
               ('residual_loo', 'two_stage', 'residual\nvs $\\Delta J$', ORANGE),
               ('rt_deleted', 'two_stage', 'rt_deleted\nvs $\\Delta J$', 'k'),
               ('residual_loo', 'residual_loo', 'residual\nacross seeds', GREY)]
    for k, target in enumerate(('DME', 'DRUSEN')):
        for i, (m, ref, name, color) in enumerate(entries):
            r = pick(rows, kind='corr', method=m, reference=ref, target=target, set='stratified',
                     scheme='stage1_split1', metric='rho')
            v, lo, hi = float(r['value']), float(r['lo']), float(r['hi'])
            ax.errorbar(i + (k - 0.5) * 0.25, v, yerr=[[v - lo], [hi - v]], fmt='os'[k], ms=4, color=color,
                        mfc=color if k == 0 else 'white', elinewidth=0.8)
            data.append(dict(panel='spearman', target=target, method=m, reference=ref, value=v, lo=lo, hi=hi))
    ax.plot([], [], 'o', color='k', ms=4, label='DME')
    ax.plot([], [], 's', color='k', mfc='white', ms=4, label='DRUSEN')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(range(len(entries)), [e[2] for e in entries])
    ax.set_ylabel('Spearman, split seeds')
    ax.legend(loc='upper left')
    for ax, s in zip(axes.flat, 'abcd'):
        label(ax, s)
    fig.tight_layout(h_pad=1.5, w_pad=1.5, rect=(0, 0, 1, 0.96))
    save(fig, dest, 'fig4_additivity', data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=RUNS)
    p.add_argument('--stage1', type=Path, default=RUNS / 'stage1_member_mixed/stage1_member_mixed.csv')
    p.add_argument('--e2', type=Path, default=RUNS / 'e2_new_subsets/e2_new_subsets.csv')
    p.add_argument('--additivity', type=Path, default=RUNS / 'e2_additivity/additivity.csv')
    p.add_argument('--dest', type=Path, required=True)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    fig1(a.stage1, a.dest)
    fig3(a.e2, a.dest)
    fig4(a.additivity, a.dest)
    fig2(a.runs, a.dest)
    print(a.dest, flush=True)


if __name__ == '__main__':
    main()
