"""Aggregation, class mean/residual accuracy and seed variability on the archived 32 subsets."""
from itertools import combinations

import numpy as np

import nsub_common as C

KS = (1, 3, 10, 30, 100, 300, 1000)


def rho(x, y):
    return (C.ranks(x) * C.ranks(y)).sum(-1)


def class_split(x, labels):
    """Orthogonal class-mean projection over the last (image) axis."""
    c = np.empty_like(x)
    for k in np.unique(labels):
        mask = labels == k
        c[..., mask] = x[..., mask].mean(-1, keepdims=True)
    return c, x - c


def ratio(x, y):
    return float(x / y) if y != 0 else np.nan


def variance_components(truth, labels):
    """Unbiased moments under additive iid seed errors, allowing correlated images.

    Project EACH seed before estimating class-mean and residual noise separately.
    Finite-panel signal estimates are left signed rather than clipped.
    """
    s = truth - truth.mean(1, keepdims=True)
    n, _, r = s.shape
    cs, us = class_split(s, labels)
    noise = lambda x: np.var(x, axis=0, ddof=1).mean()
    nc, nu = noise(cs), noise(us)
    vc, vu = (cs.mean(0) ** 2).mean() - nc / n, (us.mean(0) ** 2).mean() - nu / n
    total = vc + vu + nc + nu
    nm = np.var(s.mean(-1), axis=0, ddof=1).mean()
    return dict(signal_c=vc, signal_u=vu, noise_c=nc, noise_u=nu,
                share_c=ratio(vc, total), share_u=ratio(vu, total), share_e=ratio(nc + nu, total),
                u_reliability_model_8=ratio(vu, vu + nu / 8),
                u_reliability_model_3=ratio(vu, vu + nu / 3),
                noise_of_image_mean=nm, independent_noise_of_image_mean=(nc + nu) / r,
                mean_offdiagonal_noise_cov=(r * nm - nc - nu) / (r - 1),
                noise_cross_image_corr=ratio((r * nm - nc - nu) / (r - 1), nc + nu))


def truth_reliability(truth, labels):
    """4 vs 4 for eight seeds, 1 vs 1 for three, matched raw/residual support per split."""
    n = len(truth)
    if n == 8:
        splits = [(a, tuple(i for i in range(n) if i not in a)) for a in combinations(range(n), 4)]
        splits = [(a, b) for a, b in splits if a < b]
    else:
        splits = [((a,), (b,)) for a, b in combinations(range(n), 2)]
    raw, residual, sizes = [], [], []
    for a, b in splits:
        x, y = truth[list(a)].mean(0), truth[list(b)].mean(0)
        ux, uy = class_split(x, labels)[1], class_split(y, labels)[1]
        r, u = rho(x.T, y.T), rho(ux.T, uy.T)
        valid = np.isfinite(r) & np.isfinite(u)
        raw.append(r[valid].mean())
        residual.append(u[valid].mean())
        sizes.append(valid.sum())
    return dict(truth_seeds_available=n, seeds_per_half=len(splits[0][0]), splits=len(splits),
                rho_truth=np.mean(raw), rho_truth_residual=np.mean(residual),
                valid_images_min=min(sizes), valid_images_max=max(sizes))


def amplitude(p, t):
    """A and B within quartiles of truth amplitude (SD over subsets), and amplitude-weighted B."""
    w = t.std(0)
    q = np.searchsorted(np.quantile(w, [.25, .5, .75]), w, side='right')
    b = rho(p.T, t.T)
    rows = [dict(quartile=k + 1, images=int((q == k).sum()), median_amplitude=float(np.median(w[q == k])),
                 rho_A=rho(p[:, q == k].mean(1), t[:, q == k].mean(1)), rho_B=np.nanmean(b[q == k]))
            for k in range(4)]
    ok = np.isfinite(b)
    rows.append(dict(quartile='all', images=int(ok.sum()), rho_A=rho(p.mean(1), t.mean(1)), rho_B=b[ok].mean(),
                     rho_B_amplitude_weighted=(w[ok] * b[ok]).sum() / w[ok].sum()))
    return rows


def analyze_target(pred, truth, labels, draws, rng):
    panels = {8: truth.mean(0), 3: truth[:3].mean(0)}
    valid = np.ptp(pred, axis=0) > 0
    for t in panels.values():
        valid &= np.ptp(t, axis=0) > 0
    p, lab = pred[:, valid], labels[valid]
    cp, up = class_split(p, lab)
    n = p.shape[1]
    # Same support and random groups for both truth panels.
    groups = {k: [rng.choice(n, k, replace=False) for _ in range(draws)] for k in KS if 1 < k < n}
    curve, components, amp = [], [], []
    for ns, all_t in panels.items():
        t = all_t[:, valid]
        ct, ut = class_split(t, lab)
        raw, resid = rho(p.T, t.T), rho(up.T, ut.T)
        same = np.isfinite(raw) & np.isfinite(resid)
        record = dict(truth_seeds=ns, images_all=pred.shape[1], images_matched=n,
                      rho_A_all=rho(pred.mean(1), all_t.mean(1)),
                      rho_B_all_defined=np.nanmean(rho(pred.T, all_t.T)),
                      rho_A_matched=rho(p.mean(1), t.mean(1)), rho_B_matched=raw.mean(),
                      residual_valid_images=same.sum(), rho_B_residual_support=raw[same].mean(),
                      rho_residual=resid[same].mean())
        for c in np.unique(lab):
            i = np.flatnonzero(lab == c)[0]
            record[f'rho_class{c}'] = rho(cp[:, i], ct[:, i])
        components.append(record)
        amp += [dict(truth_seeds=ns, **r) for r in amplitude(p, t)]
        for k in sorted(set([1, *groups, n])):
            if k == 1:
                values = raw
            elif k == n:
                values = np.array([record['rho_A_matched']])
            else:
                values = np.array([rho(p[:, ix].mean(1), t[:, ix].mean(1)) for ix in groups[k]])
            curve.append(dict(truth_seeds=ns, images_matched=n, k=k, draws=len(values),
                              valid_draws=np.isfinite(values).sum(), rho_mean=np.nanmean(values),
                              group_q025=np.nanquantile(values, .025),
                              group_q975=np.nanquantile(values, .975)))
    return curve, components, amp


def plot_curve(dest, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
    for ax, target in zip(axes, ('one_minus_py', 'ce')):
        for ns, color in ((8, '#1769aa'), (3, '#c55a11')):
            data = [r for r in rows if r['target'] == target and r['truth_seeds'] == ns]
            k = [r['k'] for r in data]
            ax.plot(k, [r['rho_mean'] for r in data], 'o-', color=color, label=f'{ns} truth seeds')
            ax.fill_between(k, [r['group_q025'] for r in data], [r['group_q975'] for r in data],
                            color=color, alpha=.12)
        ax.set(xscale='log', ylim=(-1, 1), title='1 - p(y)' if target == 'one_minus_py' else 'CE',
               xlabel='Images averaged (fixed valid support)')
        ax.axhline(0, color='0.75', lw=.6)
        ax.legend(frameon=False)
    axes[0].set_ylabel('Spearman over 32 subsets')
    fig.text(.5, .01, 'Shading: 2.5th to 97.5th percentiles across image groups', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(dest / 'agg_curve.png', dpi=180)
    plt.close(fig)


def main():
    p = C.parser(__doc__)
    p.add_argument('--draws', type=int, default=500)
    a = p.parse_args()
    images = C.Images(a.runs)
    j, n = images.M.shape
    non = np.arange(n, len(images.y))
    labels = images.y[non]
    truth = {'one_minus_py': [], 'ce': []}
    for seed in C.SEEDS:
        for target, key in (('one_minus_py', 'raw'), ('ce', 'log_raw')):
            base = images.load(seed, key=key)[non, labels]
            truth[target].append(base - np.stack([images.load(seed, i, key)[non, labels] for i in range(j)]))
    pred = {'one_minus_py': [], 'ce': []}
    for seed in C.PANEL:
        dp, ce = C.interface_tangent(a.runs, images, seed)
        pred['one_minus_py'].append(-dp[:, non, labels])
        pred['ce'].append(ce[:, non])
    curve, components, amplitudes, variance, reliability = [], [], [], [], []
    for target in truth:
        s, pm = np.stack(truth[target]), np.mean(pred[target], axis=0)
        cr, co, am = analyze_target(pm, s, labels, a.draws, np.random.default_rng(C.RNG_SEED))
        curve += [dict(target=target, **r) for r in cr]
        components += [dict(target=target, **r) for r in co]
        amplitudes += [dict(target=target, **r) for r in am]
        variance.append(dict(target=target, **variance_components(s, labels)))
        for panel in (s, s[:3]):
            reliability.append(dict(target=target, **truth_reliability(panel, labels)))
    for name, rows in (('curve', curve), ('components', components), ('amplitude', amplitudes), ('variance', variance),
                       ('truth_reliability', reliability)):
        C.write(a.dest / f'agg_{name}.csv', rows)
    plot_curve(a.dest, curve)
    print(f'Aggregation results: {a.dest}', flush=True)


if __name__ == '__main__':
    main()
