"""Stage 1 OCT. Select settings on training data, then evaluate raw IF against retraining."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

import simple_data
from solver import Model

TOL = 1e-8  # inclusion criterion for the reference fits


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def results(m, theta, gnorm, x, y, screen=False):
    n = m.n
    ce = m.ce(theta, x, y).cpu().numpy()
    p = np.exp(-ce)
    ranks = rankdata(-ce)
    auc = (ranks[:n].sum() - n * (n + 1) / 2) / (n * (len(ce) - n))
    hit = (m.logits(theta, x).argmax(1) == y).double().cpu().numpy()
    stats = {
        'parameters': m.p,
        'grad_norm': gnorm,
        'converged': gnorm <= TOL,
        'n_train': n,
        'acc_train': hit[:n].mean(),
    }
    if screen:
        return dict(
            **stats,
            n_val=len(y) - n,
            acc_val=hit[n:].mean(),
            ce_val=ce[n:].mean(),
            median_p_train=np.median(p[:n]),
            median_p_val=np.median(p[n:]),
            loss_auc_train_val=auc,
        )
    return dict(
        **stats,
        acc_member=hit[:n].mean(),
        acc_nonmember=hit[n:].mean(),
        median_p_member=np.median(p[:n]),
        median_p_nonmember=np.median(p[n:]),
        loss_attack_auc=auc,
    )


def prepare(a):
    if a.screen:
        panel = simple_data.make_panel(a.split, a.per_class, a.data_seed)
        np.savez(a.out / 'panel.npz', **panel)
        return panel
    with np.load(a.panel or a.out / 'panel.npz') as f:
        panel = dict(f)
    a.per_class = len(panel['validation']) // 4
    a.data_seed = int(panel['data_seed'])
    return panel


def group_masks(y, fractions, n_subsets, seed):
    """Keep equal deletion counts per class. Use the realized fraction in all reports."""
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(y == c) for c in np.unique(y)]
    masks, requested = [], []
    for f in fractions:
        count = round(f * len(classes[0]))
        if not 0 < count < len(classes[0]):
            raise ValueError(f'{f} selects {count} of {len(classes[0])} per class')
        for _ in range(n_subsets):
            m = np.zeros(len(y), bool)
            for rows in classes:
                m[rng.choice(rows, count, replace=False)] = True
            masks.append(m)
            requested.append(f)
    return np.array(masks), np.array(requested)


def small_steps(model, theta, hinv, pred_i, base, x, y):
    """Compare two finite downweights with the derivative at the full fit."""
    rows = []
    for i in np.linspace(0, model.n - 1, min(20, model.n), dtype=int):
        for eps in (0.01, 0.001):
            w = x.new_ones(model.n)
            w[i] -= eps
            new, gn = model.newton(theta, w, hinv, tol=1e-13)
            actual = (model.outputs(new, x, y) - base) / eps
            err = (actual - pred_i[:, i]).norm(dim=1)
            scale = actual.norm(dim=1)
            for t, target in enumerate(('CE', '1-p')):
                rows.append(
                    {
                        'image': int(i),
                        'eps': eps,
                        'target': target,
                        'grad_norm': gn,
                        'converged': gn <= TOL,
                        'error': float(err[t]),
                        'reference': float(scale[t]),
                        'rel_l2': float(err[t] / scale[t]) if scale[t] > 0 else np.nan,
                    }
                )
    return rows


def deletion(a, panel, model, theta, x, y, info):
    start = time.monotonic()
    out = a.out / 'r{res}_w{width}_l{lam:g}'.format(**info)
    out.mkdir(parents=True, exist_ok=True)
    if not info['converged']:
        (out / 'info.json').write_text(json.dumps(info, indent=2))
        print('Full fit did not converge. Skipping this L2 value.')
        return
    n = model.n
    if a.fractions:
        masks, requested = group_masks(panel['y'][:n], a.fractions, a.n_subsets, a.design_seed)
        frac = masks.mean(1)
    else:
        masks = np.eye(n, dtype=bool)
        frac = requested = np.zeros(n)
    h = model.hessian(theta)
    if not model.width:
        eig = torch.linalg.eigvalsh(h)
        info.update(hessian_min=float(eig[0]), hessian_max=float(eig[-1]))
    chol, flag = torch.linalg.cholesky_ex(h)
    del h
    if int(flag):
        raise RuntimeError(f'Full Hessian failed Cholesky at pivot {int(flag)}. See full fit above.')
    hinv = torch.cholesky_inverse(chol)
    del chol
    base = model.outputs(theta, x, y)
    dtheta = model.train_grads(theta) @ hinv / n
    pred_i = torch.stack([dtheta @ s.T for s in model.output_grads(theta, x, y)])
    if not a.fractions:
        steps = small_steps(model, theta, hinv, pred_i, base, x, y)
        write(out / 'small_steps.csv', steps)
        info['step_not_converged'] = sum(not s['converged'] for s in steps if s['target'] == 'CE')
        for eps in (0.01, 0.001):
            for t in ('CE', '1-p'):
                r = [s for s in steps if s['target'] == t and s['eps'] == eps and s['converged']]
                num = np.linalg.norm([s['error'] for s in r])
                den = np.linalg.norm([s['reference'] for s in r])
                key = f'step_{t}_{eps}'
                info[key] = num / den if den else None
                print(key, 'relative L2', info[key])
    d = torch.as_tensor(masks, device=x.device, dtype=x.dtype)
    pred = torch.einsum('ji,tiz->tjz', d, pred_i) if a.fractions else pred_i
    actual, plug = torch.empty_like(pred), torch.empty_like(pred)
    scratch = torch.empty_like(pred) if a.scratch else None
    gn = np.empty((1 + int(a.scratch), len(masks)))
    for j in range(len(masks)):
        w = 1 - d[j]
        new, gn[0, j] = model.newton(theta, w, hinv)
        actual[:, j] = model.outputs(new, x, y) - base
        delta = d[j] @ dtheta if a.fractions else dtheta[j]
        plug[:, j] = model.outputs(theta + delta, x, y) - base
        if a.scratch:
            new, gn[1, j] = model.fit(w, a.init_seed)
            scratch[:, j] = model.outputs(new, x, y) - base
        if (j + 1) % 50 == 0:
            print(f'{j + 1}/{len(masks)} retrained, {time.monotonic() - start:.1f} s', flush=True)
    valid = np.isfinite(gn) & (gn <= TOL)
    info.update(
        retrain_grad_norm_max=float(gn[0].max()),
        not_converged=int((~valid).sum()),
        warm_failed=int((~valid[0]).sum()),
        seconds=time.monotonic() - start,
    )
    arrays = {'actual': actual, 'pred': pred, 'plug': plug, 'base': base, 'y': y}
    if a.scratch:
        arrays['scratch'] = scratch
        info['scratch_grad_norm_max'] = float(gn[1].max())
        info['scratch_failed'] = int((~valid[1]).sum())
    info['args'] = vars(a)
    np.savez(
        out / 'effects.npz',
        masks=masks,
        frac=frac,
        requested=requested,
        idx=panel['idx'],
        retrain_grad_norm=gn,
        valid=valid,
        **{k: v.cpu().numpy() for k, v in arrays.items()},
    )
    (out / 'info.json').write_text(json.dumps(info, default=str, indent=2))
    print(out, 'max retraining gradient norm', gn.max(), 'not converged', info['not_converged'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', type=Path, default=Path('/u/yli103/oct2-pathway2-runs/A/clean_split_v1'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--screen', action='store_true', help='draw panel, fit resolutions on train/validation')
    p.add_argument('--panel', type=Path, help='panel.npz from screen')
    p.add_argument('--res', type=int, nargs='+', default=[16])
    p.add_argument('--width', type=int, nargs='+', default=[0])
    p.add_argument('--lam', type=float, nargs='+', default=[0.01])
    p.add_argument('--per-class', type=int, default=125)
    p.add_argument('--fractions', type=float, nargs='+', help='run group deletions separately from LOO')
    p.add_argument('--n-subsets', type=int, default=200)
    p.add_argument('--scratch', action='store_true')
    p.add_argument('--data-seed', type=int, default=0)
    p.add_argument('--init-seed', type=int, default=0)
    p.add_argument('--design-seed', type=int, default=0)
    a = p.parse_args()
    if min(a.lam) <= 0:
        p.error('The full softmax Hessian needs positive L2.')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    a.out.mkdir(parents=True, exist_ok=True)
    panel = prepare(a)
    rows = []
    for res in a.res:
        x, y, n, stats = simple_data.load(a.split, panel, res, screen=a.screen)
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        for width in a.width:
            for lam in a.lam:
                model = Model(x[:n], y[:n], width, lam)
                theta, gnorm = model.fit(x.new_ones(n), a.init_seed)
                info = dict(
                    res=res, width=width, lam=lam, **stats, **results(model, theta, gnorm, x, y, a.screen)
                )
                print(' '.join(f'{k}={v:.5g}' for k, v in info.items()), flush=True)
                if a.screen:
                    rows.append(info)
                else:
                    deletion(a, panel, model, theta, x, y, info)
    if a.screen:
        write(a.out / 'screen.csv', rows)
        print(a.out / 'screen.csv')


if __name__ == '__main__':
    main()
