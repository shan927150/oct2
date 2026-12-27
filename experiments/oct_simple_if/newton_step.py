"""Same first-order formula with the Hessian of the retained images in place of the full Hessian.

IF:          dtheta_D = H^-1 (1/n) sum_{i in D} grad CE_i,      H over all training images
Newton step: dtheta_D = H_D^-1 (1/n) sum_{i in D} grad CE_i,    H_D over the retained images
Both use the full solution only and have no tuning parameter. Softmax regression only.
Reads the finished effects.npz files, keeps their retrained changes and writes the new prediction
next to them, so that analyze.py applies unchanged. The change in H_D is the only difference.
Usage: python3 newton_step.py PACKAGE OUT STAGE    e.g. experiments/oct_simple_if $out lr_r16
"""
from pathlib import Path
import json
import shutil
import sys

import numpy as np
import torch

pkg, out, stage = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
split = Path(sys.argv[4]) if len(sys.argv) > 4 else Path('/u/yli103/oct2-pathway2-runs/A/clean_split_v1')
sys.path.insert(0, str(pkg))
import simple_data
from solver import Model


def hessian(m, prob, w):
    h = m.x.new_empty(m.p, m.p)
    for a in range(m.k):
        for b in range(a + 1):
            u = w * prob[:, a] * (float(a == b) - prob[:, b])
            block = m.X.T @ (u[:, None] * m.X) / m.n
            h[a::m.k, b::m.k] = block
            h[b::m.k, a::m.k] = block.T
    h.diagonal().add_(m.lam)
    return h


with np.load(out / 'panel.npz') as f:
    panel = dict(f)
for path in sorted((out / stage).glob('r*_w0_l*/effects.npz')):
    info = json.loads((path.parent / 'info.json').read_text())
    with np.load(path) as f:
        e = dict(f)
    x, y, n, _ = simple_data.load(split, panel, info['res'])
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    m = Model(x[:n], y[:n], 0, info['lam'])
    theta, _ = m.fit(x.new_ones(n), 0)
    base = m.outputs(theta, x, y)
    assert np.abs(base.numpy() - e['base']).max() < 1e-6  # the same full model as in the run
    prob = m.logits(theta, m.x).softmax(1)
    g, slope = m.train_grads(theta), m.output_grads(theta, x, y)
    for j, mask in enumerate(torch.from_numpy(e['masks'])):
        d = mask.to(x)
        step = torch.linalg.solve(hessian(m, prob, 1 - d), d @ g / n)
        e['pred'][:, j] = (slope @ step).numpy()
        e['plug'][:, j] = (m.outputs(theta + step, x, y) - base).numpy()
    new = out / f'{stage}_newton' / path.parent.name
    new.mkdir(parents=True, exist_ok=True)
    np.savez(new / 'effects.npz', **e)
    shutil.copy(path.parent / 'info.json', new)
    print(new, flush=True)
