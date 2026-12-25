"""Synthetic tests for sampling, exact derivatives, retraining and agreement metrics."""

import numpy as np
import torch
from torch.func import grad, hessian

from analyze import agreement, groups, paired, per_image, table
from run import group_masks
from simple_data import select
from solver import Model

# The first two classes share eligible IDs. Conflicting hashes and leading zeros exercise grouping.
rows = []
for c, ids in enumerate(([1, 2, 3, 4], [1, 2, 5, 6, 7, 8], range(9, 15), range(15, 19))):
    for i in ids:
        rows.append(dict(index=len(rows), patient=str(i).zfill(2 + c), md5=str(len(rows)), **{'class': c}))
for c in (0, 1):
    rows.append(dict(index=len(rows), patient='22', md5='conflict', **{'class': c}))
member, other = select(rows, 2, 4)
idx = np.r_[member, other]
assert len({int(rows[i]['patient']) for i in idx}) == 16
assert all(rows[i]['md5'] != 'conflict' for i in idx)
for group in [member, other]:
    assert np.array_equal([rows[i]['class'] for i in group], np.repeat(range(4), 2))
mask, _ = group_masks(np.repeat(range(4), 125), [0.05, 0.2, 0.5], 1, 0)
assert mask.sum(1).tolist() == [24, 100, 248]

torch.manual_seed(0)
n, d = 60, 10
x = torch.randn(2 * n, d, dtype=torch.float64)
y = torch.arange(2 * n) % 4
ones = torch.ones(n, dtype=torch.float64)
for width in (0, 6):
    m = Model(x[:n], y[:n], width, 0.05)
    theta, gnorm = m.fit(ones, 0)
    h = m.hessian(theta)
    assert gnorm <= 1e-10 and torch.linalg.eigvalsh(h)[0] > 0
    torch.testing.assert_close(h, hessian(m.objective)(theta, ones), rtol=1e-10, atol=1e-12)
    w = ones.clone()
    w[3] = 0
    torch.testing.assert_close(m.grad(theta, w), grad(m.objective)(theta, w))
    v = torch.randn_like(theta)
    torch.testing.assert_close(m.hvp(theta, w, v), hessian(m.objective)(theta, w) @ v)
    hinv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    base = m.outputs(theta, x, y)
    pred = m.output_grads(theta, x, y) @ (hinv @ m.train_grads(theta)[3]) / n
    errors = []
    for eps in (1, 0.1, 0.01, 0.001):
        w[3] = 1 - eps
        new, gn = m.newton(theta, w, hinv, tol=1e-13)
        assert gn < 1e-10
        if eps == 1:
            deleted = new
        errors.append(float(((m.outputs(new, x, y) - base) / eps - pred).norm() / pred.norm()))
    assert errors[3] < errors[2] / 5 < errors[1] / 25, errors
    keep = torch.arange(n) != 3
    reduced = Model(x[:n][keep], y[:n][keep], width, 0.05 * n / (n - 1))
    assert reduced.grad(deleted, ones[keep]).norm() < 1e-10
    if width == 0:
        independent, gn = reduced.fit(ones[keep], 17)
        torch.testing.assert_close(independent, deleted, rtol=1e-7, atol=1e-8)
    print('width', width, 'relative errors:', ' '.join(f'{e:.3g}' for e in errors))

# Query-level ranks are invariant to the monotone CE -> 1-p map.
rng = np.random.default_rng(0)
pred, actual = rng.normal(size=(2, n, 2 * n)) * 0.02
p = rng.uniform(0.01, 0.99, size=2 * n)
use = groups(np.eye(n, dtype=bool), True)['member_other']
np.testing.assert_allclose(
    per_image(pred, actual, use), per_image(p * pred, -p * np.expm1(-actual), use), equal_nan=True
)
test = agreement(2 * actual.ravel(), actual.ravel())
np.testing.assert_allclose([test['pearson'], test['ratio'], test['rel_l2'], test['slope0']], [1, 2, 1, 2])
labels = np.tile(np.arange(n) % 4, 2)
check = paired(actual, actual, labels, np.eye(n, dtype=bool), rng, 100)
assert check['delta_rel_l2'] == 0 and abs(check['delta_B']) < 1e-12
# A failed warm fit removes one deletion, keeping the original query identities.
valid = np.ones((2, n), dtype=bool)
valid[0, 7] = False
warm = actual.copy()
warm[7] = np.nan
effects = {
    'y': labels,
    'masks': np.eye(n, dtype=bool),
    'frac': np.zeros(n),
    'valid': valid,
    'base': np.zeros((2, 2 * n)),
    'pred': np.stack([actual] * 2),
    'plug': np.stack([actual] * 2),
    'actual': np.stack([warm] * 2),
    'scratch': np.stack([actual] * 2),
}
metrics, pairs, _ = table(effects, {'res': 4, 'width': 6, 'lam': 0.05}, 25)
for row in metrics:
    size = n - 1 if row['truth'] == 'warm' else n
    assert row['valid_deletions'] == size and row['rel_l2'] == 0
    if row['group'] == 'member_self':
        assert row['cells'] == size
for row in pairs:
    assert row['pairs'] == n and row['delta_rel_l2'] == 0
    assert row['min_deletions'] == (n - 2 if row['truth'] == 'warm' else n - 1)
    assert row['max_deletions'] == n - 1
print('passed')
