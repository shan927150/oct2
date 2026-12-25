"""Balanced, disjoint numeric IDs from the clean OCT pool. Each ID contributes one scan."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

CLASSES = ('CNV', 'DME', 'DRUSEN', 'NORMAL')


def select(rows, per_class, seed):
    """A random ordering plus bipartite matching lets multi-class IDs fill one slot each."""
    rng = np.random.default_rng(seed)
    labels = defaultdict(set)
    for r in rows:
        labels[r['md5']].add(int(r['class']))
    images = defaultdict(list)
    for r in rows:
        if len(labels[r['md5']]) == 1:  # identical files with two labels are left out
            images[int(r['patient']), int(r['class'])].append(int(r['index']))

    patients = rng.permutation(sorted({p for p, _ in images}))
    eligible = np.array([[(p, c) in images for p in patients] for c in range(4)])
    # A collection of k classes needs 2 * per_class * k distinct IDs in its union.
    subsets = [[c for c in range(4) if m & (1 << c)] for m in range(1, 16)]
    cap = min(eligible[s].any(0).sum() // (2 * len(s)) for s in subsets)
    print(
        'Eligible IDs:',
        dict(zip(CLASSES, eligible.sum(1).tolist())),
        'maximum balanced count per class and role:',
        int(cap),
    )
    if not 2 <= per_class <= cap:
        raise ValueError(f'Requested {per_class} per class and role. Use PER_CLASS={cap} for this pool.')

    slots = np.repeat(np.arange(4), 2 * per_class)
    assigned = maximum_bipartite_matching(csr_matrix(eligible[slots]), perm_type='column')
    if (assigned < 0).any():
        raise ValueError('Incomplete ID assignment')
    panel = []
    for c in range(4):
        selected = patients[assigned[slots == c]]
        rng.shuffle(selected)  # role is random within the selected IDs of each class
        panel.append([rng.choice(images[p, c]) for p in selected])
    panel = np.asarray(panel)
    return panel[:, :per_class].ravel(), panel[:, per_class:].ravel()


def make_panel(split_dir, per_class, seed):
    with (Path(split_dir) / 'manifest.csv').open() as f:
        rows = list(csv.DictReader(f))
    idx = np.concatenate(select(rows, per_class, seed))
    y = np.array([int(rows[i]['class']) for i in idx])
    # Only members enter resolution/L2 selection. Every class has the same holdout size.
    n_val = max(1, round(per_class / 5))
    validation = np.tile(np.arange(per_class) < n_val, 4)
    return {'idx': idx, 'y': y, 'validation': validation, 'data_seed': seed}


def load(split_dir, panel, res, screen=False):
    """For screening, train/validate inside the member panel. For LOO, train on all members."""
    idx, y, val = panel['idx'], panel['y'], panel['validation']
    n = len(val)
    if screen:
        order = np.r_[np.flatnonzero(~val), np.flatnonzero(val)]
        idx, y, n = idx[order], y[order], int((~val).sum())
    images = np.load(Path(split_dir) / 'images_uint8.npy', mmap_mode='r')
    small = [
        np.asarray(Image.fromarray(images[i].astype('float32')).resize((res, res), Image.Resampling.BOX))
        for i in idx
    ]
    x = np.stack(small).reshape(len(idx), -1).astype(np.float64) / 255.0
    mean, std = x[:n].mean(), x[:n].std()
    return (x - mean) / std, y, n, {'pixel_mean': mean, 'pixel_std': std}
