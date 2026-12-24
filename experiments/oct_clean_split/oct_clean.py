"""Clean OCT data version: numeric patient IDs, content hashes, per-model training-set normalization.

The old loader (src/data.py) is left unchanged so archived runs keep their split and normalization.
Images are stored once as uint8 in the pool order of manifest.csv. A model's inputs are
(x / 255 - mean) / std with the mean and std of that model's full training set.
"""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ('CNV', 'DME', 'DRUSEN', 'NORMAL')
IMG_SIZE = 128


def scan(data_root):
    """All OCT2017 files as (relative path, class index, numeric patient ID)."""
    records = []
    for ci, cls in enumerate(CLASSES):
        for part in ('train', 'test', 'val'):
            for path in sorted((data_root / part / cls).glob('*.jpeg')):
                records.append((str(path.relative_to(data_root)), ci, str(int(path.stem.split('-')[1]))))
    return records


def read_image(path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as orig:
        img = orig.convert('L').resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(img, dtype=np.uint8), hashlib.md5(data).hexdigest()


def train_stats(images, idx):
    x = images[np.asarray(idx)]
    return float(x.mean(dtype=np.float64) / 255.), float(x.std(dtype=np.float64) / 255.)


def load(split_dir, model):
    """Normalized (X_train, y_train, X_test, y_test) for model 'target' or a shadow index."""
    split_dir = Path(split_dir)
    split = json.loads((split_dir / 'clean_split.json').read_text())
    images = np.load(split_dir / 'images_uint8.npy', mmap_mode='r')
    with (split_dir / 'manifest.csv').open() as f:
        y = np.array([int(r['class']) for r in csv.DictReader(f)])
    if model == 'target':
        train, test, norm = split['target_train_idx'], split['target_test_idx'], split['norm']['target']
    else:
        s = split['shadow_models'][model]
        train, test, norm = s['train_idx'], s['test_idx'], split['norm'][f'shadow_{model}']

    def prep(idx):
        x = images[np.asarray(idx)].astype(np.float32) / 255.0
        return ((x - norm['mean']) / norm['std'])[:, None]

    return prep(train), y[train], prep(test), y[test]
