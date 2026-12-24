"""Build the clean 40k OCT split (10-30 meeting rules). CPU only, no training.

1. Group images by the numeric patient ID (no class prefix).
2. Patient-level subsample of the pool, then the existing class-stratified patient split
   (src/split.py make_group_split_indices). Shadows may still share images, as before.
3. Check numeric ID and content md5 overlap. Overlapping images stay in test and are dropped
   from train. Shadow images that match any target image are dropped from that shadow.
4. Mean and std of each model's own training set.
Outputs: manifest.csv, images_uint8.npy, clean_split.json, report.json.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import oct_clean as O

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from split import make_group_split_indices  # noqa: E402


def subsample(records, n_total, seed):
    """Shuffle canonical IDs once and stop before the first group exceeding the cap."""
    by_patient = {}
    for i, r in enumerate(records):
        by_patient.setdefault(r[2], []).append(i)
    patients = sorted(by_patient)
    keep, count = [], 0
    for p in np.random.default_rng(seed).permutation(patients):
        n = len(by_patient[p])
        if count + n > n_total:
            break
        keep.extend(by_patient[p])
        count += n
    return sorted(keep)


def keys(idx, pid, md5):
    return {pid[i] for i in idx}, {md5[i] for i in idx}


def drop(idx, pids, md5s, pid, md5):
    return [i for i in idx if pid[i] not in pids and md5[i] not in md5s]


def overlap(a, b, pid, md5):
    (pa, ma), (pb, mb) = keys(a, pid, md5), keys(b, pid, md5)
    return dict(patients=len(pa & pb), md5=len(ma & mb))


def check(split, pid, md5):
    target = split['target_train_idx'] + split['target_test_idx']
    out = {'target_train_test': overlap(split['target_train_idx'], split['target_test_idx'], pid, md5)}
    for k, s in enumerate(split['shadow_models']):
        out[f'shadow_{k}_train_test'] = overlap(s['train_idx'], s['test_idx'], pid, md5)
        out[f'shadow_{k}_target'] = overlap(s['train_idx'] + s['test_idx'], target, pid, md5)
    return out


def enforce(split, pid, md5):
    tr, te = split['target_train_idx'], split['target_test_idx']
    split['target_train_idx'] = drop(tr, *keys(te, pid, md5), pid, md5)
    split['meta'].update(actual_target_train_size=len(split['target_train_idx']),
                         actual_target_test_size=len(te))
    target_keys = keys(split['target_train_idx'] + te, pid, md5)
    for s in split['shadow_models']:
        s['train_idx'] = drop(s['train_idx'], *target_keys, pid, md5)
        s['test_idx'] = drop(s['test_idx'], *target_keys, pid, md5)
        s['train_idx'] = drop(s['train_idx'], *keys(s['test_idx'], pid, md5), pid, md5)


def sizes(split, y, pid):
    def one(idx):
        return dict(images=len(idx), ids=len({pid[i] for i in idx}),
                    per_class=np.bincount(y[idx], minlength=len(O.CLASSES)).tolist())
    out = {'target_train': one(split['target_train_idx']), 'target_test': one(split['target_test_idx'])}
    for k, s in enumerate(split['shadow_models']):
        out[f'shadow_{k}_train'], out[f'shadow_{k}_test'] = one(s['train_idx']), one(s['test_idx'])
    return out


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def duplicate_summary(md5, pid, y):
    counts = Counter(md5)
    repeated = {h for h, n in counts.items() if n > 1}
    def conflicts(values):
        pairs = {(h, v) for h, v in zip(md5, values) if h in repeated}
        return sum(n > 1 for n in Counter(h for h, _ in pairs).values())
    return dict(groups=len(repeated), rows=sum(counts[h] for h in repeated),
                extra_rows=len(md5) - len(counts), cross_id_groups=conflicts(pid),
                cross_label_groups=conflicts(y))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('/u/yli103/mi_attack_oct/data/OCT2017'))
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--n-total', type=int, default=40000)
    p.add_argument('--target-size', type=int, default=2000)
    p.add_argument('--shadow-size', type=int, default=2000)
    p.add_argument('--n-shadow', type=int, default=5)
    p.add_argument('--seed', type=int, default=42005)
    a = p.parse_args()

    records = O.scan(a.data_root)
    pool = [records[i] for i in subsample(records, a.n_total, a.seed)]
    print(f'{len(records)} images, {len({r[2] for r in records})} numeric IDs; pool {len(pool)} images', flush=True)

    images = np.empty((len(pool), O.IMG_SIZE, O.IMG_SIZE), np.uint8)
    md5 = []
    for i, (rel, _, _) in enumerate(pool):
        images[i], h = O.read_image(a.data_root / rel)
        md5.append(h)
        if (i + 1) % 5000 == 0:
            print(f'  read {i + 1}/{len(pool)}', flush=True)
    y = np.array([r[1] for r in pool])
    pid = [r[2] for r in pool]
    ids = {p: k for k, p in enumerate(sorted(set(pid)))}
    groups = np.array([ids[p] for p in pid])
    duplicates = duplicate_summary(md5, pid, y)

    split = make_group_split_indices(y, groups, a.target_size, a.n_shadow, random_seed=a.seed,
                                     shadow_data_size=a.shadow_size)
    before = check(split, pid, md5)
    initial = sizes(split, y, pid)
    # Across roles, target takes precedence even when a shadow test image matches target train.
    cross_test = [overlap(split['target_train_idx'], s['test_idx'], pid, md5)
                  for s in split['shadow_models']]
    enforce(split, pid, md5)
    after = check(split, pid, md5)
    final = sizes(split, y, pid)

    norm = {'target': dict(zip(('mean', 'std'), O.train_stats(images, split['target_train_idx'])))}
    for k, s in enumerate(split['shadow_models']):
        norm[f'shadow_{k}'] = dict(zip(('mean', 'std'), O.train_stats(images, s['train_idx'])))
    split['norm'] = norm
    split['meta'].update(version='clean_split_v1', data_root=str(a.data_root), n_total=a.n_total,
                         n_pool=len(pool),
                         grouping='numeric patient ID', normalization="each model's full training set",
                         dedup='test priority within model, target priority across target and shadow')

    a.dest.mkdir(parents=True, exist_ok=True)
    with (a.dest / 'manifest.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['index', 'path', 'class', 'patient', 'md5'])
        w.writerows((i, rel, ci, p, h) for i, ((rel, ci, p), h) in enumerate(zip(pool, md5)))
    np.save(a.dest / 'images_uint8.npy', images)
    (a.dest / 'clean_split.json').write_text(json.dumps(split))
    report = dict(n_files=len(records), n_ids=len({r[2] for r in records}), n_pool=len(pool),
                  n_pool_ids=len(ids), duplicate_md5=duplicates, overlap_before=before, overlap_after=after,
                  target_train_vs_shadow_test_before=cross_test, sizes_before=initial, sizes=final,
                  removed={k: initial[k]['images'] - v['images'] for k, v in final.items()},
                  norm=norm, meta=split['meta'],
                  sha256={f: sha256(a.dest / f) for f in ('manifest.csv', 'images_uint8.npy', 'clean_split.json')})
    (a.dest / 'report.json').write_text(json.dumps(report, indent=2))

    print(f"\npool {len(pool)} images, {len(ids)} numeric IDs. Duplicate file MD5: {duplicates}")
    print('overlap (patients / md5)   before -> after')
    for k in before:
        b, c = before[k], after[k]
        print(f"{k:22s} {b['patients']:4d} / {b['md5']:4d}  ->  {c['patients']:4d} / {c['md5']:4d}")
    print('\nset sizes (images, IDs, removed rows, per class CNV/DME/DRUSEN/NORMAL)')
    for k, v in report['sizes'].items():
        print(f"{k:16s} {v['images']:5d}  {v['ids']:4d}  {report['removed'][k]:4d}  {v['per_class']}")
    print('\ntraining-set normalization (mean, std)')
    for k, v in norm.items():
        print(f"{k:10s} {v['mean']:.4f} {v['std']:.4f}")
    print(a.dest)


if __name__ == '__main__':
    main()
