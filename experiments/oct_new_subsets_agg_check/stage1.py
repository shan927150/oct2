"""Train the half-data CNNs for the new masks with the reviewed v3 training code; save the shadow-3
interface probabilities (raw weights). task = Stage-1 seed x chunk of subsets; finished subsets are skipped."""
import argparse
import sys
from pathlib import Path

import numpy as np

import nsub_common as C


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v3-repo', required=True, help='worktree that prepared the v3 run (bffa3b8)')
    p.add_argument('--v3-out', required=True)
    p.add_argument('--masks', required=True)
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--seeds', default='42,43,44')
    p.add_argument('--chunk', type=int, default=8)
    p.add_argument('--task', type=int, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.v3_repo).resolve() / 'experiments/pathway2_image_lds_v3'))
    import run as R3
    import core3
    masks = np.load(a.masks)['masks']
    n_chunks = -(-len(masks) // a.chunk)
    seed = [int(s) for s in a.seeds.split(',')][a.task // n_chunks]
    lo = (a.task % n_chunks) * a.chunk
    a.dest.mkdir(parents=True, exist_ok=True)
    S = core3.Session(R3.config(a.v3_out))
    S.M = masks.astype(float)
    for j in range(lo, min(lo + a.chunk, len(masks))):
        f = a.dest / f's{j:03d}_seed{seed}.npz'
        if f.exists():
            continue
        m = S.train(dict(kind='subset', subset=j, seed=seed))[0]
        state = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        C.save(f, raw=S.predict(S.initialize(seed, state, double=True))[0],
               raw_index=S.ctx['interface'], classes=S.ctx['y'][S.ctx['interface']])
        print(f'Stage 1 seed {seed}, subset {j} complete', flush=True)


if __name__ == '__main__':
    main()
