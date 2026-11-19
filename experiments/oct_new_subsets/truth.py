"""Retrain the v6 attacks (same table, attack seeds and classes) with shadow-3 rows from each new subset CNN.
task = Stage-1 seed index. Saves J00 [class, K] and J10 [class, K, J]."""
import json
import sys
from pathlib import Path

import numpy as np

import common as C


def main():
    p = C.parser(__doc__)
    p.add_argument('--repo', required=True, help='frozen interface checkout (attack code)')
    p.add_argument('--stage1', type=Path, required=True)
    p.add_argument('--masks', required=True)
    p.add_argument('--seeds', default='42,43,44')
    p.add_argument('--task', type=int, required=True)
    a = p.parse_args()
    seed = [int(s) for s in a.seeds.split(',')][a.task]
    sys.path.insert(0, str(Path(a.repo).resolve() / 'experiments/pathway2_interface_lds_v1'))
    import run
    import attack4 as A
    from core_if import ISession
    S = ISession(run.config(str(a.runs / C.RUN['interface'])))
    with np.load(a.runs / C.RUN['v6'] / 'smoke/fixed_rows.npz') as z:
        fixed = {k: z[k] for k in z.files}
    J = len(np.load(a.masks)['masks'])
    x0 = A.assemble(fixed, C.Images(a.runs).load(seed))
    xs = [A.assemble(fixed, np.load(a.stage1 / f's{j:03d}_seed{seed}.npz')['raw']) for j in range(J)]
    ce = lambda x, c, k: A.class_condition(S.pilot, S.hp, fixed, x, c, k)[0]['metrics']['cross_entropy']
    J00 = np.array([[ce(x0, c, k) for k in C.ATTACK] for c in C.CLASSES])
    J10 = np.array([[[ce(x, c, k) for x in xs] for k in C.ATTACK] for c in C.CLASSES])
    a.dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.dest / f'truth_seed{seed}.npz', J00=J00, J10=J10)


if __name__ == '__main__':
    main()
