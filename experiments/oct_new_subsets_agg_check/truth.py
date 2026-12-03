"""Retrain the v6 attacks (same table, attack seeds and classes) with shadow-3 rows from each new subset CNN.
task = Stage-1 seed index. Saves J00 [class, K] and J10 [class, K, J]."""
import sys
from pathlib import Path

import numpy as np

import nsub_common as C


def main():
    p = C.parser(__doc__)
    p.add_argument('--repo', required=True, help='frozen interface checkout (attack code)')
    p.add_argument('--stage1', type=Path, required=True)
    p.add_argument('--masks', required=True)
    p.add_argument('--seeds', default='42,43,44')
    p.add_argument('--task', type=int, required=True)
    a = p.parse_args()
    seed = [int(s) for s in a.seeds.split(',')][a.task]
    final = a.dest / f'truth_seed{seed}.npz'
    if final.exists():
        print(f'Using existing truth: {final}', flush=True)
        return
    sys.path.insert(0, str(Path(a.repo).resolve() / 'experiments/pathway2_interface_lds_v1'))
    import run
    import attack4 as A
    from core_if import ISession
    S = ISession(run.config(str(a.runs / C.RUN['interface'])))
    with np.load(a.runs / C.RUN['v6'] / 'smoke/fixed_rows.npz') as z:
        fixed = {k: z[k] for k in z.files}
    J = len(np.load(a.masks)['masks'])
    x0 = A.assemble(fixed, C.Images(a.runs).load(seed))
    ce = lambda x, c, k: A.class_condition(S.pilot, S.hp, fixed, x, c, k)[0]['metrics']['cross_entropy']
    baseline = a.dest / 'cells' / f'base_seed{seed}.npz'
    if not baseline.exists():
        C.save(baseline, J00=np.array([[ce(x0, c, k) for k in C.ATTACK] for c in C.CLASSES]))
    with np.load(baseline) as z:
        J00 = z['J00']
    cells = []
    for j in range(J):
        path = a.dest / 'cells' / f's{j:03d}_seed{seed}.npz'
        if not path.exists():
            with np.load(a.stage1 / f's{j:03d}_seed{seed}.npz') as z:
                x = A.assemble(fixed, z['raw'])
            C.save(path, J10=np.array([[ce(x, c, k) for k in C.ATTACK] for c in C.CLASSES]))
            print(f'Attack truth seed {seed}, subset {j} complete', flush=True)
        with np.load(path) as z:
            cells.append(z['J10'])
    C.save(final, J00=J00, J10=np.stack(cells, axis=-1))


if __name__ == '__main__':
    main()
