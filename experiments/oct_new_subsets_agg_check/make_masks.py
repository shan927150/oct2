"""New masks: 64 random half-data subsets (as v3 img32) and 32 class-stratified subsets whose per-class
deletion counts are identical, so any two of them are count-matched."""
import numpy as np

import nsub_common as C


def main():
    p = C.parser(__doc__)
    p.add_argument('--n-random', type=int, default=64)
    p.add_argument('--n-stratified', type=int, default=32)
    p.add_argument('--design-seed', type=int, default=20261119)
    a = p.parse_args()
    if (a.dest / 'masks.npz').exists():
        print(f'Using existing masks: {a.dest / "masks.npz"}')
        return
    images = C.Images(a.runs)
    y, N = images.y[:images.N], images.N
    keep = N // 2
    n = np.bincount(y)
    quota = n // 2
    quota[np.argsort(-(n % 2), kind='stable')[:keep - quota.sum()]] += 1
    rng = np.random.default_rng(a.design_seed)
    seen = {m.tobytes() for m in images.M}
    masks, kind = [], []
    while len(masks) < a.n_random + a.n_stratified:
        m = np.zeros(N, bool)
        if len(masks) < a.n_random:
            m[rng.choice(N, keep, replace=False)] = True
        else:
            for c, q in enumerate(quota):
                m[rng.choice(np.flatnonzero(y == c), q, replace=False)] = True
        if m.tobytes() not in seen:
            seen.add(m.tobytes())
            masks.append(m)
            kind.append('random' if len(masks) <= a.n_random else 'stratified')
    a.dest.mkdir(parents=True, exist_ok=True)
    C.save(a.dest / 'masks.npz', masks=np.stack(masks), kind=np.array(kind), quota=quota,
           design_seed=a.design_seed)
    print(f'{len(masks)} masks, retain {keep}, stratified delete {(n - quota).tolist()}', flush=True)


if __name__ == '__main__':
    main()
