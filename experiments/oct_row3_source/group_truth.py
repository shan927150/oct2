"""E0: grouped two-stage truth from the v5 hybrid cells (attack seeds 5101-5103).

Stage 1 replaces only group g (D deleted, R retained, N nonmember, DN = D + N) by the subset's retrained
probabilities and the attack is retrained. Per group: spread of dJ_g, rank with the full truth, the
first-order group score L_g against dJ_g, and the residual / interaction terms.
"""
import numpy as np

import common as C

GROUPS = ('deleted', 'retained', 'nonmember', 'deleted_nonmember', 'sum_D_R_N', 'I_all', 'I_DN')


def main():
    a = C.parser(__doc__).parse_args()
    run = a.runs / C.RUN['v5']
    J = len(C.Images(a.runs).M)
    data = C.cells(run, 'truth', C.A, J)
    data.update(C.cells(run, 'hybrid', C.A, J))
    data['L_deleted_nonmember'] = data['L_deleted'] + data['L_nonmember']
    bs = C.Comparison(C.draws(J, a.boots))
    summary, paired = [], []
    for panel in (C.PANEL, C.SEEDS):
        for name, w in C.weights(run).items():
            key = dict(stage1_seeds=f'{panel[0]}-{panel[-1]}', target=name)
            v = {g: C.average(x @ w, panel, C.A) for g, x in data.items()}
            F = v['F']
            v['sum_D_R_N'] = v['deleted'] + v['retained'] + v['nonmember']
            v['I_all'] = F - v['sum_D_R_N']
            v['I_DN'] = v['deleted_nonmember'] - v['deleted'] - v['nonmember']
            for g in GROUPS:
                t = v[g]
                row = dict(key, group=g, mean_over_F=t.mean() / F.mean(), sd=t.std(ddof=1),
                           sd_over_F=t.std() / F.std(), rms_over_F=np.linalg.norm(t) / np.linalg.norm(F),
                           rho_to_F=C.rho(t, F))
                if 'L_' + g in v:
                    L = v['L_' + g]
                    row.update(linear_sd_over_group=L.std() / t.std(), linear_rmse=np.sqrt(np.mean((L - t) ** 2)),
                               rho_linear_to_group=C.rho(L, t), rho_linear_to_F=C.rho(L, F))
                summary.append(row)
            for left, right in (('deleted', 'L_deleted'), ('deleted_nonmember', 'deleted')):
                paired.append(dict(key, left=left, right=right,
                                   **C.ci(bs.corr(v[left], F) - bs.corr(v[right], F))))
    C.write(a.dest / 'group_truth.csv', summary)
    C.write(a.dest / 'group_truth_paired.csv', paired)


if __name__ == '__main__':
    main()
