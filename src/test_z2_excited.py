"""
Test of z2_fast_excited against exact diagonalization: lowest three eigenvalues of the full Hamiltonian
vs the fast ground state and the penalty DMRG first (and second) excited states, on lattices where
chi is exact.  python test_z2_excited.py [workers]
"""
import sys
import numpy as np
import scipy.sparse.linalg as spla
from multiprocessing import Pool
import exec_z2_statics_grid as G
from test_z2_fast_dmrg import args
import z2_fast_excited as X

EXTRA = "--conv-tol 1e-14 --eig-tol 1e-14 --n-sweeps 20 --cold-restarts 4"
PENALTY = 20.0


def ed(N, L, R, sec, g, bc, k=4):
    m = G.build_model(g, R, sec, args(N, L, 8, False, bc))
    m.mpo()
    W, d = [np.real(w) for w in m.w], 2 ** N
    w = W[0].shape[0]

    def mv(v):
        x = np.zeros((1, w, v.size))
        x[0, 0] = v.ravel()
        for t in W:
            x = x.reshape(x.shape[0], w, d, -1)
            x = np.einsum("pasr,abst->pbtr", x, t, optimize=True).transpose(0, 2, 1, 3)
            x = x.reshape(x.shape[0] * d, w, -1)
        return x[:, -1, 0]
    n = d ** L
    op = spla.LinearOperator((n, n), matvec=mv, dtype=float)
    e = spla.eigsh(op, k=k, which="SA", tol=1e-14, ncv=60,
                   v0=np.random.default_rng(0).normal(size=n), return_eigenvectors=False)
    return np.sort(e) * (1.0 if bc == "pbc" else g)


def case(c):
    N, L, chi, R, sec, g, bc = c
    a = args(N, L, chi, True, bc, 0, EXTRA)
    e_ed = ed(N, L, R, sec, g, bc)
    s0, i0, _ = G.ground_state(g, R, sec, None, a)
    s1, i1, _ = X.excited_state(g, R, sec, [s0], None, a, PENALTY)
    s2, i2, _ = X.excited_state(g, R, sec, [s0, s1], None, a, PENALTY)
    return c, e_ed, (i0["E"], i1["E"], i2["E"]), (i1["ov"], i2["ov"])


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    cases = [(N, L, chi, R, 1, g, "pbc") for (N, L, chi) in [(3, 5, 64), (4, 4, 256)]
             for R in (0, 2) for g in (0.6, 0.8, 1.2)]
    with Pool(nw) as p:
        for c, e, d, ov in p.imap(case, cases):
            print(f"N={c[0]} L={c[1]} R={c[3]} g={c[5]}: ED {np.round(e[:3], 10)}  gaps ED {e[1]-e[0]:.10f} {e[2]-e[0]:.10f}"
                  f" | DMRG E0 err {d[0]-e[0]:+.1e} E1 err {d[1]-e[1]:+.1e} E2 err {d[2]-e[2]:+.1e}"
                  f" | overlaps {ov[0]:.1e} {ov[1]:.1e}", flush=True)
