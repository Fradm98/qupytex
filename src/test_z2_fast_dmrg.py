"""
test_z2_fast_dmrg.py
====================
Benchmark of z2_fast_dmrg.FastZ2MPS against the qs-mps solver (and exact diagonalization).

  python test_z2_fast_dmrg.py operator       same H_eff and environments on the same vectors (incl. complex)
  python test_z2_fast_dmrg.py ed             converged energies against exact diagonalization
  python test_z2_fast_dmrg.py large          both solvers from the same start on larger lattices
All errors are relative unless stated. Double precision eps = 2.2e-16.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import time
import numpy as np
import scipy.sparse.linalg as spla
from multiprocessing import Pool

import exec_z2_statics_grid as G


def args(N, L, chi, fast, bc="pbc", dy=0, extra=""):
    return G.parse_args(f"--N {N} --L {L} --chi {chi} --bc {bc} --dy {dy} {extra} {'--fast' if fast else ''}".split())


def rel(x, y):
    return float(np.linalg.norm(np.ravel(x - y)) / max(np.linalg.norm(np.ravel(y)), 1e-300))


# ------------------------------------------------------------------ 1. operator
def operator_case(c):
    N, L, chi, R, sec, g, bc, dy = c
    rng = np.random.default_rng(1)
    b = [1] + [min(chi, 2 ** (N * min(i, L - i))) for i in range(1, L)] + [1]
    sites = [rng.normal(size=(b[i], 2 ** N, b[i + 1])) for i in range(L)]
    mo, mf = (G.build_model(g, R, sec, args(N, L, chi, f, bc, dy)) for f in (False, True))
    mo.sites = [t.astype(complex) for t in sites]
    mo.canonical_form(trunc_chi=True, trunc_tol=False)
    mf.sites = [np.real(t).copy() for t in mo.sites]
    mo.sites = [t.astype(complex) for t in mf.sites]
    for m in (mo, mf):
        m.mpo() if m.w is None else None
        m.envs()
    e_env = max(rel(x, y) for x, y in zip(mf.env_right, mo.env_right))
    e_mv = e_cx = e_E = 0.0
    test = {1, 2, L // 2, L // 2 + 1, L}
    for s in range(1, L + 1):
        mo.site = mf.site = s
        A = mo.sites[s - 1]
        l, d, r = A.shape
        if s in test:
            v = rng.normal(size=(l, d, r)) + 1j * rng.normal(size=(l, d, r))
            ref = mo.mv(v.ravel()).reshape(l, d, r)
            a_, b_, D, O = mf._parts[s - 1]
            M = mf._M(mf.env_right[-1], a_)
            M[:, np.arange(r), np.arange(r)] += D[:, None]
            Nm = mf._N(mf.env_left[-1], b_)
            H = lambda x: (np.matmul(x, M) + np.matmul(Nm, x) + mf._off(O, x))
            x = v.transpose(1, 0, 2)
            re, im = H(np.ascontiguousarray(x.real)), H(np.ascontiguousarray(x.imag))
            e_mv = max(e_mv, rel(re, ref.real.transpose(1, 0, 2)))
            e_cx = max(e_cx, rel(re + 1j * im, ref.transpose(1, 0, 2)))
            x0 = A.real.transpose(1, 0, 2)
            n2 = np.vdot(A, A).real
            Eo, Ef = np.vdot(A.ravel(), mo.mv(A.ravel())).real / n2, float(np.vdot(x0, H(np.ascontiguousarray(x0)))) / n2
            e_E = max(e_E, abs(Ef - Eo) / abs(Eo))
        if s < L:                         # move the centre identically in both, then grow the left env
            q, rr = np.linalg.qr(A.real.reshape(l * d, r))
            nxt = np.tensordot(rr, mo.sites[s].real, axes=(1, 0))
            for m, t in ((mo, complex), (mf, float)):
                m.sites[s - 1], m.sites[s] = q.reshape(l, d, -1).astype(t), nxt.astype(t)
                m.update_envs("right", s)
            e_env = max(e_env, rel(mf.env_left[-1], mo.env_left[-1]))
    return c, e_mv, e_cx, e_env, e_E


# ------------------------------------------------------------------ 2. exact diagonalization
def ed_energy(N, L, R, sec, g, bc, dy):
    """lowest eigenvalue of the full 2^(N L) Hamiltonian (the MPO applied to the full vector)."""
    m = G.build_model(g, R, sec, args(N, L, 8, False, bc, dy))
    m.mpo()
    W, d = [np.real(w) for w in m.w], 2 ** N
    w = W[0].shape[0]

    def mv(v):
        x = np.zeros((1, w, v.size))
        x[0, 0] = v.ravel()
        for t in W:                       # x (done, aux, rest) -> apply t on the first site of rest
            x = x.reshape(x.shape[0], w, d, -1)
            x = np.einsum("pasr,abst->pbtr", x, t, optimize=True).transpose(0, 2, 1, 3)
            x = x.reshape(x.shape[0] * d, w, -1)
        return x[:, -1, 0]
    n = d ** L
    op = spla.LinearOperator((n, n), matvec=mv, dtype=float)
    v0 = np.random.default_rng(0).normal(size=n)
    e, v = spla.eigsh(op, k=1, which="SA", tol=1e-15, ncv=40, v0=v0)
    x = v[:, 0] / np.linalg.norm(v[:, 0])
    return (1.0 if bc == "pbc" else g) * float(x @ mv(x))


TIGHT = "--conv-tol 1e-15 --eig-tol 1e-14 --n-sweeps 14 --cold-restarts 4"


def solve(c, fast, extra=TIGHT, init=None):
    N, L, chi, R, sec, g, bc, dy = c
    a = args(N, L, chi, fast, bc, dy, extra)
    t = time.time()
    s, i, _ = G.ground_state(g, R, sec, init, a)
    return s, i, time.time() - t


def ed_case(c):
    N, L, chi, R, sec, g, bc, dy = c
    e0 = ed_energy(N, L, R, sec, g, bc, dy)
    eo, ef = solve(c, False)[1]["E"], solve(c, True)[1]["E"]
    return c, e0, (eo - e0) / abs(e0), (ef - e0) / abs(e0), (ef - eo) / abs(e0)


# ------------------------------------------------------------------ 3. larger lattices
NORMAL = "--conv-tol 1e-12 --eig-tol 1e-11 --n-sweeps 14 --cold-restarts 2"


def large_case(c):
    """Cold starts of both solvers at the same normal tolerance (independent runs, timed), then both
    continued with tight tolerances, the original one FROM THE FAST STATE: if the fast result were not
    the ground state of the original code, its energy would move."""
    from z2_observables import schmidt_and_rdms, overlap
    from z2_fast_efield import electric_field_Z2_fast
    N, L, chi, R, sec, g, bc, dy = c
    so, io, to = solve(c, False, NORMAL)
    sf, i_f, tf = solve(c, True, NORMAL)
    st, it, _ = solve(c, True, TIGHT, sf)
    s2, i2, _ = solve(c, False, "--conv-tol 1e-14 --eig-tol 1e-14 --n-sweeps 4", st)
    S, E = [], []
    for s in (st, s2):
        S.append(schmidt_and_rdms(s, N, [0, 1], L // 2)[0])
        m = G.build_model(g, R, sec, args(N, L, chi, False, bc, dy))
        m.sites = s
        E.append(electric_field_Z2_fast(m, np.zeros((2 * N, 2 * L + 1)), cc="h", topological_sector=sec))
    return (c, io["E"], (i_f["E"] - io["E"]) / abs(io["E"]), (i2["E"] - it["E"]) / abs(it["E"]),
            1 - overlap(so, sf), 1 - overlap(st, s2), np.abs(S[0] - S[1]).max(), np.abs(E[0] - E[1]).max(),
            it["smin"], to, tf)


def name(c):
    N, L, chi, R, sec, g, bc, dy = c
    kind = "vacuum " if R == 0 else f"R={R:<2d} dy={dy}"
    return f"N={N} L={L:2d} chi={chi:3d} {bc} {kind:9s} sec={sec:+d} g={g:.2f}"


def main():
    what, w = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
    p = "pbc"
    if what == "operator":
        cases = [(N, L, chi, R, sec, g, p, 0) for N, L, chi in ((2, 8, 16), (3, 10, 32), (4, 20, 64), (5, 20, 64),
                 (6, 20, 64)) for R, sec in ((0, 1), (6, 1), (5, -1)) for g in (0.6, 1.4)]
        cases += [(4, 10, 32, 4, 1, 0.8, p, 1), (4, 10, 32, 4, 1, 0.8, "obc", 0), (4, 10, 32, 0, 1, 0.8, "obc", 0),
                  (6, 30, 256, 0, 1, 0.7, p, 0), (6, 30, 256, 16, 1, 0.7, p, 0)]
        print("relative difference fast - original:  H v (real v) | H v (complex v) | environments | <H>")
        f = operator_case
    elif what == "ed":
        cases = [(N, L, chi, R, sec, g, p, 0) for N, L, chi in ((2, 8, 256), (3, 5, 64), (4, 4, 256), (6, 3, 64))
                 for R, sec in ((0, 1), (1, 1), (2, 1), (2, -1)) for g in (0.6, 0.8, 1.2)]
        cases += [(3, 6, 64, R, 1, g, p, 0) for R in (0, 3) for g in (0.6, 0.8, 1.2)]
        cases += [(3, 5, 64, 2, 1, 0.8, p, 1), (3, 5, 64, 2, 1, 0.8, "obc", 0), (3, 5, 64, 0, 1, 0.8, "obc", 0)]
        print("E exact | relative error: original | fast | fast - original")
        f = ed_case
    else:
        cases = [(N, L, chi, R, 1, g, p, 0) for N, L, chi in ((3, 20, 32), (4, 20, 64), (4, 30, 64), (5, 20, 64),
                 (6, 20, 64)) for R in (0, 4, 10) for g in (0.6, 0.8, 1.2)]
        if len(sys.argv) > 3:                 # only these sizes, e.g. 5,20 6,20
            cases = [c for c in cases if f"{c[0]},{c[1]}" in sys.argv[3:]]
        print("E original (cold) | rel dE cold runs fast-original | rel dE original continued from fast | "
              "1 - overlap cold runs | 1 - overlap continued | max dS | max dEfield | smin | time original -> fast")
        f = large_case
    t = time.time()
    with Pool(w) as pool:
        for r in pool.imap(f, cases):
            x = r[1:]
            if what == "operator":
                s = " | ".join(f"{v:.1e}" for v in x)
            elif what == "ed":
                s = f"{x[0]:.12f} | " + " | ".join(f"{v:+.1e}" for v in x[1:])
            else:
                s = (f"{x[0]:.10f} | {x[1]:+.1e} | {x[2]:+.1e} | {x[3]:.1e} | {x[4]:.1e} | {x[5]:.1e} | {x[6]:.1e} | "
                     f"{x[7]:.0e} | {x[8]:.0f}s -> {x[9]:.1f}s")
            print(name(r[0]), "|", s, flush=True)
    print(f"done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
