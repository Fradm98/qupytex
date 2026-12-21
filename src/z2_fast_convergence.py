"""
z2_fast_convergence.py
======================
Sweep-by-sweep convergence of the fast Z2 solver (z2_fast_dmrg) and of the original qs-mps one.
Both start from the same product state + noise and do the same fixed number of half-sweeps; the energy and
the time of EVERY local update are stored in conv_<case>_<orig|fast>.npz (existing files are skipped).

  python z2_fast_convergence.py run orig  OUT 6    # N=6, L=20, chi=64; workers
  python z2_fast_convergence.py run fast  OUT 6    # same cases, same number of workers (comparable times)
  python z2_fast_convergence.py run large OUT 8    # N=6, L=30, chi=256, g=1.5, fast solver only
"""
import os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import time
import numpy as np
from multiprocessing import get_context
import exec_z2_statics_grid as G
import test_z2_fast_dmrg as T

SMALL = [(6, 20, 64, R, 1, g, "pbc", 0) for g in (0.6, 0.8, 1.2) for R in (10, 0)]
LARGE = [(6, 30, 256, R, 1, 1.5, "pbc", 0) for R in (0, 6, 10, 16, 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 15)]


def fname(out, c, kind):
    N, L, chi, R, sec, g, bc, dy = c
    return f"{out}/conv_N_{N}_L_{L}_chi_{chi}_R_{R}_g_{g:.2f}_{kind}.npz"


def record(job):
    c, fast, half_sweeps, out = job
    f = fname(out, c, "fast" if fast else "orig")
    if os.path.exists(f):
        return f + " exists"
    from qs_mps.mps_class import MPS
    from z2_fast_dmrg import FastZ2MPS, robust_svd
    robust_svd()
    cls = FastZ2MPS if fast else MPS
    solver, log = cls.__dict__["eigensolver"], []

    def logged(self, *a, **k):
        e = solver(self, *a, **k)
        log.append((self.site, np.real(e), time.perf_counter()))
        return e
    cls.eigensolver = logged
    t0 = time.perf_counter()
    try:
        extra = f"--conv-tol 0 --eig-tol 1e-11 --n-sweeps {half_sweeps} --cold-restarts 0"
        T.solve(c, fast, extra)
    finally:
        cls.eigensolver = solver
    site, E, t = np.array(log).T
    np.savez(f, site=site.astype(int), E=E, t=t - t0, updates_per_half_sweep=c[1] - 1, case=np.array(c, dtype=object))
    return f"{os.path.basename(f)} {t[-1] - t0:.0f}s E={E[-1]:.10f}"


if __name__ == "__main__":
    kind, out, workers = sys.argv[2], sys.argv[3], int(sys.argv[4])
    os.makedirs(out, exist_ok=True)
    jobs = {"orig": [(c, False, 16, out) for c in SMALL], "fast": [(c, True, 16, out) for c in SMALL],
            "large": [(c, True, 7, out) for c in LARGE],
            "smoke": [((3, 8, 16, 2, 1, 0.8, "pbc", 0), f, 6, out) for f in (False, True)]}[kind]
    with get_context("spawn").Pool(workers, maxtasksperchild=1) as p:
        for r in p.imap_unordered(record, jobs):
            print(r, flush=True)
