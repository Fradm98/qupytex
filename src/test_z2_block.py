"""The compressed block of z2_observables against brute force: N = 2, L = 8 and 10, block of 4 and 6 columns."""
import itertools
import numpy as np
import exec_z2_statics_grid as G
import test_z2_fast_dmrg as T
from z2_observables import central_block, block_rdm


def full_rdm(sites, N, spins):
    """partial trace of the full state vector; spins = absolute (column, row), sorted"""
    v = np.ones((1, 1))
    for t in sites:
        v = np.tensordot(v, t, axes=(1, 0)).reshape(-1, t.shape[2])
    v = v.ravel() / np.linalg.norm(v)
    n, keep = N * len(sites), [N * c + r for c, r in spins]
    x = v.reshape([2] * n).transpose(keep + [i for i in range(n) if i not in keep]).reshape(2 ** len(keep), -1)
    return x @ x.conj().T


worst = 0
for L, nb, R, g in itertools.product((8, 10), (4, 6), (0, 3), (0.6, 1.1)):
    N = 2
    sites, _, _ = T.solve((N, L, 16, R, 1, g, "pbc", 0), True, T.NORMAL)
    sites = [s.copy() for s in sites]
    before = [s.copy() for s in sites]
    B, start, lost = central_block(sites, nb)
    assert all(np.array_equal(a, b) for a, b in zip(sites, before)), "input changed"
    for spins in ([(c, 0) for c in range(nb)], [(0, 0), (1, 1), (nb - 1, 0), (nb - 1, 1)],
                  [(c, r) for c in range(min(nb, 4)) for r in range(2)]):
        a = block_rdm(B, N, spins)
        b = full_rdm(sites, N, [(c + start, r) for c, r in sorted(spins)])
        worst = max(worst, np.abs(a - b).max(), abs(np.trace(a) - 1))
    print(f"L={L} block={nb} R={R} g={g} start={start} bonds={[t.shape[0] for t in B] + [B[-1].shape[2]]} "
          f"discarded={lost:.0e} worst so far {worst:.1e}")
assert worst < 1e-12
print("ok")
