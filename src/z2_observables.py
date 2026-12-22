"""
z2_observables.py
=================
Everything the Z2 statics analysis needs from one ground state, small enough to keep for every
grid point instead of the MPS (about 1.5 MB for N = 6, L = 30, against 1.8 GB for the chi = 256 state):

  efield     (2N, 2L+1)     (2N+1 rows for open boundaries) electric field on every link (string width), z2_fast_efield
  S_bonds    (L-1,)         entanglement entropy at every bond, natural log
  mz         (L, N)         <Z> of every dual spin (dual magnetization)
  rho_col    (L, d, d)      RDM of every single MPS site = one column of N dual spins, d = 2^N
  block_0 ... block_5       the 6 central MPS sites (block_start = index of the first one) as MPS tensors
                            (chi_l, d, chi_r) in the Schmidt bases of the two cuts: rho_block = M M^T with
                            M = block_0 block_1 ... block_5 seen as a matrix (d^6, chi_l chi_r). This is the RDM of
                            the 6 full columns without writing the d^6 x d^6 matrix (d^6 = 2^36 for N = 6).
                            Schmidt states with a total weight (sum of s^2) below 1e-16 at the two cuts and 1e-28
                            at the inner bonds are dropped: an error ~1e-16 and ~1e-14 on the RDM.
                            block_rdm() gives the explicit RDM of any chosen dual spins inside the block.
                            e.g. row n of the 6 columns: block_rdm(block, N, [(c, n) for c in range(6)])
                            (the runner writes the block_* arrays to a separate file, block_col_*.npz)
  overlap                   |<psi(g_prev)|psi(g)>| with the previous point of the column (nan for the first)

The block and rho_col are the input for the reduced fidelity susceptibility, like the central RDMs of
exec_annni_rfs_grid.py. They are RDMs of the DUAL spins. Qubit 0 (row 0) is the most significant.
"""
import numpy as np
from z2_fast_efield import electric_field_Z2_fast, site_distributions, _zdiag


def overlap(s1, s2):
    """|<s1|s2>| / (|s1| |s2|)"""
    def c(a, b):
        E = np.ones((1, 1))
        for x, y in zip(a, b):
            E = np.tensordot(x.conj(), np.tensordot(E, y, axes=(1, 0)), axes=((0, 1), (0, 1)))
        return E[0, 0]
    return float(abs(c(s1, s2)) / np.sqrt(abs(c(s1, s1)) * abs(c(s2, s2))))


def _pair(T, N, rows):
    """sum over the other rows of conj(T[.., k, u, ..]) T[.., k', u, ..] on the physical leg:
    T (a, d, b), contracted over a -> (K, K, b, b), K = 2^len(rows), bra first."""
    a, d, b = T.shape
    rest = [n for n in range(N) if n not in rows]
    X = T.reshape([a] + [2] * N + [b]).transpose([1 + n for n in rows] + [0] + [1 + n for n in rest] + [N + 1])
    K = 2 ** len(rows)
    X = X.reshape(K, -1, b)
    return np.array([[X[k].conj().T @ X[q] for q in range(K)] for k in range(K)])


def schmidt_and_rdms(sites, N, rows, mid):
    from z2_fast_dmrg import _svd
    L, A = len(sites), list(sites)
    for i in range(L - 1):                                        # left-canonical
        l, d, r = A[i].shape
        q, R = np.linalg.qr(A[i].reshape(l * d, r))
        A[i] = q.reshape(l, d, -1)
        A[i + 1] = np.tensordot(R, A[i + 1], axes=(1, 0))
    A[-1] = A[-1] / np.linalg.norm(A[-1])
    S, rho_col, patch, C = np.zeros(L - 1), [], None, A[-1]
    for i in range(L - 1, -1, -1):                                # C: orthogonality centre at i
        l, d, r = C.shape
        X = C.transpose(1, 0, 2).reshape(d, -1)
        rho_col.append(X @ X.conj().T)
        if rows is not None and i == mid - 1:                     # two central sites, only the given rows
            E1 = _pair(C, N, rows)                                # (k, q, b, b')
            E2 = _pair(B.transpose(2, 1, 0), N, rows)
            K = E1.shape[0]
            patch = E1.reshape(K * K, -1) @ E2.reshape(K * K, -1).T   # (k q, m n): <k m| .. |q n>
            patch = patch.reshape(K, K, K, K).transpose(0, 2, 1, 3).reshape(K * K, K * K).conj()
        if i == 0:
            break
        u, s, v = _svd(C.reshape(l, d * r), full_matrices=False)
        p = s[s > 1e-15] ** 2
        S[i - 1] = -np.sum(p * np.log(p))
        B = v.reshape(-1, d, r)
        C = np.tensordot(A[i - 1], u * s, axes=(2, 0))
    return S, np.array(rho_col[::-1]), patch


def central_block(sites, n_block, tol_edge=1e-16, tol_in=1e-28):
    """The n_block central sites as MPS tensors with Schmidt bases at both ends (norm in the block)."""
    from z2_fast_dmrg import _svd
    L, A = len(sites), list(sites)
    start = L // 2 - n_block // 2
    stop = start + n_block
    for i in range(stop - 1):                                     # left-canonical up to the last block site
        l, d, r = A[i].shape
        q, R = np.linalg.qr(A[i].reshape(l * d, r))
        A[i] = q.reshape(l, d, -1)
        A[i + 1] = np.tensordot(R, A[i + 1], axes=(1, 0))
    for i in range(L - 1, stop - 1, -1):                          # right-canonical outside the block
        l, d, r = A[i].shape
        q, R = np.linalg.qr(A[i].reshape(l, d * r).T)
        A[i] = q.T.reshape(-1, d, r)
        A[i - 1] = np.tensordot(A[i - 1], R.T, axes=(2, 0))
    T, lost = A[start:stop], 0.0
    T[-1] = T[-1] / np.linalg.norm(T[-1])                         # centre of orthogonality: last block site

    def cut(x, tol):
        u, s, v = _svd(x, full_matrices=False)
        w = np.cumsum((s ** 2)[::-1])[::-1]                       # weight of s[k:]
        k = max(1, int(np.sum(w > tol * w[0])))
        return u[:, :k], s[:k], v[:k], (w[k] / w[0] if k < len(s) else 0.0)
    l, d, r = T[-1].shape                                         # right cut: rotate to its Schmidt basis
    u, s, v, w = cut(T[-1].reshape(l * d, r), tol_edge)
    T[-1], lost = (u * s).reshape(l, d, -1), max(lost, w)
    for i in range(n_block - 1, 0, -1):                           # move the centre to the first site
        l, d, r = T[i].shape
        u, s, v, w = cut(T[i].reshape(l, d * r), tol_in)
        T[i], lost = v.reshape(-1, d, r), max(lost, w)
        T[i - 1] = np.tensordot(T[i - 1], u * s, axes=(2, 0))
    l, d, r = T[0].shape                                          # left cut
    u, s, v, w = cut(T[0].reshape(l, d * r), tol_edge)
    T[0], lost = (s[:, None] * v).reshape(-1, d, r), max(lost, w)
    return T, start, lost


def _grow(E, T, N, rows):
    """E (bra, ket, a, a') extended by one site, keeping the dual spins in rows"""
    l, d, r = T.shape
    rest, q = [n for n in range(N) if n not in rows], 2 ** len(rows)
    X = T.reshape([l] + [2] * N + [r]).transpose([0] + [1 + n for n in rows] + [1 + n for n in rest] + [N + 1])
    X = X.reshape(l, q, -1, r)
    Y = np.tensordot(E, X, axes=(3, 0))                           # (bra, ket, a, q', rest, b')
    E = np.tensordot(X.conj(), Y, axes=((0, 2), (2, 4)))          # (q, b, bra, ket, q', b')
    K = E.shape[2] * q
    return E.transpose(2, 0, 3, 4, 1, 5).reshape(K, K, r, r)


def block_rdm(block, N, spins):
    """Explicit RDM (2^k, 2^k) of the dual spins [(column, row), ...] of a central_block (column 0 = its
    first site). The qubits are ordered by column, then by row."""
    rows = [sorted(n for c, n in spins if c == i) for i in range(len(block))]
    half = len(block) // 2
    EL = np.eye(block[0].shape[0])[None, None]
    for T, rr in zip(block[:half], rows[:half]):
        EL = _grow(EL, T, N, rr)
    ER, nq = np.eye(block[-1].shape[2])[None, None], []           # from the right: spins in reverse column order
    for T, rr in zip(block[:half - 1 if half else None:-1], rows[:half - 1 if half else None:-1]):
        ER = _grow(ER, T.transpose(2, 1, 0), N, rr)
        nq.append(2 ** len(rr))
    KL, KR = EL.shape[0], ER.shape[0]
    ER = ER.reshape(nq + nq + [-1])                               # back to increasing column order
    m = len(nq)
    ER = ER.transpose(list(range(m))[::-1] + [m + i for i in range(m)][::-1] + [2 * m]).reshape(KR * KR, -1)
    rho = EL.reshape(KL * KL, -1) @ ER.T                          # (bra_L ket_L, bra_R ket_R)
    return rho.reshape(KL, KL, KR, KR).transpose(1, 3, 0, 2).reshape(KL * KR, KL * KR)


def _real(x):
    return x.real if np.abs(np.imag(x)).max() < 1e-10 else x


def observables(model, sites, sector, prev=None, n_block=6):
    L, N = model.L, model.Z2.l
    model.sites = sites
    p, P = site_distributions(sites)
    E = electric_field_Z2_fast(model, np.full((2 * N + (model.bc == "obc"), 2 * L + 1), np.nan), cc="h",
                               topological_sector=sector, p=p, P=P)
    S, rho_col, _ = schmidt_and_rdms(sites, N, None, L // 2)
    z = np.array([_zdiag(n, N) for n in range(N)])
    block, start, lost = central_block(sites, min(n_block, L - 2 + L % 2))
    return dict({f"block_{i}": _real(t) for i, t in enumerate(block)}, block_start=start, block_discarded=lost,
                efield=E, S_bonds=S, mz=np.array(p) @ z.T, rho_col=_real(rho_col),
                overlap=np.nan if prev is None else overlap(prev, sites))
