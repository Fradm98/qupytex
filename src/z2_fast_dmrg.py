"""
z2_fast_dmrg.py
===============
Faster single-site DMRG for the Z2 dual ladder of qs-mps (model "Z2_dual"), same algorithm and
same results. FastZ2MPS subclasses qs_mps MPS and replaces only envs, update_envs and eigensolver.

qs-mps contracts the MPO as a dense complex (w, w, d, d) tensor, d = 2^N, w = N + 2. That step costs
chi^2 w^2 d^2 complex operations per Lanczos step, on top of 2 w chi^3 d for the environments.
Here the structure of the MPO is used (checked in envs(), error if it does not hold):
  W[0,0] = W[-1,-1] = 1,  W[0,f+1] = a_f,  W[f+1,-1] = b_f  with a_f, b_f DIAGONAL (Pauli Z's),
  W[0,-1] = D + O,  D diagonal, O = off-diagonal part (plaquette terms); everything real.
With the orthogonality centre on the optimized site, L[0] = 1 and R[-1] = 1, so for each basis state s
  (H v)_s = v_s M_s + N_s v_s + sum_t O_st v_t
  M_s = R[0] + sum_f a_f(s) R[f+1] + D(s) 1,     N_s = L[-1] + sum_f b_f(s) L[f+1]
M_s, N_s are formed once per site; a Lanczos step then costs 2 chi^3 d REAL operations.

robust_svd(): qs-mps calls scipy's SVD (gesdd), which sometimes fails on matrices with many Schmidt
values ~1e-14. Inside this module's process it is retried with gesvd.
"""
import types
import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as spla
import qs_mps.mps_class as _mc
from qs_mps.mps_class import MPS


def _svd(m, *args, **kw):
    try:
        return la.svd(m, *args, **kw)
    except la.LinAlgError:
        kw["lapack_driver"] = "gesvd"
        return la.svd(m, *args, **kw)


def robust_svd():
    """Make qs_mps.mps_class use _svd (only in this process; scipy itself is not changed)."""
    shim = types.SimpleNamespace(**{k: getattr(la, k) for k in dir(la) if not k.startswith("__")})
    shim.svd = _svd
    _mc.la = shim


def _split(W):
    """(a, b, D, O) of one MPO tensor (w, w, d, d); raises if the structure is different."""
    W = np.asarray(W)
    w, d = W.shape[0], W.shape[2]
    if np.abs(W.imag).max() > 0:
        raise ValueError("MPO is not real")
    W = W.real
    eye = np.eye(d)
    a = np.array([np.diag(W[0, f]) for f in range(1, w - 1)])
    b = np.array([np.diag(W[f, -1]) for f in range(1, w - 1)])
    D = np.diag(W[0, -1]).copy()
    O = W[0, -1] - np.diag(D)
    T = np.zeros_like(W)
    T[0, 0] = T[-1, -1] = eye
    for f in range(w - 2):
        T[0, f + 1], T[f + 1, -1] = np.diag(a[f]), np.diag(b[f])
    T[0, -1] = O + np.diag(D)
    if not np.array_equal(T, W) or not np.allclose(O, O.T, atol=0):
        raise ValueError("unexpected MPO structure")
    return a, b, D, O


def to_real(sites, chi):
    """Real MPS of a state that is real up to a global phase, from complex tensors (qs-mps eigsh and
    SVD leave arbitrary complex phases on the bonds). The phase comes from psi^T psi; the real part is
    written with doubled bonds, [[Re, -Im], [Im, Re]], and truncated back to chi. Returns
    right-canonical real tensors. Raises if the state is not real."""
    L = len(sites)
    S = nn = np.ones((1, 1), dtype=complex)
    for t in sites:
        S = np.tensordot(t, np.tensordot(S, t, axes=(1, 0)), axes=((0, 1), (0, 1)))
        nn = np.tensordot(t.conj(), np.tensordot(nn, t, axes=(1, 0)), axes=((0, 1), (0, 1)))
    ov = S[0, 0] / nn[0, 0].real
    if abs(abs(ov) - 1) > 1e-8:
        raise ValueError(f"state is not real up to a phase (|psi^T psi| = {abs(ov):.10f})")
    out = []
    for i, t in enumerate(sites):
        if i == 0:
            t = t * np.exp(-0.5j * np.angle(ov))
        l, d, r = t.shape
        B = np.empty((2 * l, d, 2 * r))
        B[:l, :, :r] = B[l:, :, r:] = t.real
        B[:l, :, r:], B[l:, :, :r] = -t.imag, t.imag
        out.append(B[:1] if i == 0 else B)
    out[-1] = out[-1][:, :, :1]
    for i in range(L - 1):
        l, d, r = out[i].shape
        q, R = np.linalg.qr(out[i].reshape(l * d, r))
        out[i] = q.reshape(l, d, -1)
        out[i + 1] = np.tensordot(R, out[i + 1], axes=(1, 0))
    for i in range(L - 1, 0, -1):
        l, d, r = out[i].shape
        u, s, v = _svd(out[i].reshape(l, d * r), full_matrices=False)
        k = min(chi, len(s))
        out[i] = v[:k].reshape(k, d, r)
        out[i - 1] = np.tensordot(out[i - 1], u[:, :k] * s[:k], axes=(2, 0))
    out[0] = out[0] / np.linalg.norm(out[0])
    return out


class FastZ2MPS(MPS):
    n_matvec = 0

    # sites: (chi_l, d, chi_r). Environments as in qs-mps: (chi, w, chi)
    def _prepare(self):
        self._parts = [_split(W) for W in self.w]
        big = max(np.abs(np.imag(t)).max() for t in self.sites)
        if big > 1e-12:
            self.sites = to_real(self.sites, self.chi)
        self.sites = [np.ascontiguousarray(np.real(t)) for t in self.sites]

    @staticmethod
    def _N(E_l, b):                          # N_s^T, (d, chi, chi): out_j = sum_i N[i, j] v_i
        chi, w, _ = E_l.shape
        N = np.tensordot(b.T, E_l[:, 1:-1], axes=(1, 1)) + E_l[:, -1][None]
        return np.ascontiguousarray(N.transpose(0, 2, 1))

    @staticmethod
    def _M(E_r, a):                          # M_s, (d, chi, chi), without the D(s) term
        return np.ascontiguousarray(np.tensordot(a.T, E_r[:, 1:-1], axes=(1, 1)) + E_r[:, 0][None])

    @staticmethod
    def _off(O, x):                          # sum_t O_st x_t on x (d, chi_l, chi_r)
        return (O @ x.reshape(x.shape[0], -1)).reshape(x.shape)

    def _grow_left(self, i):
        a, b, D, O = self._parts[i]
        E_l, A = self.env_left[-1], self.sites[i]
        x = np.ascontiguousarray(A.transpose(1, 0, 2))                      # (d, l, r)
        xt = np.ascontiguousarray(A.transpose(1, 2, 0))                     # (d, r, l)
        y = np.matmul(self._N(E_l, b), x) + D[:, None, None] * x + self._off(O, x)
        G = np.matmul(xt, x)                                                 # A_s^T A_s
        out = np.empty((A.shape[2], len(a) + 2, A.shape[2]))
        out[:, 0] = np.eye(A.shape[2])
        out[:, 1:-1] = np.tensordot(a, G, axes=(1, 0)).transpose(1, 0, 2)
        last = np.matmul(xt, y).sum(0)
        out[:, -1] = 0.5 * (last + last.T)
        self.env_left.append(out)

    def _grow_right(self, i):
        a, b, D, O = self._parts[i]
        E_r, A = self.env_right[-1], self.sites[i]
        x = np.ascontiguousarray(A.transpose(1, 0, 2))
        xt = np.ascontiguousarray(A.transpose(1, 2, 0))
        y = np.matmul(x, self._M(E_r, a)) + D[:, None, None] * x + self._off(O, x)
        G = np.matmul(x, xt)                                                 # A_s A_s^T
        out = np.empty((A.shape[0], len(a) + 2, A.shape[0]))
        out[:, -1] = np.eye(A.shape[0])
        out[:, 1:-1] = np.tensordot(b, G, axes=(1, 0)).transpose(1, 0, 2)
        first = np.matmul(y, xt).sum(0)
        out[:, 0] = 0.5 * (first + first.T)
        self.env_right.append(out)

    def envs(self, site=1, **kw):
        if site != 1 or any(kw.values()):
            return super().envs(site=site, **kw)
        self._prepare()
        w = self.w[0].shape[0]
        E_l, E_r = np.zeros((1, w, 1)), np.zeros((1, w, 1))
        E_l[0, 0, 0] = E_r[0, -1, 0] = 1
        self.env_left, self.env_right = [E_l], [E_r]
        for i in range(self.L - 1, 0, -1):
            self._grow_right(i)
        return self

    def update_envs(self, sweep, site, mixed=False, rev=False, DMRG2=False):
        if mixed or rev or DMRG2:
            raise NotImplementedError("FastZ2MPS: single-site ground state only")
        if sweep == "right":
            self._grow_left(site - 1)
            self.env_right.pop(-1)
        else:
            self._grow_right(site - 1)
            self.env_left.pop(-1)
        return self

    def eigensolver(self, v0=None, H_eff=None, excited=False, DMRG2=False, sweep="right",
                    eigsh_params=None):
        if excited or DMRG2 or H_eff is not None:
            raise NotImplementedError("FastZ2MPS: single-site ground state only")
        a, b, D, O = self._parts[self.site - 1]
        A = self.sites[self.site - 1]
        l, d, r = A.shape
        M = self._M(self.env_right[-1], a)
        M[:, np.arange(r), np.arange(r)] += D[:, None]
        N = self._N(self.env_left[-1], b)

        def mv(v):
            self.n_matvec += 1
            x = v.reshape(d, l, r)
            return (np.matmul(x, M) + np.matmul(N, x) + self._off(O, x)).ravel()

        op = spla.LinearOperator((l * d * r,) * 2, matvec=mv, dtype=np.float64)
        x0 = np.ascontiguousarray(A.transpose(1, 0, 2)).ravel()
        e, v = self._eigsh_capped(op, x0, eigsh_params or {})
        v = np.real(v[:, 0]).reshape(d, l, r)
        self.sites[self.site - 1] = np.ascontiguousarray(v.transpose(1, 0, 2))
        return float(np.real(e[0]))
