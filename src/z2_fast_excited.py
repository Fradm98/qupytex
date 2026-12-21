"""
z2_fast_excited.py
==================
Excited states with the fast Z2 DMRG: FastZ2MPSExcited adds the penalty  w sum_k |psi_k><psi_k|
(psi_k = lower states, normalized, real) to H, so the single-site DMRG converges to the lowest state
orthogonal to them (for w larger than the gap). The overlaps <psi_k|psi> are carried as left/right
environments next to the H environments; with the orthogonality centre on the optimized site,
<psi_k|psi> = p_k . v with p_k = L_k B_k R_k, and the local problem is (H_eff + w sum_k p_k p_k^T) v.

    excited_state(g, R, sector, lower, init_sites, a, penalty)  -> sites, info, s_mid
        same as exec_z2_statics_grid.ground_state (cold start + warm restarts, or warm start), with
        lower = [sites of psi_0, ...]; info also has "ov" = max_k |<psi_k|psi>| at the end.
The running grids import exec_z2_statics_grid / z2_fast_dmrg; this file changes neither.
"""
import numpy as np
import scipy.sparse.linalg as spla
import exec_z2_statics_grid as G
from z2_fast_dmrg import FastZ2MPS, to_real


def mps_overlap(A, B):
    """<A|B> for two MPS (lists of (l, d, r)), real or complex"""
    E = np.ones((1, 1))
    for a, b in zip(A, B):
        E = np.tensordot(E, b, axes=(1, 0))                       # (la, d, rb)
        E = np.tensordot(np.conj(a), E, axes=([0, 1], [0, 1]))    # (ra, rb)
    return E[0, 0]


def real_normalized(sites, chi):
    s = [np.array(t) for t in sites]
    if max(np.abs(np.imag(t)).max() for t in s) > 1e-12:
        s = to_real(s, chi)
    s = [np.ascontiguousarray(np.real(t)) for t in s]
    n = np.sqrt(abs(mps_overlap(s, s)))
    s[0] = s[0] / n
    return s


class FastZ2MPSExcited(FastZ2MPS):
    lower = ()          # list of real normalized MPS (lists of (l, d, r))
    penalty = 0.0

    def _ov_left(self, k, i):
        E, A, B = self.ov_left[k][-1], self.sites[i], self.lower[k][i]
        T = np.tensordot(E, B, axes=(1, 0))                       # (la, d, rb)
        self.ov_left[k].append(np.tensordot(A, T, axes=([0, 1], [0, 1])))

    def _ov_right(self, k, i):
        E, A, B = self.ov_right[k][-1], self.sites[i], self.lower[k][i]
        T = np.tensordot(B, E, axes=(2, 1))                       # (lb, d, ra)
        self.ov_right[k].append(np.tensordot(A, T, axes=([1, 2], [1, 2])))

    def envs(self, site=1, **kw):
        super().envs(site=site, **kw)
        n = len(self.lower)
        self.ov_left = [[np.ones((1, 1))] for _ in range(n)]
        self.ov_right = [[np.ones((1, 1))] for _ in range(n)]
        for k in range(n):
            for i in range(self.L - 1, 0, -1):
                self._ov_right(k, i)
        return self

    def update_envs(self, sweep, site, mixed=False, rev=False, DMRG2=False):
        super().update_envs(sweep, site, mixed=mixed, rev=rev, DMRG2=DMRG2)
        for k in range(len(self.lower)):
            if sweep == "right":
                self._ov_left(k, site - 1)
                self.ov_right[k].pop(-1)
            else:
                self._ov_right(k, site - 1)
                self.ov_left[k].pop(-1)
        return self

    def projections(self):
        """p_k in the (d, l, r) layout of the local vector"""
        i = self.site - 1
        out = []
        for k in range(len(self.lower)):
            T = np.tensordot(self.ov_left[k][-1], self.lower[k][i], axes=(1, 0))   # (la, d, rb)
            p = np.tensordot(T, self.ov_right[k][-1], axes=(2, 1))                  # (la, d, ra)
            out.append(np.ascontiguousarray(p.transpose(1, 0, 2)).ravel())
        return out

    def eigensolver(self, v0=None, H_eff=None, excited=False, DMRG2=False, sweep="right",
                    eigsh_params=None):
        if excited or DMRG2 or H_eff is not None:
            raise NotImplementedError("FastZ2MPSExcited: single-site only")
        a, b, D, O = self._parts[self.site - 1]
        A = self.sites[self.site - 1]
        l, d, r = A.shape
        M = self._M(self.env_right[-1], a)
        M[:, np.arange(r), np.arange(r)] += D[:, None]
        N = self._N(self.env_left[-1], b)
        P = self.projections()
        w = self.penalty

        def mv(v):
            self.n_matvec += 1
            x = v.reshape(d, l, r)
            y = (np.matmul(x, M) + np.matmul(N, x) + self._off(O, x)).ravel()
            for p in P:
                y += (w * (p @ v)) * p
            return y

        op = spla.LinearOperator((l * d * r,) * 2, matvec=mv, dtype=np.float64)
        x0 = np.ascontiguousarray(A.transpose(1, 0, 2)).ravel()
        if P:                                  # start orthogonal to the lower states
            for p in P:
                x0 = x0 - (p @ x0) / max(p @ p, 1e-300) * p
            if np.linalg.norm(x0) < 1e-8:
                x0 = np.random.default_rng(self.site).normal(size=x0.size)
        e, v = self._eigsh_capped(op, x0, eigsh_params or {})
        v = np.real(v[:, 0])
        self.last_overlaps = [float(p @ v) for p in P]
        self.sites[self.site - 1] = np.ascontiguousarray(v.reshape(d, l, r).transpose(1, 0, 2))
        return float(np.real(e[0]))


def build_model(g, R, sector, a, lower, penalty):
    m = G.build_model(g, R, sector, a)             # FastZ2MPS (a.fast) with charges and sector
    x = FastZ2MPSExcited(L=a.L, d=2**a.N, model="Z2_dual", chi=a.chi, h=m.h, bc=a.bc, cc="h")
    x.Z2 = m.Z2
    x.lower = [real_normalized(s, a.chi) for s in lower]
    x.penalty = penalty
    return x


def _dmrg_once(g, R, sector, lower, init_sites, a, penalty, seed=11):
    model = build_model(g, R, sector, a, lower, penalty)
    if init_sites is None:
        up = np.zeros((1, 2**a.N, 1), dtype=complex)
        up[0, 0, 0] = 1
        model.sites = [up.copy() for _ in range(a.L)]
        model.enlarge_chi(noise_std=max(a.noise, 1e-2), seed=seed)
    else:
        model.sites = [t.copy() for t in init_sites]
    model.canonical_form(trunc_chi=True, trunc_tol=False)
    _, entropy, schmidt, _ = model.DMRG(
        trunc_chi=True, trunc_tol=False, where=a.L // 2, n_sweeps=a.n_sweeps,
        eigsh_params={"ncv": a.ncv, "tol": a.eig_tol, "maxiter": a.maxiter},
        conv_criterion="mid_chain", conv_tol=a.conv_tol,
    )
    scale = 1.0 if a.bc == "pbc" else g
    sites = [np.array(t) for t in model.sites]
    s_mid = np.asarray(schmidt[-1]) if len(schmidt) else np.array([np.nan])
    # true energy <H> (the mid-chain eigenvalue includes w |<psi_k|psi>|^2, ~0 at convergence)
    e = scale * np.real(np.array(model.mid_chain_energies))
    psi = real_normalized(sites, a.chi)
    ov = max([abs(mps_overlap(lo, psi)) for lo in model.lower] or [0.0])
    dE = float(abs(e[-1] - e[-2]) / abs(e[-1])) if len(e) > 1 else np.nan
    info = dict(E=float(e[-1]) - scale * penalty * ov**2, E_pen=float(e[-1]), dE=dE, sweeps=len(e),
                S_mid=float(entropy[-1]) if len(entropy) else np.nan,
                smin=float(np.min(np.abs(s_mid))), converged=float(dE < a.conv_tol),
                eig_nc=float(getattr(model, "eig_no_conv", 0)), ov=float(ov))
    return sites, info, s_mid


def excited_state(g, R, sector, lower, init_sites, a, penalty):
    sites, info, s_mid = _dmrg_once(g, R, sector, lower, init_sites, a, penalty)
    if init_sites is None:
        sweeps = info["sweeps"]
        for _ in range(a.cold_restarts):
            s2, i2, m2 = _dmrg_once(g, R, sector, lower, sites, a, penalty)
            sweeps += i2["sweeps"]
            change = abs(i2["E"] - info["E"]) / abs(i2["E"])
            sites, info, s_mid = s2, i2, m2
            if change < a.conv_tol:
                break
        info["sweeps"] = sweeps
    return sites, info, s_mid
