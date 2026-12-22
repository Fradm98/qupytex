"""
z2_fast_efield.py
=================
Fast electric field of the Z2 gauge theory on every link of the direct lattice, from an MPS
of the dual (ladder) model in qs-mps. Drop-in replacement for
    MPS.electric_field_Z2(E, cc=..., reduced=False, topological_sector=...)
returning the same (2l [+1], 2L+1) array, except the last vertical column on the cylinder: there the
field is sector * prod(charges) * Z_f, consistent with the corrected MPO.

Why it is faster
----------------
Every electric field is a product of Pauli Z's on ONE MPS site (links along the MPS sites'
local 2^l space) or on TWO NEIGHBOURING sites (links between sites). The qs-mps version builds
a full-length MPO for each link and contracts it with fresh left/right environments
(mpo_first_moment), i.e. about 2 l L full-chain contractions, cost ~ l L^2 (chi^3 d + chi^2 d^2).

Here the MPS is put in mixed canonical form once and the orthogonality centre is swept left to
right. At the centre site i we form
    G_i[s, b, b'] = sum_a conj(C[a,s,b]) C[a,s,b']          (chi^3 d)
    p_i(s)        = tr G_i[s]                                  one-site distribution
    P_i(s, t)     = sum_bb' G_i[s,b,b'] Y_{i+1}[t,b,b'],      two-site distribution
    Y_{i+1}[t,b,b'] = sum_c conj(B[b,t,c]) B[b',t,c]           (B right-canonical)
All the Z-string observables are diagonal, so each is a dot product with p_i or P_i: the whole
lattice costs one sweep, ~ L (chi^3 d + chi^2 d^2), independent of the number of links.
"""
import numpy as np


def _zdiag(n, l):
    """diagonal of sparse_pauli_z(n, l) (qs-mps qubit ordering: qubit 0 is the most significant)."""
    block = np.ones(2 ** (l - n))
    block[2 ** (l - n) // 2:] = -1
    return np.tile(block, 2 ** n)


def site_distributions(sites):
    """One-site and two-site computational-basis distributions of an MPS (any gauge, any norm).
    Right environments first, then a left sweep; plain matrix products only (no QR/SVD), about
    6 d chi^3 per site. Returns
    p[i] (d,)   one-site probabilities at site i
    P[i] (d,d)  two-site joint probabilities on bond (i, i+1), i = 0..L-2
    Both are normalised by <psi|psi>."""
    L = len(sites)
    A = [np.ascontiguousarray(t, dtype=complex) for t in sites]
    assert A[0].shape[0] == 1 and A[-1].shape[2] == 1, "open-boundary MPS expected"

    def right_k(Ai, Rm):
        # K[a', s, b] = sum_b' Ai[a', s, b'] Rm[b, b']
        a, d, b = Ai.shape
        return (Ai.reshape(a * d, b) @ Rm.T).reshape(a, d, -1)

    # Rm[i][a, a'] = environment of sites i..L-1 (bra index first); Rm[L] = 1
    Rm = [None] * (L + 1)
    Rm[L] = np.ones((A[-1].shape[2], A[-1].shape[2]), dtype=complex)
    for i in range(L - 1, 0, -1):
        a, d, b = A[i].shape
        K = right_k(A[i], Rm[i + 1])
        Rm[i] = A[i].reshape(a, d * b).conj() @ K.reshape(a, d * b).T

    p, P = [], []
    Lm = np.ones((A[0].shape[0], A[0].shape[0]), dtype=complex)
    H_next = None
    for i in range(L):
        a, d, b = A[i].shape
        if H_next is None:
            M = (Lm @ A[i].reshape(a, d * b)).reshape(a, d, b)          # M[a, s, c'] (ket side)
            H = np.matmul(np.ascontiguousarray(A[i].conj().transpose(1, 2, 0)),
                          np.ascontiguousarray(M.transpose(1, 0, 2)))   # H[s, c, c'] (bra, ket)
        else:
            H = H_next
        Ri = Rm[i + 1]
        p.append(np.real(np.einsum("scd,cd->s", H, Ri, optimize=True)))
        if i == L - 1:
            break
        # Y[t, c, c'] = sum_e conj(A[c,t,e]) (A Rm^T)[c',t,e]  for the next site
        An = A[i + 1]
        an, dn, bn = An.shape
        K = right_k(An, Rm[i + 2])
        Y = np.matmul(np.ascontiguousarray(An.conj().transpose(1, 0, 2)),
                      np.ascontiguousarray(K.transpose(1, 2, 0)))       # (t, c, c')
        P.append(np.real(H.reshape(d, -1) @ Y.reshape(dn, -1).T))
        Lm = H.sum(0)
        H_next = None
    norm = p[0].sum()
    return [x / norm for x in p], [x / norm for x in P]


def site_distributions_qr(sites):
    """Older variant: sweep the orthogonality centre left to right with QR; returns
    p[i] (d,)   one-site probabilities of the computational basis at site i
    P[i] (d,d)  two-site joint probabilities on bond (i, i+1), i = 0..L-2
    Works on a copy; the state is normalised along the way."""
    L = len(sites)
    T = [np.asarray(t, dtype=complex) for t in sites]
    # right-canonicalise from the right (LQ via QR of the transpose)
    for i in range(L - 1, 0, -1):
        a, d, b = T[i].shape
        q, r = np.linalg.qr(T[i].reshape(a, d * b).T)          # (d b, k), (k, a)
        k = q.shape[1]
        T[i] = q.T.reshape(k, d, b)
        T[i - 1] = np.tensordot(T[i - 1], r.T, axes=(2, 0))      # (.., d, k)
    nrm = np.linalg.norm(T[0])
    T[0] = T[0] / nrm

    p, P = [], []
    C = T[0]
    for i in range(L):
        a, d, b = C.shape
        # G[s,b,b'] = sum_a conj(C[a,s,b]) C[a,s,b']
        Cs = C.transpose(1, 0, 2)                                  # (d, a, b)
        G = np.matmul(Cs.conj().transpose(0, 2, 1), Cs)           # (d, b, b')
        p.append(np.real(np.einsum("sbb->s", G)))
        if i == L - 1:
            break
        B = T[i + 1]                                               # (b, t, c) right-canonical
        Bt = B.transpose(1, 0, 2)                                  # (t, b, c)
        Y = np.matmul(Bt.conj(), Bt.transpose(0, 2, 1))           # (t, b, b')  conj(B[b,t,c]) B[b',t,c]
        dn = B.shape[1]
        P.append(np.real(G.reshape(d, -1) @ Y.reshape(dn, -1).T))
        # move the centre: C = Q R, next centre = R B
        q, r = np.linalg.qr(C.reshape(a * d, b))
        C = np.tensordot(r, B, axes=(1, 0))
    return p, P


def electric_field_Z2_fast(model, E, cc="h", topological_sector=1, p=None, P=None):
    """Same output as model.electric_field_Z2(E, cc, reduced=False, topological_sector).
    p, P can be passed if already computed (site_distributions(model.sites))."""
    Z2, L, l, bc = model.Z2, model.L, model.Z2.l, model.bc
    if p is None:
        p, P = site_distributions(model.sites)
    z = [_zdiag(n, l) for n in range(l)]

    def one(site, op):                     # <op> with op a diagonal on one site
        return float(p[site] @ op)

    # boundary fields
    i = 0
    for mpo_site in range(L):
        j = 0
        if mpo_site == 0:                                   # vertical left
            E[1::2, 0] = [one(0, z[ll]) for ll in range(l)]
            i = 1
        if mpo_site == L - 1:                               # vertical right
            E_v = []
            prod_rows = np.prod(Z2.charges, axis=1).tolist()
            for ll in range(l):
                if bc == "obc":
                    coeff = (np.prod(prod_rows[: ll + 1]) if cc == "v"
                             else np.prod(Z2.charges[: ll + 1, : L + 1]))
                    E_v.append(coeff * one(mpo_site, z[ll]))
                else:
                    coeff = np.prod(prod_rows[: ll + 1])
                    # sector * prod(charges) * Z_f, as in the MPO since qs-mps 5bfcbed (before: Z_f Z_{l-1})
                    E_v.append(coeff * topological_sector * one(mpo_site, z[ll]))
            E[1::2, (mpo_site + i) * 2] = E_v
        if bc == "obc":                                     # horizontal top and bottom
            for ll in [0, l - 1]:
                coeff = (Z2.charge_coeff_v(mpo_site=mpo_site, l=ll) if cc == "v"
                         else np.prod(Z2.charges[ll + j, : mpo_site + 1]))
                E[(ll + j) * 2, mpo_site * 2 + 1] = coeff * one(mpo_site, z[ll])
                j = 1

    # bulk horizontal links (local ZZ inside a site)
    for ll in range(l - 1):
        E_v, E_v_pbc = [], []
        for mpo_site in range(L):
            if ll == 0 and bc == "pbc":
                coeff = np.prod(Z2.charges[0, : mpo_site + 1])
                E_v_pbc.append(coeff * one(mpo_site, z[l - 1] * z[0]))
            coeff = (Z2.charge_coeff_interaction(n=ll + 1, mpo_site=mpo_site) if cc == "v"
                     else np.prod(Z2.charges[ll + 1, : mpo_site + 1]))
            E_v.append(coeff * one(mpo_site, z[ll] * z[ll + 1]))
        E[(ll + 1) * 2, 1::2] = E_v
        if ll == 0 and bc == "pbc":
            E[0, 1::2] = E_v_pbc

    # bulk vertical links (ZZ between neighbouring sites)
    for ll in range(l):
        E_h = [float(z[ll] @ P[s] @ z[ll]) for s in range(L - 1)]
        E_h.append(E[ll * 2 + 1, -1])
        E[ll * 2 + 1, 2::2] = E_h
    return E
