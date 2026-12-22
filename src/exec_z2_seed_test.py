"""
Does the final state depend on the seed, on the stop criterion or on the solver?

    python exec_z2_seed_test.py SOLVER CHI G R INIT SEED [--edge old] [--max-trips 15]

SOLVER: fast (z2_fast_dmrg) or slow (qs-mps).  INIT: random (qs-mps _random_state, as in the old runs) or product
(product state + 1e-6 noise, as in exec_z2_statics_grid).  One DMRG round trip (right + left) at a time, all from the
same trajectory; after each one the file stores the two mid-chain energies, the last two local energies (what the
qs-mps "standard" criterion compares) and the entropies of all bonds.  Runs until the mid-chain energy changes by less
than 1e-12 (relative) in both half-sweeps.  States kept: after the first round trip and the last one.
--edge old: right-edge term with the extra Z_{N-1} that qs-mps had from 29 Jul 2025 to 16 Dec 2026.
Output: results/data/z2_seed_test/<name>.npz and <name>_mps.npz
"""
import argparse, os, time
import numpy as np
import exec_z2_statics_grid as G
from exec_z2_excited_grid import bond_entropies
from z2_fast_dmrg import robust_svd

p = argparse.ArgumentParser()
p.add_argument("solver", choices=["fast", "slow"]); p.add_argument("chi", type=int); p.add_argument("g", type=float)
p.add_argument("R", type=int); p.add_argument("init", choices=["random", "product"]); p.add_argument("seed", type=int)
p.add_argument("--edge", choices=["new", "old"], default="new"); p.add_argument("--max-trips", type=int, default=15)
p.add_argument("--N", type=int, default=6); p.add_argument("--L", type=int, default=30)
c = p.parse_args()
robust_svd()
a = G.parse_args(f"--N {c.N} --L {c.L} --chi {c.chi} --R {c.R}".split() + (["--fast"] if c.solver == "fast" else []))
name = f"{c.solver}_N{c.N}_L{c.L}_chi{c.chi}_g{c.g:g}_R{c.R}_{c.init}_s{c.seed}" + ("_oldedge" if c.edge == "old" else "")
out = f"{G.ROOTS['marcos']}/results/data/z2_seed_test/{name}"
if os.path.exists(out + ".npz") and bool(np.load(out + ".npz")["done"]):
    print(name, "already done"); raise SystemExit

m = G.build_model(c.g, c.R, 1, a)
if c.init == "random":
    m._random_state(seed=c.seed, chi=c.chi, type_shape="rectangular")
else:
    up = np.zeros((1, 2**c.N, 1), dtype=complex)
    up[0, 0, 0] = 1
    m.sites = [up.copy() for _ in range(c.L)]
    m.enlarge_chi(noise_std=a.noise, seed=c.seed)
m.canonical_form(trunc_chi=True, trunc_tol=False)
m.mpo()
if c.edge == "old":                                # Z_f -> Z_f Z_{N-1} in the longitudinal field of the last column
    z = np.array([1 - 2 * ((np.arange(2**c.N) >> (c.N - 1 - f)) & 1) for f in range(c.N)])
    W = m.w[-1][0, -1]
    D = np.real(np.diag(W)).copy()
    h = np.array([(D * z[f]).mean() for f in range(c.N)])          # coefficients of the single Z_f
    m.w[-1][0, -1] = W - np.diag(h @ z) + np.diag((h[:, None] * z * z[-1]).sum(0))
    print("edge field coefficients", np.round(h, 6), flush=True)

E_mid, E_end, S, T, t0 = [], [], [], [], time.time()
for n in range(c.max_trips):
    e, _, _, _ = m.DMRG(trunc_chi=True, trunc_tol=False, where=c.L // 2, n_sweeps=2, conv_criterion="mid_chain", conv_tol=0.0,
                        eigsh_params={"ncv": 20, "tol": 1e-10, "maxiter": 5000})
    E_mid += list(np.real(m.mid_chain_energies)); E_end.append(np.real(e[-2:])); S.append(bond_entropies(m.sites))
    T.append(time.time() - t0)
    d = np.abs(np.diff(E_mid)) / abs(E_mid[-1])
    done = len(d) > 2 and d[-1] < 1e-12 and d[-2] < 1e-12
    st = abs(E_end[-1][1] - E_end[-1][0]) / abs(E_end[-1][1])
    G.save_npz(out + ".npz", E_mid=np.array(E_mid), E_end=np.array(E_end), S=np.array(S), t=np.array(T), done=done or n == c.max_trips - 1,
               converged=done, seed=c.seed, chi=c.chi, g=c.g, R=c.R)
    if n == 0 or done or n == c.max_trips - 1:
        G.save_npz(out + ("_mps_trip1.npz" if n == 0 else "_mps.npz"), **{f"a{i}": np.asarray(t) for i, t in enumerate(m.sites)})
    print(f"{name} trip {n + 1}: E_mid {E_mid[-1]:.10f} dE_mid {d[-1]:.1e} standard-criterion dE {st:.1e} "
          f"S_mid {S[-1][c.L // 2 - 1] / np.log(2):.6f} bits  {T[-1]:.0f}s", flush=True)
    if done:
        break
