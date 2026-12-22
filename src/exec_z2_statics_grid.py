"""
exec_z2_statics_grid.py
=======================
DMRG scan in the coupling g of the (2+1)D Z2 lattice gauge theory, in its dual (quantum Ising)
formulation from qs-mps, for static charge pairs at several separations R. Input for the string
tension, string width, Luscher term and gap analyses (thesis Sec. 3.7).

  direct lattice: N x L plaquettes (N = number of ladders, d = 2^N per MPS site)
  bc = pbc (cylinder): H = -g sum ZZ - (1/g) sum X, right edge = sector * prod(charges) * Z
                       (MPO_ladder.mpo_Z2_ladder_generalized_topological), h = g
  bc = obc           : mpo_Z2_dual_obc (cc = "h"), h = 1/g^2, energies reported in units of g
                       (E = g * E_mpo), so that E is the gauge-theory energy as for pbc.

Columns: one per (R, topological sector). R = 0 is the vacuum. Each column is an independent
warm-started sweep in g, from g_max (confined side, start from the product state |0...0>) down
to g_min. Columns run in a process pool with one BLAS thread per process (much faster than
multithreaded BLAS for these sizes; parallelize over columns instead).

Charges: x positions from qs_mps.utils.get_cx(L, R) (centred), rows cy = [y0, y0 + dy]
(y0 default: 0 for pbc, N // 2 for obc; dy = 0 on-axis, dy != 0 off-axis).

Stored per grid point: E, dE (last relative change of the mid-chain energy), sweeps, S_mid,
smin (smallest kept Schmidt value at the mid bond, chi adequacy), wall time, converged flag,
eig_nc (local eigsh calls that hit maxiter), rss_gb (peak resident memory of the worker so far,
to decide how many runs fit in parallel), plus the mid-bond Schmidt values.
Note: S_mid, smin and schmidt_mid are those of the last update of site L/2 + 1 in the DMRG: after an even
number of half-sweeps the bond is L/2 | L/2, after an odd number it is the next one (L/2 + 1 | L/2 - 1).
S_mid is in bits (log2, qs-mps). Use S_bonds of --save-obs (every bond, natural log) for entropies.

Resumable: every column is saved after each point (col_XXX.npz + its last MPS); a restart
continues where it stopped. With --save-states every point's MPS is also kept (large: about
L * chi^2 * 2^N * 16 bytes per state, e.g. 1.3 GB for N = 6, L = 20, chi = 256).
--save-obs stores instead obs_col_XXX_g_<g>.npz per point: electric field on all links, entropy at all
bonds, dual magnetization, single-site RDMs, overlap with the previous g (z2_observables),
and block_col_XXX_g_<g>.npz: the RDM of the 6 central sites in MPS form (130-200 MB for N = 6, chi = 256).
--fast uses the structured real solver of z2_fast_dmrg (same results, about 20x faster for N = 4 and
more for N = 6). On Apple M2 Ultra the total throughput saturates at about 8 workers.

Usage (from src/):
  python exec_z2_statics_grid.py --N 4 --L 20 --chi 64 --R 0 2 4 6 8 10 --workers 6 --device marcos
  python exec_z2_statics_grid.py --N 3 --L 6 --chi 16 --R 0 2 --ng 4 --workers 2 \
         --project /tmp/z2_smoke --tag-suffix _smoke
"""
import os
# One BLAS thread per worker. Must be set before numpy is imported (also in spawned children).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import json
import time
import argparse
import resource
import traceback
import numpy as np
from multiprocessing import Pool


ROOTS = {
    "pc": "C:/Users/HP/Desktop/projects/1_Z2",
    "mac": "/Users/fradm98/Desktop/projects/1_Z2",
    "marcos": "/Users/fradm/Desktop/projects/1_Z2",
    "ngt": "/eos/user/f/fdimarca/projects/1_Z2",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--N", type=int, default=4, help="number of ladders (rows of plaquettes)")
    p.add_argument("--L", type=int, default=20, help="number of plaquette columns (MPS sites)")
    p.add_argument("--chi", type=int, default=64, help="bond dimension (rule of thumb chi >= 2^(N+2))")
    p.add_argument("--bc", choices=["pbc", "obc"], default="pbc")
    p.add_argument("--R", type=int, nargs="+", default=[0], help="string lengths; 0 = vacuum")
    p.add_argument("--y0", type=int, default=None, help="row of the first charge (default 0 pbc, N//2 obc)")
    p.add_argument("--dy", type=int, default=0, help="row offset of the second charge (off-axis if != 0)")
    p.add_argument("--sector", choices=["1", "-1", "both"], default="1",
                   help="topological sector(s) of the cylinder; obc ignores it")
    p.add_argument("--gmin", type=float, default=0.4)
    p.add_argument("--gmax", type=float, default=1.5)
    p.add_argument("--ng", type=int, default=23, help="number of g points")
    p.add_argument("--zoom", type=float, nargs=3, default=None, metavar=("GMIN", "GMAX", "DG"),
                   help="add a finer g grid in [GMIN, GMAX] with step DG to the uniform one")
    p.add_argument("--n-sweeps", type=int, default=12)
    p.add_argument("--conv-tol", type=float, default=1e-10)
    p.add_argument("--eig-tol", type=float, default=1e-10)
    p.add_argument("--ncv", type=int, default=20)
    p.add_argument("--maxiter", type=int, default=5000, help="ARPACK restart cap per local eigsh")
    p.add_argument("--tol-schedule", type=float, nargs="+", default=None,
                   help="staged energy tolerances, e.g. 1e-5 1e-8 1e-11 (replaces --conv-tol); "
                        "n-sweeps is the budget split over the stages")
    p.add_argument("--eig-tol-schedule", type=float, nargs="+", default=None,
                   help="eigsh tol per stage (default min(1e-3, 0.1 sqrt(tol)))")
    p.add_argument("--dmrg2", action="store_true", help="two-site DMRG (default single site)")
    p.add_argument("--cold-restarts", type=int, default=3,
                   help="max warm restarts after a cold (product-state) start, to avoid false convergence")
    p.add_argument("--noise", type=float, default=1e-6, help="noise when enlarging the product state")
    p.add_argument("--save-states", action="store_true", help="keep the MPS of every grid point")
    p.add_argument("--save-obs", action="store_true",
                   help="store observables and RDMs of every grid point (z2_observables)")
    p.add_argument("--no-blocks", action="store_true",
                   help="with --save-obs: do not write the block_col_* files (6 central MPS sites, most of the disk)")
    p.add_argument("--fast", action="store_true", help="structured real DMRG solver (z2_fast_dmrg)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", choices=list(ROOTS), default="marcos")
    p.add_argument("--project", default=None, help="overrides the device root")
    p.add_argument("--tag-suffix", default="")
    p.add_argument("--cols", type=int, nargs="+", default=None,
                   help="run only these column indices (0-based); the rest can be resumed later")
    return p.parse_args(argv)


def sectors(a):
    if a.bc == "obc":
        return [1]
    return [1, -1] if a.sector == "both" else [int(a.sector)]


def g_grid(a):
    """Descending g values: uniform grid, plus the points of --zoom."""
    gs = np.round(np.linspace(a.gmax, a.gmin, a.ng), 10)           # row 0 = g_max
    if a.zoom:
        lo, hi, dg = a.zoom
        gs = np.union1d(gs, np.round(np.linspace(lo, hi, int(round((hi - lo) / dg)) + 1), 10))[::-1]
    return gs


def y0(a):
    return a.y0 if a.y0 is not None else (0 if a.bc == "pbc" else a.N // 2)


def make_tag(a):
    axis = "on_axis" if a.dy == 0 else f"off_axis_dy_{a.dy}"
    return (f"z2_statics_{a.bc}_N_{a.N}_L_{a.L}_chi_{a.chi}_y0_{y0(a)}_{axis}"
            f"_g_{a.gmin:g}-{a.gmax:g}_ng_{a.ng}{a.tag_suffix}")


def out_dir(a):
    return f"{a.project or ROOTS[a.device]}/results/data/z2_statics_grid/{make_tag(a)}"


def charges(a, R):
    """(cx, cy) for a pair at distance R, or (None, None) for the vacuum."""
    if R == 0:
        return None, None
    from qs_mps.utils import get_cx
    cx = get_cx(a.L, R)
    cy = [y0(a), y0(a) + a.dy]
    n_rows = a.N if a.bc == "pbc" else a.N + 1
    assert all(0 <= y < n_rows for y in cy), f"charge rows {cy} outside 0..{n_rows - 1}"
    return cx, cy


def build_model(g, R, sector, a):
    if a.fast:
        from z2_fast_dmrg import FastZ2MPS as MPS
    else:
        from qs_mps.mps_class import MPS
    h = g if a.bc == "pbc" else 1.0 / g**2
    model = MPS(L=a.L, d=2**a.N, model="Z2_dual", chi=a.chi, h=h, bc=a.bc, cc="h")
    cx, cy = charges(a, R)
    if cx is not None:
        model.Z2.add_charges(rows=cx, columns=cy)
        model.Z2._define_sector()
    model.Z2.topological_sector = sector
    return model


def peak_rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6   # bytes on macOS, kB on Linux


def ground_state(g, R, sector, init_sites, a):
    """DMRG at one grid point. A cold start (init_sites None) can stop early on a
    mid-chain energy plateau, so it is followed by warm restarts from its own result
    until the energy changes by less than the final tolerance (at most --cold-restarts)."""
    sites, info, s_mid = _dmrg_once(g, R, sector, init_sites, a)
    if init_sites is None:
        tol = a.tol_schedule[-1] if a.tol_schedule else a.conv_tol
        sweeps = info["sweeps"]
        for _ in range(a.cold_restarts):
            sites2, info2, s_mid2 = _dmrg_once(g, R, sector, sites, a)
            sweeps += info2["sweeps"]
            change = abs(info2["E"] - info["E"]) / abs(info2["E"])
            sites, info, s_mid = sites2, info2, s_mid2
            if change < tol:
                break
        info["sweeps"] = sweeps
    return sites, info, s_mid


def _dmrg_once(g, R, sector, init_sites, a):
    model = build_model(g, R, sector, a)
    if init_sites is None:
        up = np.zeros((1, 2**a.N, 1), dtype=complex)
        up[0, 0, 0] = 1
        model.sites = [up.copy() for _ in range(a.L)]
        model.enlarge_chi(noise_std=a.noise, seed=7)
    else:
        model.sites = [t.copy() for t in init_sites]
    model.canonical_form(trunc_chi=True, trunc_tol=False)
    staged = dict(tol_schedule=a.tol_schedule, eig_tol_schedule=a.eig_tol_schedule) if a.tol_schedule else {}
    _, entropy, schmidt, _ = model.DMRG(
        trunc_chi=True, trunc_tol=False, where=a.L // 2, n_sweeps=a.n_sweeps,
        eigsh_params={"ncv": a.ncv, "tol": a.eig_tol, "maxiter": a.maxiter},
        conv_criterion="mid_chain", conv_tol=a.conv_tol, DMRG2=a.dmrg2, **staged,
    )
    scale = 1.0 if a.bc == "pbc" else g          # obc MPO energies are in units of 1/g
    e = scale * np.real(np.array(model.mid_chain_energies))
    sites = [np.array(t) for t in model.sites]
    s_mid = np.asarray(schmidt[-1]) if len(schmidt) else np.array([np.nan])
    dE = float(abs(e[-1] - e[-2]) / abs(e[-1])) if len(e) > 1 else np.nan
    final_tol = a.tol_schedule[-1] if a.tol_schedule else a.conv_tol
    info = dict(E=float(e[-1]), dE=dE, sweeps=len(e),
                S_mid=float(entropy[-1]) if len(entropy) else np.nan,
                smin=float(np.min(np.abs(s_mid))),
                converged=float(model.dmrg_info["converged"] if a.tol_schedule else dE < final_tol),
                eig_nc=float(getattr(model, "eig_no_conv", 0)))
    return sites, info, s_mid


def save_npz(path, *args, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, *args, **arrays)
    os.replace(tmp, path)


def save_obs(d, j, g, R, sector, E, sites, prev, a):
    """obs_col_*: light file; block_col_*: the 6 central sites as MPS tensors (up to 200 MB for chi = 256)"""
    from z2_observables import observables
    o = observables(build_model(g, R, sector, a), sites, sector, prev)
    big = {k: o.pop(k) for k in [k for k in o if k.startswith("block_")]}
    head = dict(g=g, R=R, sector=sector, E=E)
    if not a.no_blocks:
        save_npz(f"{d}/block_col_{j:03d}_g_{g:.6f}.npz", **head, **big)
    save_npz(f"{d}/obs_col_{j:03d}_g_{g:.6f}.npz", **head, block_start=big["block_start"], **o)


def run_column(job):
    j, R, sector, gs, argv = job
    a = parse_args(argv)
    from z2_fast_dmrg import robust_svd
    robust_svd()                                      # gesdd failures are retried with gesvd
    d = out_dir(a)
    col_path = f"{d}/col_{j:03d}.npz"
    state_path = f"{d}/col_{j:03d}_last_state.npz"
    keys = ("E", "dE", "sweeps", "S_mid", "smin", "time", "converged", "eig_nc", "rss_gb")

    rec, svals, prev = {kk: [] for kk in keys}, [], None
    if os.path.exists(col_path):
        with np.load(col_path, allow_pickle=True) as z:
            if bool(z["done"]):
                return j, len(gs), 0.0, float(np.max(z["rss_gb"]))
            rec = {kk: list(z[kk]) for kk in keys}
            svals = list(z["schmidt_mid"])
        if os.path.exists(state_path) and rec["E"]:
            with np.load(state_path) as z:
                prev = [z[f"arr_{i}"] for i in range(len(z.files))]
        else:
            rec, svals = {kk: [] for kk in keys}, []

    cx, cy = charges(a, R)
    t_col = time.time()
    for i in range(len(rec["E"]), len(gs)):
        g = float(gs[i])
        t0 = time.time()
        try:
            s, info, sm = ground_state(g, R, sector, prev, a)
        except Exception:
            print(f"[col {j}] DMRG failed at R={R} sector={sector} g={g:.4f}, restarting from "
                  f"product state\n{traceback.format_exc()}", flush=True)
            s, info, sm = ground_state(g, R, sector, None, a)
        info["time"] = time.time() - t0
        info["rss_gb"] = peak_rss_gb()
        for kk in keys:
            rec[kk].append(info[kk])
        svals.append(np.asarray(sm))
        if a.save_obs:
            save_obs(d, j, g, R, sector, info["E"], s, prev, a)
        prev = s
        save_npz(state_path, *s)
        if a.save_states:
            save_npz(f"{d}/state_col_{j:03d}_g_{g:.6f}.npz", *s)
        sv = np.empty(len(svals), dtype=object)
        sv[:] = svals
        save_npz(col_path, R=R, sector=sector, cx=np.array(cx if cx else []), cy=np.array(cy if cy else []),
                 g=gs[: i + 1], schmidt_mid=sv, done=(i == len(gs) - 1),
                 **{kk: np.array(v) for kk, v in rec.items()})
        print(f"  [col {j:3d} R={R} sec={sector:+d}] g={g:.4f} E={info['E']:.10f} "
              f"sweeps={info['sweeps']} smin={info['smin']:.1e} {info['time']:.0f}s "
              f"rss={info['rss_gb']:.2f} GB", flush=True)
    if os.path.exists(state_path):
        os.remove(state_path)
    return j, len(gs), time.time() - t_col, float(np.max(rec["rss_gb"]))


def main():
    a = parse_args()
    d = out_dir(a)
    os.makedirs(d, exist_ok=True)
    gs = g_grid(a)
    cols = [(R, s) for R in a.R for s in sectors(a)]
    meta = dict(vars(a), tag=make_tag(a), gs=gs.tolist(), row_order="descending",
                columns=[dict(col=j, R=R, sector=s, cx=charges(a, R)[0], cy=charges(a, R)[1])
                         for j, (R, s) in enumerate(cols)],
                hamiltonian="Z2 gauge theory, dual MPO from qs-mps (pbc: topological sector MPO, "
                            "obc: mpo_Z2_dual_obc, cc=h); E in gauge-theory units",
                dmrg=f"qs-mps {'two' if a.dmrg2 else 'single'}-site, mid_chain convergence, start "
                     f"|0...0> at g_max per column, warm start along the column")
    with open(f"{d}/meta.json", "w") as f:
        json.dump(meta, f, indent=1)

    order = a.cols if a.cols else list(range(len(cols)))
    jobs = [(j, cols[j][0], cols[j][1], gs, sys.argv[1:]) for j in order if 0 <= j < len(cols)]
    print(f"── {make_tag(a)} ── {len(cols)} columns x {len(gs)} g points, running {len(jobs)} columns, "
          f"{a.workers} workers → {d}", flush=True)
    t0, n_done = time.time(), 0
    with Pool(a.workers) as pool:
        for j, n, t, rss in pool.imap_unordered(run_column, jobs):
            n_done += 1
            R, s = cols[j]
            print(f"  col {j:3d} (R={R}, sector={s:+d}) done in {t / 60:.1f} min, peak {rss:.2f} GB | "
                  f"{n_done}/{len(jobs)} cols, elapsed {(time.time() - t0) / 3600:.2f} h", flush=True)
    print(f"Saved → {d}", flush=True)


if __name__ == "__main__":
    main()
