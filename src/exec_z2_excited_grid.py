"""
First excited state of the Z2 gauge theory on the cylinder, on a (R, g) grid, for the speed of sound of the
string: for a massless string of length R with the charges as fixed ends, E1 - E0 = pi v / R + O(1/R^3).

    python exec_z2_excited_grid.py --N 6 --L 30 --chi 64 --R $(seq 0 20) --gmin 0.55 --gmax 1.2 --ng 14 \
        --fast --workers 8 [--penalty 50] [--tag-suffix ...]

Same flags as exec_z2_statics_grid.py (needs --fast), plus --penalty. One column per string R; along a
column g descends from gmax; at each g the ground state psi0 is warm-started from the previous g (cold at
the first g, with restarts), then the excited state minimizes H + penalty |psi0><psi0| (z2_fast_excited),
also warm-started from the previous g. No states are kept. Output (results/data/z2_excited_grid/<tag>/):
  col_XXX.npz: g, E0, E1, gap, ov (|<psi0|psi1>|), dE0, dE1, sweeps0, sweeps1, smin0, smin1, time,
               S0_bonds, S1_bonds (L-1 natural-log entropies), R, cx, cy, penalty, flag, done
  flag = 1 where the gap is above 0.8 * penalty (then the penalty may be too small).
Resumes from the last finished g of a column (the states of that point are kept in col_XXX_last.npz
while the column runs).
"""
import os, sys, time, json, traceback
import numpy as np
from multiprocessing import Pool
import exec_z2_statics_grid as G


def parse(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    pen = 50.0
    if "--penalty" in argv:
        k = argv.index("--penalty")
        pen = float(argv[k + 1])
        del argv[k:k + 2]
    a = G.parse_args(argv)
    a.penalty = pen
    assert a.fast, "use --fast"
    return a


def out_dir(a):
    return f"{a.project or G.ROOTS[a.device]}/results/data/z2_excited_grid/" + \
        G.make_tag(a).replace("z2_statics", "z2_excited")


def bond_entropies(sites):
    """natural-log entanglement entropy at every bond of an MPS (any gauge)"""
    from z2_fast_dmrg import _svd
    s = [np.array(t) for t in sites]
    for i in range(len(s) - 1, 0, -1):                       # right-canonical
        l, d, r = s[i].shape
        q, rr = np.linalg.qr(s[i].reshape(l, d * r).T)
        s[i] = q.T.reshape(-1, d, r)
        s[i - 1] = np.tensordot(s[i - 1], rr.T, axes=(2, 0))
    out = []
    for i in range(len(s) - 1):
        l, d, r = s[i].shape
        u, sv, vh = _svd(s[i].reshape(l * d, r), full_matrices=False)     # gesdd, retried with gesvd
        s[i + 1] = np.tensordot(np.diag(sv) @ vh, s[i + 1], axes=(1, 0))
        s[i] = u.reshape(l, d, -1)
        p = sv**2 / np.sum(sv**2)
        p = p[p > 1e-300]
        out.append(float(-np.sum(p * np.log(p))))
    return np.array(out)


KEYS = ("E0", "E1", "gap", "ov", "dE0", "dE1", "sweeps0", "sweeps1", "smin0", "smin1", "time", "flag")


def run_column(job):
    import z2_fast_excited as X
    from z2_fast_dmrg import robust_svd
    j, R, gs, argv = job
    a = parse(argv)
    robust_svd()
    d = out_dir(a)
    path, last = f"{d}/col_{j:03d}.npz", f"{d}/col_{j:03d}_last.npz"
    rec, S0, S1, s0, s1 = {k: [] for k in KEYS}, [], [], None, None
    if os.path.exists(path):
        with np.load(path, allow_pickle=True) as z:
            if bool(z["done"]):
                return j, 0.0
            rec = {k: list(z[k]) for k in KEYS}
            S0, S1 = list(z["S0_bonds"]), list(z["S1_bonds"])
        if os.path.exists(last):
            with np.load(last) as z:
                n = int(z["n"])
                s0 = [z[f"a{i}"] for i in range(n)]
                s1 = [z[f"b{i}"] for i in range(n)]
        else:
            rec, S0, S1 = {k: [] for k in KEYS}, [], []
    cx, cy = G.charges(a, R)
    t_col = time.time()
    for i in range(len(rec["E0"]), len(gs)):
        g = float(gs[i])
        t = time.time()
        try:
            s0, i0, _ = G.ground_state(g, R, 1, s0, a)
            s1, i1, _ = X.excited_state(g, R, 1, [s0], s1, a, a.penalty)
        except Exception:
            print(f"[col {j}] failed at R={R} g={g:.4f}, cold restart\n{traceback.format_exc()}", flush=True)
            s0, i0, _ = G.ground_state(g, R, 1, None, a)
            s1, i1, _ = X.excited_state(g, R, 1, [s0], None, a, a.penalty)
        gap = i1["E"] - i0["E"]
        vals = dict(E0=i0["E"], E1=i1["E"], gap=gap, ov=i1["ov"], dE0=i0["dE"], dE1=i1["dE"],
                    sweeps0=i0["sweeps"], sweeps1=i1["sweeps"], smin0=i0["smin"], smin1=i1["smin"],
                    time=time.time() - t, flag=float(gap > 0.8 * a.penalty))
        for k in KEYS:
            rec[k].append(vals[k])
        S0.append(bond_entropies(s0)), S1.append(bond_entropies(s1))
        G.save_npz(last, n=len(s0), **{f"a{q}": x for q, x in enumerate(s0)},
                   **{f"b{q}": x for q, x in enumerate(s1)})
        G.save_npz(path, R=R, cx=np.array(cx if cx else []), cy=np.array(cy if cy else []), g=gs[: i + 1],
                   penalty=a.penalty, S0_bonds=np.array(S0), S1_bonds=np.array(S1), done=(i == len(gs) - 1),
                   **{k: np.array(v) for k, v in rec.items()})
        print(f"  [col {j:3d} R={R}] g={g:.4f} E0={i0['E']:.10f} gap={gap:.8f} R*gap/pi={R * gap / np.pi:.4f} "
              f"ov={i1['ov']:.1e} sweeps={i0['sweeps']},{i1['sweeps']} {vals['time']:.0f}s", flush=True)
    if os.path.exists(last):
        os.remove(last)
    return j, time.time() - t_col


def main():
    a = parse()
    d = out_dir(a)
    os.makedirs(d, exist_ok=True)
    gs = G.g_grid(a)
    with open(f"{d}/meta.json", "w") as f:
        json.dump(dict(vars(a), gs=gs.tolist(), columns=[dict(col=j, R=R) for j, R in enumerate(a.R)],
                       method="penalty DMRG H + penalty |psi0><psi0| (z2_fast_excited), warm start along g"),
                  f, indent=1)
    jobs = [(j, R, gs, sys.argv[1:]) for j, R in enumerate(a.R)]
    print(f"── {os.path.basename(d)} ── {len(jobs)} columns x {len(gs)} g, {a.workers} workers → {d}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for n, (j, t) in enumerate(pool.imap_unordered(run_column, jobs), 1):
            print(f"  col {j} (R={a.R[j]}) done in {t / 60:.1f} min | {n}/{len(jobs)}, "
                  f"elapsed {(time.time() - t0) / 3600:.2f} h", flush=True)
    print(f"Saved → {d}", flush=True)


if __name__ == "__main__":
    main()
