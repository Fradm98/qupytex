"""Deconfinement peak with and without a string: vacuum (R = 0) against the longest string (R = L - 1), for
several N, from exec_z2_statics_grid.py --save-obs folders.

    python analyze_z2_twist.py OUT_PNG DIR [DIR ...]

Why a string moves the peak (dual picture, qs-mps mpo_Z2_ladder_generalized_topological): the dual Ising
model is H = -g sum ZZ - (1/g) sum X on the N x L cylinder. A pair of charges at (cx0, 0), (cx1, 0) flips the
sign of the vertical coupling between rows N-1 and 0 in every column cx0 <= c < cx1. A ring of N spins with one
negative bond is an Ising ring with ANTIPERIODIC boundary conditions. So inside the string the columns are
twisted rings, outside they are periodic rings. The confined phase is the ordered dual phase (large g), and a
twisted ring must hold a domain wall, which costs energy in the ordered phase only: the twisted ladder orders
at a larger g than the periodic one. Both pseudo-critical points tend to the 2+1D Ising point as N grows,
(h/J)_c = 3.04438 (Bloete & Deng 2002) -> g_c = 1/sqrt(3.04438) = 0.5731.

Peak positions (parabola through the three largest points, on log chi):
  global fidelity susceptibility from the saved overlaps, RFS of the central column (rho_col), entanglement
  entropy at the middle bond.
"""
import sys, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exec_z2_rfs_scan import root_fidelity, chi_from_pairs

G_BULK = 1 / np.sqrt(3.04438)


def peak(x, y, log=True):
    i = int(np.nanargmax(y))
    if i == 0 or i == len(y) - 1:
        return x[i]
    f = np.log if log else (lambda v: v)
    y0, y1, y2 = f(y[i - 1]), f(y[i]), f(y[i + 1])
    return x[i] + 0.5 * (x[i + 1] - x[i - 1]) / 2 * (y0 - y2) / (y0 - 2 * y1 + y2)


def load(d, j, gs):
    ov, rc, S = [], [], []
    for x in gs:
        with np.load(f"{d}/obs_col_{j:03d}_g_{x:.6f}.npz") as o:
            ov.append(float(o["overlap"])), S.append(o["S_bonds"])
            L = o["rho_col"].shape[0]
            rc.append(o["rho_col"][L // 2])
            N = o["efield"].shape[0] // 2
    return np.array(ov), np.array(rc), np.array(S), N, L


def analyse(d, rmax_only=True):
    out = {}
    cols = {}
    for f in sorted(glob.glob(f"{d}/col_*.npz")):
        if f.endswith("_last_state.npz"):
            continue
        z = np.load(f, allow_pickle=True)
        if bool(z["done"]):
            cols[int(z["R"])] = (int(os.path.basename(f)[4:7]), np.asarray(z["g"], float))
    for R, (j, gs) in cols.items():
        ov, rc, S, N, L = load(d, j, gs)
        dg = abs(gs[1] - gs[0])
        gi = gs[1:-1]
        gfs = chi_from_pairs(ov[1:], dg) / (N * L)
        Fc = np.array([root_fidelity(rc[i], rc[i + 1]) for i in range(len(gs) - 1)])
        rfs = chi_from_pairs(Fc, dg)
        smid = S[:, L // 2 - 1]
        out[R] = dict(N=N, L=L, g=gs, gi=gi, gfs=gfs, rfs=rfs, S=smid,
                      p_gfs=peak(gi, gfs), p_rfs=peak(gi, rfs), p_S=peak(gs, smid, log=False))
    return out


if __name__ == "__main__":
    png, dirs = sys.argv[1], sys.argv[2:]
    res = {}
    for d in dirs:
        a = analyse(d)
        for R, v in a.items():
            res.setdefault(v["N"], {})[R] = v
    print(f"bulk 2+1D Ising: g_c = {G_BULK:.4f}")
    print(" N |  R  | peak GFS | peak column RFS | peak S_mid")
    for N in sorted(res):
        for R in sorted(res[N]):
            v = res[N][R]
            print(f"{N:2d} | {R:3d} | {v['p_gfs']:.4f}   | {v['p_rfs']:.4f}          | {v['p_S']:.4f}")
    np.savez(png.replace(".png", ".npz"), **{f"N{N}_R{R}_{k}": v[k] for N in res for R in res[N]
                                               for k in ("g", "gi", "gfs", "rfs", "S", "p_gfs", "p_rfs", "p_S")})

    INK2, GRID = "#666666", "#e6e6e6"
    C0, C1 = "#1b64be", "#e8833a"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    Ns = sorted(res)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
    for k, (key, lab) in enumerate((("p_gfs", "global fidelity susceptibility"), ("p_rfs", "central-column RFS"),
                                    ("p_S", "half-chain entropy"))):
        ax = axs[k]
        for R, c, name in ((0, C0, "vacuum: periodic rings"), (None, C1, "longest string: twisted rings")):
            xs, ys = [], []
            for N in Ns:
                Rk = 0 if R == 0 else max(res[N])
                if Rk in res[N] and (R == 0 or Rk > 0):
                    xs.append(N), ys.append(res[N][Rk][key])
            ax.plot(xs, ys, "o-", color=c, lw=1.6, ms=5, label=name)
        ax.axhline(G_BULK, color=INK2, ls=":", lw=1, label="2+1D Ising, g_c = 0.573")
        ax.set_xlabel("N (cylinder circumference)"); ax.set_ylabel("g of the peak")
        ax.set_xticks(Ns); ax.set_title(f"({'abc'[k]}) {lab}", loc="left")
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=8)
    L = res[Ns[0]][0]["L"]
    fig.suptitle(f"Deconfinement peak without and with a string (R = L−1), L = {L}", fontsize=9, color=INK2)
    fig.tight_layout(); fig.savefig(png, dpi=160); print(png)
