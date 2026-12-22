"""
Reduced fidelity susceptibility (RFS) scan of a Z2 statics grid (exec_z2_statics_grid.py --save-obs), from the
saved data only (no states):

  global   |<psi(g_i)|psi(g_i+1)>| saved in obs_col_*  -> quantum fidelity susceptibility of the full state
  column   rho_col (L, d, d) saved in obs_col_*         -> RFS of every single column (N dual spins), x = 0..L-1
  row n    6 dual spins of row n across the 6 central columns, from block_col_* (block_rdm), n = 0..N-1
  patch    2 central columns x rows (N-1, 0, 1) around the string row y0 = 0, from block_col_*

All are on the same g grid (descending, step dg). With the root (Uhlmann) fidelity F = Tr sqrt(sqrt(r1) r2 sqrt(r1)) of qphaset.fidelity
(|<psi|psi'>| for pure states) the susceptibility at an interior point is

  chi(g_i) = (2 - F(g_i-1, g_i) - F(g_i, g_i+1)) / dg^2            (as qphaset.fidelity_laplacian_1d / dg^2)

which tends to the fidelity susceptibility (F = 1 - chi dg^2 / 2 + ...). The global one is divided by the number of
plaquettes N L (a density).

The full 6-column block (36 dual spins) is not used: its fidelity needs || M1^T M2 ||_* with M of size
(d^6, chi_l chi_r), and chi_l chi_r reaches 2.5e4-6.5e4 for the Schmidt weight to stay below 1e-8-1e-10.

    python exec_z2_rfs_scan.py block GRID_DIR OUT_DIR [workers] [--rows-only]   # block-derived RDMs, resumable per R (slow)
      --rows-only: only the N row RDMs; the patch slot is stored as NaN and its RFS is NaN
    python exec_z2_rfs_scan.py analyze GRID_DIR OUT_DIR           # fidelities, RFS, figures (fast)
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, glob, time
import numpy as np
from multiprocessing import Pool

N_ROWS = 6


def columns(grid):
    out = {}
    for f in sorted(glob.glob(f"{grid}/col_*.npz")):
        if f.endswith("_last_state.npz"):
            continue
        z = np.load(f, allow_pickle=True)
        if bool(z["done"]):
            out[int(z["R"])] = (int(os.path.basename(f)[4:7]), np.asarray(z["g"], float))
    return dict(sorted(out.items()))


def block_spins(N, patch=True):
    sets = [[(c, n) for c in range(6)] for n in range(N)]                 # rows
    if patch:
        sets.append([(c, n % N) for c in (2, 3) for n in (N - 1, 0, 1)])  # patch around the string row
    return sets


def block_job(job):
    grid, out, R, j, gs, N, rows_only = job
    from z2_observables import block_rdm
    path = f"{out}/rdm_block_R{R:03d}.npz"
    if os.path.exists(path):
        return R, 0.0
    t = time.time()
    rho = np.full((len(gs), N + 1, 2**6, 2**6), np.nan)
    for i, g in enumerate(gs):
        with np.load(f"{grid}/block_col_{j:03d}_g_{g:.6f}.npz") as b:
            B = [b[f"block_{k}"] for k in range(6)]
        for s, sp in enumerate(block_spins(N, patch=not rows_only)):
            rho[i, s] = block_rdm(B, N, sp)
    np.savez(path + ".tmp.npz", g=gs, rho=rho, names=np.array([f"row{n}" for n in range(N)] + ["patch"]))
    os.replace(path + ".tmp.npz", path)
    return R, time.time() - t


def root_fidelity(r1, r2):
    """root Uhlmann fidelity, qphaset.fidelity.uhlmann_fidelity(sqrt=True) (|<psi|psi'>| for pure states)"""
    from qphaset.fidelity import uhlmann_fidelity
    return float(uhlmann_fidelity(r1 / np.trace(r1).real, r2 / np.trace(r2).real, sqrt=True))


def chi_from_pairs(F, dg):
    """F[i] = fidelity between points i and i+1 -> chi at the interior points 1..n-2:
    -qphaset.fidelity.fidelity_laplacian_1d / dg^2 = (2 - F[i-1] - F[i]) / dg^2, applied along axis 0"""
    return (2 - F[:-1] - F[1:]) / dg**2


def analyze(grid, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = columns(grid)
    Rs = np.array(list(cols))
    g = cols[Rs[0]][1]
    dg = abs(g[1] - g[0])
    gi = g[1:-1]
    res = dict(g=gi, R=Rs, dg=dg)
    glob_, colr, blk = [], [], []
    for R in Rs:
        j = cols[R][0]
        ov, rc = [], []
        for x in g:
            with np.load(f"{grid}/obs_col_{j:03d}_g_{x:.6f}.npz") as o:
                ov.append(float(o["overlap"]))
                rc.append(o["rho_col"])
                N = o["efield"].shape[0] // 2
                L = o["rho_col"].shape[0]
        ov, rc = np.array(ov), np.array(rc)                                     # ov[i] = F(i-1, i)
        glob_.append(chi_from_pairs(ov[1:], dg) / (N * L))
        Fc = np.array([[root_fidelity(rc[i, x], rc[i + 1, x]) for x in range(L)] for i in range(len(g) - 1)])
        colr.append(chi_from_pairs(Fc, dg))                                     # (ng-2, L)
        p = f"{out}/rdm_block_R{R:03d}.npz"
        if os.path.exists(p):
            z = np.load(p)
            rb = z["rho"]
            ok = [not np.isnan(rb[:, s]).any() for s in range(rb.shape[1])]   # patch slot is NaN in --rows-only files
            Fb = np.array([[root_fidelity(rb[i, s], rb[i + 1, s]) if ok[s] else np.nan for s in range(rb.shape[1])]
                           for i in range(len(g) - 1)])
            blk.append(chi_from_pairs(Fb, dg))
            names = list(z["names"])
        else:
            blk.append(np.full((len(gi), N_ROWS + 1), np.nan))
            names = [f"row{n}" for n in range(N_ROWS)] + ["patch"]
        print(f"R={R}: done", flush=True)
    res.update(chi_global=np.array(glob_), chi_column=np.array(colr), chi_block=np.array(blk),
               block_names=np.array(names), N=N, L=L)
    np.savez(f"{out}/rfs_N{N}_L{L}.npz", **res)
    peaks(res)
    plots(res, out, plt)


def peaks(r):
    g = r["g"]
    xm = r["L"] // 2
    print("R | g_peak: global, column x=L/2, row0, row3, patch  (max on g > 0.45)")
    m = g > 0.45
    for k, R in enumerate(r["R"]):
        vals = [r["chi_global"][k], r["chi_column"][k][:, xm], r["chi_block"][k][:, 0],
                r["chi_block"][k][:, 3], r["chi_block"][k][:, -1]]
        txt = []
        for v in vals:
            if np.all(np.isnan(v[m])):
                txt.append("  -  ")
            else:
                i = np.nanargmax(np.where(m, v, -np.inf))
                txt.append(f"{g[i]:.2f} ({v[i]:.3g})")
        print(f"{R:2d} | " + " | ".join(txt))


def plots(r, out, plt):
    from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm, LogNorm
    from matplotlib.cm import ScalarMappable
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    CMAP = LinearSegmentedColormap.from_list("b", ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False,
                         "axes.spines.right": False})
    g, Rs, N, L = r["g"], r["R"], int(r["N"]), int(r["L"])
    note = f"N={N}, L={L}, χ=256, Δg={r['dg']:.2f}"

    def rbar(fig, ax):
        e = np.r_[Rs[0] - 0.5, (Rs[1:] + Rs[:-1]) / 2, Rs[-1] + 0.5]
        cb = fig.colorbar(ScalarMappable(norm=BoundaryNorm(e, CMAP.N), cmap=CMAP), ax=ax, pad=0.02,
                          fraction=0.05, ticks=Rs[::max(1, len(Rs) // 8)])
        cb.set_label("R"); cb.outline.set_visible(False)

    def deco(ax, title, ylabel):
        ax.set_yscale("log"); ax.set_xlim(g.min(), g.max()); ax.set_xlabel("g"); ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left"); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

    col = [CMAP(k / max(len(Rs) - 1, 1)) for k in range(len(Rs))]
    xm = L // 2
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
    for k in range(len(Rs)):
        axs[0, 0].plot(g, r["chi_global"][k], color=col[k], lw=1.3)
        axs[0, 1].plot(g, r["chi_column"][k][:, xm], color=col[k], lw=1.3)
        axs[1, 0].plot(g, r["chi_block"][k][:, 0], color=col[k], lw=1.3)
        axs[1, 1].plot(g, r["chi_block"][k][:, -1], color=col[k], lw=1.3)
    deco(axs[0, 0], "(a) global fidelity susceptibility per plaquette", r"$\chi_F/(NL)$")
    deco(axs[0, 1], f"(b) RFS of the central column x = {xm} ({N} dual spins)", "RFS")
    deco(axs[1, 0], "(c) RFS of row 0 across the 6 central columns", "RFS")
    deco(axs[1, 1], "(d) RFS of the 2×3 patch on the string row", "RFS")
    for ax in axs.ravel():
        rbar(fig, ax)
    fig.suptitle(f"Z2 fidelity susceptibilities vs g, strings R = {Rs[0]}..{Rs[-1]}; {note}", fontsize=9, color=INK2)
    fig.tight_layout(); fig.savefig(f"{out}/rfs_vs_g.png", dpi=160); print(f"{out}/rfs_vs_g.png")

    # column RFS map along the chain, vacuum and the longest string
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, k in zip(axs, (0, len(Rs) - 1)):
        o = np.argsort(g)                                                     # g ascending, left to right
        Z = np.clip(r["chi_column"][k][o].T, 1e-4, None)
        im = ax.imshow(Z, aspect="auto", origin="lower", cmap="magma", norm=LogNorm(vmin=1e-2, vmax=Z.max()),
                       extent=[g.min() - r["dg"] / 2, g.max() + r["dg"] / 2, -0.5, L - 0.5])
        ax.set_xlabel("g"); ax.set_title(f"({'ab'[k > 0]}) column RFS along the chain, R = {Rs[k]}", loc="left")
        fig.colorbar(im, ax=ax, pad=0.02).set_label("RFS")
    axs[0].set_ylabel("column x")
    fig.suptitle(f"Z2 single-column RFS; {note}", fontsize=9, color=INK2)
    fig.tight_layout(); fig.savefig(f"{out}/rfs_columns_map.png", dpi=160); print(f"{out}/rfs_columns_map.png")

    # rows: vacuum vs longest string
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cr = [CMAP(n / (N - 1)) for n in range(N)]
    for ax, k in zip(axs, (0, len(Rs) - 1)):
        for n in range(N):
            ax.plot(g, r["chi_block"][k][:, n], color=cr[n], lw=1.4, label=f"row {n}")
        ax.plot(g, r["chi_block"][k][:, -1], color="#e8833a", lw=1.4, ls="--", label="2×3 patch")
        deco(ax, f"({'ab'[k > 0]}) 6-spin RDMs from the central block, R = {Rs[k]}", "RFS")
        ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(f"Z2 RFS of rows (6 dual spins across the 6 central columns); {note}", fontsize=9, color=INK2)
    fig.tight_layout(); fig.savefig(f"{out}/rfs_rows.png", dpi=160); print(f"{out}/rfs_rows.png")


if __name__ == "__main__":
    stage, grid, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    if stage == "block":
        rows_only = "--rows-only" in sys.argv
        pos = [a for a in sys.argv[4:] if not a.startswith("--")]
        nw = int(pos[0]) if pos else 4
        cols = columns(grid)
        with np.load(glob.glob(f"{grid}/obs_col_*.npz")[0]) as o:
            N = o["efield"].shape[0] // 2
        jobs = [(grid, out, R, j, gs, N, rows_only) for R, (j, gs) in cols.items()]
        t0 = time.time()
        with Pool(nw) as p:
            for R, t in p.imap_unordered(block_job, jobs):
                print(f"R={R} block RDMs done in {t / 60:.1f} min, elapsed {(time.time() - t0) / 3600:.2f} h", flush=True)
    else:
        analyze(grid, out)
