"""
plot_z2_fast_convergence.py
===========================
Figures from the files of z2_fast_convergence.py:
  python plot_z2_fast_convergence.py DATA_DIR GRID_DIR OUT_DIR
Fig. 1: energy of every local update, original and fast solver, N=6, L=20, chi=64.
Fig. 2: the same against wall time (one case), and the fast solver at N=6, L=30, chi=256, g=1.5 against the
        final energies of the original runs stored in GRID_DIR.
"""
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA, GRID, OUT = sys.argv[1:4]
ORIG, FAST, DIFF = "#257de0", "#f47230", "#8a8a8a"
INK, INK2 = "#191919", "#666666"
EPS = 1e-16
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True})


def load(N, L, chi, R, g, kind):
    return np.load(f"{DATA}/conv_N_{N}_L_{L}_chi_{chi}_R_{R}_g_{g:.2f}_{kind}.npz", allow_pickle=True)


def curve(z):
    """half-sweep number (fractional) and energy of every local update"""
    return (np.arange(len(z["E"])) + 1) / int(z["updates_per_half_sweep"]), z["E"], z["t"]


def err(E, ref):
    return np.maximum(np.abs(E - ref) / abs(ref), EPS)


# --------------------------------------------------------------- figure 1
gs, Rs, n_show = (0.6, 0.8, 1.2), (0, 10), 12
fig, axs = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True, layout="constrained")
for i, R in enumerate(Rs):
    for j, g in enumerate(gs):
        ax = axs[i, j]
        x, Eo, _ = curve(load(6, 20, 64, R, g, "orig"))
        _, Ef, _ = curve(load(6, 20, 64, R, g, "fast"))
        ref, k = Eo[-1], x <= n_show
        ax.semilogy(x[k], err(Eo, ref)[k], color=ORIG, lw=5, alpha=0.45, solid_capstyle="round",
                    label="original qs-mps")
        ax.semilogy(x[k], err(Ef, ref)[k], color=FAST, lw=1.6, label="fast solver")
        ax.semilogy(x[k], np.maximum(np.abs(Ef - Eo) / abs(ref), EPS)[k], color=DIFF, lw=1, ls=(0, (4, 2)),
                    label="|fast − original| at the same update")
        ax.set_title(f"{'vacuum' if R == 0 else f'charged, R = {R}'},  g = {g}", loc="left", fontsize=10.5)
        print(f"R={R} g={g} max |fast-orig|/|E| {np.max(np.abs(Ef - Eo) / abs(ref)):.1e} "
              f"after the first half-sweep {np.max((np.abs(Ef - Eo) / abs(ref))[x > 1]):.1e}; "
              f"distance from the last energy at half-sweep 12: {err(Eo, ref)[k][-1]:.1e}")
axs[0, 0].set(xlim=(0, n_show), ylim=(EPS, 3))
axs[0, 0].set_xticks(range(0, n_show + 1, 2))
for ax in axs[-1]:
    ax.set_xlabel("half-sweeps")
fig.supylabel("relative energy difference", fontsize=10)
fig.suptitle("Energy at every local update, relative to the final qs-mps energy   (N = 6, L = 20, χ = 64)",
             x=0.01, ha="left", fontsize=12.5)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower left", ncols=3, frameon=False)
fig.savefig(f"{OUT}/z2_fast_convergence_sweeps.png", dpi=170)

if not glob.glob(f"{DATA}/*_chi_256_*_fast.npz"):
    sys.exit("no chi=256 files yet: figure 2 skipped")

# --------------------------------------------------------------- figure 2
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
R, g = 10, 0.8
zo, zf = load(6, 20, 64, R, g, "orig"), load(6, 20, 64, R, g, "fast")
ref = zo["E"][-1]
for z, c, lab in ((zo, ORIG, "original qs-mps"), (zf, FAST, "fast solver")):
    x, E, t = curve(z)
    k = x <= n_show
    a.loglog(t[k], err(E, ref)[k], color=c, lw=2)
    a.annotate(lab, (t[k][-1], err(E, ref)[k][-1]), xytext=(0, -14), textcoords="offset points", ha="right",
               fontsize=9.5)
    print(f"{lab}: {t[k][-1]:.0f} s for {n_show} half-sweeps")
a.set(xlabel="wall time (s)", ylabel="relative distance from the final qs-mps energy")
a.set_title(f"Same path, less time: N = 6, L = 20, χ = 64, R = {R}, g = {g}", loc="left", fontsize=11)
a.set_ylim(1e-14, 3)

refs = {}
for f in glob.glob(f"{GRID}/*N_6_L_30_chi_256*/col_0??.npz"):
    z = np.load(f, allow_pickle=True)
    for g_, e, tt, ok in zip(z["g"], z["E"], z["time"], z["converged"]):
        if abs(g_ - 1.5) < 1e-9 and np.isfinite(e):
            refs[int(z["R"])] = (float(e), float(tt), bool(ok))
worst, tf, to = [], [], []
for R in sorted(refs, reverse=True):
    x, E, t = curve(load(6, 30, 256, R, 1.5, "fast"))
    e0, t0, ok = refs[R]
    b.semilogy(x, err(E, e0), color=INK if R == 0 else FAST, lw=2.2 if R == 0 else 1, zorder=3 if R == 0 else 2,
               label="fast solver, vacuum" if R == 0 else ("fast solver, charged, R = 1…16" if R == 16 else None))
    worst.append((err(E, e0)[-1], R)); tf.append(t[-1]); to.append(t0)
    print(f"R={R:2d} qs-mps E={e0:.10f} ({t0:.0f}s, converged={ok})  fast E={E[-1]:.10f} ({t[-1]:.0f}s) "
          f"rel diff {(E[-1] - e0) / abs(e0):+.1e}")
print("largest final difference", max(worst), "| fast", min(tf), max(tf), "s | original", min(to), max(to), "s")
b.set(xlabel="half-sweeps", ylabel="relative distance from the stored qs-mps energy", ylim=(EPS, 3), xlim=(0, None))
b.set_title("Fast solver, 17 runs: N = 6, L = 30, χ = 256, g = 1.5", loc="left",
            fontsize=11)
b.legend(frameon=False, loc="upper right")
fig.savefig(f"{OUT}/z2_fast_convergence_time_chi256.png", dpi=170)
