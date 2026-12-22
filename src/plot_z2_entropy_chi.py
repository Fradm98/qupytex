"""Middle-bond entropy against g for the vacuum and one string, at several bond dimensions.

Usage: plot_z2_entropy_chi.py GRID_TEMPLATE OUT_PNG R CHI [CHI ...]     ({chi} in GRID_TEMPLATE; the last CHI is the reference)
"""
import glob
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEMPLATE, OUT, R = sys.argv[1], sys.argv[2], int(sys.argv[3])
CHIS = [int(c) for c in sys.argv[4:]]
INK, MUTED, GRID = "#1a1a19", "#5f5e5a", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def load(chi, r):
    """S_bonds of the obs files (natural log), bond L/2 | L/2.  S_mid in col_*.npz is in bits and may sit one bond off."""
    out = []
    for f in glob.glob(f"{TEMPLATE.format(chi=chi)}/obs_col_{r:03d}_g_*.npz"):
        with np.load(f) as d:
            S = d["S_bonds"]
            out.append((float(f.rsplit("_g_", 1)[1][:-4]), S[len(S) // 2], np.abs(S - S[::-1]).max()))
    g, S, asym = np.array(sorted(out)).T
    print(f"R={r:2d} chi={chi}: {len(g)} points, max left-right asymmetry of S_bonds {asym.max():.1e} at g={g[asym.argmax()]:.2f}")
    return g, S


STYLE = {0: dict(ls="none", marker="o", ms=5.5, mfc="none", mew=1.1), 1: dict(ls="none", marker="x", ms=4, mew=1.1)}
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 6.8), sharex=True, height_ratios=[2.4, 1], constrained_layout=True)
for r, col, name in ((0, "#2a78d6", "vacuum\n(R = 0)"), (R, "#eb6834", f"string (R = {R})")):
    g, ref = load(CHIS[-1], r)
    a.plot(g, ref, color=col, lw=2)
    for i, c in enumerate(CHIS[:-1]):
        _, S = load(c, r)
        a.plot(g, S, color=col, **STYLE[i])
        diff = np.abs(S - ref)
        b.semilogy(g, np.where(diff > 1e-12, diff, np.nan), color=col, lw=1.8, ls=("--", "-")[i])
        m = diff.argmax()
        print(f"R={r:2d} chi={c}: max |dS| = {diff[m]:.1e} at g={g[m]:.2f} (S={ref[m]:.4f}); median {np.median(diff):.1e}; g>=0.7 max {diff[g > 0.695].max():.1e}")
    m = ref.argmax()
    print(f"R={r:2d} chi={CHIS[-1]}: peak S={ref[m]:.4f} at g={g[m]:.2f}")
    a.annotate(name, (0.41, 0.36) if r == 0 else (0.74, 0.48), fontsize=10)
for i, c in enumerate(CHIS[:-1]):
    a.plot([], [], color=MUTED, label=f"χ = {c}", **STYLE[i])
    b.plot([], [], color=MUTED, lw=1.8, ls=("--", "-")[i], label=f"χ = {c}")
a.plot([], [], color=MUTED, lw=2, label=f"χ = {CHIS[-1]}")
a.set(ylabel="S at the middle bond (natural log)", ylim=(0, 0.66))
a.legend(frameon=False)
a.set_title("Z2 entanglement entropy, N=6, L=30", loc="left", fontsize=11)
b.set(xlabel="g", ylabel=f"|S − S(χ={CHIS[-1]})|", xlim=(0.4, 1.5))
b.legend(frameon=False, ncols=2, loc="upper right")
for x in (a, b):
    x.grid(color=GRID, lw=0.7)
    x.set_axisbelow(True)
fig.savefig(OUT, dpi=150)
print(OUT)
