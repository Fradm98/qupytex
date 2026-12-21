"""String tension of the N=6 Z2 grid from the strings finished so far.

    python plot_z2_tension_partial.py GRID_DIR OUT_DIR [RMAX]

V(R) = E(R) - E(0) at each g, from col_XXX.npz (only columns with done=True and R <= RMAX).
(a) sigma(g) from least-squares fits over R = 2..RMAX:
      V = sigma R + c            (linear)
      V = sigma R - b/R + c      (with Luscher term; b = pi/24 expected in the rough phase)
(b) effective tension sigma_eff(R + 1/2) = V(R+1) - V(R), log scale.
"""
import sys, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

grid, out = sys.argv[1], sys.argv[2]
rmax = int(sys.argv[3]) if len(sys.argv) > 3 else 7
os.makedirs(out, exist_ok=True)

cols = {}
for f in sorted(glob.glob(f"{grid}/col_*.npz")):
    if f.endswith("_last_state.npz"):
        continue
    z = np.load(f, allow_pickle=True)
    if bool(z["done"]) and int(z["R"]) <= rmax:
        cols[int(z["R"])] = (np.asarray(z["g"], float), np.asarray(z["E"], float))
Rs = np.array(sorted(cols))
assert Rs[0] == 0 and np.array_equal(Rs, np.arange(len(Rs))), f"need R = 0..n finished, have {Rs}"
g = cols[0][0]
E = np.array([cols[R][1] for R in Rs])
V = E - E[0]

fitR = Rs[Rs >= 2]
A1 = np.c_[fitR, np.ones_like(fitR)]
A2 = np.c_[fitR, -1.0 / fitR, np.ones_like(fitR)]
p1 = np.linalg.lstsq(A1, V[fitR], rcond=None)[0]
p2 = np.linalg.lstsq(A2, V[fitR], rcond=None)[0]
sig_lin, sig_lus, b_lus = p1[0], p2[0], p2[1]
seff = np.diff(V, axis=0)                    # rows: R + 1/2 = 0.5, 1.5, ...

np.savez(f"{out}/string_tension_R0-{Rs[-1]}.npz", g=g, R=Rs, V=V, sigma_linear=sig_lin,
         sigma_luscher=sig_lus, b_luscher=b_lus, sigma_eff=seff, fit_R=fitR)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
CMAP = LinearSegmentedColormap.from_list("blue_ord", ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

def r_colors(values):
    """one colour per ordered value, light to dark"""
    n = len(values)
    return [CMAP(k / max(n - 1, 1)) for k in range(n)]

def r_key(fig, ax, values, label, max_legend=8, **legend_kw):
    """legend for few lines, else a discrete colour bar"""
    if len(values) <= max_legend:
        ax.legend(frameon=False, fontsize=8, **legend_kw)
        return
    v = np.asarray(values)
    edges = np.r_[v[0] - 0.5, (v[1:] + v[:-1]) / 2, v[-1] + 0.5]
    sm = ScalarMappable(norm=BoundaryNorm(edges, CMAP.N), cmap=CMAP)
    cb = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.05, ticks=v[:: max(1, len(v) // 8)])
    cb.set_label(label); cb.outline.set_visible(False)
    extra = [h for h, l in zip(*ax.get_legend_handles_labels()) if not l.startswith(("R=", "V("))]
    if extra:
        ax.legend(handles=extra, frameon=False, fontsize=8, loc=legend_kw.get("loc", "best"))
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

ax1.plot(g, sig_lus, color="#257de0", lw=2, label=r"$V=\sigma R - b/R + c$")
ax1.plot(g, sig_lin, color="#f47230", lw=2, ls=(0, (4, 2)), label=r"$V=\sigma R + c$")
ax1.set_xlabel("g")
ax1.set_ylabel(r"string tension $\sigma$")
ax1.set_title(f"(a) fits of V(R) over R = {fitR[0]}..{fitR[-1]}", loc="left")
ax1.legend(frameon=False)

colS = r_colors(Rs[1:])
for k in range(seff.shape[0]):
    ax2.plot(g, seff[k], color=colS[k], lw=1.6, label=f"V({k+1}) − V({k})")
ax2.set_yscale("log")
ax2.set_xlabel("g")
ax2.set_ylabel(r"$\sigma_{\rm eff}(R+\frac{1}{2}) = V(R+1) - V(R)$")
ax2.set_title("(b) effective tension, log scale", loc="left")
r_key(fig, ax2, Rs[1:], "R in V(R) − V(R−1)", loc="lower right")

for ax in (ax1, ax2):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(g.min(), g.max())
fig.suptitle(f"Z2 string tension, N=6, L=30, χ=256 (fast solver), strings R = 0..{Rs[-1]}"
             + ("" if Rs[-1] >= 20 else " only (preliminary: R up to 20 still running)"), fontsize=9, color=INK2)
fig.tight_layout()
path = f"{out}/string_tension_R0-{Rs[-1]}.png"
fig.savefig(path, dpi=170)
print(path)
for i in range(0, len(g), 10):
    print(f"g={g[i]:.2f} sigma_lus={sig_lus[i]:.6f} b={b_lus[i]:+.4f} sigma_lin={sig_lin[i]:.6f}")
