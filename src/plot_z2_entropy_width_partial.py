"""Entanglement entropy and electric string width of the N=6 Z2 grid, from the light obs files.

    python plot_z2_entropy_width_partial.py GRID_DIR OUT_DIR [RMAX]

Only finished columns (col_XXX.npz with done=True) with R <= RMAX.
Entropy: S_bonds (natural log). Bond k = L/2 - 1 is the middle of the chain; the strings are
centred on it for even R and on the site next to it for odd R (then bonds k and k-1 are equal).
String width (formula as analyze_z2_statics_grid.string_width2), on the N horizontal links at the
centre of the string: the link between columns c and c+1 is efield[0::2, 2c+1]; for charges at columns
cx0 < cx1 the centre is c = (cx0 + cx1 - 1)/2 (one link for odd R, the mean of two mirror links for
even R). eps_y = -1/2 (<E_y>_qq - <E_y>_vac), w^2 = sum_y d_y^2 eps_y / sum_y eps_y,
d_y = min(|y - y0|, N - |y - y0|), y0 = 0. Where the total flux sum_y eps_y < FLUX_MIN the string has
dissolved (deconfined side) and w^2 is not plotted.
(The middle column 2*(L//2)+1 used by analyze_z2_statics_grid lies outside the R = 1 string.)
"""
import sys, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

grid, out = sys.argv[1], sys.argv[2]
rmax = int(sys.argv[3]) if len(sys.argv) > 3 else 7
FLUX_MIN = 0.05
os.makedirs(out, exist_ok=True)

Rs, g, cxs = [], None, {}
for f in sorted(glob.glob(f"{grid}/col_*.npz")):
    if f.endswith("_last_state.npz"):
        continue
    z = np.load(f, allow_pickle=True)
    if bool(z["done"]) and int(z["R"]) <= rmax:
        Rs.append(int(z["R"]))
        cxs[int(z["R"])] = np.asarray(z["cx"], int)
        g = np.asarray(z["g"], float)
Rs = np.array(sorted(Rs))
assert Rs[0] == 0, "the vacuum column R = 0 is needed"

S, Emid = [], []
for R in Rs:
    s, e = [], []
    for x in g:
        with np.load(f"{grid}/obs_col_{R:03d}_g_{x:.6f}.npz") as o:
            s.append(o["S_bonds"])
            L = o["S_bonds"].shape[0] + 1
            Ef = o["efield"][0::2]
            if R == 0:
                e.append(Ef[:, 2 * (L // 2) + 1])           # vacuum: translation invariant
            else:
                c2 = cxs[R][0] + cxs[R][1] - 1                # twice the centre link's column
                e.append(0.5 * (Ef[:, 2 * (c2 // 2) + 1] + Ef[:, 2 * ((c2 + 1) // 2) + 1]))
    S.append(s), Emid.append(e)
S, Emid = np.array(S), np.array(Emid)            # (nR, ng, L-1), (nR, ng, N)
N = Emid.shape[-1]
kmid = L // 2 - 1
ys = np.arange(N)
dy = np.minimum(ys, N - ys)
eps = -0.5 * (Emid[1:] - Emid[0])                # (nR-1, ng, N)
flux = eps.sum(-1)
w2 = np.where(flux >= FLUX_MIN, (eps * dy**2).sum(-1) / flux, np.nan)
np.savez(f"{out}/entropy_width_R0-{Rs[-1]}.npz", g=g, R=Rs, S_bonds=S, S_mid=S[:, :, kmid],
         efield_centre=Emid, eps=eps, flux=flux, w2=w2, dy=dy, flux_min=FLUX_MIN)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
note = f"N={N}, L={L}, χ=256 (fast solver), strings R = 0..{Rs[-1]}" + (
    "" if Rs[-1] >= 20 else " only (preliminary: R up to 20 still running)")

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

def finish(fig, ax_list, name, title):
    for ax in ax_list:
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"{title}, {note}", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(f"{out}/{name}", dpi=170)
    print(f"{out}/{name}")

# ---- entropy
g_prof = 0.70
ip = int(np.argmin(np.abs(g - g_prof)))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
colR = r_colors(Rs)
for k, R in enumerate(Rs):
    c = colR[k]
    a1.plot(g, S[k, :, kmid], color=c, lw=1.6, label=f"R={R}" if R else "R=0 (vacuum)")
    a2.plot(np.arange(1, L), S[k, ip], color=c, lw=1.6, marker="o", ms=3, label=f"R={R}" if R else "R=0")
a1.set_xlabel("g"); a1.set_ylabel(r"$S$ at the middle bond (natural log)")
a1.set_xlim(g.min(), g.max())
a1.set_title("(a) half-chain entanglement entropy", loc="left")
r_key(fig, a1, Rs, "R")
a2.set_xlabel("bond (between MPS sites b and b+1)"); a2.set_ylabel(r"$S$ (natural log)")
a2.set_title(f"(b) entropy profile at g = {g[ip]:.2f}", loc="left")
r_key(fig, a2, Rs, "R", ncol=2)
finish(fig, (a1, a2), f"entropy_R0-{Rs[-1]}.png", "Z2 entanglement entropy")

# ---- string width
g_sel = [0.60, 0.65, 0.70, 0.80, 0.90, 1.00, 1.20]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(10, 4.2))
colW = r_colors(Rs[1:])
for k, R in enumerate(Rs[1:]):
    b1.plot(g, w2[k], color=colW[k], lw=1.6, label=f"R={R}")
b1.axhline((dy**2).mean(), color=INK2, lw=0.9, ls=":", label="uniform flux on the cylinder")
b1.set_xlabel("g"); b1.set_ylabel(r"$w^2$ (string centre)")
b1.set_xlim(g.min(), g.max())
b1.set_title(f"(a) squared string width vs g (where total flux >= {FLUX_MIN})", loc="left")
r_key(fig, b1, Rs[1:], "R", loc="center right")
for k, gx in enumerate(g_sel):
    i = int(np.argmin(np.abs(g - gx)))
    b2.plot(Rs[1:], w2[:, i], color=CMAP(k / (len(g_sel) - 1)), lw=1.6, marker="o", ms=4, label=f"g={g[i]:.2f}")
b2.set_xlabel("R"); b2.set_ylabel(r"$w^2$ (string centre)")
b2.set_xscale("log")
rt = [r for r in (1, 2, 3, 5, 7, 10, 15, 20) if r <= Rs[-1]]
b2.set_xticks(rt); b2.set_xticklabels([str(r) for r in rt]); b2.minorticks_off()
b2.set_title("(b) squared width vs R (log R axis)", loc="left")
b2.legend(frameon=False, fontsize=8)
finish(fig, (b1, b2), f"string_width_R0-{Rs[-1]}.png", "Z2 electric string width")

for i in range(0, len(g), 10):
    print(f"g={g[i]:.2f} S_mid(R=0,{Rs[-1]})={S[0, i, kmid]:.4f},{S[-1, i, kmid]:.4f} w2(R=1..{Rs[-1]})=",
          np.round(w2[:, i], 4), " flux", np.round(flux[:, i], 3))
