"""Speed of sound of the string from the first excited state (exec_z2_excited_grid.py), against the Luescher and width
estimates (analyze_z2_cc_width.py).

    python plot_z2_speed_of_sound.py EXC_DIR CC_WIDTH_NPZ OUT_PNG [CHI_EXC] [CHI_CC]

(a) R*gap/pi against R: constant (= v) if the gap closes as pi v / R (rough string), growing with R if the gap stays finite.
(b) relative growth of R*gap/pi between R = 12 and R = 20: 0 for a rough string, 20/12 - 1 = 0.67 for a constant gap.
(c) v against g. Gap: value at R = 20, bar = range over R = 12..20, only where that range is below 5 %.
g < 0.65 is left out: the excited state is not converged in 12 sweeps there.
"""
import sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

exc, ccf, png = sys.argv[1:4]
chi_e = sys.argv[4] if len(sys.argv) > 4 else "64"
chi_c = sys.argv[5] if len(sys.argv) > 5 else "256"
GMIN, R0, TOL = 0.645, 12, 0.05

cols = {}
for f in glob.glob(f"{exc}/col_*.npz"):
    if "last" not in f:
        z = np.load(f)
        cols[int(z["R"])] = z
Rs = np.array(sorted(r for r in cols if r > 0))
g = np.asarray(cols[Rs[0]]["g"], float)
V = np.array([[r * cols[r]["gap"][i] / np.pi for r in Rs] for i in range(len(g))])      # (g, R)
o = np.argsort(g); g, V = g[o], V[o]
m = g > GMIN; g, V = g[m], V[m]
RM = Rs[-1]
win = V[:, Rs >= R0]
spread = (win.max(1) - win.min(1)) / win.mean(1)
growth = V[:, -1] / V[:, list(Rs).index(R0)] - 1
rough = spread < TOL
print("   g   v(R=20)  range R=12..20      spread  growth 12->20")
for i in range(len(g)):
    print(f"{g[i]:.2f}   {V[i,-1]:.3f}   [{win[i].min():.3f}, {win[i].max():.3f}]   {spread[i]:.3f}   {growth[i]:+.3f}")

INK, INK2, GRID = "#222222", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN = "#1b64be", "#e8833a", "#2a9d6f"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.5, 4.6), gridspec_kw=dict(width_ratios=[1.15, 0.9, 1.1]))
for ax in (a, b, c):
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

ramp = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#8dbcf5", "#1b64be", "#0b2f66"])
for i in range(len(g)):
    a.plot(Rs, V[i], "-", marker="o", ms=3, lw=1.6, color=ramp(i / (len(g) - 1)))
ends, last = V[:, -1].copy(), -9
for i in np.argsort(ends):                                       # labels at the line ends, pushed apart
    y = max(ends[i], last + 0.36); last = y
    a.annotate(f"{g[i]:.2f}", (RM, ends[i]), xytext=(RM + 0.9, y), fontsize=7.5, color=INK, va="center",
               arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.5, shrinkA=0, shrinkB=2))
a.text(RM + 0.9, last + 0.5, "g", fontsize=8.5, color=INK, style="italic")
a.set_xlim(0, RM + 3); a.set_xticks(range(0, RM + 1, 4)); a.set_ylim(0, last + 0.9)
a.set_xlabel("R"); a.set_ylabel("R · ΔE / π"); a.set_title("(a) scaled gap: flat in R = rough string", loc="left", color=INK)

b.plot(g, growth, "-o", color=BLUE, lw=1.8, ms=5)
b.axhline(0, color=INK2, lw=0.8); b.axhline(RM / R0 - 1, color=INK2, lw=0.9, ls="--")
b.text(0.655, RM / R0 - 1 - 0.012, "constant gap", fontsize=8, color=INK2, va="top")
b.text(1.2, 0.008, "ΔE ∝ 1/R", fontsize=8, color=INK2, va="bottom", ha="right")
b.axvline(0.91, color=INK2, lw=0.9, ls=":"); b.text(0.902, 0.42, "thesis\ng ≈ 0.91", fontsize=8, color=INK2, ha="right")
b.set_xlabel("g"); b.set_ylabel(f"[RΔE](R={RM}) / [RΔE](R={R0}) − 1")
b.set_title("(b) growth of the scaled gap with R", loc="left", color=INK)

z = np.load(ccf); gc = z["g"]; k = (gc > GMIN) & (gc < 0.905)
for key, col, lab in (("v_L", ORANGE, f"Lüscher term, −24γ/π (χ={chi_c})"), ("v_w", GREEN, f"string width, 2πσw₀² (χ={chi_c})")):
    s = np.argsort(gc[k])
    c.fill_between(gc[k][s], z[key + "_lo"][k][s], z[key + "_hi"][k][s], color=col, alpha=0.22, lw=0)
    c.plot(gc[k][s], z[key + "_c"][k][s], color=col, lw=1.8, label=lab)
gr = g[rough]
c.errorbar(gr, V[rough, -1], yerr=[V[rough, -1] - win[rough].min(1), win[rough].max(1) - V[rough, -1]], fmt="o-", color=BLUE,
           lw=1.8, ms=5.5, capsize=3, label=f"gap, RΔE/π at R={RM} (χ={chi_e})", zorder=5)
c.set_ylim(0, 3.2); c.set_xlabel("g"); c.set_ylabel("speed of sound v")
c.set_title("(c) three estimates of v", loc="left", color=INK); c.legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle(f"Z2 string, first excited state: N=6, L=30, χ={chi_e}", fontsize=10, color=INK2)
fig.tight_layout(); fig.savefig(png, dpi=160); print(png)

# second figure: the scaled gap against g, one line per R (full range and zoom on the collapse)
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[1, 1.1]))
norm = matplotlib.colors.BoundaryNorm(np.arange(0.5, RM + 1.5), ramp.N)
for ax, (x0, x1, y0, y1) in zip(axs, ((0.64, 1.21, 0, V.max() * 1.04), (0.64, 1.01, 1.4, 4.2))):
    for j, r in enumerate(Rs):
        ax.plot(g, V[:, j], "-o", ms=3, lw=1.4, color=ramp(norm(r)))
    ax.axvline(0.91, color=INK2, lw=0.9, ls=":")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("g"); ax.set_ylabel("R · ΔE / π")
axs[0].text(0.902, V.max() * 0.9, "thesis\ng ≈ 0.91", fontsize=8, color=INK2, ha="right")
axs[0].set_title("(a) scaled gap, one line per R", loc="left", color=INK)
axs[1].set_title("(b) zoom: the lines collapse where the string is rough", loc="left", color=INK)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ramp), ax=axs, pad=0.015, ticks=[1, 4, 8, 12, 16, 20])
cb.set_label("R"); cb.outline.set_visible(False)
fig.suptitle(f"Z2 string, first excited state: N=6, L=30, χ={chi_e}", fontsize=10, color=INK2)
png2 = png.replace(".png", "_vs_g.png"); fig.savefig(png2, dpi=160, bbox_inches="tight"); print(png2)

# third figure: the absolute gap against g for the long strings, R >= 10
RL = Rs[Rs >= 10]
G = V[:, Rs >= 10] * np.pi / RL                                  # Delta E (g, R)
norm = matplotlib.colors.BoundaryNorm(np.arange(RL[0] - 0.5, RM + 1.5), ramp.N)
fig, ax = plt.subplots(figsize=(7.6, 5.0))
for j, r in enumerate(RL):
    ax.plot(g, G[:, j], "-o", ms=3.5, lw=1.5, color=ramp(norm(r)))
ax.axvline(0.91, color=INK2, lw=0.9, ls=":")
ax.text(0.902, G.max() * 0.9, "thesis\ng ≈ 0.91", fontsize=8, color=INK2, ha="right")
ax.set_xlim(0.64, 1.21); ax.set_ylim(0, G.max() * 1.05)
ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_xlabel("g"); ax.set_ylabel("ΔE = E₁ − E₀")
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ramp), ax=ax, pad=0.02, ticks=range(RL[0], RM + 1, 2))
cb.set_label("R"); cb.outline.set_visible(False)
ax.set_title(f"Gap of the string, R = {RL[0]}..{RM}: N=6, L=30, χ={chi_e}", loc="left", color=INK)
png3 = png.replace("speed_of_sound", "gap_vs_g"); fig.savefig(png3, dpi=160, bbox_inches="tight"); print(png3)
print("DeltaE at R = 10, 15, 20 and ratio R20/R10 (1/R law: 0.5)")
for i in range(len(g)):
    print(f"{g[i]:.2f}  {G[i,0]:.3f}  {G[i,5]:.3f}  {G[i,-1]:.3f}   {G[i,-1]/G[i,0]:.3f}")
