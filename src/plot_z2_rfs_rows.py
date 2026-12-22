"""Row-resolved reduced fidelity susceptibility around the Z2 string.

Usage: plot_z2_rfs_rows.py RFS_NPZ ENTROPY_WIDTH_NPZ OUT_PNG

RFS_NPZ comes from exec_z2_rfs_scan.py analyze (blocks with --rows-only are enough).  Each row RDM holds
the dual spins of the L/2-centred 6-column block in one row; the string lies between rows N-1 and 0, so
rows are averaged in mirror pairs at distance d = 1/2, 3/2, ... from it.
Panel (c): w2_RFS = sum d^2 dX(d) / sum dX(d), dX = row RFS minus the R=0 one, against the electric width.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SRC, WID, OUT = sys.argv[1:4]
INK, MUTED, GRID = "#1a1a19", "#5f5e5a", "#e4e3df"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

d = np.load(SRC, allow_pickle=True)
o = np.argsort(d["g"])                      # stored in scan order (descending)
g, R, N = d["g"][o], d["R"], int(d["N"])
X = d["chi_block"][:, o, :N]
P = 0.5 * (X[:, :, :N // 2] + X[:, :, ::-1][:, :, :N // 2])
dist = np.arange(N // 2) + 0.5
D = P - P[list(R).index(0)]

w = np.load(WID, allow_pickle=True)
wg = w["g"]
wR = w["R"][-w["w2"].shape[0]:]            # w2 has no R=0 row

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
k = len(R) - 1
for i, (c, n) in enumerate(zip(CAT, ("next to the string", "second row", "third row"))):
    ax[0].semilogy(g, P[k, :, i], color=c, lw=2, label=n)
ax[0].semilogy(g, P[0, :, 0], color=MUTED, lw=1.4, ls="--", label="any row, R = 0")
ax[0].set(xlabel="g", ylabel="RFS", xlim=(0.5, 1.4), ylim=(0.04, 600))
ax[0].set_title(f"(a) rows at R = {R[k]}", loc="left", fontsize=11)
ax[0].legend(frameon=False, fontsize=9)

cmap = LinearSegmentedColormap.from_list("b", ["#9cc6f7", "#2a78d6", "#0b2f66"])
for r in range(4, len(R), 2):
    col = cmap((r - 4) / (len(R) - 5))
    y = P[r, :, 0]
    ax[1].plot(g, y, color=col, lw=2)
    j = [i for i in range(1, len(g) - 1) if 0.72 < g[i] < 1.3 and y[i] > y[i - 1] and y[i] >= y[i + 1]]
    for i in j:
        a, b, c = y[i - 1:i + 2]
        gp = g[i] + 0.5 * (g[1] - g[0]) * (a - c) / (a - 2 * b + c)
        ax[1].plot(gp, b, "o", ms=6, color=col, mec="white", mew=1)
        print(f"R={R[r]:2d}  second maximum next to the string: g={gp:.4f}  RFS={b:.2f}")
ax[1].set(xlabel="g", ylabel="RFS", xlim=(0.72, 1.2), ylim=(0, 9))
ax[1].set_title("(b) row next to the string", loc="left", fontsize=11)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(4, R[-1]))
fig.colorbar(sm, ax=ax[1], label="R")

for c, x in zip(CAT, (0.85, 0.90, 0.95, 1.00)):
    i, iw = np.argmin(abs(g - x)), np.argmin(abs(wg - x))
    rr = np.arange(6, len(R))
    wr = (D[rr][:, i] * dist ** 2).sum(-1) / D[rr][:, i].sum(-1)
    we = np.array([w["w2"][list(wR).index(R[r]), iw] for r in rr])
    ax[2].plot(R[rr], wr, "-o", color=c, lw=2, ms=4)
    ax[2].plot(R[rr], we, "--", color=c, lw=1.6)
    ax[2].annotate(f"g = {x:.2f}", (R[rr][-1], wr[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    s = lambda y: np.polyfit(np.log(R[rr][-9:]), y[-9:], 1)[0]
    print(f"g={x:.2f}  w2_RFS R=6,12,20: {wr[0]:.3f} {wr[6]:.3f} {wr[-1]:.3f} | electric: {we[0]:.3f} {we[6]:.3f} {we[-1]:.3f}"
          f" | slope in ln R (R 12-20): {s(wr):.3f} vs {s(we):.3f}")
ax[2].plot([], [], "-o", color=MUTED, ms=4, label="from the row RFS")
ax[2].plot([], [], "--", color=MUTED, label="from the electric field")
ax[2].set_xscale("log")
ax[2].set_xticks([6, 8, 10, 14, 20], ["6", "8", "10", "14", "20"])
ax[2].minorticks_off()
ax[2].set(xlabel="R (log scale)", ylabel="squared width w²", xlim=(5.7, 25), ylim=(0, None))
ax[2].set_title("(c) two squared widths", loc="left", fontsize=11)
ax[2].legend(frameon=False, fontsize=9, loc="upper left")
for a in ax:
    a.grid(color=GRID, lw=0.7)
    a.set_axisbelow(True)
fig.suptitle(f"Z2 string, RFS row by row: N={N}, L={int(d['L'])}, χ=256, Δg=0.01", color=MUTED, fontsize=11)
fig.savefig(OUT, dpi=150)
print(OUT)
