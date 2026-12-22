"""3D surfaces of the single-column RFS, chi_col(x, g), from exec_z2_rfs_scan.py output.

    python plot_z2_rfs_3d.py RFS_NPZ OUT_PNG [R ...]      (default R = 0 10 20)

Height and colour: log10 of the RFS. g restricted to [0.45, 1.25] (deconfinement peak and the bump near 0.94).
The charges of each string are marked by vertical lines at the columns where the string starts and ends.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

f, out = sys.argv[1], sys.argv[2]
Rsel = [int(x) for x in sys.argv[3:]] or [0, 10, 20]
r = np.load(f)
g, Rs, L = r["g"], list(r["R"]), int(r["L"])
o = np.argsort(g)
g = g[o]
m = (g >= 0.45) & (g <= 1.25)
G, X = np.meshgrid(g[m], np.arange(L), indexing="ij")
Z = {R: np.log10(np.clip(r["chi_column"][Rs.index(R)][o][m], 1e-3, None)) for R in Rsel}
zmin, zmax = min(z.min() for z in Z.values()), max(z.max() for z in Z.values())
norm = Normalize(zmin, zmax)

plt.rcParams.update({"font.size": 9})
fig = plt.figure(figsize=(5.2 * len(Rsel) + 0.8, 4.6))
for k, R in enumerate(Rsel):
    ax = fig.add_axes([0.01 + k * 0.94 / len(Rsel), 0.02, 0.94 / len(Rsel) - 0.01, 0.86], projection="3d")
    ax.plot_surface(G, X, Z[R], facecolors=plt.cm.magma(norm(Z[R])), rstride=1, cstride=1,
                    linewidth=0, antialiased=True, shade=False)
    if R:
        cx0 = int(L / 2 - R / 2)
        for xc in (cx0, cx0 + R - 1):                 # first and last column inside the string
            ax.plot([g[m][0], g[m][-1]], [xc, xc], [zmin, zmin], color="#2a9d6f", lw=1.2)
    ax.set_xlabel("g"); ax.set_ylabel("column x"); ax.set_zlabel("log10 RFS", labelpad=2)
    ax.set_zlim(zmin, zmax)
    ax.view_init(elev=28, azim=-58)
    ax.set_title(f"R = {R}" + ("  (vacuum)" if R == 0 else f"  (string: columns {int(L/2-R/2)}–{int(L/2-R/2)+R-1}, green)"),
                 fontsize=9)
sm = plt.cm.ScalarMappable(norm=norm, cmap="magma")
cb = fig.colorbar(sm, cax=fig.add_axes([0.955, 0.2, 0.012, 0.55]))
cb.set_label("log10 RFS of one column (6 dual spins)")
fig.suptitle(f"Z2 single-column reduced fidelity susceptibility, N=6, L={L}, χ=256, Δg={float(r['dg']):.2f}",
             fontsize=10, color="#444444", y=0.98)
fig.savefig(out, dpi=160, bbox_inches="tight")
print(out)
