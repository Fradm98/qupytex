"""Luescher term divided by the string gap: a universal number without the speed of sound.

    python plot_z2_ceff.py EXC_DIR OUT_PNG CHI [--tension STRING_TENSION_NPZ CHI_T]

Rough string: V(R) = sigma R + beta + gamma/R with gamma = -pi c v/24, and dE = pi v/R, so
    c_eff(R) = -24 gamma / (R dE)  = c = 1 in the whole rough phase, 0 in the smooth phase (finite gap, no 1/R term).
gamma is local in R: three-parameter fit on the 5 strings R-2..R+2. V(R) = E0(R) - E0(0) and dE come from the same
excited-state run (exec_z2_excited_grid.py), so from the same bond dimension. --tension takes V from a
string_tension_R0-20.npz of another run instead (drawn dashed in panel (b), and printed).
g < 0.65 is left out: the excited state is not converged in 12 sweeps there.
"""
import argparse, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("exc"), p.add_argument("png"), p.add_argument("chi")
p.add_argument("--tension", nargs=2, default=None)
A = p.parse_args()

cols = {}
for f in glob.glob(f"{A.exc}/col_*.npz"):
    if "last" not in f:
        z = np.load(f); cols[int(z["R"])] = z
Rs = np.array(sorted(cols)); assert Rs[0] == 0 and (np.diff(Rs) == 1).all(), "needs R = 0, 1, 2, ..."
g = np.asarray(cols[0]["g"], float); o = np.argsort(g); o = o[g[o] > 0.645]; g = g[o]
E0 = np.array([cols[r]["E0"][o] for r in Rs]); gap = np.array([cols[r]["gap"][o] for r in Rs])      # (R, g)


def c_eff(V):
    Rc = np.arange(4, Rs[-1] - 1)                              # window centres, windows from R = 2
    out = []
    for c in Rc:
        r = np.arange(c - 2, c + 3.0)
        gam = np.linalg.lstsq(np.c_[r, np.ones(5), 1 / r], V[c - 2:c + 3], rcond=None)[0][2]
        out.append(-24 * gam / (c * gap[c]))
    return Rc, np.array(out)


Rc, C = c_eff(E0 - E0[0])
Ct = None
if A.tension:
    t = np.load(A.tension[0]); assert (t["R"] == Rs).all()
    _, Ct = c_eff(t["V"][:, [int(np.argmin(abs(t["g"] - x))) for x in g]])
show = [10, 14, 18]
print(f"c_eff at R = {show}, V and gap at chi={A.chi}" + (f" | V at chi={A.tension[1]}" if A.tension else ""))
for i, x in enumerate(g):
    k = [list(Rc).index(r) for r in show]
    print(f"g={x:.2f}  " + "  ".join(f"{v:6.3f}" for v in C[k, i]) + (("  |  " + "  ".join(f"{v:6.3f}" for v in Ct[k, i])) if A.tension else ""))
np.savez(A.png.replace(".png", ".npz"), g=g, R=Rc, c_eff=C, chi=A.chi, **(dict(c_eff_tension=Ct) if A.tension else {}))

INK, INK2, GRID = "#222222", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
ramp = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#8dbcf5", "#1b64be", "#0b2f66"])
fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
top = max(1.5, 1.08 * max(C.max(), Ct.max() if Ct is not None else 0))
norm = matplotlib.colors.BoundaryNorm(np.arange(Rc[0] - 0.5, Rc[-1] + 1), ramp.N)
for k, r in enumerate(Rc):
    a.plot(g, C[k], "-o", ms=3, lw=1.4, color=ramp(norm(r)))
a.axvline(0.91, color=INK2, lw=0.9, ls=":"); a.text(0.915, top * 0.96, "thesis g ≈ 0.91", fontsize=8, color=INK2, va="top")
a.text(1.21, 1.015, "rough: c = 1", fontsize=8, color=INK2, ha="right"); a.text(0.65, 0.015, "smooth: 0", fontsize=8, color=INK2)
a.set_xlabel("g"); a.set_title("(a) against g, one line per R", loc="left", color=INK)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ramp), ax=a, pad=0.01, ticks=range(Rc[0], Rc[-1] + 1, 2))
cb.set_label("R (centre of the 5-string fit)"); cb.outline.set_visible(False)

sel = [i for i, x in enumerate(g) if x < 1.06]
last, order = -9, sorted(sel, key=lambda i: C[-1, i])
for i in sel:
    col = ramp(i / max(sel))
    b.plot(Rc, C[:, i], "-o", ms=3, lw=1.6, color=col)
    if Ct is not None:
        b.plot(Rc, Ct[:, i], "--", lw=1.1, color=col)
for i in order:
    y = max(C[-1, i], last + 0.058 * top / 1.5); last = y
    b.annotate(f"{g[i]:.2f}", (Rc[-1], C[-1, i]), xytext=(Rc[-1] + 0.7, y), fontsize=7.5, color=INK, va="center",
               arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.5, shrinkA=0, shrinkB=2))
b.text(Rc[-1] + 0.7, last + 0.07, "g", fontsize=8.5, color=INK, style="italic")
b.set_xlim(Rc[0] - 0.5, Rc[-1] + 2); b.set_xticks(range(Rc[0], Rc[-1] + 1, 2)); b.set_xlabel("R (centre of the 5-string fit)")
b.set_title("(b) against R, one line per g" + (f"  (dashed: V at χ={A.tension[1]})" if A.tension else ""), loc="left", color=INK)
for ax in (a, b):
    ax.axhline(1, color=INK2, lw=0.9, ls="--"); ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(min(-0.05, C.min() * 1.05), top); ax.set_ylabel("c_eff = −24 γ / (R ΔE)")
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.suptitle(f"Z2 string, Lüscher term over gap: N=6, L=30, χ={A.chi}", fontsize=10, color=INK2)
fig.savefig(A.png, dpi=160); print(A.png)
