"""
Finite-size scaling of the global fidelity susceptibility (GFS) of the Z2 vacuum, at fixed shape L = 5N.

X_F(g) = [2 - F(g, g+dg) - F(g, g-dg)] / dg^2, with F = |<psi(g)|psi(g')>| stored by exec_z2_statics_grid.py --save-obs
("overlap", between g and the previous, larger, g). Thesis: X_F(g_c) ~ a N^d + b N^(2/nu), so with d = 2
  peak height / (L N) ~ N^(2/nu - 2),   peak position g*(N) = g_c + A N^(-1/nu).
Run: exec_z2_statics_grid.py --N N --L 5N --R 0 --gmin 0.54 --gmax 0.66 --ng 49 ... --tag-suffix _sec_p1_fast_gfs
Usage: python analyze_z2_gfs_fss.py [--sizes 4:128 5:128 6:256 7:256]
"""
import argparse
import glob
import os

import numpy as np

GRID = os.path.expanduser("~/Desktop/projects/1_Z2/results/data/z2_statics_grid")
GC, NU = 0.573, 0.62997  # g_c used in the thesis; nu of the 3D Ising class


def gfs(folder, R=0):
    """g (interior points, ascending) and X_F from the stored overlaps."""
    ov = {}
    for f in glob.glob(f"{folder}/obs_col_*_g_*.npz"):
        with np.load(f, allow_pickle=True) as d:
            if int(d["R"]) == R:
                ov[round(float(f.rsplit("_g_", 1)[1][:-4]), 6)] = float(d["overlap"])
    g = np.array(sorted(ov))
    if len(g) < 3:
        return np.array([]), np.array([])
    dg = np.diff(g)
    F = np.array([ov[x] for x in g])  # F[i] = overlap(g[i], g[i+1]); the largest g has none (nan)
    ok = np.isclose(dg[1:], dg[:-1], rtol=1e-3) & np.isfinite(F[:-2]) & np.isfinite(F[1:-1])
    return g[1:-1][ok], ((2 - F[1:-1] - F[:-2]) / dg[1:] ** 2)[ok]


def peak(g, X, half=3):
    """parabola through the 2*half+1 points around the maximum: position, height; None if the maximum is at the border."""
    i = int(np.argmax(X))
    if i < half or i > len(g) - half - 1:
        return None
    s = slice(i - half, i + half + 1)
    c = np.polyfit(g[s] - g[i], X[s], 2)
    x = -c[1] / (2 * c[0])
    return g[i] + x, np.polyval(c, x)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", default=["4:128", "5:128", "6:256", "7:256"], help="N:chi")
    a = p.parse_args()
    out = []
    for s in a.sizes:
        N, chi = map(int, s.split(":"))
        d = f"{GRID}/z2_statics_pbc_N_{N}_L_{5*N}_chi_{chi}_y0_0_on_axis_g_0.54-0.66_ng_49_sec_p1_fast_gfs"
        g, X = gfs(d)
        if len(g) < 7:
            print(f"N={N}: {len(g)} points only")
            continue
        pk = [peak(g, X, h) for h in (2, 3, 4)]
        if None in pk:
            print(f"N={N}: {len(g)} points, maximum at the border of the points available")
            continue
        out.append((N, pk[1][0], pk[1][1]))
        print(f"N={N} L={5*N} chi={chi}: g*={pk[1][0]:.5f} (fit window: {pk[0][0]:.5f}..{pk[2][0]:.5f})  "
              f"X={pk[1][1]:.2f}  X/(LN)={pk[1][1]/(5*N*N):.4f}")
    if len(out) > 1:
        N, gs, X = np.array(out).T
        print("\nlocal exponent 2/nu from pairs (3D Ising 2/nu = %.3f):" % (2 / NU))
        for i in range(len(N) - 1):
            print(f"  N={N[i]:.0f},{N[i+1]:.0f}: {np.log(X[i+1]/X[i])/np.log(N[i+1]/N[i]):.3f}")
        print("g_c from pairs, g* = g_c + A N^(-1/nu) with nu = %.3f fixed (thesis g_c = %.3f):" % (NU, GC))
        x = N ** (-1 / NU)
        for i in range(len(N) - 1):
            A = (gs[i] - gs[i + 1]) / (x[i] - x[i + 1])
            print(f"  N={N[i]:.0f},{N[i+1]:.0f}: g_c={gs[i] - A*x[i]:.5f}  A={A:.3f}")
