"""Central charge from the entanglement entropy, and the prefactor of the logarithmic string width
(thesis eq. 3.40, w^2 = w0^2 log(R/R_UV)), with error bars.

    python analyze_z2_cc_width.py FIG_DIR [RMAX] [CHI_LABEL] [--chi-ref FIG_DIR_LOWER_CHI ...]

FIG_DIR holds string_tension_R0-RMAX.npz and entropy_width_R0-RMAX.npz (written by
plot_z2_tension_partial.py and plot_z2_entropy_width_partial.py).

Fits
  Central charge, S(l) = c/6 log[(2R/pi) sin(pi l/R)] + s0  (open string, charges as boundaries; the MPS
  bond k cuts the string at l = k + 1 - cx0, cx0 = int(L/2 - R/2)):
    "mid-bond": S at the middle bond vs the chord length, over strings R = Rmin..Rmax (thesis: 15..20);
    "profile":  excess entropy S_qq(l) - S_vac(l) of one string R, cuts l = lcut..R-lcut.
  Luscher, V = sigma R + beta + gamma/R over R = Rmin..Rmax (thesis 7..21), v_L = -24 gamma / pi.
  Width, w^2 = w0^2 log R + const over R = Rmin..Rmax; effective string: w0^2 = v / (2 pi sigma), so
    v_w = 2 pi sigma w0^2 (sigma from the Luscher fit of the same window).

Errors (the data are deterministic: a fit's residual error only measures how well the form fits)
  1. fit window: every quantity is refitted over a set of windows (below); the band is [min, max]
     over the windows, the line is the central window.
  2. bond dimension: with --chi-ref DIR (same analysis at a lower chi), |X(chi) - X(chi_ref)| for the
     largest chi_ref given; added in quadrature to both sides of the window band. Not shown otherwise.
  3. finite cylinder N: not estimated (needs other N). The width plot marks where w^2(R = RMAX) is above
     half of the saturation value (N^2 + 2)/12 (flux spread evenly on the N = 6 cylinder): there the
     string cannot widen freely up to R = RMAX and the log fit is N-limited.
"""
import sys, os, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("fig_dir")
ap.add_argument("rmax", nargs="?", type=int, default=20)
ap.add_argument("chi_label", nargs="?", default="χ=256")
ap.add_argument("--chi-ref", nargs="*", default=[])
A = ap.parse_args()
L = 30

# central windows and the window sets for the error bands
RL0, RW0, RC0, PROF0 = (7, A.rmax), (7, A.rmax), (15, A.rmax), (A.rmax, 3)
WIN_LW = [(a, b) for a in range(4, 14) for b in range(A.rmax - 4, A.rmax + 1) if b - a >= 6]
WIN_C = [(a, b) for a in range(12, 17) for b in range(A.rmax - 2, A.rmax + 1) if b - a >= 3]
WIN_P = [(R, lc) for R in range(A.rmax - 4, A.rmax + 1) for lc in (2, 3, 4, 5)]


def chord(R, l):
    return np.log(2 * R / np.pi * np.sin(np.pi * l / R))


def fit(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def analyse(fig_dir, rmax):
    """all quantities for every window: dict name -> {window: array over g}"""
    t = np.load(f"{fig_dir}/string_tension_R0-{rmax}.npz")
    e = np.load(f"{fig_dir}/entropy_width_R0-{rmax}.npz")
    g, Rs, V, S, w2 = t["g"], t["R"], t["V"], e["S_bonds"], e["w2"]
    assert np.all(Rs == np.arange(rmax + 1)) and np.allclose(g, e["g"])
    ng, kmid = len(g), L // 2 - 1
    cx0 = {R: int(L / 2 - R / 2) for R in Rs}
    out = {k: {} for k in ("sigma", "gamma", "v_L", "w0sq", "v_w", "ratio", "c_mid", "c_prof")}
    for (a, b) in set(WIN_LW) | {RL0}:
        R = np.arange(a, b + 1)
        cl = fit(np.c_[R, np.ones(len(R)), 1.0 / R], V[R])                     # (3, ng)
        sig, gam = cl[0], cl[2]
        y = w2[R - 1]
        ok = np.all(np.isfinite(y), axis=0)
        w0 = np.full(ng, np.nan)
        w0[ok] = fit(np.c_[np.log(R), np.ones(len(R))], y[:, ok])[0]
        vL = -24 * gam / np.pi
        out["sigma"][(a, b)], out["gamma"][(a, b)], out["v_L"][(a, b)] = sig, gam, vL
        out["w0sq"][(a, b)], out["v_w"][(a, b)] = w0, 2 * np.pi * sig * w0
        out["ratio"][(a, b)] = 2 * np.pi * sig * w0 / vL
    for (a, b) in set(WIN_C) | {RC0}:
        R = np.arange(a, b + 1)
        x = np.array([chord(r, kmid + 1 - cx0[r]) for r in R])
        out["c_mid"][(a, b)] = fit(np.c_[x / 6, np.ones(len(R))], S[R, :, kmid])[0]
    for (R, lc) in set(WIN_P) | {PROF0}:
        l = np.arange(lc, R - lc + 1)
        k = l - 1 + cx0[R]
        out["c_prof"][(R, lc)] = fit(np.c_[chord(R, l) / 6, np.ones(len(l))], S[R][:, k].T - S[0][:, k].T)[0]
    return g, out, w2, S, cx0


g, Q, w2, S, cx0 = analyse(A.fig_dir, A.rmax)
CENTRAL = dict(sigma=RL0, gamma=RL0, v_L=RL0, w0sq=RW0, v_w=RW0, ratio=RW0, c_mid=RC0, c_prof=PROF0)
WINDOWS = dict(sigma=WIN_LW, gamma=WIN_LW, v_L=WIN_LW, w0sq=WIN_LW, v_w=WIN_LW, ratio=WIN_LW,
               c_mid=WIN_C, c_prof=WIN_P)

# chi error: from the analysis at the largest lower chi given
chi_err = {}
if A.chi_ref:
    ref = A.chi_ref[0]
    _, Qr, *_ = analyse(ref, A.rmax)
    for k in Q:
        chi_err[k] = np.abs(Q[k][CENTRAL[k]] - Qr[k][CENTRAL[k]])
    print(f"chi error from {ref}")

res = {}
for k in Q:
    c = Q[k][CENTRAL[k]]
    allw = np.array([Q[k][w] for w in WINDOWS[k]])
    with np.errstate(all="ignore"):
        lo = np.nanmin(allw, 0) - c
        hi = np.nanmax(allw, 0) - c
    ce = chi_err.get(k, np.zeros_like(c))
    res[k] = dict(c=c, lo=c - np.sqrt(lo**2 + ce**2), hi=c + np.sqrt(hi**2 + ce**2),
                  win_lo=c + lo, win_hi=c + hi, chi=ce)

N = 6
W2_SAT = (N**2 + 2) / 12                         # (2k^2+1)/6 for N = 2k: uniform flux on the cylinder
n_limited = w2[A.rmax - 1] > 0.5 * W2_SAT

np.savez(f"{A.fig_dir}/cc_width_R0-{A.rmax}.npz", g=g, w2_sat=W2_SAT, n_limited=n_limited,
         chi_ref=np.array(A.chi_ref[:1]),
         **{f"{k}_{f}": res[k][f] for k in res for f in res[k]},
         **{f"windows_{k}": np.array(WINDOWS[k]) for k in WINDOWS},
         **{f"central_{k}": np.array(CENTRAL[k]) for k in CENTRAL})

print(" g    | c_mid            | c_prof           | v_L              | v_w              | v_w/v_L")
for x in (0.62, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
    i = int(np.argmin(np.abs(g - x)))
    row = [f"{g[i]:.2f}"]
    for k in ("c_mid", "c_prof", "v_L", "v_w", "ratio"):
        r = res[k]
        row.append(f"{r['c'][i]:6.3f} [{r['lo'][i]:5.2f},{r['hi'][i]:5.2f}]")
    print(" | ".join(row) + ("  N-limited" if n_limited[i] else ""))

# ---------------------------------------------------------------- figures
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2, C3 = "#1b64be", "#e8833a", "#2a9d6f"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
err_note = "bands: spread over fit windows" + (" ⊕ |χ − χ_ref|" if A.chi_ref else " (χ and N errors not included)")
note = f"N={N}, L={L}, {A.chi_label}, R = 0..{A.rmax}; {err_note}"


def band(ax, k, color, label, scale=1.0, ls="-"):
    r = res[k]
    ax.fill_between(g, scale * r["lo"], scale * r["hi"], color=color, alpha=0.18, lw=0)
    ax.plot(g, scale * r["c"], color=color, lw=1.8, ls=ls, label=label)


def shade_n(ax):
    m = n_limited & (g > 0.5)
    if m.any():
        ax.fill_between(g, 0, 1, where=m, transform=ax.get_xaxis_transform(), color="#999999",
                        alpha=0.12, lw=0, label=f"w²(R={A.rmax}) > half the N={N} saturation")


def win_txt(ws):
    a = sorted({w[0] for w in ws}); b = sorted({w[1] for w in ws})
    return f"{a[0]}–{a[-1]}", f"{b[0]}–{b[-1]}"


fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
ra, rb = win_txt(WIN_C)
band(a1, "c_mid", C1, f"middle bond vs chord, R = {RC0[0]}..{RC0[1]}  (band: Rmin {ra}, Rmax {rb})")
pr, pl = sorted({w[0] for w in WIN_P}), sorted({w[1] for w in WIN_P})
band(a1, "c_prof", C2, f"profile of R = {PROF0[0]}, l = {PROF0[1]}..R−{PROF0[1]}  "
                       f"(band: R {pr[0]}–{pr[-1]}, cut {pl[0]}–{pl[-1]})")
a1.axhline(1, color=INK2, lw=0.9, ls=":", label="c = 1 (free boson)")
a1.set_xlim(0.5, 1.4); a1.set_ylim(-0.2, 2.0)
a1.set_xlabel("g"); a1.set_ylabel("central charge c")
a1.set_title("(a) central charge from S = c/6 log[(2R/π) sin(πl/R)] + s0", loc="left")
a1.legend(frameon=False, fontsize=7.5, loc="upper right")
# (b): c vs g zoomed on the plateau
band(a2, "c_mid", C1, "middle bond")
band(a2, "c_prof", C2, "profile")
a2.axhline(1, color=INK2, lw=0.9, ls=":")
a2.set_xlim(0.62, 0.98); a2.set_ylim(0.6, 1.5)
a2.set_xlabel("g"); a2.set_ylabel("central charge c")
a2.set_title("(b) zoom on the rough region", loc="left")
a2.legend(frameon=False, fontsize=8, loc="lower center")
for ax in (a1, a2):
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.suptitle(f"Z2 central charge — {note}", fontsize=8.5, color=INK2)
fig.tight_layout(); fig.savefig(f"{A.fig_dir}/central_charge_R0-{A.rmax}.png", dpi=170)
print(f"{A.fig_dir}/central_charge_R0-{A.rmax}.png")

ra, rb = win_txt(WIN_LW)
fig, (b1, b2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
band(b1, "w0sq", C1, rf"fit $w_0^2$, $w^2 = w_0^2\log(R/R_{{UV}})$, R = {RW0[0]}..{RW0[1]}")
sig, vL = res["sigma"]["c"], res["v_L"]["c"]
b1.plot(g, vL / (2 * np.pi * sig), color=C2, lw=1.6, label=r"$v_L/(2\pi\sigma)$, $v_L = -24\gamma/\pi$ (Lüscher)")
b1.plot(g, 1 / (2 * np.pi * sig), color=C3, lw=1.4, ls="--", label=r"$1/(2\pi\sigma)$ (v = 1)")
shade_n(b1)
b1.set_xlim(0.55, 1.4); b1.set_ylim(0, 1.0)
b1.set_xlabel("g"); b1.set_ylabel(r"$w_0^2$")
b1.set_title(f"(a) prefactor of the log width (band: Rmin {ra}, Rmax {rb})", loc="left")
b1.legend(frameon=False, fontsize=7.5)
band(b2, "v_L", C2, rf"$v_L = -24\gamma/\pi$ (Lüscher, R = {RL0[0]}..{RL0[1]})")
band(b2, "v_w", C1, rf"$v_w = 2\pi\sigma w_0^2$ (width, R = {RW0[0]}..{RW0[1]})")
b2.axhline(2, color=INK2, lw=0.9, ls=":", label="v = 2 (gap at g = 0.80, χ=64; thesis γ = −π/12)")
shade_n(b2)
b2.set_xlim(0.55, 1.4); b2.set_ylim(0, 4)
b2.set_xlabel("g"); b2.set_ylabel("speed of sound v")
b2.set_title(f"(b) speed of sound (band: Rmin {ra}, Rmax {rb})", loc="left")
b2.legend(frameon=False, fontsize=7.5, loc="upper right")
for ax in (b1, b2):
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.suptitle(f"Z2 string width prefactor — {note}", fontsize=8.5, color=INK2)
fig.tight_layout(); fig.savefig(f"{A.fig_dir}/width_prefactor_R0-{A.rmax}.png", dpi=170)
print(f"{A.fig_dir}/width_prefactor_R0-{A.rmax}.png")
