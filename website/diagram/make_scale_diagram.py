"""J1013 'system to scale' diagram for the website, light and dark, transparent background.
Geometry from the lcurve mesh scalars (q, disc radius) and the Roche potential; Roche-lobe and stream
functions follow ../../j1013_geometry_diagram.py. Hot-spot arc = the rim azimuths used in the render (SPOT_RIM)."""
import math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "j1013_lcurve_mesh.npz"), allow_pickle=True)
q = float(d["scalar_q"]); R = float(np.hypot(d["edge_posn"][:, 0], d["edge_posn"][:, 1]).mean())
mu2 = q / (1 + q); mu1 = 1 - mu2


def phi(x, y):
    return -(mu1 / np.hypot(x, y) + mu2 / np.hypot(x - 1, y) + 0.5 * ((x - mu2) ** 2 + y * y))


def find_L1():
    lo, hi = 0.01, 0.99
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if mu1 / m**2 - mu2 / (1 - m)**2 - (m - mu2) > 0: lo = m
        else: hi = m
    return 0.5 * (lo + hi)


L1 = find_L1(); pL = phi(L1, 0.0)
lobe = []
for t in np.linspace(0, 2 * np.pi, 721):
    dx, dy = math.cos(t), math.sin(t); lo, hi = 1e-4, (1 - L1)
    if phi(1 + hi * dx, hi * dy) < pL: hi = 0.6
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if phi(1 + m * dx, m * dy) < pL: lo = m
        else: hi = m
    lobe.append((1 + lo * dx, lo * dy))
lobe = np.array(lobe)


def stream(dt=0.0003):
    def acc(x, y, vx, vy):
        r1 = math.hypot(x, y); r2 = math.hypot(x - 1, y)
        return (-mu1 * x / r1**3 - mu2 * (x - 1) / r2**3 + (x - mu2) + 2 * vy,
                -mu1 * y / r1**3 - mu2 * y / r2**3 + y - 2 * vx)
    x, y, vx, vy = L1 - 0.001, 0.0, -0.05, 0.0; pts = [(x, y)]
    for _ in range(20000):
        ax, ay = acc(x, y, vx, vy); vxh, vyh = vx + 0.5 * dt * ax, vy + 0.5 * dt * ay
        x += dt * vxh; y += dt * vyh
        ax, ay = acc(x, y, vxh, vyh); vx, vy = vxh + 0.5 * dt * ax, vyh + 0.5 * dt * ay
        pts.append((x, y))
        if math.hypot(x, y) < R: break
    return np.array(pts)


st = stream()
# hot-spot arc: same rule as build_spot_rim (line elements brighter than half of peak, projected onto the rim)
p = d["spot_posn"].astype(float); f = d["spot_flux"].astype(float); p, f = p[0::2], f[0::2] + f[1::2]
k = int(np.argmax(f)); lo = hi = k
while lo > 0 and f[lo - 1] >= 0.5 * f[k]: lo -= 1
while hi < len(f) - 1 and f[hi + 1] >= 0.5 * f[k]: hi += 1
az = np.arctan2(p[lo:hi + 1, 1], p[lo:hi + 1, 0]); th = np.linspace(az.min(), az.max(), 80)

TH = {"light": dict(fg="#1a1c1f", mut="#6b7075", donor="#8fbdf5", donor_e="#1f5fc4", disc="#f2c39b", disc_e="#b4551a",
                    stream="#d08a00", spot="#c0239f", dl="#1f5fc4", sl="#a86a00"),
      "dark": dict(fg="#f0f1f2", mut="#8b9096", donor="#5f95e6", donor_e="#9cc4ff", disc="#d99a6a", disc_e="#f0a468",
                   stream="#ffc23a", spot="#ff6fe0", dl="#9cc4ff", sl="#ffc23a")}
for name, c in TH.items():
    fig = plt.figure(figsize=(8.2, 4.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-0.66, 1.36); ax.set_ylim(-0.66, 0.56)
    ax.add_patch(Circle((0, 0), R, fc=c["disc"], ec=c["disc_e"], lw=1.6))
    ax.fill(lobe[:, 0], lobe[:, 1], fc=c["donor"], ec=c["donor_e"], lw=1.6)
    ax.plot(st[:, 0], st[:, 1], color=c["stream"], lw=3.2, solid_capstyle="round")
    ax.plot(1.012 * R * np.cos(th), 1.012 * R * np.sin(th), color=c["spot"], lw=4.5, solid_capstyle="butt")
    ink = "#1a1c1f" if name == "light" else "#1c0f05"     # text and marks that sit on the disc
    ax.plot(0, 0, "o", ms=4.5, mfc=ink, mec=ink)
    ax.plot(mu2, 0, "+", ms=11, mew=1.8, color=ink)
    kw = dict(fontsize=21, fontweight="bold", ha="center", va="center")
    ax.text(1.02, 0.0, "Donor star", color="#0b2a5c" if name == "light" else "#06162f", **dict(kw, fontsize=18))
    ax.text(-0.12, 0.25, "Accretion disc", color="#6e2f08" if name == "light" else "#3a1a05", **kw)
    kw2 = dict(fontsize=17, ha="center", va="center", color=ink)
    ax.annotate("White dwarf\n(too small to draw)", (0, 0), (-0.2, -0.2), arrowprops=dict(arrowstyle="-", color=ink, lw=1, shrinkB=4), **kw2)
    ax.annotate("Centre of mass", (mu2, 0), (0.16, -0.36), arrowprops=dict(arrowstyle="-", color=ink, lw=1, shrinkB=7), **kw2)
    i = len(st) // 2
    ax.annotate("Gas stream", st[i], (0.80, 0.36), color=c["sl"], fontsize=19, fontweight="bold", ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=c["sl"], lw=1.2, shrinkB=3))
    ax.annotate("Hot spot", (1.03 * R * math.cos(th[20]), 1.03 * R * math.sin(th[20])), (0.80, -0.38), color=c["spot"], fontsize=19,
                fontweight="bold", ha="center", va="center", arrowprops=dict(arrowstyle="-", color=c["spot"], lw=1.2, shrinkB=3))
    ax.plot([0, 1], [-0.585, -0.585], color=c["fg"], lw=2); 
    for x in (0, 1): ax.plot([x, x], [-0.605, -0.565], color=c["fg"], lw=2)
    ax.text(0.5, -0.632, "separation of the two stars", color=c["fg"], fontsize=17, ha="center", va="center")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"scale_{name}.png")
    fig.savefig(out, dpi=200, transparent=True); plt.close(fig); print(out)
print(f"q={q:.4f} R_disc={R:.4f} L1={L1:.4f} mu2={mu2:.4f} stream end r={math.hypot(*st[-1]):.4f} az={math.degrees(math.atan2(st[-1][1], st[-1][0])):.1f} spot az {math.degrees(az.min()):.1f}..{math.degrees(az.max()):.1f}")
