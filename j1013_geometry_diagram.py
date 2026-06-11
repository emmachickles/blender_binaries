"""
J1013: top-down schematic of the binary geometry in lcurve units (a = 1).
Draws the donor's Roche-lobe boundary, the disk, M1, M2, L1, the stream
trajectory, and a scale bar — purely for sanity-checking the rendered
Blender scene against the fit values.

Output: j1013_geometry_diagram.png
"""

import math
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrow
from matplotlib.lines import Line2D

MOD_FILE = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good/good.mod"
OUT_PATH = "/home/echickle/projects/blender_astro/j1013_geometry_diagram.png"


def read_mod(path, names):
    with open(path) as f:
        lines = f.readlines()
    out = {}
    for nm in names:
        pat = re.compile(rf'^{re.escape(nm)}\s*=\s*([^\s]+)')
        for ln in lines:
            m = pat.match(ln)
            if m:
                out[nm] = float(m.group(1))
                break
    return out


# ---------------------------- physics ----------------------------

def roche_phi(x, y, q):
    """Standard synodic Roche potential — origin at M1, M2 at (1,0), CoM at (μ2,0)."""
    mu2 = q / (1 + q)
    mu1 = 1 - mu2
    r1 = np.sqrt(x*x + y*y)
    r2 = np.sqrt((x - 1)**2 + y*y)
    return -(mu1 / r1 + mu2 / r2 + 0.5 * ((x - mu2)**2 + y*y))


def find_L1(q):
    mu2 = q / (1 + q); mu1 = 1 - mu2
    def grad(x):
        return mu1 / x**2 - mu2 / (1 - x)**2 - (x - mu2)
    lo, hi = 0.01, 0.99
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if grad(mid) > 0: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def roche_lobe_boundary(q, n=400):
    """Sample the donor's Roche lobe in the orbital plane (z=0)."""
    L1 = find_L1(q)
    phi_L1 = roche_phi(L1, 0.0, q)
    pts = []
    for k in range(n):
        theta = 2 * math.pi * k / n
        dx, dy = math.cos(theta), math.sin(theta)
        # Step out from M2 until phi crosses phi_L1.
        r_cap = (1 - L1) * (1 - 1e-5) if dx < -1e-6 else 0.5
        r_in, r_out = 1e-4, None
        r = r_in + 0.002
        while r < r_cap:
            ph = roche_phi(1 + r*dx, r*dy, q)
            if ph >= phi_L1:
                r_out = r; break
            r_in = r; r += 0.002
        if r_out is None:
            r = r_cap
        else:
            lo_, hi_ = r_in, r_out
            for _ in range(50):
                mid = 0.5*(lo_+hi_)
                if roche_phi(1+mid*dx, mid*dy, q) < phi_L1: lo_ = mid
                else: hi_ = mid
            r = 0.5*(lo_+hi_)
        pts.append((1 + r*dx, r*dy))
    return np.array(pts), L1


def ballistic_stream(q, L1, n_steps=4000, dt=0.0003, r_disk_outer=None):
    """L1 → disk ballistic stream (corotating frame, Coriolis)."""
    mu2 = q / (1 + q); mu1 = 1 - mu2
    omega = 1.0
    def accel(x, y, vx, vy):
        r1 = math.sqrt(x*x + y*y); r2 = math.sqrt((x-1)**2 + y*y)
        if r1 < 1e-10 or r2 < 1e-10: return 0, 0
        ax = -mu1*x/r1**3 - mu2*(x-1)/r2**3 + (1+q)*x - q/(1+q)
        ay = -mu1*y/r1**3 - mu2*y/r2**3 + (1+q)*y
        ax += 2*omega*vy; ay -= 2*omega*vx
        return ax, ay
    x, y, vx, vy = L1 - 0.001, 0.0, -0.05, 0.0
    pts = [(x, y)]
    for _ in range(n_steps):
        ax, ay = accel(x, y, vx, vy)
        vxh = vx + 0.5*dt*ax; vyh = vy + 0.5*dt*ay
        x += dt*vxh; y += dt*vyh
        ax2, ay2 = accel(x, y, vxh, vyh)
        vx = vxh + 0.5*dt*ax2; vy = vyh + 0.5*dt*ay2
        pts.append((x, y))
        r = math.sqrt(x*x + y*y)
        if r_disk_outer and r < r_disk_outer: break
        if r < 0.01: break
    return np.array(pts)


# ---------------------------- plot ----------------------------

P = read_mod(MOD_FILE, ['q', 'r1', 'radius_spot', 'rdisc1', 'rdisc2',
                         'height_disc', 'beta_disc'])
q = P['q']
r1 = P['r1']
r_disk_inner = r1 if P['rdisc1'] < 0 else P['rdisc1']
r_disk_outer = P['radius_spot'] if P['rdisc2'] < 0 else P['rdisc2']

donor_pts, L1 = roche_lobe_boundary(q)
stream_pts = ballistic_stream(q, L1, r_disk_outer=r_disk_outer)
mu2 = q / (1 + q); com_x = mu2
tidal_trunc = 0.60 / math.sqrt(1 + q)

plt.rcParams.update({
    'figure.facecolor': '#02030a', 'axes.facecolor': '#02030a',
    'axes.edgecolor': '0.6', 'axes.labelcolor': 'white',
    'text.color': 'white', 'xtick.color': '0.7', 'ytick.color': '0.7',
    'font.size': 11, 'savefig.facecolor': '#02030a',
})
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_aspect('equal')
ax.set_xlim(-0.7, 1.5)
ax.set_ylim(-0.7, 0.7)
ax.set_xlabel('x  /  binary separation a')
ax.set_ylabel('y  /  binary separation a')
ax.grid(True, color='0.18', linestyle='-', linewidth=0.5)

# Tidal truncation reference circle around M1
tidal_circle = Circle((0, 0), tidal_trunc, fill=False, edgecolor='#ff6699',
                       linestyle=':', linewidth=1.0, alpha=0.7,
                       label=f'tidal-trunc max r={tidal_trunc:.3f} a')
ax.add_patch(tidal_circle)

# Disk
disk = Circle((0, 0), r_disk_outer, fill=True, facecolor='#ffb43a',
               edgecolor='#ff9020', alpha=0.55, linewidth=1.5,
               label=f'accretion disk  r={r_disk_outer:.3f} a')
ax.add_patch(disk)
ax.add_patch(Circle((0, 0), r_disk_inner, fill=True,
                     facecolor='#02030a', edgecolor='#ffd070',
                     linewidth=0.6, alpha=1.0))

# Donor Roche lobe (filled)
ax.fill(donor_pts[:, 0], donor_pts[:, 1], color='#34e0ff', alpha=0.55,
        edgecolor='#9be6ff', linewidth=1.5,
        label='donor Roche lobe')

# Mass-transfer stream
ax.plot(stream_pts[:, 0], stream_pts[:, 1], '-', color='#ffd070',
        linewidth=1.6, alpha=0.9, label='ballistic stream')

# Stars / point markers
ax.plot(0, 0, marker='*', markersize=14, color='white',
        markeredgecolor='black', label='M1 (accretor, point)')
ax.plot(1, 0, marker='*', markersize=14, color='#9be6ff',
        markeredgecolor='black', label='M2 (donor mass, point)')
ax.plot(L1, 0, marker='x', markersize=10, color='#ff6699',
        markeredgewidth=2.5, label=f'L1 at x={L1:.3f}')
ax.plot(com_x, 0, marker='+', markersize=12, color='lime',
        markeredgewidth=2.0, label=f'centre of mass (μ2={mu2:.3f})')

# Scale bar at lower right
bar_x_start = 1.0
bar_y = -0.6
bar_len = 0.5
ax.plot([bar_x_start, bar_x_start + bar_len], [bar_y, bar_y],
        color='white', linewidth=3, solid_capstyle='butt')
ax.text(bar_x_start + bar_len / 2, bar_y - 0.04,
        f'0.5 a', ha='center', va='top', color='white', fontsize=12)

# Annotations
ax.annotate(f'q = {q:.3f}\nr1 (true) = {r1:.5f} a  (sub-pixel)\n'
            f'r_disk = {r_disk_outer:.3f} a\n'
            f'L1 = {L1:.3f} a',
            xy=(-0.65, 0.55), ha='left', va='top',
            color='white', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#0a0a18',
                      edgecolor='0.3'))

ax.set_title('ATLAS J1013$-$4516  —  binary geometry to scale',
             color='white', fontsize=13, pad=12)
ax.legend(loc='lower left', fontsize=9, framealpha=0.8,
          facecolor='#0a0a18', edgecolor='0.3', labelcolor='white')

fig.tight_layout()
fig.savefig(OUT_PATH, dpi=140, facecolor='#02030a')
print(f"Saved {OUT_PATH}")
