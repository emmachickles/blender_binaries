"""
Honesty test for the J1138 render mesh.

Re-integrates the exported lcurve mesh (j1138_lcurve_mesh.npz) face by face in
NumPy, with the same visibility, eclipse-window, Claret-4 limb-darkening and
earth-vector conventions as lcurve_gpu's flux kernel (the integrator functions
are imported unchanged from ../j1013_honesty_test.py), and compares against

  (a) lcurve_gpu's own light curve on the same grids (j1138_lcurve_gpu_lc.npz),
  (b) Tom Marsh's C++ lroche rendering of the same model (cpp_ref/v_full.out,
      run on ORCD), total and per component (stars / disc+rim / spot from the
      add_disc / add_spot toggles in cpp_ref/v_*.out).

g.mod has opaque = 0 and beam factors 0, so no opaque-disc or beaming term is
needed (the two places lcurve_gpu and C++ were known to differ for J1013).

Writes j1138_honesty_test.png and j1138_honesty.npz (phase, our components,
C++ total) -- the latter feeds the light-curve panel of the animation.
"""
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from j1013_honesty_test import component_flux_series  # noqa: E402

NPZ = os.path.join(HERE, "j1138_lcurve_mesh.npz")
GPU_LC = os.path.join(HERE, "j1138_lcurve_gpu_lc.npz")
CPP = {k: os.path.join(HERE, "cpp_ref", f"v_{k}.out") for k in ("full", "nodisc", "nospot", "stars")}
OUT_PNG = os.path.join(HERE, "j1138_honesty_test.png")
OUT_NPZ = os.path.join(HERE, "j1138_honesty.npz")


def integrate(d, phases):
    sini = math.sin(math.radians(float(d["scalar_iangle"])))
    cosi = math.cos(math.radians(float(d["scalar_iangle"])))
    F = {}
    for s, ldc in (("star1", d["ldc1"]), ("star2", d["ldc2"])):
        F[s] = component_flux_series(
            phases, d[f"{s}_posn"], d[f"{s}_dirn"], d[f"{s}_flux"], d[f"{s}_n_ecl"],
            d[f"{s}_ecl_in"], d[f"{s}_ecl_out"], sini, cosi, ldc=ldc, ldc_claret=True,
            mucrit=float(d[f"scalar_mucrit{s[-1]}"]), has_beam=False)
    ld = (float(d["scalar_lin_limb_disc"]), float(d["scalar_quad_limb_disc"]), 0, 0)
    for s in ("disc", "edge"):
        F[s] = component_flux_series(
            phases, d[f"{s}_posn"], d[f"{s}_dirn"], d[f"{s}_flux"], d[f"{s}_n_ecl"],
            d[f"{s}_ecl_in"], d[f"{s}_ecl_out"], sini, cosi, ldc=ld, ldc_claret=False)
    F["spot"] = component_flux_series(
        phases, d["spot_posn"], d["spot_dirn"], d["spot_flux"], d["spot_n_ecl"],
        d["spot_ecl_in"], d["spot_ecl_out"], sini, cosi, ldc=(0, 0, 0, 0), ldc_claret=False)
    F["total"] = sum(F[k] for k in ("star1", "star2", "disc", "edge", "spot")) + float(d["scalar_third"])
    return F


def main():
    d = np.load(NPZ, allow_pickle=True)
    g = np.load(GPU_LC)
    phases = g["phases"]
    F = integrate(d, phases)
    cpp = {k: np.loadtxt(v)[:, 2] for k, v in CPP.items()}

    # (a) vs lcurve_gpu: same units, no free scale
    r_gpu = F["total"] / g["calc_gpu"] - 1
    # (b) vs C++: one overall flux scale (lroche's absolute units differ)
    s = np.median(cpp["full"] / F["total"])
    r_cpp = s * F["total"] / cpp["full"] - 1
    comp_cpp = {"stars": cpp["stars"], "disc+rim": cpp["full"] - cpp["nodisc"],
                "spot": cpp["full"] - cpp["nospot"]}
    comp_ours = {"stars": s * (F["star1"] + F["star2"]), "disc+rim": s * (F["disc"] + F["edge"]),
                 "spot": s * F["spot"]}
    lines = []
    lines.append(f"ours vs lcurve_gpu : median |d| {np.median(abs(r_gpu))*100:.4f}%  max {np.max(abs(r_gpu))*100:.4f}%")
    lines.append(f"ours vs C++ lroche : median |d| {np.median(abs(r_cpp))*100:.3f}%  max {np.max(abs(r_cpp))*100:.3f}%  (1 free scale)")
    for k in comp_cpp:
        dd = (comp_ours[k] - comp_cpp[k]) / cpp["full"]
        lines.append(f"  {k:9s} share of total: ours {np.median(comp_ours[k]/cpp['full'])*100:6.3f}%  "
                     f"C++ {np.median(comp_cpp[k]/cpp['full'])*100:6.3f}%  max |diff| {np.max(abs(dd))*100:.3f}% of total")
    print("\n".join(lines))
    open(os.path.join(HERE, "j1138_honesty_summary.txt"), "w").write("\n".join(lines) + "\n")

    np.savez(OUT_NPZ, phases=phases, cpp_full=cpp["full"], scale_to_cpp=s,
             **{f"ours_{k}": v for k, v in F.items()})

    plt.rcParams.update({"figure.facecolor": "#02030a", "axes.facecolor": "#02030a",
                         "axes.edgecolor": "0.6", "axes.labelcolor": "white", "text.color": "white",
                         "xtick.color": "0.7", "ytick.color": "0.7", "font.size": 12})
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1.3], hspace=0.07))
    n = cpp["full"].max()
    ax.plot(phases, cpp["full"] / n, "-", c="#ffb43a", lw=3, label="C++ lroche (g.mod)")
    ax.plot(phases, g["calc_gpu"] * s / n, "-", c="#9be6ff", lw=1.6, label="lcurve_gpu")
    ax.plot(phases, F["total"] * s / n, "--", c="#ff5b8a", lw=1.4, label="our re-integration of the render mesh")
    for k, c in (("stars", "#6fa0f0"), ("disc+rim", "#e88c47")):
        ax.plot(phases, comp_cpp[k] / n, ":", c=c, lw=1.6, label=f"C++ {k}")
        ax.plot(phases, comp_ours[k] / n, "-", c=c, lw=0.8, alpha=0.7)
    ax.set_ylabel("flux / max")
    ax.legend(fontsize=9, frameon=False, loc="center right")
    ax.set_title("J1138 honesty test: the rendered mesh reproduces the lcurve model\n" + lines[1], fontsize=12)
    ax2.plot(phases, r_cpp * 100, c="#ffb43a", lw=1.2, label="ours vs C++")
    ax2.plot(phases, r_gpu * 100, c="#9be6ff", lw=1.2, label="ours vs lcurve_gpu")
    ax2.axhline(0, c="0.4", lw=0.6)
    ax2.set_ylabel("residual [%]"); ax2.set_xlabel("orbital phase")
    ax2.legend(fontsize=9, frameon=False)
    fig.savefig(OUT_PNG, dpi=130, bbox_inches="tight")
    print("saved", OUT_PNG)


if __name__ == "__main__":
    main()
