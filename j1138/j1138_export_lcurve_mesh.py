"""
Export the lcurve mesh of the published ATLAS J1138-5139 g-band fit
(ATLASJ1138-5139/g.mod, Chickles et al. 2025) to j1138_lcurve_mesh.npz,
in the same layout as ../j1013_lcurve_mesh.npz.

Uses Kevin Burdge's lcurve_gpu (CuPy port of Tom Marsh's C++ lcurve), copied
read-only from hypernova:/data/ZTFJ1539/New_LCURVE/lcurve-gpu into
./lcurve-gpu, run locally on oreo's RTX 5070. The grids are built exactly as
lcurve_gpu.lightcurve.light_curve_comp builds them (same calls, same order),
so the per-face position / normal / area / flux / eclipse windows are the
ones that produce lcurve_gpu's light curve.

Also writes the lcurve_gpu light curve at the C++ reference times
(cpp_ref/v_full.out) to j1138_lcurve_gpu_lc.npz for the honesty test.

The model's polynomial trend (slope/quad/cube, a per-night normalisation
over the g.dat time range) is switched off for the periodic model: we use
cpp_ref/v_full.mod, which is g.mod with slope = quad = cube = 0.

Run:  ~/miniforge3-fresh/envs/wd-periodicity/bin/python j1138_export_lcurve_mesh.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lcurve-gpu", "src"))

import cupy as cp  # noqa: E402
from lcurve_gpu import Model, Data, roche  # noqa: E402
from lcurve_gpu import grid as grid_mod  # noqa: E402
from lcurve_gpu.lightcurve import light_curve_comp  # noqa: E402

MOD = os.path.join(HERE, "cpp_ref", "v_full.mod")
CPP_REF = os.path.join(HERE, "cpp_ref", "v_full.out")
OUT_NPZ = os.path.join(HERE, "j1138_lcurve_mesh.npz")
OUT_LC = os.path.join(HERE, "j1138_lcurve_gpu_lc.npz")


def g2np(g, pre, out):
    out[f"{pre}_n"] = np.int64(g.n)
    for k in ("posn", "dirn", "area", "gravity", "flux", "n_ecl", "ecl_in", "ecl_out"):
        out[f"{pre}_{k}"] = cp.asnumpy(getattr(g, k))


def main():
    mdl = Model(MOD)
    r1, r2 = mdl.get_r1r2()
    rl2 = 1.0 - roche.xl12(mdl.q.value, mdl.spin2.value)
    if r2 < 0:
        r2 = rl2
    assert mdl.nlat1f == mdl.nlat1c and mdl.nlat2f == mdl.nlat2c, \
        "fine/coarse grids differ; exporter assumes one grid per star"

    star1 = grid_mod.set_star_grid(mdl, "primary", True)
    star2 = grid_mod.set_star_grid(mdl, "secondary", True)
    grid_mod.set_star_continuum(mdl, star1, star2)
    out = {}
    g2np(star1, "star1", out)
    g2np(star2, "star2", out)

    rdisc2 = float("nan")
    if mdl.add_disc:
        disc, rdisc2 = grid_mod.set_disc_grid(mdl)
        edge = grid_mod.set_disc_edge(mdl)
        grid_mod.set_disc_continuum(rdisc2, mdl.temp_disc.value, mdl.texp_disc.value,
                                    mdl.wavelength, disc)
        grid_mod.set_edge_continuum(mdl.temp_edge.value, r2, abs(mdl.t2.value),
                                    mdl.absorb_edge.value, mdl.wavelength, edge)
        g2np(disc, "disc", out)
        g2np(edge, "edge", out)
    if mdl.add_spot:
        spot = grid_mod.set_bright_spot_grid(mdl)
        g2np(spot, "spot", out)

    sc = {
        "q": mdl.q.value, "iangle": mdl.iangle.value, "t1": mdl.t1.value, "t2": mdl.t2.value,
        "r1": r1, "r2": r2, "temp_disc": mdl.temp_disc.value, "texp_disc": mdl.texp_disc.value,
        "rdisc_outer": rdisc2, "radius_spot": mdl.radius_spot.value,
        "angle_spot": mdl.angle_spot.value, "temp_spot": mdl.temp_spot.value,
        "wavelength_nm": mdl.wavelength, "period_d": mdl.period.value, "t0": mdl.t0.value,
        "velocity_scale": mdl.velocity_scale.value, "beam_factor1": mdl.beam_factor1.value,
        "beam_factor2": mdl.beam_factor2.value, "gravity_dark1": mdl.gravity_dark1.value,
        "gravity_dark2": mdl.gravity_dark2.value, "absorb": mdl.absorb.value,
        "mucrit1": mdl.mucrit1, "mucrit2": mdl.mucrit2,
        "lin_limb_disc": mdl.lin_limb_disc.value, "quad_limb_disc": mdl.quad_limb_disc.value,
        "spin1": mdl.spin1.value, "spin2": mdl.spin2.value, "third": mdl.third.value,
    }
    for k, v in sc.items():
        out[f"scalar_{k}"] = np.float64(v)
    out["scalar_limb1"] = np.str_(mdl.limb1)
    out["scalar_limb2"] = np.str_(mdl.limb2)
    out["ldc1"] = np.array([mdl.ldc1_1.value, mdl.ldc1_2.value, mdl.ldc1_3.value, mdl.ldc1_4.value])
    out["ldc2"] = np.array([mdl.ldc2_1.value, mdl.ldc2_2.value, mdl.ldc2_3.value, mdl.ldc2_4.value])
    np.savez_compressed(OUT_NPZ, **out)
    print(f"wrote {OUT_NPZ}: star1 {star1.n}, star2 {star2.n}, "
          f"disc {out.get('disc_n', 0)}, edge {out.get('edge_n', 0)}, spot {out.get('spot_n', 0)}")
    print(f"  r1={r1:.4f} r2={r2:.4f} (RL2={rl2:.4f}) rdisc_outer={rdisc2:.4f} i={mdl.iangle.value:.3f}")

    # lcurve_gpu light curve at the C++ reference times (unit weights, no scaling)
    ref = np.loadtxt(CPP_REF)
    tmp = os.path.join(HERE, "cpp_ref", "_times.dat")
    np.savetxt(tmp, np.column_stack([ref[:, 0], np.zeros(len(ref)), np.ones(len(ref)),
                                     np.ones(len(ref)), np.ones(len(ref)), np.ones(len(ref))]),
               fmt=["%.12f", "%g", "%g", "%g", "%g", "%d"])
    calc, chisq, wd, sfac, wnok = light_curve_comp(mdl, Data(tmp), scale=False)
    phases = (ref[:, 0] - mdl.t0.value) / mdl.period.value
    np.savez(OUT_LC, times=ref[:, 0], phases=phases, calc_gpu=calc, calc_cpp=ref[:, 2])
    rel = calc / np.median(calc) / (ref[:, 2] / np.median(ref[:, 2])) - 1
    print(f"lcurve_gpu vs C++ (shape, median-normalised): median |d| {np.median(abs(rel))*100:.3f}%, "
          f"max {np.max(abs(rel))*100:.3f}%")
    print(f"wrote {OUT_LC}")


if __name__ == "__main__":
    main()
