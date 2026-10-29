"""
Export the lcurve mesh of an epoch-specific J1013 fit to an npz (same layout as ../j1013_lcurve_mesh.npz
and ../j1138/j1138_lcurve_mesh.npz), using Kevin Burdge's lcurve_gpu (../j1138/lcurve-gpu, unchanged).
The grids are built exactly as lcurve_gpu.lightcurve.light_curve_comp builds them.

Epochs (copies of the read-only source .mod files in ./mods):
  ucam : ATLASJ101342.5-451656.8/results/lcurve/good/good.mod      ULTRACAM g (473.2 nm)
  ls   : ATLASJ101342.5-451656.8/results/lightspeed/good/bin2.mod  Lightspeed g' (477 nm), the paper's fiducial
         (diskspot.mod in the same folder is bin2.mod with t1 = t2 = 500 K, i.e. the stars switched off to
          render the disc+spot component -> good_model_diskspot.dat; its geometry is identical to bin2.mod)

The trend polynomial (slope/quad/cube) does not touch the mesh; the honesty test applies it to the light curve.

Run: ~/miniforge3-fresh/envs/wd-periodicity/bin/python export_mesh.py ucam|ls|j1138_pub|j1138_adopt|j1138_opq
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "j1138", "lcurve-gpu", "src"))
import cupy as cp  # noqa: E402
from lcurve_gpu import Model, roche  # noqa: E402
from lcurve_gpu import grid as grid_mod  # noqa: E402

MODS = {"ucam": "mods/j1013_ucam.mod", "ls": "mods/j1013_ls.mod",
        # ATLAS J1138-5139, the three models of the O-C analysis (EphemerisRefit/work/refit, read-only), all on the
        # 6-night ULTRACAM g stack: published g.mod geometry (F1_opq0_v2.mod = g.mod with stack t0/P, no trend),
        # the adopted refit (out/F1_opq0_v2.fit) and the rejected opaque-disc refit (out/F2_opq1_v2.fit)
        "j1138_pub": "mods/j1138_pub.mod", "j1138_adopt": "mods/j1138_adopt.mod", "j1138_opq": "mods/j1138_opq.mod"}
# J1138 per-night fits with disc + spot free (base F1_opq0_v2; ORCD ~/j1138_timing/freespot, copied to j1138_orcd/freespot;
# provenance gaiawd_periodicity_search/experiments/analysis_review_2026-10-15/j1138_lcurve_freespot/README.md)
NIGHTS = ["UC_2023-03-08", "UC_2023-03-10", "UC_2023-03-19", "UC_2024-02-06", "UC_2024-02-10", "UC_2024-02-11", "LS_2026-05-23"]
MODS.update({f"j1138n_{n}": f"mods/j1138n_{n}.mod" for n in NIGHTS})
OUTNAME = lambda ep: f"mesh_j1013_{ep}.npz" if ep in ("ucam", "ls") else f"mesh_{ep}.npz"


def g2np(g, pre, out):
    out[f"{pre}_n"] = np.int64(g.n)
    for k in ("posn", "dirn", "area", "gravity", "flux", "n_ecl", "ecl_in", "ecl_out"):
        out[f"{pre}_{k}"] = cp.asnumpy(getattr(g, k))


def export(ep):
    mdl = Model(os.path.join(HERE, MODS[ep]))
    r1, r2 = mdl.get_r1r2()
    rl2 = 1.0 - roche.xl12(mdl.q.value, mdl.spin2.value)
    if r2 < 0:
        r2 = rl2
    assert mdl.nlat1f == mdl.nlat1c and mdl.nlat2f == mdl.nlat2c
    star1 = grid_mod.set_star_grid(mdl, "primary", True)
    star2 = grid_mod.set_star_grid(mdl, "secondary", True)
    grid_mod.set_star_continuum(mdl, star1, star2)
    out = {}
    g2np(star1, "star1", out); g2np(star2, "star2", out)
    disc, rdisc2 = grid_mod.set_disc_grid(mdl)
    edge = grid_mod.set_disc_edge(mdl)
    grid_mod.set_disc_continuum(rdisc2, mdl.temp_disc.value, mdl.texp_disc.value, mdl.wavelength, disc)
    grid_mod.set_edge_continuum(mdl.temp_edge.value, r2, abs(mdl.t2.value), mdl.absorb_edge.value, mdl.wavelength, edge)
    g2np(disc, "disc", out); g2np(edge, "edge", out)
    spot = grid_mod.set_bright_spot_grid(mdl)
    g2np(spot, "spot", out)
    sc = dict(q=mdl.q.value, iangle=mdl.iangle.value, t1=mdl.t1.value, t2=mdl.t2.value, r1=r1, r2=r2,
              temp_disc=mdl.temp_disc.value, texp_disc=mdl.texp_disc.value, rdisc_inner=r1 if mdl.rdisc1.value < 0 else mdl.rdisc1.value,
              rdisc_outer=rdisc2, radius_spot=mdl.radius_spot.value, height_disc=mdl.height_disc.value,
              beta_disc=mdl.beta_disc.value, angle_spot=mdl.angle_spot.value, temp_spot=mdl.temp_spot.value,
              temp_edge=mdl.temp_edge.value, wavelength_nm=mdl.wavelength, t0=mdl.t0.value, period=mdl.period.value,
              velocity_scale=mdl.velocity_scale.value, beam_factor1=mdl.beam_factor1.value,
              beam_factor2=mdl.beam_factor2.value, spin1=mdl.spin1.value, spin2=mdl.spin2.value,
              mucrit1=mdl.mucrit1, mucrit2=mdl.mucrit2, lin_limb_disc=mdl.lin_limb_disc.value,
              quad_limb_disc=mdl.quad_limb_disc.value, third=mdl.third.value, opaque=float(mdl.opaque),
              slope=mdl.slope.value, quad=mdl.quad.value, cube=mdl.cube.value,
              length_spot=mdl.length_spot.value, cfrac_spot=mdl.cfrac_spot.value, height_spot=mdl.height_spot.value)
    for k, v in sc.items():
        out[f"scalar_{k}"] = np.float64(v)
    out["ldc1"] = np.array([mdl.ldc1_1.value, mdl.ldc1_2.value, mdl.ldc1_3.value, mdl.ldc1_4.value])
    out["ldc2"] = np.array([mdl.ldc2_1.value, mdl.ldc2_2.value, mdl.ldc2_3.value, mdl.ldc2_4.value])
    fn = os.path.join(HERE, OUTNAME(ep))
    np.savez_compressed(fn, **out)
    print(f"{ep}: wrote {fn}: star1 {star1.n}, star2 {star2.n}, disc {disc.n}, edge {edge.n}, spot {spot.n}")
    print(f"  q={mdl.q.value:.4f} i={mdl.iangle.value:.3f} r1={r1:.5f} r2={r2:.4f} rdisc_out={rdisc2:.4f} opaque={mdl.opaque}")


if __name__ == "__main__":
    for ep in (sys.argv[1:] or ["ucam", "ls"]):
        export(ep)
