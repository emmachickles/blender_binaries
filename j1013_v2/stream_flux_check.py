"""What does removing the stream rod (and not drawing the faint spot tail) do to the model flux?

1. The 'MassStream' rod of the old renders is a render-only ballistic curve. lcurve has no stream
   component: the published g-band model decomposes exactly into disc(+rim) + donor + accretor + spot.
   We check total vs. sum of the C++ component files.
2. lcurve's bright spot is a line of 2 x nspot elements along the stream direction with a power-law
   brightness profile; the clay render (old and v2) draws only the compact patch with flux > 10 % of max.
   We integrate the dropped tail elements with the honesty-test integrator (same kernel as lcurve_gpu)
   and quote their share of the total model flux. Neither the rod nor the tail is removed from the light
   curve: the plotted model and residuals are the full lcurve fit.
"""
import sys, math, numpy as np
sys.path.insert(0, "/home/echickle/projects/blender_astro")
import j1013_honesty_test as ht

L = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good/"
tot = np.loadtxt(L + "good_model_g.dat")[:, 2]
comps = sum(np.loadtxt(L + f"good_model_g_{k}.dat")[:, 2] for k in ("disc", "star1", "star2", "spot"))
print(f"C++ total - (disc+donor+accretor+spot): max |diff| / total = {np.max(np.abs(tot - comps) / tot):.2e}"
      f", median {np.median(np.abs(tot - comps) / tot):.2e}")

d = np.load(ht.NPZ_FILE, allow_pickle=True)
sini, cosi = math.sin(math.radians(float(d["scalar_iangle"]))), math.cos(math.radians(float(d["scalar_iangle"])))
ph = np.linspace(0, 1, 400, endpoint=False)
f = d["spot_flux"].astype(float); keep = f > 0.10 * f.max()
def spot(sel):
    return ht.component_flux_series(ph, d["spot_posn"][sel], d["spot_dirn"][sel], f[sel], d["spot_n_ecl"][sel],
                                    d["spot_ecl_in"][sel], d["spot_ecl_out"][sel], sini, cosi, ldc=(0, 0, 0, 0), ldc_claret=False)
Fk, Ft = spot(keep), spot(~keep)
# total (unscaled) mesh flux, as in the honesty test (without the opaque-disc refinement; fine for a ratio)
q = float(d["scalar_q"]); xc = q / (1 + q); vfac = float(d["scalar_velocity_scale"]) / ht.C_KM_S
F2 = ht.component_flux_series(ph, d["star2_posn"], d["star2_dirn"], d["star2_flux"], d["star2_n_ecl"], d["star2_ecl_in"],
                              d["star2_ecl_out"], sini, cosi, ldc=d["ldc2"], mucrit=float(d["scalar_mucrit2"]),
                              has_beam=True, beam_factor=float(d["scalar_beam_factor2"]), vfac=vfac, xcofm=xc, is_star2=True)
ld = (float(d["scalar_lin_limb_disc"]), float(d["scalar_quad_limb_disc"]), 0, 0)
Fd = sum(ht.component_flux_series(ph, d[f"{k}_posn"], d[f"{k}_dirn"], d[f"{k}_flux"], d[f"{k}_n_ecl"], d[f"{k}_ecl_in"],
                                  d[f"{k}_ecl_out"], sini, cosi, ldc=ld, ldc_claret=False) for k in ("disc", "edge"))
F1 = ht.component_flux_series(ph, d["star1_posn"], d["star1_dirn"], d["star1_flux"], d["star1_n_ecl"], d["star1_ecl_in"],
                              d["star1_ecl_out"], sini, cosi, ldc=d["ldc1"], mucrit=float(d["scalar_mucrit1"]))
Ftot = F1 + F2 + Fd + Fk + Ft
print(f"spot elements: {len(f)}; drawn (compact patch) {keep.sum()}, not drawn (faint tail) {(~keep).sum()}")
print(f"tail share of spot flux: mean {Ft.sum() / (Fk + Ft).sum():.3%}, max over phase {np.max(Ft / np.maximum(Fk + Ft, 1e-30)):.3%}")
print(f"tail share of TOTAL model flux: mean {np.mean(Ft / Ftot):.3%}, max over phase {np.max(Ft / Ftot):.3%}")
print(f"whole spot share of total: mean {np.mean((Fk + Ft) / Ftot):.2%}, max {np.max((Fk + Ft) / Ftot):.2%}")
