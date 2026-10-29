"""Is the v2 render phase-mirrored like the old one? (old driver: camera azimuth +2*pi*phase; lcurve: -2*pi*phase)

Flux-based test that does not trust the Blender camera code:
  1. From the RENDERED top-down silhouettes, measure the donor's angle theta_k about the centre of mass
     in each frame (image +x = toward Earth, +y up). The line of sight in the binary's own frame is then
     (cos theta, -sin theta) * sin i + z cos i, i.e. lcurve's earth(phase') with phase' = theta/2pi.
  2. Re-integrate the lcurve mesh (honesty-test integrator, same kernel as lcurve_gpu) along that
     line of sight -> spot and total light curves 'as rendered'.
  3. Compare with the lcurve model at the frame's phase, and with the mirrored assignment (1 - phase).
The edge-on and top-down renders share the same rotation code (pivot +2*pi*phase), and the edge-on
camera direction in the body frame is also checked directly against earth(phase).
"""
import json, glob, math, sys, numpy as np
from PIL import Image
sys.path.insert(0, "/home/echickle/projects/blender_astro")
import j1013_honesty_test as ht
H = "/home/echickle/projects/blender_astro/j1013_v2"
L = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good/"
ld = lambda f: sorted(sum((json.load(open(x))["frames"] for x in glob.glob(f)), []), key=lambda r: r["k"])
me, mt = ld(H + "/frames_edgeon/manifest_*.json"), ld(H + "/frames_topdown/manifest_*.json")
print(f"edge-on: max |camera dir in body frame - lcurve earth(phase)| = {max(r['earth_dir_err'] for r in me):.1e}")
ph = np.array([r["phase"] for r in mt])
th = []
for k in range(len(mt)):
    m = np.asarray(Image.open(f"{H}/masks_topdown/donor/frame_{k:04d}.png"))[..., 3] > 128
    ys, xs = np.nonzero(m); h, w = m.shape
    th.append(math.atan2(-(ys.mean() - h / 2), xs.mean() - w / 2))     # image centre = centre of mass
php = (np.unwrap(th) / (2 * np.pi)) % 1
dphi = (php - ph + 0.5) % 1 - 0.5
print(f"measured donor angle -> phase' - phase: mean {dphi.mean():+.4f}, max |.| {np.abs(dphi).max():.4f}")
d = np.load(ht.NPZ_FILE, allow_pickle=True)
inc = math.radians(float(d["scalar_iangle"])); si, ci = math.sin(inc), math.cos(inc)
f = d["spot_flux"]
Fs = ht.component_flux_series(php, d["spot_posn"], d["spot_dirn"], f, d["spot_n_ecl"], d["spot_ecl_in"],
                              d["spot_ecl_out"], si, ci, ldc=(0, 0, 0, 0), ldc_claret=False)
spot = np.loadtxt(L + "good_model_g_spot.dat")
S = lambda p: np.interp(p % 1, spot[:, 0], spot[:, 2], period=1)
for name, p in (("as rendered (phase)", ph), ("mirrored (1 - phase)", 1 - ph)):
    c = np.corrcoef(Fs, S(p))[0, 1]
    print(f"spot flux along rendered line of sight vs lcurve spot curve at {name}: r = {c:+.3f}")
print(f"peak of rendered-LOS spot flux at frame phase {ph[np.argmax(Fs)]:.2f}; lcurve spot peak at "
      f"{spot[np.argmax(spot[:, 2]), 0]:.2f}")
