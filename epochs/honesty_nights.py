"""
Honesty test for the seven J1138 per-night meshes (mesh_j1138n_<night>.npz; disc + spot free per night, base
F1_opq0_v2; opaque = 0, so no disc-occultation term is needed).

  (1) mesh re-integration (integrate() from honesty.py) vs lcurve_gpu on the same grids, one orbit, 400 phases,
      no free parameters;
  (2) lcurve_gpu at the night's own data times (exposure smearing ndiv and the fit's trend included) vs the C++
      lcurve model file written by the fit (j1138_orcd/freespot/<night>_freespot_model.txt), one free scale.
(1) x (2) = the rendered mesh vs the fit's C++ light curve. Writes honesty_nights_summary.txt.
"""
import os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from honesty import integrate  # noqa: E402
from lcurve_gpu import Model, Data  # noqa: E402
from lcurve_gpu.lightcurve import light_curve_comp  # noqa: E402

FS = os.path.join(HERE, "j1138_orcd", "freespot")
NIGHTS = ["UC_2023-03-08", "UC_2023-03-10", "UC_2023-03-19", "UC_2024-02-06", "UC_2024-02-10", "UC_2024-02-11", "LS_2026-05-23"]
lines = []
for n in NIGHTS:
    m = f"j1138n_{n}"
    d = np.load(os.path.join(HERE, f"mesh_{m}.npz"))
    mdl = Model(os.path.join(HERE, "mods", f"{m}.mod"))
    t0, P = float(d["scalar_t0"]), float(d["scalar_period"])
    ph = np.arange(400) / 400
    tg = t0 + ph * P
    tmp = os.path.join(HERE, f"_t_{m}.dat")
    np.savetxt(tmp, np.column_stack([tg, np.zeros_like(tg), np.ones_like(tg), np.ones_like(tg), np.ones_like(tg), np.ones_like(tg)]),
               fmt=["%.12f", "%g", "%g", "%g", "%g", "%d"])
    mdl0 = Model(os.path.join(HERE, "mods", f"{m}.mod")); mdl0.slope.value = 0.0
    g = light_curve_comp(mdl0, Data(tmp), scale=False)[0]; os.remove(tmp)
    F = integrate(d, ph, opaque=False)
    r1 = F["total"] / g - 1
    calc = light_curve_comp(mdl, Data(os.path.join(FS, f"{n}.dat")), scale=True)[0]
    cpp = np.loadtxt(os.path.join(FS, f"{n}_freespot_model.txt"))
    s = np.sum(calc * cpp[:, 2]) / np.sum(calc * calc)
    r2 = s * calc / cpp[:, 2] - 1
    chi = re.findall(r"Minimum weighted chi\*\*2 = ([\d.e+-]+)", open(os.path.join(FS, f"{n}_freespot.log")).read())[-1]
    neg = float(-F["spot"].min() / F["total"].mean()) if F["spot"].min() < 0 else 0.0
    lines.append(f"{n}: mesh vs lcurve_gpu max |d| {np.max(abs(r1))*100:.4f}%;  lcurve_gpu vs C++ model file (1 scale) "
                 f"median {np.median(abs(r2))*100:.3f}% max {np.max(abs(r2))*100:.3f}%;  levmarq chi2 {chi};  "
                 f"spot share median {np.median(F['spot']/F['total'])*100:.2f}% (min {F['spot'].min()/F['total'].mean()*100:.2f}%), "
                 f"disc+rim {np.median((F['disc']+F['edge'])/F['total'])*100:.1f}%")
    print(lines[-1], flush=True)
open(os.path.join(HERE, "honesty_nights_summary.txt"), "w").write("\n".join(lines) + "\n")
