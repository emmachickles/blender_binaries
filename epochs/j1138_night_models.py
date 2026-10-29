"""
ATLAS J1138-5139 per-night lcurve refits (EphemerisRefit/work/refit/out/F1_opq0_<night>_full.fit, read-only):
one geometry for all seven nights; only t0 and the linear trend `slope` were refitted per night (and the
Lightspeed night is modelled at 540 nm, unfiltered). This script
  1. verifies that by diffing every .fit against the first one,
  2. evaluates each fit on its own night's data (<night>_full.dat) with lcurve_gpu (opaque = 0 in these fits,
     so lcurve_gpu needs no disc-occultation correction; for g.mod it matched C++ to 0.6 % max) with one free
     scale, and checks the chi2 against the levmarq log,
  3. reads the C++ lroche evaluation of the same .fit on the same data (j1138/cpp/<night>_cpp.out, made on the
     ORCD login node by j1138/cpp/run_lroche.sh, scale=yes) -- this is the model that is plotted,
  4. writes j1138/<night>.npz: model phase (t - t0)/P with each fit's own t0 and period (no BJD conversion of
     any kind), data, model, trend factor.
"""
import os, re, sys, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "j1138", "lcurve-gpu", "src"))
from lcurve_gpu import Model, Data  # noqa: E402
from lcurve_gpu.lightcurve import light_curve_comp  # noqa: E402

W = "/home/echickle/projects/ATLASJ1138-5139/EphemerisRefit/work/"
NIGHTS = ["UC_2023-03-08", "UC_2023-03-10", "UC_2023-03-19", "UC_2024-02-06", "UC_2024-02-10", "UC_2024-02-11", "LS_2026-05-23"]


def params(fn):
    out = {}
    for ln in open(fn):
        m = re.match(r"^(\w+)\s*=\s*(\S+)", ln)
        if m: out[m.group(1)] = m.group(2)
    return out


ref = params(W + f"refit/out/F1_opq0_{NIGHTS[0]}_full.fit")
lines = []
for n in NIGHTS:
    fit = W + f"refit/out/F1_opq0_{n}_full.fit"
    p = params(fit)
    diff = sorted(k for k in set(p) | set(ref) if p.get(k) != ref.get(k))
    lines.append(f"{n}: parameters differing from {NIGHTS[0]}: {diff if diff else 'none (reference)'}")
    mdl = Model(fit); dat = Data(W + f"levmarq/{n}_full.dat")
    calc, chisq, wd, sfac = light_curve_comp(mdl, dat, scale=True)[:4]
    raw = np.loadtxt(W + f"levmarq/{n}_full.dat")
    t, y, e = raw[:, 0], raw[:, 2], raw[:, 3]
    log = open(W + f"refit/out/F1_opq0_{n}_full.log").read()
    chi_lm = float(re.findall(r"Minimum weighted chi\*\*2 = ([\d.]+)", log)[-1])
    chi = float(np.sum(((y - calc) / e) ** 2))
    mid, rng = (t.min() + t.max()) / 2, (t.max() - t.min()) / 2
    tr = 1 + (t - mid) / rng * float(p["slope"])
    cpp = np.loadtxt(os.path.join(HERE, "j1138", "cpp", f"{n}_cpp.out"))
    assert np.allclose(cpp[:, 0], t, atol=1e-7, rtol=0)
    chi_cpp = float(re.findall(r"Weighted chi\*\*2 = ([\d.e+-]+)", open(os.path.join(HERE, "j1138", "cpp", f"{n}_cpp.log")).read())[0])
    dgc = np.max(np.abs(calc / cpp[:, 2] - 1))
    T0, P = float(p["t0"]), float(p["period"])
    ph = (t - T0) / P
    lines.append(f"   N={len(t)}  chi2: lcurve_gpu {chi:.1f} | C++ lroche on this .fit {chi_cpp:.1f} | levmarq log {chi_lm:.1f}; "
                 f"max |gpu/C++ - 1| {dgc * 100:.2f}%  "
                 f"t0={T0:.9f} P={P * 86400:.4f} s slope={float(p['slope']):+.5f} wavelength={p['wavelength']} nm  "
                 f"phase span {ph.min():.2f}..{ph.max():.2f}")
    np.savez(os.path.join(HERE, "j1138", f"{n}.npz"), t=t, y=y, e=e, model=cpp[:, 2], model_gpu=calc, chi2_lroche=chi_cpp, trend=tr, phase=ph, t0=T0, P=P,
             slope=float(p["slope"]), chi2_gpu=chi, chi2_cpp=chi_lm)
    print("\n".join(lines[-2:]), flush=True)
geo = {k: ref[k] for k in ("q", "iangle", "r1", "t1", "t2", "temp_disc", "opaque", "add_disc")}
lines.append(f"shared geometry: {geo}")
open(os.path.join(HERE, "j1138", "nights_summary.txt"), "w").write("\n".join(lines) + "\n")
print(lines[-1])
