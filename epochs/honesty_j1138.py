"""
Honesty test for the three ATLAS J1138-5139 O-C models (mesh_j1138_{pub,adopt,opq}.npz).

Re-integrates each exported lcurve mesh face by face (integrate() from honesty.py: the ../j1013_honesty_test.py
integrator plus, for opaque = 1, the solid flared disc as an occulter of both stars) and compares with
  (1) lcurve_gpu's own light curve on the same grids (no free parameters; no opaque disc in either), and
  (2) C++ lroche noise-free one-orbit renders of the same .mod (j1138/stack/<m>_grid.out, expose = 0,
      500 phases, made on ORCD by j1138/stack/run_grid.sh), one free flux scale.
Also records chi2 of each model on the 6-night ULTRACAM g stack (C++ lroche, j1138/stack/<m>_stack.log).
Writes honesty_j1138_summary.txt, honesty_j1138.png and honesty_<m>.npz.
"""
import math, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from honesty import integrate  # noqa: E402
from lcurve_gpu import Model, Data  # noqa: E402  (path set up by honesty.py)
from lcurve_gpu.lightcurve import light_curve_comp  # noqa: E402

MODELS = {"j1138_pub": "published g.mod geometry", "j1138_adopt": "adopted O−C refit (F1_opq0_v2)",
          "j1138_opq": "opaque-disc refit (F2_opq1_v2, rejected)"}


def main():
    lines, res = [], {}
    for m, lab in MODELS.items():
        d = np.load(os.path.join(HERE, f"mesh_{m}.npz"))
        cpp = np.loadtxt(os.path.join(HERE, "j1138", "stack", f"{m}_grid.out"))
        t = cpp[:, 0]; t0, P = float(d["scalar_t0"]), float(d["scalar_period"])
        ph = (t - t0) / P
        mdl = Model(os.path.join(HERE, "mods", f"{m}.mod"))
        tmp = os.path.join(HERE, f"_times_{m}.dat")
        np.savetxt(tmp, np.column_stack([t, np.zeros_like(t), np.ones_like(t), np.ones_like(t), np.ones_like(t), np.ones_like(t)]),
                   fmt=["%.12f", "%g", "%g", "%g", "%g", "%d"])
        gpu = light_curve_comp(mdl, Data(tmp), scale=False)[0]; os.remove(tmp)
        F0 = integrate(d, ph, opaque=False)
        r_gpu = F0["total"] / gpu - 1
        opq = bool(d["scalar_opaque"])
        F = integrate(d, ph, opaque=opq, self_occult=True)   # opaque=1: disc also hides its own inner surface (as C++ does)
        s = np.sum(F["total"] * cpp[:, 2]) / np.sum(F["total"] ** 2)
        r = s * F["total"] / cpp[:, 2] - 1
        chi = float(re.findall(r"Weighted chi\*\*2 = ([\d.]+)", open(os.path.join(HERE, "j1138", "stack", f"{m}_stack.log")).read())[0])
        lines += [f"[{m}] {lab}: opaque={int(opq)}  q={float(d['scalar_q']):.3f} i={float(d['scalar_iangle']):.2f} r1={float(d['scalar_r1']):.4f} "
                  f"T1={float(d['scalar_t1']):.0f} K T_spot={float(d['scalar_temp_spot']):.0f} K;  chi2 on 6-night UC g stack (C++, N=5196) = {chi:.1f}",
                  f"[{m}]   mesh vs lcurve_gpu: max |d| {np.max(abs(r_gpu))*100:.5f}%",
                  f"[{m}]   mesh{' + opaque flared disc (stars + disc self-occultation)' if opq else ''} vs C++ lroche (1 free scale): median |d| {np.median(abs(r))*100:.3f}%  max {np.max(abs(r))*100:.3f}%",
                  f"[{m}]   visible flux shares (median): accretor {np.median(F['star1']/F['total'])*100:.2f}%  donor {np.median(F['star2']/F['total'])*100:.2f}%  "
                  f"disc+rim {np.median((F['disc']+F['edge'])/F['total'])*100:.2f}%  spot {np.median(F['spot']/F['total'])*100:.3f}%"]
        print("\n".join(lines[-4:]), flush=True)
        np.savez(os.path.join(HERE, f"honesty_{m}.npz"), phase=ph % 1, cpp=cpp[:, 2], ours=s * F["total"], r=r, chi2_stack=chi)
        res[m] = (ph % 1, cpp[:, 2], s * F["total"], r)
    open(os.path.join(HERE, "honesty_j1138_summary.txt"), "w").write("\n".join(lines) + "\n")
    plt.rcParams.update({"figure.facecolor": "#02030a", "axes.facecolor": "#02030a", "axes.edgecolor": "0.6",
                         "axes.labelcolor": "white", "text.color": "white", "xtick.color": "0.7", "ytick.color": "0.7"})
    fig, ax = plt.subplots(2, 3, figsize=(18, 7), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2], hspace=0.06))
    for j, (m, (p, c, o, r)) in enumerate(res.items()):
        k = np.argsort(p)
        ax[0, j].plot(p[k], c[k] / c.max(), c="#ffb43a", lw=3, label="C++ lroche")
        ax[0, j].plot(p[k], o[k] / c.max(), "--", c="#ff5b8a", lw=1.4, label="re-integrated render mesh")
        ax[0, j].set_title(MODELS[m]); ax[0, j].legend(frameon=False, fontsize=9)
        ax[1, j].plot(p[k], r[k] * 100, c="#ffb43a", lw=1); ax[1, j].axhline(0, c="0.4", lw=0.6)
        ax[1, j].set_xlabel("orbital phase"); ax[1, j].set_ylabel("mesh/C++ − 1 [%]")
    fig.savefig(os.path.join(HERE, "honesty_j1138.png"), dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
