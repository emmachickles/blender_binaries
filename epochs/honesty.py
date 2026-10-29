"""
Honesty test for the two epoch-specific J1013 meshes (mesh_j1013_{ucam,ls}.npz).

Re-integrates each exported lcurve mesh face by face (integrator imported unchanged from
../j1013_honesty_test.py: visibility, eclipse windows, Claret-4 limb darkening, Doppler beaming),
and compares with
  (1) lcurve_gpu's own light curve on the same grids (no free parameters), and
  (2) Tom Marsh's C++ lcurve model files written by the fits themselves (one free flux scale):
        ucam: results/lcurve/good/binned_model.dat        (good.mod at the binned-data phases)
        ls  : results/lightspeed/good/good_model.dat      (bin2.mod at the data times, incl. its trend polynomial)

Both fits have opaque = 1 (the disc blocks light from both stars). lcurve_gpu does not implement this, so
here the disc is added as an occulter of the star faces: a face is hidden at a phase if its ray towards
Earth passes through the solid flared disc  r_in <= r <= r_out, |z| <= height_disc * r^beta_disc
(ray-marched on the GPU). The previous J1013 test used a thin z = 0 annulus instead (8 % peak residual).

Writes honesty_<ep>.npz (phase grid + model components for the light-curve panels), honesty_summary.txt,
honesty.png.
"""
import math, os, sys
import numpy as np
import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "j1138", "lcurve-gpu", "src"))
from j1013_honesty_test import component_flux_series  # noqa: E402
from lcurve_gpu import Model, Data  # noqa: E402
from lcurve_gpu.lightcurve import light_curve_comp  # noqa: E402

SRC = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/"
EP = {"ucam": dict(cpp=SRC + "lcurve/good/binned_model.dat", data=SRC + "lcurve/good/binned.dat"),
      "ls": dict(cpp=SRC + "lightspeed/good/good_model.dat", data=SRC + "lightspeed/good/binned.dat")}
C_KM_S = 299792.458


def disc_occults(posn, phases, sini, cosi, rin, rout, H, beta, ns=400):
    """(M, N) bool: ray from each face towards Earth crosses the solid flared disc."""
    P = cp.asarray(posn, dtype=cp.float64)
    out = np.zeros((len(phases), len(posn)), dtype=bool)
    hmax = H * rout ** beta
    for m, ph in enumerate(phases):
        rp = 2 * math.pi * ph
        e = cp.asarray([sini * math.cos(rp), -sini * math.sin(rp), cosi])
        # t interval where |z| <= hmax
        ta = (-hmax - P[:, 2]) / e[2]; tb = (hmax - P[:, 2]) / e[2]
        t_lo = cp.maximum(cp.minimum(ta, tb), 0.0); t_hi = cp.maximum(ta, tb)
        # and where r <= rout:  |pxy + t exy|^2 <= rout^2
        a = e[0] ** 2 + e[1] ** 2; b = 2 * (P[:, 0] * e[0] + P[:, 1] * e[1]); c = P[:, 0] ** 2 + P[:, 1] ** 2 - rout ** 2
        disc_ = b * b - 4 * a * c
        ok = disc_ > 0
        sq = cp.sqrt(cp.maximum(disc_, 0))
        t_lo = cp.maximum(t_lo, (-b - sq) / (2 * a)); t_hi = cp.minimum(t_hi, (-b + sq) / (2 * a))
        ok &= t_hi > t_lo
        s = cp.linspace(0.0, 1.0, ns)[None, :]
        t = t_lo[:, None] + s * (t_hi - t_lo)[:, None]
        x = P[:, 0:1] + t * e[0]; y = P[:, 1:2] + t * e[1]; z = P[:, 2:3] + t * e[2]
        r = cp.sqrt(x * x + y * y)
        inside = (r >= rin) & (r <= rout) & (cp.abs(z) <= H * r ** beta) & (t > 1e-9)
        out[m] = cp.asnumpy(ok & inside.any(axis=1))
    return out


def integrate(d, phases, opaque=True, self_occult=False):
    inc = float(d["scalar_iangle"]); sini, cosi = math.sin(math.radians(inc)), math.cos(math.radians(inc))
    q = float(d["scalar_q"]); xcofm = q / (1 + q); vfac = float(d["scalar_velocity_scale"]) / C_KM_S
    geo = (float(d["scalar_rdisc_inner"]), float(d["scalar_rdisc_outer"]), float(d["scalar_height_disc"]), float(d["scalar_beta_disc"]))
    F = {}
    for s, ldc, beam, spin, is2 in (("star1", d["ldc1"], "beam_factor1", "spin1", False), ("star2", d["ldc2"], "beam_factor2", "spin2", True)):
        occ = disc_occults(d[f"{s}_posn"], phases, sini, cosi, *geo) if opaque else None
        bf = float(d[f"scalar_{beam}"])
        F[s] = component_flux_series(phases, d[f"{s}_posn"], d[f"{s}_dirn"], d[f"{s}_flux"], d[f"{s}_n_ecl"],
                                     d[f"{s}_ecl_in"], d[f"{s}_ecl_out"], sini, cosi, ldc=ldc, ldc_claret=True,
                                     mucrit=float(d[f"scalar_mucrit{s[-1]}"]), has_beam=bf != 0, beam_factor=bf,
                                     vfac=vfac, spin=float(d[f"scalar_{spin}"]), xcofm=xcofm, is_star2=is2,
                                     extra_occlusion=occ)
    ld = (float(d["scalar_lin_limb_disc"]), float(d["scalar_quad_limb_disc"]), 0, 0)
    for s in ("disc", "edge"):
        # opaque disc: the disc also hides parts of its own surface (near edge-on, the flared surface and rim block
        # the inner disc). Ray-march from each face, started 1e-5 a off the surface along its normal.
        occ = None
        if opaque and self_occult:
            occ = disc_occults(d[f"{s}_posn"] + 1e-5 * d[f"{s}_dirn"], phases, sini, cosi, *geo)
        F[s] = component_flux_series(phases, d[f"{s}_posn"], d[f"{s}_dirn"], d[f"{s}_flux"], d[f"{s}_n_ecl"],
                                     d[f"{s}_ecl_in"], d[f"{s}_ecl_out"], sini, cosi, ldc=ld, ldc_claret=False,
                                     extra_occlusion=occ)
    F["spot"] = component_flux_series(phases, d["spot_posn"], d["spot_dirn"], d["spot_flux"], d["spot_n_ecl"],
                                      d["spot_ecl_in"], d["spot_ecl_out"], sini, cosi, ldc=(0, 0, 0, 0), ldc_claret=False)
    F["total"] = sum(F[k] for k in ("star1", "star2", "disc", "edge", "spot")) + float(d["scalar_third"])
    return F


def trend(d, times):
    mid, rng = (times.min() + times.max()) / 2, (times.max() - times.min()) / 2
    f = (times - mid) / rng
    return 1 + f * (float(d["scalar_slope"]) + f * (float(d["scalar_quad"]) + f * float(d["scalar_cube"])))


def main():
    lines, res = [], {}
    for ep, cfg in EP.items():
        d = np.load(os.path.join(HERE, f"mesh_j1013_{ep}.npz"))
        cpp = np.loadtxt(cfg["cpp"]); times = cpp[:, 0]
        t0, P = float(d["scalar_t0"]), float(d["scalar_period"])
        phases = (times - t0) / P
        tr = trend(d, times)
        # (1) vs lcurve_gpu itself (no opaque disc in either): exact-agreement check
        mdl = Model(os.path.join(HERE, "mods", f"j1013_{ep}.mod"))
        tmp = os.path.join(HERE, f"_times_{ep}.dat")
        np.savetxt(tmp, np.column_stack([times, np.zeros_like(times), np.ones_like(times), np.ones_like(times),
                                         np.ones_like(times), np.ones_like(times)]), fmt=["%.12f", "%g", "%g", "%g", "%g", "%d"])
        calc_gpu = light_curve_comp(mdl, Data(tmp), scale=False)[0]
        F0 = integrate(d, phases, opaque=False)
        r_gpu = F0["total"] * tr / calc_gpu - 1
        # (2) vs C++ (opaque disc added), one free scale
        F = integrate(d, phases, opaque=True)
        mod = F["total"] * tr
        s = np.sum(mod * cpp[:, 2]) / np.sum(mod * mod)
        r_cpp = s * mod / cpp[:, 2] - 1
        s0 = np.sum(F0["total"] * tr * cpp[:, 2]) / np.sum((F0["total"] * tr) ** 2)
        r_cpp0 = s0 * F0["total"] * tr / cpp[:, 2] - 1
        dat = np.loadtxt(cfg["data"])
        chi_cpp = np.sum(((dat[:, 2] - cpp[:, 2]) / dat[:, 3]) ** 2); chi_ours = np.sum(((dat[:, 2] - s * mod) / dat[:, 3]) ** 2)
        lines += [f"[{ep}] mesh vs lcurve_gpu (no opaque disc in either): median |d| {np.median(abs(r_gpu))*100:.5f}%  max {np.max(abs(r_gpu))*100:.5f}%",
                  f"[{ep}] mesh + opaque flared disc vs C++ model file (1 free scale): median |d| {np.median(abs(r_cpp))*100:.3f}%  max {np.max(abs(r_cpp))*100:.3f}%",
                  f"[{ep}]   (without the opaque-disc occultation: median {np.median(abs(r_cpp0))*100:.3f}%  max {np.max(abs(r_cpp0))*100:.3f}%)",
                  f"[{ep}]   chi2 vs data: C++ model {chi_cpp:.1f}, our re-integration {chi_ours:.1f}  (N = {len(dat)})",
                  f"[{ep}]   visible flux shares (median over phase): accretor {np.median(F['star1']/F['total'])*100:.2f}%  donor {np.median(F['star2']/F['total'])*100:.2f}%  "
                  f"disc {np.median(F['disc']/F['total'])*100:.2f}%  rim {np.median(F['edge']/F['total'])*100:.2f}%  spot {np.median(F['spot']/F['total'])*100:.2f}%  "
                  f"(accretor max {np.max(F['star1']/F['total'])*100:.3f}%)"]
        print("\n".join(lines[-5:]), flush=True)
        # model at a fine uniform phase grid for the light-curve panels (trend off: periodic model)
        pg = np.arange(1000) / 1000.0
        Fg = integrate(d, pg, opaque=True)
        np.savez(os.path.join(HERE, f"honesty_{ep}.npz"), phases=phases, times=times, cpp=cpp[:, 2], ours=s * mod,
                 r_cpp=r_cpp, r_gpu=r_gpu, scale=s, grid_phase=pg, **{f"grid_{k}": s * v for k, v in Fg.items()})
        res[ep] = (phases, cpp[:, 2], s * mod, r_cpp)
        os.remove(tmp)
    open(os.path.join(HERE, "honesty_summary.txt"), "w").write("\n".join(lines) + "\n")
    plt.rcParams.update({"figure.facecolor": "#02030a", "axes.facecolor": "#02030a", "axes.edgecolor": "0.6",
                         "axes.labelcolor": "white", "text.color": "white", "xtick.color": "0.7", "ytick.color": "0.7"})
    fig, ax = plt.subplots(2, 2, figsize=(14, 7), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2], hspace=0.06))
    for j, (ep, (ph, c, o, r)) in enumerate(res.items()):
        p = ph % 1; k = np.argsort(p)
        ax[0, j].plot(p[k], c[k], c="#ffb43a", lw=3, label="C++ lcurve (fit's own model file)")
        ax[0, j].plot(p[k], o[k], "--", c="#ff5b8a", lw=1.4, label="re-integrated render mesh")
        ax[0, j].set_title({"ucam": "ULTRACAM fit (good.mod)", "ls": "Lightspeed fit (bin2.mod)"}[ep]); ax[0, j].legend(frameon=False, fontsize=9)
        ax[1, j].plot(p[k], r[k] * 100, c="#ffb43a", lw=1); ax[1, j].axhline(0, c="0.4", lw=0.6)
        ax[1, j].set_xlabel("orbital phase"); ax[1, j].set_ylabel("mesh/C++ − 1 [%]")
    fig.savefig(os.path.join(HERE, "honesty.png"), dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
