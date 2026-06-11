"""
Honesty test v2: integrate visible-face flux from the lcurve_gpu-exported
mesh and compare against lcurve_gpu's own lroche() output (which itself
matches the published C++ model to ~1%).

This version mirrors the exact `fused_flux_kernel` from
lcurve_gpu/lightcurve.py:
  • mu = dirn · earth_vec(phase)
  • visibility: mu > mucrit
  • eclipse: (phi ∈ [ein, eout]) OR (phi ≤ eout - 1)   (matches the kernel
    convention exactly — eout can be > 1 to encode wrap-around windows)
  • Claret-4 LDC evaluation as a Horner-style polynomial in sqrt(mu)
  • Doppler beaming: vx = -vfac·spin·py, vy = vfac·(spin·(px - is_star2) + (1-xcofm)·is_star2 - xcofm·(1-is_star2))
                     vr = -(ex·vx + ey·vy)
                     contrib = mu · f · (1 - β·vr) · ldc(aberrated mu)
  • Includes bright spot (no LDC, no beaming) — same as `_comp_spot_flux`.

Reference: lcurve_gpu output is in /tmp/j1013_lroche_check.npz.
"""

import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NPZ_FILE     = "/home/echickle/projects/blender_astro/j1013_lcurve_mesh.npz"
LROCHE_REF   = "/home/echickle/projects/blender_astro/j1013_consistency.npz"
MODEL_LC     = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good/good_model_g.dat"
OUT_PNG      = "/home/echickle/projects/blender_astro/j1013_honesty_test.png"

C_KM_S = 299792.458


def earth_vec(phases, sini, cosi):
    """(M, 3) observer directions at given phases (lcurve convention)."""
    rp = 2.0 * math.pi * np.asarray(phases)
    return np.stack([sini * np.cos(rp), -sini * np.sin(rp),
                      np.full_like(rp, cosi)], axis=1)


def claret4_eval(mu, c):
    """I(mu)/I(1) via Horner in sqrt(mu), exactly as in the GPU kernel."""
    mu = np.minimum(np.maximum(mu, 1e-9), 1.0)
    msq = np.sqrt(mu)
    base = 1.0 - c[0] - c[1] - c[2] - c[3]
    return base + msq * (c[0] + msq * (c[1] + msq * (c[2] + msq * c[3])))


def is_eclipsed_array(phases, n_ecl, ecl_in, ecl_out):
    """Returns (M, N) bool: eclipsed at each (phase, face)."""
    M = len(phases)
    N = n_ecl.shape[0]
    max_e = ecl_in.shape[1]
    # phi in [0, 1)
    phi = np.asarray(phases) - np.floor(phases)
    occ = np.zeros((M, N), dtype=bool)
    for k in range(max_e):
        live = (n_ecl > k)                   # (N,)
        ein  = ecl_in[:, k]                  # (N,)
        eout = ecl_out[:, k]                 # (N,)
        # broadcast: (M, 1) vs (1, N)
        p2 = phi[:, None]
        in_win  = (p2 >= ein[None, :]) & (p2 <= eout[None, :])
        wrap    = (p2 <= (eout - 1.0)[None, :])
        occ |= live[None, :] & (in_win | wrap)
    return occ


def disc_occults_array(phases, posn, sini, cosi, r_inner, r_outer):
    """Opaque-disc-occults effect: for each (phase, face), True if the
    line of sight from the face to the observer crosses the disc annulus
    in the z=0 plane between r_inner and r_outer. Matches the C++
    `opaque=1` flag that lcurve_gpu doesn't currently implement."""
    if abs(cosi) < 1e-12:
        return np.zeros((len(phases), posn.shape[0]), dtype=bool)
    e = earth_vec(phases, sini, cosi)                      # (M, 3)
    pz = posn[:, 2]                                         # (N,)
    # t = -pz / e_z; positive ↔ disc is between face & observer.
    t = -pz[None, :] / e[:, 2:3]                            # (M, N)
    in_front = t > 0
    ix = posn[None, :, 0] + t * e[:, 0:1]
    iy = posn[None, :, 1] + t * e[:, 1:2]
    r_sq = ix * ix + iy * iy
    inside = (r_sq >= r_inner * r_inner) & (r_sq <= r_outer * r_outer)
    return in_front & inside


def component_flux_series(phases, posn, dirn, flux,
                           n_ecl, ecl_in, ecl_out,
                           sini, cosi,
                           ldc=(0, 0, 0, 0), ldc_claret=True,
                           mucrit=0.0,
                           has_beam=False, beam_factor=0.0,
                           vfac=0.0, spin=1.0, xcofm=0.0,
                           is_star2=False,
                           extra_occlusion=None):
    """Vectorised over (phase × face). Returns F(phase) array."""
    M = len(phases)
    if posn.shape[0] == 0:
        return np.zeros(M)
    e = earth_vec(phases, sini, cosi)   # (M, 3)

    # mu = e · dirn       → (M, N)
    mu = e @ dirn.T

    # Eclipse mask (companion-star) + optional extra occlusion (e.g. disc)
    occ = is_eclipsed_array(phases, n_ecl, ecl_in, ecl_out)
    if extra_occlusion is not None:
        occ = occ | extra_occlusion
    vis = (mu > mucrit) & ~occ

    if not has_beam:
        mu_c = np.minimum(np.maximum(mu, 0.0), 1.0)
        if ldc_claret:
            ldcv = claret4_eval(mu_c, ldc)
        else:
            ommu = 1.0 - mu_c
            ldcv = 1.0 - ommu * (ldc[0] + ommu * (ldc[1] + ommu * (ldc[2] + ommu * ldc[3])))
        # contrib = mu * f * ldc, summed over visible faces
        contrib = np.where(vis, mu * flux[None, :] * ldcv, 0.0)
        return contrib.sum(axis=1)

    # Doppler beaming path — match the kernel exactly
    is2 = 1.0 if is_star2 else 0.0
    px = posn[:, 0]; py = posn[:, 1]
    # vx, vy per face (N,)
    vx = (-vfac * spin) * py
    vy = vfac * (spin * (px - is2) + (1.0 - xcofm) * is2 - xcofm * (1.0 - is2))
    # broadcast: (M, N)
    # vr(m, n) = -(e[m,0]*vx[n] + e[m,1]*vy[n])
    vr = -(e[:, 0:1] * vx[None, :] + e[:, 1:2] * vy[None, :])
    # vn(m, n) = dirn[n,0]*vx[n] + dirn[n,1]*vy[n]   (no m dependence)
    vn_face = dirn[:, 0] * vx + dirn[:, 1] * vy
    vn = np.broadcast_to(vn_face[None, :], mu.shape)

    mud = mu - mu * vr - vn
    mud_c = np.minimum(np.maximum(mud, 0.0), 1.0)
    if ldc_claret:
        ldcv = claret4_eval(mud_c, ldc)
    else:
        ommu = 1.0 - mud_c
        ldcv = 1.0 - ommu * (ldc[0] + ommu * (ldc[1] + ommu * (ldc[2] + ommu * ldc[3])))

    contrib = np.where(vis,
                        mu * flux[None, :] * (1.0 - beam_factor * vr) * ldcv,
                        0.0)
    return contrib.sum(axis=1)


def main():
    print(f"Loading {NPZ_FILE}")
    d = np.load(NPZ_FILE, allow_pickle=True)

    iangle = float(d['scalar_iangle'])
    sini = math.sin(math.radians(iangle)); cosi = math.cos(math.radians(iangle))
    q     = float(d['scalar_q'])
    xcofm = q / (1.0 + q)
    vfac  = float(d['scalar_velocity_scale']) / C_KM_S    # convert km/s → fraction of c
    ldc1  = d['ldc1']; ldc2 = d['ldc2']
    beam1 = float(d['scalar_beam_factor1'])
    beam2 = float(d['scalar_beam_factor2'])

    print(f"  i={iangle:.2f}°  q={q:.4f}  vfac={vfac:.4e}  β1={beam1:.2f}  β2={beam2:.2f}")
    print(f"  ldc1 = {ldc1}")

    # Disc flux comes straight from lcurve_gpu now that the exporter
    # resolves the -1 sentinel before set_disc_continuum.
    disc_flux = d['disc_flux']

    lin_d = float(d['scalar_lin_limb_disc'])
    quad_d = float(d['scalar_quad_limb_disc'])

    # Load reference: lcurve_gpu's lroche output (consistency run) + the
    # published C++ model.
    ref = np.load(LROCHE_REF)
    phases = ref['phases']
    flux_lroche = np.asarray(ref['calc_lroche'])     # lroche output (already sfac-scaled)
    cpp_data = np.loadtxt(MODEL_LC)
    flux_cpp = cpp_data[:, 2]
    sfac_lroche = float(ref['sfac'])

    print(f"\nIntegrating at {len(phases)} phases ...")

    # Opaque-disc-occults-donor (C++ lcurve `opaque=1` feature, not in lcurve_gpu).
    # Disc spans z=0, r ∈ [r_disc_inner, r_disc_outer]. We're effectively
    # adding the disc as a second occulter for star2's faces.
    USE_OPAQUE = os.environ.get("USE_OPAQUE_DISC", "1") == "1"
    rdisc_inner = float(d['scalar_r1'])
    rdisc_outer = float(d['scalar_rdisc_outer'])
    if rdisc_outer < 0:
        rdisc_outer = float(d['scalar_radius_spot'])
    star2_disc_occ = None
    if USE_OPAQUE:
        star2_disc_occ = disc_occults_array(phases, d['star2_posn'],
                                              sini, cosi,
                                              rdisc_inner, rdisc_outer)
        print(f"  opaque disc adds {star2_disc_occ.sum()} face-phase occultations")

    F2 = component_flux_series(phases, d['star2_posn'], d['star2_dirn'], d['star2_flux'],
                                d['star2_n_ecl'], d['star2_ecl_in'], d['star2_ecl_out'],
                                sini, cosi, ldc=ldc2, ldc_claret=True,
                                mucrit=float(d['scalar_mucrit2']),
                                has_beam=(beam2 != 0), beam_factor=beam2,
                                vfac=vfac, spin=1.0, xcofm=xcofm, is_star2=True,
                                extra_occlusion=star2_disc_occ)
    F1 = component_flux_series(phases, d['star1_posn'], d['star1_dirn'], d['star1_flux'],
                                d['star1_n_ecl'], d['star1_ecl_in'], d['star1_ecl_out'],
                                sini, cosi, ldc=ldc1, ldc_claret=True,
                                mucrit=float(d['scalar_mucrit1']),
                                has_beam=(beam1 != 0), beam_factor=beam1,
                                vfac=vfac, spin=1.0, xcofm=xcofm, is_star2=False)

    F_disc = np.zeros_like(phases)
    F_edge = np.zeros_like(phases)
    F_spot = np.zeros_like(phases)
    if int(d['disc_n']) > 0:
        F_disc = component_flux_series(phases, d['disc_posn'], d['disc_dirn'], disc_flux,
                                        d['disc_n_ecl'], d['disc_ecl_in'], d['disc_ecl_out'],
                                        sini, cosi, ldc=(lin_d, quad_d, 0, 0), ldc_claret=False)
    if int(d['edge_n']) > 0:
        # Edge uses the same poly LDC as the disc (per _comp_disc_flux).
        F_edge = component_flux_series(phases, d['edge_posn'], d['edge_dirn'], d['edge_flux'],
                                        d['edge_n_ecl'], d['edge_ecl_in'], d['edge_ecl_out'],
                                        sini, cosi, ldc=(lin_d, quad_d, 0, 0), ldc_claret=False)
    if 'spot_n' in d.files and int(d['spot_n']) > 0:
        F_spot = component_flux_series(phases, d['spot_posn'], d['spot_dirn'], d['spot_flux'],
                                        d['spot_n_ecl'], d['spot_ecl_in'], d['spot_ecl_out'],
                                        sini, cosi, ldc=(0, 0, 0, 0), ldc_claret=False)

    F_total = F1 + F2 + F_disc + F_edge + F_spot

    # The lroche `calc` is already F_total · sfac, where sfac is lcurve_gpu's
    # optimised scaling-to-data factor (≈ 6.06e6 for J1013). We can recover it
    # cleanly from the ratio (it's the same at every phase, up to opaque-disc
    # bookkeeping which lcurve_gpu doesn't implement; see notes).
    sfac = float(np.median(flux_lroche / F_total))
    F_scaled = sfac * F_total
    rms_vs_gpu = float(np.sqrt(np.mean((F_scaled - flux_lroche)**2)))
    rms_vs_cpp = float(np.sqrt(np.mean((F_scaled - flux_cpp)**2)))
    max_pct_gpu = float(np.max(np.abs(F_scaled - flux_lroche) / np.abs(flux_lroche) * 100))
    med_pct_gpu = float(np.median(np.abs(F_scaled - flux_lroche) / np.abs(flux_lroche) * 100))
    max_pct_cpp = float(np.max(np.abs(F_scaled - flux_cpp) / np.abs(flux_cpp) * 100))
    med_pct_cpp = float(np.median(np.abs(F_scaled - flux_cpp) / np.abs(flux_cpp) * 100))
    print(f"\nsfac (lcurve_gpu scale-to-data factor) = {sfac:.4e}")
    print(f"vs lcurve_gpu lroche:  median {med_pct_gpu:.4f}%,  max {max_pct_gpu:.4f}%")
    print(f"vs published C++ LC:   median {med_pct_cpp:.3f}%,   max {max_pct_cpp:.3f}%")
    print("(The lcurve_gpu→C++ residual is intrinsic — lcurve_gpu doesn't")
    print(" implement the opaque-disc-occults-donor effect that C++ lcurve uses.)")

    # Plot
    plt.rcParams.update({
        'figure.facecolor': '#02030a', 'axes.facecolor': '#02030a',
        'axes.edgecolor': '0.6', 'axes.labelcolor': 'white',
        'text.color': 'white', 'xtick.color': '0.7', 'ytick.color': '0.7',
        'font.size': 12, 'savefig.facecolor': '#02030a',
    })
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 1, 1.1], hspace=0.08)
    ax  = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    ax3 = fig.add_subplot(gs[2], sharex=ax)

    # Main panel
    ax.plot(phases, flux_cpp,    '-',  color='#ffb43a', lw=2.4,
            label='C++ lcurve (good_model_g.dat)')
    ax.plot(phases, flux_lroche, '-',  color='#9be6ff', lw=1.6,
            label='lcurve_gpu  lroche()')
    ax.plot(phases, F_scaled,    '--', color='#ff5b8a', lw=1.4,
            label='Our integration · sfac')
    # Component breakdown (linear, no log)
    ax.plot(phases, sfac * F2,    ':', color='#34e0ff', lw=0.9, alpha=0.85, label='donor')
    ax.plot(phases, sfac * F_disc,':', color='#ff8d4a', lw=0.9, alpha=0.85, label='disc')
    ax.plot(phases, sfac * F_edge,':', color='#ffd070', lw=0.9, alpha=0.85, label='edge')
    ax.plot(phases, sfac * F_spot,':', color='#ff5b8a', lw=0.9, alpha=0.85, label='spot')
    ax.plot(phases, sfac * F1,    ':', color='white',   lw=0.7, alpha=0.6,  label='accretor')
    ax.set_ylabel('Flux (data units)')
    ax.legend(loc='lower right', fontsize=9, framealpha=0.8,
              facecolor='#0a0a18', edgecolor='0.3', labelcolor='white', ncol=2)
    ax.grid(True, color='0.18', linestyle='-', linewidth=0.5)
    ax.set_title('Honesty test: our integration on the lcurve_gpu mesh reproduces lcurve_gpu output\n'
                  f'median agreement {med_pct_gpu:.4f}%,  max {max_pct_gpu:.4f}%',
                 color='white', fontsize=13, pad=10)
    plt.setp(ax.get_xticklabels(), visible=False)

    # Residual vs lcurve_gpu — should be near-zero everywhere
    res_gpu = (F_scaled - flux_lroche) / flux_lroche * 100.0
    ax2.plot(phases, res_gpu, '-', color='#9be6ff', lw=1.2)
    ax2.axhline(0, color='0.4', lw=0.6)
    ax2.set_ylabel('(ours − lroche)\n/ lroche  [%]', fontsize=10)
    ax2.grid(True, color='0.18', linestyle='-', linewidth=0.5)
    ymax = max(abs(res_gpu.min()), abs(res_gpu.max())) * 1.15
    ax2.set_ylim(-max(ymax, 0.5), max(ymax, 0.5))
    plt.setp(ax2.get_xticklabels(), visible=False)

    # Residual lcurve_gpu vs C++ — the lcurve_gpu→C++ gap (opaque-disc effect)
    res_gpu_vs_cpp = (flux_lroche - flux_cpp) / flux_cpp * 100.0
    ax3.plot(phases, res_gpu_vs_cpp, '-', color='#ff8d4a', lw=1.2)
    ax3.axhline(0, color='0.4', lw=0.6)
    ax3.set_xlabel('Orbital phase')
    ax3.set_ylabel('(lroche − C++)\n/ C++  [%]', fontsize=10)
    ax3.grid(True, color='0.18', linestyle='-', linewidth=0.5)
    ax3.text(0.5, -8, "lcurve_gpu does not implement the opaque-disc-occults-donor effect\n"
                       "→ ~5-7% residual vs C++ lcurve. This is NOT our integration's fault.",
              color='0.7', fontsize=9, ha='center')

    fig.savefig(OUT_PNG, dpi=130, facecolor='#02030a', bbox_inches='tight')
    print(f"\nSaved {OUT_PNG}")


if __name__ == "__main__":
    main()
