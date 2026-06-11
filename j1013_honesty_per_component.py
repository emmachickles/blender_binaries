"""
Per-component honesty test: compare OUR per-face integration of each
component (donor, accretor, disc, spot) against the same component as
output by C++ lcurve (`good_model_g_{star1,star2,disc,spot}.dat`).

This is a stronger test than the total light curve because errors in
one component can be hidden by another. With per-component matching,
we know each integration is faithful.
"""

import os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from j1013_honesty_test import (
    NPZ_FILE, C_KM_S, earth_vec, component_flux_series, disc_occults_array,
)

LCURVE_DIR = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good"
OUT_PNG    = "/home/echickle/projects/blender_astro/j1013_honesty_per_component.png"

# Per-component model files from C++ lcurve
COMP_FILES = {
    'star2 (donor)':  ('good_model_g_star2.dat',          '#34e0ff'),
    'star1 (accretor)': ('good_model_g_star1.dat',         '#ffffff'),
    'disc':           ('good_model_g_disc.dat',            '#ff8d4a'),
    'spot':           ('good_model_g_spot.dat',            '#ff5b8a'),
}


def main():
    d = np.load(NPZ_FILE, allow_pickle=True)
    iangle = float(d['scalar_iangle'])
    sini = math.sin(math.radians(iangle)); cosi = math.cos(math.radians(iangle))
    q = float(d['scalar_q'])
    xcofm = q / (1.0 + q)
    vfac = float(d['scalar_velocity_scale']) / C_KM_S
    ldc1 = d['ldc1']; ldc2 = d['ldc2']
    beam1 = float(d['scalar_beam_factor1']); beam2 = float(d['scalar_beam_factor2'])
    lin_d  = float(d['scalar_lin_limb_disc'])
    quad_d = float(d['scalar_quad_limb_disc'])

    # phases from the published model file
    cpp_total = np.loadtxt(os.path.join(LCURVE_DIR, 'good_model_g.dat'))
    phases = cpp_total[:, 0]

    # Our per-component integrations
    rdisc_inner = float(d['scalar_r1'])
    rdisc_outer = float(d['scalar_rdisc_outer'])
    if rdisc_outer < 0:
        rdisc_outer = float(d['scalar_radius_spot'])
    star2_disc_occ = disc_occults_array(phases, d['star2_posn'], sini, cosi,
                                          rdisc_inner, rdisc_outer)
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
    Fd = component_flux_series(phases, d['disc_posn'], d['disc_dirn'], d['disc_flux'],
                                d['disc_n_ecl'], d['disc_ecl_in'], d['disc_ecl_out'],
                                sini, cosi, ldc=(lin_d, quad_d, 0, 0), ldc_claret=False)
    Fe = component_flux_series(phases, d['edge_posn'], d['edge_dirn'], d['edge_flux'],
                                d['edge_n_ecl'], d['edge_ecl_in'], d['edge_ecl_out'],
                                sini, cosi, ldc=(lin_d, quad_d, 0, 0), ldc_claret=False)
    Fs = component_flux_series(phases, d['spot_posn'], d['spot_dirn'], d['spot_flux'],
                                d['spot_n_ecl'], d['spot_ecl_in'], d['spot_ecl_out'],
                                sini, cosi, ldc=(0, 0, 0, 0), ldc_claret=False)

    ours = {
        'star2 (donor)':    F2,
        'star1 (accretor)': F1,
        'disc':             Fd + Fe,    # cpp lcurve lumps these into "disc"
        'spot':             Fs,
    }

    plt.rcParams.update({
        'figure.facecolor': '#02030a', 'axes.facecolor': '#02030a',
        'axes.edgecolor': '0.6', 'axes.labelcolor': 'white',
        'text.color': 'white', 'xtick.color': '0.7', 'ytick.color': '0.7',
        'font.size': 11, 'savefig.facecolor': '#02030a',
    })
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True)
    axes = axes.ravel()
    for k, (name, (fname, color)) in enumerate(COMP_FILES.items()):
        cpp = np.loadtxt(os.path.join(LCURVE_DIR, fname))
        cpp_flux = cpp[:, 2]
        our_flux = ours[name]
        # Single overall scale per component
        if cpp_flux.max() > 0 and our_flux.max() > 0:
            scale = np.dot(our_flux, cpp_flux) / np.dot(our_flux, our_flux)
        else:
            scale = 0.0
        our_scaled = our_flux * scale

        ax = axes[k]
        ax.plot(phases, cpp_flux,    '-',  color=color,    lw=2.4, label='C++ lcurve')
        ax.plot(phases, our_scaled, '--', color='#ff5b8a', lw=1.4, label='Our integration · scale')
        ax.set_title(name, color='white', fontsize=13, pad=6)
        ax.set_ylabel('Flux (model units)')
        ax.grid(True, color='0.18', linewidth=0.4)
        ax.legend(loc='lower right', fontsize=9, framealpha=0.7,
                   facecolor='#0a0a18', edgecolor='0.3', labelcolor='white')
        # Residual stat
        nonzero = cpp_flux > 1e-12 * cpp_flux.max()
        if nonzero.any():
            res_pct = np.abs(our_scaled - cpp_flux)[nonzero] / np.abs(cpp_flux)[nonzero] * 100
            ax.text(0.02, 0.95,
                    f'median residual: {np.median(res_pct):.2f}%\n'
                    f'max residual:    {res_pct.max():.2f}%',
                    transform=ax.transAxes, color='white', fontsize=10,
                    va='top', ha='left',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#0a0a18',
                              edgecolor='0.3'))

    for ax in axes[2:]:
        ax.set_xlabel('Orbital phase')

    fig.suptitle('Honesty test, per component: our integration vs. C++ lcurve',
                 color='white', fontsize=15, fontweight='semibold', y=0.995)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140, facecolor='#02030a')
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
