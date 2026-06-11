"""
Shared light-curve panel for the J1013 clay animations.

Loads the lcurve g-band model + binned data and (optionally) the per-
component model light curves (donor / disc / hot spot / accretor) so the
bottom panel can show the full decomposition. Colours match the clay
render components.
"""

import os
import numpy as np

LCURVE_DIR = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good"

# component key -> (legend label, colour) ; colours match the clay materials
COMP_STYLE = [
    ('disc',  'Disc',     '#e88c47'),
    ('star2', 'Donor',    '#6fa0f0'),
    ('spot',  'Hot spot', '#e659d9'),
    ('star1', 'Accretor', '#cfd6e6'),
]
DATA_C, MODEL_C, DOT_C = '#3ee05a', '#ffb43a', '#ff3b6a'


def _dbl(t, y):
    t2 = np.concatenate([t, t + 1.0]); y2 = np.concatenate([y, y])
    o = np.argsort(t2)
    return t2[o], y2[o]


def load_lc(components=False):
    d = np.loadtxt(os.path.join(LCURVE_DIR, "binned.dat"))
    tdat2 = np.concatenate([d[:, 0], d[:, 0] + 1])
    ydat2 = np.concatenate([d[:, 2], d[:, 2]])
    edat2 = np.concatenate([d[:, 3], d[:, 3]])
    m = np.loadtxt(os.path.join(LCURVE_DIR, "good_model_g.dat"))
    tmod2, ymod2 = _dbl(m[:, 0], m[:, 2])
    comps = None
    if components:
        comps = {}
        for key, _, _ in COMP_STYLE:
            mc = np.loadtxt(os.path.join(LCURVE_DIR, f"good_model_g_{key}.dat"))
            comps[key] = _dbl(mc[:, 0], mc[:, 2])
    return dict(tdat2=tdat2, ydat2=ydat2, edat2=edat2,
                tmod2=tmod2, ymod2=ymod2, comps=comps)


def setup_lc_axis(ax, lc, components=False):
    """Draw the static LC panel content; return the phase-tracker dot artist."""
    ax.errorbar(lc['tdat2'], lc['ydat2'], lc['edat2'], c=DATA_C, ls='',
                elinewidth=1.0, alpha=0.8, marker='o', ms=3.5,
                markeredgewidth=0, label='Observed (g)', zorder=3)
    if components and lc['comps']:
        for key, label, col in COMP_STYLE:
            tc, yc = lc['comps'][key]
            if np.max(yc) < 1e-3:
                label += ' (≈0)'
            ax.plot(tc, yc, '-', c=col, lw=1.8, alpha=0.92, zorder=4, label=label)
    ax.plot(lc['tmod2'], lc['ymod2'], '-', c=MODEL_C, lw=2.6, alpha=0.97,
            zorder=5, label='Model (total)')
    dot, = ax.plot([], [], 'o', c=DOT_C, ms=12, markeredgecolor='white',
                   markeredgewidth=1.4, zorder=10, ls='')
    ax.set_xlim(0, 2)
    span = np.max(lc['ymod2']) - np.min(lc['ymod2'])
    ymin = 0.0 if components else np.min(lc['ymod2']) - 0.08 * span
    ax.set_ylim(ymin, np.max(lc['ymod2']) + 0.12 * span)
    ax.set_xlabel('Orbital Phase'); ax.set_ylabel('Relative Brightness')
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.18, color='white')
    ax.legend(loc='upper right', ncol=3 if components else 2, frameon=False,
              labelcolor='white', fontsize=10)
    return dot


def dot_xy(lc, phase):
    k = int(np.argmin(np.abs(lc['tmod2'] - phase)))
    return lc['tmod2'][k], lc['ymod2'][k]
