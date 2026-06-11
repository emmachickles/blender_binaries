"""
J1013 orbital-phase animation driver.

Pipeline:
  1. Render N Blender frames at evenly-spaced orbital phases by calling
     j1013_render_phase.py once per frame.
  2. Composite each frame with a phase-folded light-curve panel (red dot
     tracks the current orbital phase) and write an MP4.

Usage:
    python j1013_animate.py --n 5                # smoke test
    python j1013_animate.py --n 200              # full run
    python j1013_animate.py --n 200 --skip-render  # composite existing frames
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec

PROJECT_DIR = "/home/echickle/projects/blender_astro"
RENDER_SCRIPT = os.path.join(PROJECT_DIR, "j1013_render_phase.py")
FRAMES_DIR = os.path.join(PROJECT_DIR, "frames")
OUT_VIDEO = os.path.join(PROJECT_DIR, "j1013_animation.mp4")
LCURVE_DIR = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good"
LCURVE_BINNED = os.path.join(LCURVE_DIR, "binned.dat")
LCURVE_MODEL = os.path.join(LCURVE_DIR, "good_model_g.dat")
LCURVE_COMPONENTS = [
    # filename, label, color (matches Blender scene where possible)
    ("good_model_g_disc.dat",  "Disc",        "#ff8c2a"),
    ("good_model_g_star2.dat", "Donor",       "#f0e0c8"),
    ("good_model_g_spot.dat",  "Bright spot", "#7ab8ff"),
    ("good_model_g_star1.dat", "Accretor",    "#cfe5ff"),
]


def render_frames(n_frames, blender_bin="blender"):
    os.makedirs(FRAMES_DIR, exist_ok=True)
    t0 = time.time()
    for i in range(n_frames):
        phase = i / n_frames
        out_path = os.path.join(FRAMES_DIR, f"frame_{i:04d}.png")
        if os.path.exists(out_path):
            print(f"[{i+1}/{n_frames}] phase={phase:.4f} (exists, skip)")
            continue
        print(f"[{i+1}/{n_frames}] phase={phase:.4f} rendering ...")
        t_frame = time.time()
        cmd = [
            blender_bin, "--background", "--python", RENDER_SCRIPT,
            "--", str(phase), str(i), FRAMES_DIR,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 or not os.path.exists(out_path):
            print("--- Blender stdout ---")
            print(result.stdout[-2000:])
            print("--- Blender stderr ---")
            print(result.stderr[-2000:])
            raise RuntimeError(f"Frame {i} render failed")
        print(f"    done in {time.time() - t_frame:.1f}s")
    print(f"All {n_frames} frames rendered in {time.time() - t0:.1f}s")


def _load_phase_flux(path):
    arr = np.loadtxt(path)
    return arr[:, 0], arr[:, 2]


def build_composite(n_frames, out_path):
    # Load phase-folded data + total model
    data = np.loadtxt(LCURVE_BINNED)
    tdat, ydat, edat = data[:, 0], data[:, 2], data[:, 3]
    tmod, ymod = _load_phase_flux(LCURVE_MODEL)

    # Load per-component models (filter out the accretor if its flux is
    # numerically zero — for J1013 it's ~1e-23, would clutter the panel).
    components = []
    for fname, label, color in LCURVE_COMPONENTS:
        cphase, cflux = _load_phase_flux(os.path.join(LCURVE_DIR, fname))
        if np.max(cflux) < 1e-6:
            print(f"  skipping component {label!r}: max flux {np.max(cflux):.2e}")
            continue
        components.append((label, color, cphase, cflux))

    # Show two cycles
    def tile2(p, y):
        return np.concatenate([p, p + 1]), np.concatenate([y, y])

    tdat2 = np.concatenate([tdat, tdat + 1])
    ydat2 = np.concatenate([ydat, ydat])
    edat2 = np.concatenate([edat, edat])
    tmod2, ymod2 = tile2(tmod, ymod)
    components2 = [(label, color, *tile2(p, y))
                   for (label, color, p, y) in components]

    # Read first frame to size the figure
    frame0 = plt.imread(os.path.join(FRAMES_DIR, "frame_0000.png"))
    img_h, img_w = frame0.shape[:2]

    # Set plot styles (white-on-black, like the reference)
    plt.rcParams.update({
        'figure.facecolor': 'black',
        'axes.facecolor': 'black',
        'axes.edgecolor': 'white',
        'axes.labelcolor': 'white',
        'text.color': 'white',
        'xtick.color': 'white',
        'ytick.color': 'white',
        'grid.color': '0.35',
        'lines.linewidth': 2.0,
        'savefig.facecolor': 'black',
    })

    # Figure: image on top, LC strip on bottom. Match image aspect ratio.
    fig_w_in = 12.0
    img_ax_height_in = fig_w_in * img_h / img_w
    lc_ax_height_in = 3.0
    fig_h_in = img_ax_height_in + lc_ax_height_in

    fig = plt.figure(figsize=(fig_w_in, fig_h_in))
    gs = GridSpec(2, 1, height_ratios=[img_ax_height_in, lc_ax_height_in],
                  hspace=0.05)
    ax_img = fig.add_subplot(gs[0])
    ax_lc = fig.add_subplot(gs[1])

    ax_img.axis('off')
    img_artist = ax_img.imshow(frame0)

    # Phase-folded LC panel
    # Stacked semi-transparent fills for components (cumulative bottom→top),
    # plus a solid line per component on top, plus the total model in white,
    # plus the binned data with error bars.
    cumulative = np.zeros_like(components2[0][2]) if components2 else None
    for (label, color, cphase, cflux) in components2:
        if cumulative is None:
            cumulative = np.zeros_like(cphase)
        # Sort by phase so fill_between is well-defined
        order = np.argsort(cphase)
        p_sorted = cphase[order]
        c_sorted = cflux[order]
        cum_sorted = cumulative[order]
        ax_lc.fill_between(p_sorted, cum_sorted, cum_sorted + c_sorted,
                            color=color, alpha=0.35, lw=0,
                            label=label, zorder=2)
        ax_lc.plot(p_sorted, c_sorted, '-', color=color, lw=1.2,
                   alpha=0.95, zorder=3)
        cumulative = cumulative + cflux

    ax_lc.plot(tmod2, ymod2, '-', c='white', lw=1.6, zorder=5,
               label='Total model')
    ax_lc.errorbar(tdat2, ydat2, edat2, c='#7cf07c', ls='', elinewidth=1,
                   alpha=0.7, marker='.', ms=2.5, zorder=4, label='Binned data')
    dot, = ax_lc.plot([], [], 'o', c='red', ms=10, zorder=10)

    ax_lc.set_xlim(0, 2)
    ymax = max(np.max(ymod2), np.max(cumulative) if cumulative is not None else 0)
    ymin = 0.0
    pad = 0.05 * (ymax - ymin)
    ax_lc.set_ylim(ymin, ymax + pad)
    ax_lc.set_xlabel('Orbital Phase')
    ax_lc.set_ylabel('Relative Flux')
    ax_lc.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_lc.spines['top'].set_visible(False)
    ax_lc.spines['right'].set_visible(False)
    ax_lc.legend(loc='upper right', ncol=5, fontsize=8, frameon=False,
                 labelcolor='white')

    # Title with orbital period
    fig.suptitle("ATLAS J1013$-$4516  |  $P_{\\rm orb}=8.56$ min",
                 color='white', y=0.995, fontsize=13)

    def update(i):
        # We show each frame twice — once at phase i/N (in cycle 0..1) and
        # again at phase (i/N + 1) (in cycle 1..2) — so the dot makes two
        # full traversals while the binary rotates twice.
        frame_idx = i % n_frames
        cycle = i // n_frames  # 0 or 1
        phase = frame_idx / n_frames + cycle

        img = plt.imread(os.path.join(FRAMES_DIR, f"frame_{frame_idx:04d}.png"))
        img_artist.set_data(img)

        # Place dot on the model curve at the current phase
        idx = int(np.argmin(np.abs(tmod2 - phase)))
        dot.set_data([tmod2[idx]], [ymod2[idx]])
        return img_artist, dot

    total_frames = n_frames * 2
    ani = animation.FuncAnimation(
        fig, update, frames=total_frames, blit=True, interval=50)

    # Prefer MP4 (smaller, ubiquitous). Fall back to GIF if ffmpeg is missing.
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        try:
            import imageio_ffmpeg as _imf
            ffmpeg_path = _imf.get_ffmpeg_exe()
        except Exception:
            ffmpeg_path = None
    has_ffmpeg = ffmpeg_path is not None
    if has_ffmpeg and out_path.endswith(".mp4"):
        matplotlib.rcParams['animation.ffmpeg_path'] = ffmpeg_path
        writer = animation.FFMpegWriter(
            fps=20, bitrate=4000, codec='h264',
            extra_args=['-pix_fmt', 'yuv420p'])
        print(f"Writing {out_path} ({total_frames} frames @ 20 fps, ffmpeg) ...")
        ani.save(out_path, writer=writer, dpi=120,
                 savefig_kwargs={'facecolor': 'black'})
    else:
        if out_path.endswith(".mp4"):
            out_path = out_path.replace(".mp4", ".gif")
            print(f"ffmpeg not found — falling back to GIF: {out_path}")
        writer = animation.PillowWriter(fps=20)
        print(f"Writing {out_path} ({total_frames} frames @ 20 fps, Pillow) ...")
        ani.save(out_path, writer=writer, dpi=100,
                 savefig_kwargs={'facecolor': 'black'})
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5,
                    help="Number of phase frames (default 5 for smoke test)")
    ap.add_argument("--skip-render", action="store_true",
                    help="Skip Blender step and composite existing frames")
    ap.add_argument("--output", default=None,
                    help="Override output mp4 path")
    ap.add_argument("--blender", default="blender",
                    help="Path to Blender binary")
    args = ap.parse_args()

    out_path = args.output or (
        OUT_VIDEO if args.n >= 100
        else os.path.join(PROJECT_DIR, f"j1013_animation_smoke{args.n}.mp4")
    )

    if not args.skip_render:
        render_frames(args.n, blender_bin=args.blender)
    build_composite(args.n, out_path)


if __name__ == "__main__":
    main()
