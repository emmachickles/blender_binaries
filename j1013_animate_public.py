"""
J1013 orbital-phase animation — PUBLIC-FACING (astrobites article version).

Differences from j1013_animate.py:
  - Renders via j1013_render_phase_public.py (no hot spot, punchier disk).
  - Frames live in ./frames_public.
  - The LC panel shows only the observed binned data + the smooth total
    model with a phase tracker — no per-component breakdown.
  - Larger, more legible fonts; slightly more vivid color palette.

Usage:
    python j1013_animate_public.py --n 5                 # smoke test
    python j1013_animate_public.py --n 200               # full run
    python j1013_animate_public.py --n 200 --skip-render # composite only
"""

import argparse
import os
import shutil
import subprocess
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec

PROJECT_DIR = "/home/echickle/projects/blender_astro"
RENDER_SCRIPT = os.path.join(PROJECT_DIR, "j1013_render_phase_public.py")
FRAMES_DIR = os.path.join(PROJECT_DIR, "frames_public")
OUT_VIDEO = os.path.join(PROJECT_DIR, "j1013_animation_public.mp4")
LCURVE_DIR = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good"
LCURVE_BINNED = os.path.join(LCURVE_DIR, "binned.dat")
LCURVE_MODEL = os.path.join(LCURVE_DIR, "good_model_g.dat")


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
    data = np.loadtxt(LCURVE_BINNED)
    tdat, ydat, edat = data[:, 0], data[:, 2], data[:, 3]
    tmod, ymod = _load_phase_flux(LCURVE_MODEL)

    # Two cycles
    tdat2 = np.concatenate([tdat, tdat + 1])
    ydat2 = np.concatenate([ydat, ydat])
    edat2 = np.concatenate([edat, edat])
    tmod2 = np.concatenate([tmod, tmod + 1])
    ymod2 = np.concatenate([ymod, ymod])
    order = np.argsort(tmod2)
    tmod2, ymod2 = tmod2[order], ymod2[order]

    frame0 = plt.imread(os.path.join(FRAMES_DIR, "frame_0000.png"))
    img_h, img_w = frame0.shape[:2]

    # Public styling: deeper background, brighter accents, larger fonts
    plt.rcParams.update({
        'figure.facecolor': '#02030a',
        'axes.facecolor': '#02030a',
        'axes.edgecolor': 'white',
        'axes.labelcolor': 'white',
        'text.color': 'white',
        'xtick.color': 'white',
        'ytick.color': 'white',
        'font.size': 14,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13,
        'lines.linewidth': 2.4,
        'savefig.facecolor': '#02030a',
    })

    fig_w_in = 12.0
    img_ax_height_in = fig_w_in * img_h / img_w
    lc_ax_height_in = 3.2
    fig_h_in = img_ax_height_in + lc_ax_height_in + 0.5

    fig = plt.figure(figsize=(fig_w_in, fig_h_in))
    gs = GridSpec(2, 1,
                  height_ratios=[img_ax_height_in, lc_ax_height_in],
                  hspace=0.08)
    ax_img = fig.add_subplot(gs[0])
    ax_lc = fig.add_subplot(gs[1])

    ax_img.axis('off')
    img_artist = ax_img.imshow(frame0)

    # Observed light curve panel — vivid cyan data, warm gold model line,
    # red phase tracker. Color palette chosen for high contrast on a dark
    # background and for color-blind friendliness.
    DATA_COLOR  = '#3ee05a'   # bright green for observed points (g band)
    MODEL_COLOR = '#ffb43a'   # warm gold for the smooth model
    DOT_COLOR   = '#ff3b6a'   # punchy pink-red for the phase tracker

    ax_lc.errorbar(tdat2, ydat2, edat2, c=DATA_COLOR, ls='',
                   elinewidth=1.1, alpha=0.85, marker='o', ms=3.5,
                   markeredgewidth=0, label='Observed', zorder=3)
    ax_lc.plot(tmod2, ymod2, '-', c=MODEL_COLOR, lw=2.6,
               alpha=0.95, zorder=4, label='Model fit')

    dot, = ax_lc.plot([], [], marker='o', c=DOT_COLOR,
                       markersize=14, markeredgecolor='white',
                       markeredgewidth=1.5, zorder=10, ls='')

    ax_lc.set_xlim(0, 2)
    span = np.max(ymod2) - np.min(ymod2)
    ax_lc.set_ylim(np.min(ymod2) - 0.08 * span, np.max(ymod2) + 0.12 * span)
    ax_lc.set_xlabel('Orbital Phase')
    ax_lc.set_ylabel('Relative Brightness')
    ax_lc.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_lc.spines['top'].set_visible(False)
    ax_lc.spines['right'].set_visible(False)
    ax_lc.grid(True, alpha=0.18, color='white')
    leg = ax_lc.legend(loc='upper right', ncol=2, frameon=False,
                       labelcolor='white')
    for txt in leg.get_texts():
        txt.set_fontweight('semibold')

    # Public-friendly title — name first, then short description
    fig.suptitle("ATLAS J1013$-$4516   |   an 8.56-minute eclipsing white-dwarf binary",
                 color='white', y=0.995, fontsize=16, fontweight='semibold')

    def update(i):
        frame_idx = i % n_frames
        cycle = i // n_frames
        phase = frame_idx / n_frames + cycle
        img = plt.imread(os.path.join(FRAMES_DIR, f"frame_{frame_idx:04d}.png"))
        img_artist.set_data(img)
        idx = int(np.argmin(np.abs(tmod2 - phase)))
        dot.set_data([tmod2[idx]], [ymod2[idx]])
        return img_artist, dot

    total_frames = n_frames * 2
    ani = animation.FuncAnimation(
        fig, update, frames=total_frames, blit=True, interval=50)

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
                 savefig_kwargs={'facecolor': '#02030a'})
    else:
        if out_path.endswith(".mp4"):
            out_path = out_path.replace(".mp4", ".gif")
            print(f"ffmpeg not found — falling back to GIF: {out_path}")
        writer = animation.PillowWriter(fps=20)
        print(f"Writing {out_path} ({total_frames} frames @ 20 fps, Pillow) ...")
        ani.save(out_path, writer=writer, dpi=100,
                 savefig_kwargs={'facecolor': '#02030a'})
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5,
                    help="Number of phase frames (default 5 for smoke test)")
    ap.add_argument("--skip-render", action="store_true",
                    help="Skip Blender step and composite existing frames")
    ap.add_argument("--output", default=None, help="Override output path")
    ap.add_argument("--blender", default="blender", help="Path to Blender binary")
    args = ap.parse_args()

    out_path = args.output or (
        OUT_VIDEO if args.n >= 100
        else os.path.join(PROJECT_DIR, f"j1013_animation_public_smoke{args.n}.mp4")
    )

    if not args.skip_render:
        render_frames(args.n, blender_bin=args.blender)
    build_composite(args.n, out_path)


if __name__ == "__main__":
    main()
