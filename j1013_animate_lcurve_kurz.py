"""
J1013 animation driver — honest lcurve_gpu mesh + Kurzgesagt skin.

Renders 200 phases of the lcurve-mesh-driven Blender scene, then
composites each frame with a phase-folded light-curve panel showing the
ACTUAL lcurve_gpu model (`good_model_g.dat`) — so the visualization and
the LC come from the same physics.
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

PROJECT_DIR     = "/home/echickle/projects/blender_astro"
RENDER_SCRIPT   = os.path.join(PROJECT_DIR, "j1013_render_lcurve_kurz.py")
FRAMES_DIR      = os.path.join(PROJECT_DIR, "frames_lcurve_kurz")
OUT_VIDEO       = os.path.join(PROJECT_DIR, "j1013_animation_lcurve.mp4")
LCURVE_DIR      = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good"
LCURVE_BINNED   = os.path.join(LCURVE_DIR, "binned.dat")
LCURVE_MODEL    = os.path.join(LCURVE_DIR, "good_model_g.dat")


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
        env = dict(os.environ); env.setdefault("BLENDER_FORCE_CPU", "1")
        cmd = [blender_bin, "--background", "--python", RENDER_SCRIPT,
               "--", str(phase), str(i), FRAMES_DIR]
        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if result.returncode != 0 or not os.path.exists(out_path):
            print("--- Blender stdout ---")
            print(result.stdout[-2000:])
            print("--- Blender stderr ---")
            print(result.stderr[-2000:])
            raise RuntimeError(f"Frame {i} render failed")
        print(f"    done in {time.time() - t_frame:.1f}s")
    print(f"All {n_frames} frames rendered in {time.time() - t0:.1f}s")


def build_composite(n_frames, out_path):
    data = np.loadtxt(LCURVE_BINNED)
    tdat, ydat, edat = data[:, 0], data[:, 2], data[:, 3]
    model = np.loadtxt(LCURVE_MODEL)
    tmod, ymod = model[:, 0], model[:, 2]

    tdat2 = np.concatenate([tdat, tdat + 1])
    ydat2 = np.concatenate([ydat, ydat])
    edat2 = np.concatenate([edat, edat])
    tmod2 = np.concatenate([tmod, tmod + 1])
    ymod2 = np.concatenate([ymod, ymod])
    order = np.argsort(tmod2)
    tmod2, ymod2 = tmod2[order], ymod2[order]

    frame0 = plt.imread(os.path.join(FRAMES_DIR, "frame_0000.png"))
    img_h, img_w = frame0.shape[:2]

    plt.rcParams.update({
        'figure.facecolor': '#02030a', 'axes.facecolor': '#02030a',
        'axes.edgecolor': 'white', 'axes.labelcolor': 'white',
        'text.color': 'white', 'xtick.color': 'white', 'ytick.color': 'white',
        'font.size': 13, 'axes.labelsize': 15, 'axes.titlesize': 16,
        'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
        'lines.linewidth': 2.2, 'savefig.facecolor': '#02030a',
    })
    fig_w_in = 12.0
    img_h_in = fig_w_in * img_h / img_w
    lc_h_in  = 3.0
    fig_h_in = img_h_in + lc_h_in + 0.4
    fig = plt.figure(figsize=(fig_w_in, fig_h_in))
    gs = GridSpec(2, 1, height_ratios=[img_h_in, lc_h_in], hspace=0.08)
    ax_img = fig.add_subplot(gs[0])
    ax_lc  = fig.add_subplot(gs[1])
    ax_img.axis('off')
    img_artist = ax_img.imshow(frame0)

    DATA_C  = '#3ee05a'    # g-band green
    MODEL_C = '#ffb43a'    # warm gold
    DOT_C   = '#ff3b6a'    # phase tracker
    ax_lc.errorbar(tdat2, ydat2, edat2, c=DATA_C, ls='', elinewidth=1.0,
                    alpha=0.8, marker='o', ms=3.5, markeredgewidth=0,
                    label='Observed (g band)', zorder=3)
    ax_lc.plot(tmod2, ymod2, '-', c=MODEL_C, lw=2.4, alpha=0.95, zorder=4,
                label='lcurve model fit')
    dot, = ax_lc.plot([], [], 'o', c=DOT_C, ms=12, markeredgecolor='white',
                      markeredgewidth=1.4, zorder=10, ls='')
    ax_lc.set_xlim(0, 2)
    span = np.max(ymod2) - np.min(ymod2)
    ax_lc.set_ylim(np.min(ymod2) - 0.08 * span, np.max(ymod2) + 0.12 * span)
    ax_lc.set_xlabel('Orbital Phase')
    ax_lc.set_ylabel('Relative Brightness')
    ax_lc.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_lc.spines['top'].set_visible(False)
    ax_lc.spines['right'].set_visible(False)
    ax_lc.grid(True, alpha=0.18, color='white')
    ax_lc.legend(loc='upper right', ncol=2, frameon=False, labelcolor='white')

    fig.suptitle("ATLAS J1013$-$4516   |   honest lcurve mesh + visual skin",
                 color='white', y=0.995, fontsize=15, fontweight='semibold')

    def update(i):
        idx = i % n_frames
        cycle = i // n_frames
        phase = idx / n_frames + cycle
        img = plt.imread(os.path.join(FRAMES_DIR, f"frame_{idx:04d}.png"))
        img_artist.set_data(img)
        k = int(np.argmin(np.abs(tmod2 - phase)))
        dot.set_data([tmod2[k]], [ymod2[k]])
        return img_artist, dot

    total = n_frames * 2
    ani = animation.FuncAnimation(fig, update, frames=total,
                                    blit=True, interval=50)

    # Find ffmpeg: first PATH, then imageio_ffmpeg's bundled binary.
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        try:
            import imageio_ffmpeg as _imf
            ffmpeg_path = _imf.get_ffmpeg_exe()
        except Exception:
            ffmpeg_path = None
    if ffmpeg_path and out_path.endswith(".mp4"):
        matplotlib.rcParams['animation.ffmpeg_path'] = ffmpeg_path
        writer = animation.FFMpegWriter(
            fps=20, bitrate=4000, codec='h264',
            extra_args=['-pix_fmt', 'yuv420p'])
        print(f"Writing {out_path} ({total} frames @ 20 fps, ffmpeg) ...")
        ani.save(out_path, writer=writer, dpi=120,
                  savefig_kwargs={'facecolor': '#02030a'})
    else:
        if out_path.endswith(".mp4"):
            out_path = out_path.replace(".mp4", ".gif")
            print(f"ffmpeg not found — falling back to GIF: {out_path}")
        writer = animation.PillowWriter(fps=20)
        ani.save(out_path, writer=writer, dpi=100,
                  savefig_kwargs={'facecolor': '#02030a'})
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--output", default=None)
    ap.add_argument("--blender", default="blender")
    args = ap.parse_args()

    out_path = args.output or (
        OUT_VIDEO if args.n >= 100
        else os.path.join(PROJECT_DIR, f"j1013_animation_lcurve_smoke{args.n}.mp4"))

    if not args.skip_render:
        render_frames(args.n, blender_bin=args.blender)
    build_composite(args.n, out_path)


if __name__ == "__main__":
    main()
