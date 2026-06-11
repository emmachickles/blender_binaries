"""
J1013 CLAY animation driver — honest lcurve_gpu mesh, no artistic skin.

Identical to j1013_animate_lcurve_kurz.py, but renders the lcurve mesh in
CLAY_MODE (matte Principled BSDF materials under a single sun lamp, no
emission, no bloom, no decorative stars). The result is a clay-model view
of the EXACT geometry that produces the light curve, composited with the
same phase-folded light-curve panel below.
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
FRAMES_DIR      = os.path.join(PROJECT_DIR, "frames_lcurve_clay")
OUT_VIDEO       = os.path.join(PROJECT_DIR, "j1013_animation_lcurve_clay.mp4")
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
        print(f"[{i+1}/{n_frames}] phase={phase:.4f} rendering (clay) ...")
        t_frame = time.time()
        env = dict(os.environ)
        env["CLAY_MODE"] = "1"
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


def build_composite(n_frames, out_path, fps=20, cycles=2, components=False):
    import j1013_lc_panel as lcp
    lc = lcp.load_lc(components=components)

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

    dot = lcp.setup_lc_axis(ax_lc, lc, components=components)

    subtitle = ("honest lcurve mesh (clay render) — model components"
                if components else "honest lcurve mesh (clay render)")
    fig.suptitle(f"ATLAS J1013$-$4516   |   {subtitle}",
                 color='white', y=0.995, fontsize=15, fontweight='semibold')

    def update(i):
        idx = i % n_frames
        cycle = i // n_frames
        phase = idx / n_frames + cycle
        img = plt.imread(os.path.join(FRAMES_DIR, f"frame_{idx:04d}.png"))
        img_artist.set_data(img)
        dx, dy = lcp.dot_xy(lc, phase)
        dot.set_data([dx], [dy])
        return img_artist, dot

    total = n_frames * cycles
    ani = animation.FuncAnimation(fig, update, frames=total,
                                    blit=True, interval=1000.0 / fps)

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
            fps=fps, bitrate=4000, codec='h264',
            extra_args=['-pix_fmt', 'yuv420p'])
        print(f"Writing {out_path} ({total} frames @ 20 fps, ffmpeg) ...")
        ani.save(out_path, writer=writer, dpi=120,
                  savefig_kwargs={'facecolor': '#02030a'})
    else:
        if out_path.endswith(".mp4"):
            out_path = out_path.replace(".mp4", ".gif")
            print(f"ffmpeg not found — falling back to GIF: {out_path}")
        writer = animation.PillowWriter(fps=fps)
        ani.save(out_path, writer=writer, dpi=100,
                  savefig_kwargs={'facecolor': '#02030a'})
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--fps", type=int, default=20,
                    help="playback frames/sec (lower = slower)")
    ap.add_argument("--cycles", type=int, default=2,
                    help="number of orbital cycles to play")
    ap.add_argument("--components", action="store_true",
                    help="show model-component decomposition in the LC panel")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--output", default=None)
    ap.add_argument("--blender", default="blender")
    args = ap.parse_args()

    out_path = args.output or (
        OUT_VIDEO if args.n >= 100
        else os.path.join(PROJECT_DIR, f"j1013_animation_lcurve_clay_smoke{args.n}.mp4"))

    if not args.skip_render:
        render_frames(args.n, blender_bin=args.blender)
    build_composite(args.n, out_path, fps=args.fps, cycles=args.cycles,
                    components=args.components)


if __name__ == "__main__":
    main()
