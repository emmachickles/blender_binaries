"""
J1013 CLAY animation — BIRD'S-EYE (top-down) view, two modes:

  sweep : binary STATIC, line of sight ROTATES around it (corotating frame).
          One render + rotating dashed-sightline overlay.
  spin  : binary ROTATES, line of sight FIXED toward Earth (inertial/observer
          frame). N renders (camera rolled by phase) + fixed sightline overlay.

Optionally (--components) the bottom panel shows the lcurve model decomposed
into donor / disc / hot spot / accretor contributions.
"""

import argparse
import os
import shutil
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec

import j1013_lc_panel as lcp

PROJECT_DIR   = "/home/echickle/projects/blender_astro"
RENDER_SCRIPT = os.path.join(PROJECT_DIR, "j1013_render_lcurve_kurz.py")
NPZ_FILE      = os.path.join(PROJECT_DIR, "j1013_lcurve_mesh.npz")

SCALE       = 8.0      # must match j1013_render_lcurve_kurz.py
ORTHO_SCALE = 26.0     # must match TOPDOWN_SCALE in the render
RES_X, RES_Y = 1280, 720
LOS_C = '#6fe3ff'


def _frames_dir(mode):
    return os.path.join(PROJECT_DIR, f"frames_lcurve_clay_topdown_{mode}")


def render_frames(mode, n_frames, blender_bin="blender"):
    fdir = _frames_dir(mode)
    os.makedirs(fdir, exist_ok=True)
    n = 1 if mode == "sweep" else n_frames
    for i in range(n):
        phase = 0.0 if mode == "sweep" else i / n_frames
        out = os.path.join(fdir, f"frame_{i:04d}.png")
        if os.path.exists(out):
            print(f"[{i+1}/{n}] phase={phase:.3f} (exists)"); continue
        print(f"[{i+1}/{n}] phase={phase:.3f} rendering (topdown {mode}) ...")
        env = dict(os.environ)
        env["CLAY_MODE"] = "1"; env["TOPDOWN"] = "1"
        env["TOPDOWN_SCALE"] = str(ORTHO_SCALE)
        env["TOPDOWN_SPIN"] = "1" if mode == "spin" else "0"
        cmd = [blender_bin, "--background", "--python", RENDER_SCRIPT,
               "--", str(phase), str(i), fdir]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if r.returncode != 0 or not os.path.exists(out):
            print(r.stdout[-1500:]); print(r.stderr[-1500:])
            raise RuntimeError(f"topdown {mode} frame {i} failed")
    print(f"rendered {n} {mode} frame(s)")


def _world_to_px(x, y, com_x):
    ppu = RES_X / ORTHO_SCALE
    return RES_X / 2.0 + (x - com_x) * ppu, RES_Y / 2.0 - y * ppu


def build(mode, n_frames, out_path, fps=20, cycles=2, components=False):
    q = float(np.load(NPZ_FILE, allow_pickle=True)['scalar_q'])
    com_x = SCALE * q / (1.0 + q)
    fdir = _frames_dir(mode)
    lc = lcp.load_lc(components=components)

    f0 = plt.imread(os.path.join(fdir, "frame_0000.png"))
    img_h, img_w = f0.shape[:2]

    plt.rcParams.update({
        'figure.facecolor': '#02030a', 'axes.facecolor': '#02030a',
        'axes.edgecolor': 'white', 'axes.labelcolor': 'white',
        'text.color': 'white', 'xtick.color': 'white', 'ytick.color': 'white',
        'font.size': 13, 'axes.labelsize': 15, 'xtick.labelsize': 12,
        'ytick.labelsize': 12, 'legend.fontsize': 12, 'savefig.facecolor': '#02030a',
    })
    fig_w_in = 12.0
    img_h_in = fig_w_in * img_h / img_w
    fig = plt.figure(figsize=(fig_w_in, img_h_in + 3.0 + 0.4))
    gs = GridSpec(2, 1, height_ratios=[img_h_in, 3.0], hspace=0.08)
    ax_img = fig.add_subplot(gs[0]); ax_lc = fig.add_subplot(gs[1])
    img_artist = ax_img.imshow(f0)
    ax_img.set_xlim(0, img_w); ax_img.set_ylim(img_h, 0); ax_img.axis('off')

    cx, cy = _world_to_px(com_x, 0.0, com_x)   # == image centre
    R = float(np.hypot(img_w, img_h))
    los_line, = ax_img.plot([], [], ls=(0, (9, 6)), lw=2.2, color=LOS_C,
                            alpha=0.9, zorder=5)
    earth_dot, = ax_img.plot([], [], marker='o', ms=11, mfc=LOS_C,
                             mec='white', mew=1.3, ls='', zorder=7)
    earth_txt = ax_img.text(0, 0, "to Earth\n(our line of sight)", color=LOS_C,
                            fontsize=11, fontweight='semibold', ha='center',
                            va='center', zorder=8,
                            bbox=dict(boxstyle='round,pad=0.3', fc='#02030a',
                                      ec=LOS_C, alpha=0.72, lw=1.0))
    ax_img.plot([cx], [cy], marker='+', ms=10, color='white', mew=1.4,
                ls='', zorder=6, alpha=0.7)

    def place_los(theta):
        dx, dy = np.cos(theta), -np.sin(theta)
        px, py = -dy, dx
        los_line.set_data([cx - R * dx, cx + R * dx], [cy - R * dy, cy + R * dy])
        earth_dot.set_data([cx + 0.93 * (img_w / 2) * dx],
                           [cy + 0.93 * (img_h / 2) * dy])
        earth_txt.set_position((cx + 0.78 * (img_w / 2) * dx + 34 * px,
                                cy + 0.78 * (img_h / 2) * dy + 34 * py))

    if mode == "spin":
        place_los(0.0)   # fixed sightline toward Earth at +x (right)

    dot = lcp.setup_lc_axis(ax_lc, lc, components=components)
    title = ("ATLAS J1013$-$4516   |   bird's-eye — "
             + ("binary spins, fixed line of sight" if mode == "spin"
                else "fixed binary, sweeping line of sight"))
    fig.suptitle(title, color='white', y=0.995, fontsize=15, fontweight='semibold')

    def update(i):
        idx = i % n_frames
        cyc = i // n_frames
        phase = idx / n_frames + cyc
        if mode == "sweep":
            place_los(2.0 * np.pi * phase)
        else:
            img_artist.set_data(plt.imread(os.path.join(fdir, f"frame_{idx:04d}.png")))
        dx, dy = lcp.dot_xy(lc, phase)
        dot.set_data([dx], [dy])
        if mode == "sweep":
            return los_line, earth_dot, earth_txt, dot
        return img_artist, dot

    total = n_frames * cycles
    ani = animation.FuncAnimation(fig, update, frames=total, blit=True,
                                  interval=1000.0 / fps)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg as _i; ffmpeg = _i.get_ffmpeg_exe()
        except Exception:
            ffmpeg = None
    if ffmpeg and out_path.endswith(".mp4"):
        matplotlib.rcParams['animation.ffmpeg_path'] = ffmpeg
        w = animation.FFMpegWriter(fps=fps, bitrate=4000, codec='h264',
                                   extra_args=['-pix_fmt', 'yuv420p'])
        print(f"Writing {out_path} ({total} frames @ {fps} fps) ...")
        ani.save(out_path, writer=w, dpi=120, savefig_kwargs={'facecolor': '#02030a'})
    else:
        out_path = out_path.replace(".mp4", ".gif")
        ani.save(out_path, writer=animation.PillowWriter(fps=fps), dpi=100,
                 savefig_kwargs={'facecolor': '#02030a'})
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sweep", "spin"], default="spin")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--components", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--output", required=True)
    ap.add_argument("--blender", default="blender")
    args = ap.parse_args()
    if not args.skip_render:
        render_frames(args.mode, args.n, blender_bin=args.blender)
    build(args.mode, args.n, args.output, fps=args.fps, cycles=args.cycles,
          components=args.components)


if __name__ == "__main__":
    main()
