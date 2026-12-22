"""Render the J1013 edge-on animation in two variants for the website:
  dark  = emission 'skin' + bloom on the indigo background
  light = matte clay model on white
then composite each with the phase-folded light curve (one orbit, loops seamlessly).
Run: python3 render_all.py [n_frames]
"""
import os, subprocess, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec

W = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get("BLENDER", "/snap/bin/blender")
SCRIPT = os.path.join(W, "j1013_render_lcurve_kurz.py")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
VARIANTS = {"dark": {"SAMPLES": "32"}, "light": {"SAMPLES": "32", "CLAY_MODE": "1", "LIGHT_BG": "1"}}
STYLE = {
    "dark":  dict(bg="#02030a", fg="white", data="#3ee05a", model="#ffb43a", dot="#ff3b6a", dotedge="white", grid="white"),
    "light": dict(bg="#ffffff", fg="#1a1c1f", data="#1e9e3c", model="#c96a00", dot="#d81b60", dotedge="#1a1c1f", grid="#1a1c1f"),
}


def render(variant):
    d = os.path.join(W, f"frames_{variant}"); os.makedirs(d, exist_ok=True)
    env = dict(os.environ, **VARIANTS[variant])
    t0 = time.time()
    for i in range(N):
        out = os.path.join(d, f"frame_{i:04d}.png")
        if os.path.exists(out):
            continue
        r = subprocess.run([BLENDER, "--background", "--python", SCRIPT, "--", str(i / N), str(i), d],
                           capture_output=True, text=True, env=env)
        if not os.path.exists(out):
            print(r.stdout[-1500:], r.stderr[-1500:]); raise RuntimeError(f"{variant} frame {i} failed")
        if i % 10 == 0:
            print(f"[{variant}] {i + 1}/{N}  {time.time() - t0:.0f}s", flush=True)
    return d


def composite(variant, d):
    st = STYLE[variant]
    dat = np.loadtxt(os.path.join(W, "lcurve", "binned.dat")); mod = np.loadtxt(os.path.join(W, "lcurve", "good_model_g.dat"))
    t, y, e = dat[:, 0], dat[:, 2], dat[:, 3]; tm, ym = mod[:, 0], mod[:, 2]
    t2, y2, e2 = np.r_[t, t + 1], np.r_[y, y], np.r_[e, e]
    tm2, ym2 = np.r_[tm, tm + 1], np.r_[ym, ym]; o = np.argsort(tm2); tm2, ym2 = tm2[o], ym2[o]
    f0 = plt.imread(os.path.join(d, "frame_0000.png")); h, w = f0.shape[:2]
    plt.rcParams.update({"figure.facecolor": st["bg"], "axes.facecolor": st["bg"], "axes.edgecolor": st["fg"],
                         "axes.labelcolor": st["fg"], "text.color": st["fg"], "xtick.color": st["fg"], "ytick.color": st["fg"],
                         "font.size": 13, "axes.labelsize": 15, "savefig.facecolor": st["bg"]})
    fw = 12.0; ih = fw * h / w; lh = 3.0
    fig = plt.figure(figsize=(fw, ih + lh + 0.2))
    gs = GridSpec(2, 1, height_ratios=[ih, lh], hspace=0.04, left=0.075, right=0.985, top=0.995, bottom=0.085)
    ai = fig.add_subplot(gs[0]); al = fig.add_subplot(gs[1]); ai.axis("off")
    im = ai.imshow(f0)
    al.errorbar(t2, y2, e2, c=st["data"], ls="", elinewidth=1.0, alpha=0.85, marker="o", ms=3.5, mew=0, label="Observed (g band)", zorder=3)
    al.plot(tm2, ym2, "-", c=st["model"], lw=2.4, zorder=4, label="Model")
    dot, = al.plot([], [], "o", c=st["dot"], ms=12, mec=st["dotedge"], mew=1.4, zorder=10, ls="")
    al.set_xlim(0, 2); sp = ym2.max() - ym2.min(); al.set_ylim(ym2.min() - 0.08 * sp, ym2.max() + 0.14 * sp)
    al.set_xlabel("Orbital phase"); al.set_ylabel("Relative brightness"); al.set_xticks([0, 0.5, 1, 1.5, 2])
    for s in ("top", "right"): al.spines[s].set_visible(False)
    al.grid(True, alpha=0.15, color=st["grid"]); al.legend(loc="upper right", ncol=2, frameon=False, fontsize=12)

    def upd(i):
        im.set_data(plt.imread(os.path.join(d, f"frame_{i:04d}.png")))
        ph = i / N; k = int(np.argmin(np.abs(tm2 - ph))); dot.set_data([tm2[k]], [ym2[k]])
        return im, dot

    out = os.path.join(W, f"j1013_hero_{variant}.mp4")
    ani = animation.FuncAnimation(fig, upd, frames=N, blit=True)
    ani.save(out, writer=animation.FFMpegWriter(fps=20, bitrate=5000, codec="h264", extra_args=["-pix_fmt", "yuv420p"]),
             dpi=120, savefig_kwargs={"facecolor": st["bg"]})
    plt.close(fig); print("wrote", out, flush=True)


if __name__ == "__main__":
    for v in VARIANTS:
        composite(v, render(v))
