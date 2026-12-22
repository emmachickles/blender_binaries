"""J1138 site animation: clay render of the published lcurve mesh + phase-folded light curve,
dark and light variants, 120 frames = one orbit at 20 fps (same timing as the J1013 set).
Light-curve data/model loading is imported unchanged from j1138_animate_clay.py.
Run: python3 render_j1138.py
"""
import os, subprocess, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from PIL import Image
import j1138_animate_clay as A

W = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get("BLENDER", "/snap/bin/blender")
N, FPS = 120, 20
CROP = (185, 735)
ST = {"dark": dict(bg="#02030a", fg="white", data="#3ee05a", model="#ffb43a", dot="#ff3b6a", edge="white", env={}),
      "light": dict(bg="#ffffff", fg="#1a1c1f", data="#1e9e3c", model="#c96a00", dot="#d81b60", edge="#1a1c1f", env={"LIGHT_BG": "1"})}


def render(theme):
    d = os.path.join(W, "frames_" + theme); os.makedirs(d, exist_ok=True); t0 = time.time()
    env = dict(os.environ, SAMPLES="32", **ST[theme]["env"])
    for i in range(N):
        out = os.path.join(d, f"frame_{i:04d}.png")
        if os.path.exists(out):
            continue
        r = subprocess.run([BLENDER, "-b", "-P", os.path.join(W, "j1138_render_clay.py"), "--", repr(i / N), str(i), d],
                           capture_output=True, text=True, env=env)
        if not os.path.exists(out):
            print(r.stdout[-1500:], r.stderr[-1500:]); raise RuntimeError(f"{theme} frame {i} failed")
        if i % 20 == 0:
            print(f"[j1138 {theme}] {i + 1}/{N}  {time.time() - t0:.0f}s", flush=True)
    return d


def frame(d, i, bg):
    im = Image.open(os.path.join(d, f"frame_{i:04d}.png")).convert("RGBA")
    base = Image.new("RGBA", im.size, bg); base.alpha_composite(im)
    return np.asarray(base.convert("RGB").crop((0, CROP[0], im.size[0], CROP[1])))


def composite(theme, d):
    st = ST[theme]; lc = A.load_lc()
    tm = np.r_[lc["mph"], lc["mph"] + 1]; ym = np.r_[lc["mf"], lc["mf"]]
    tb = np.r_[lc["bx"], lc["bx"] + 1]; yb = np.r_[lc["by"], lc["by"]]; eb = np.r_[lc["be"], lc["be"]]
    f0 = frame(d, 0, st["bg"]); h, w = f0.shape[:2]
    plt.rcParams.update({"figure.facecolor": st["bg"], "axes.facecolor": st["bg"], "axes.edgecolor": st["fg"],
                         "axes.labelcolor": st["fg"], "text.color": st["fg"], "xtick.color": st["fg"], "ytick.color": st["fg"],
                         "font.size": 13, "axes.labelsize": 15, "savefig.facecolor": st["bg"]})
    fw = 12.0; ih = fw * h / w; lh = 3.0
    fig = plt.figure(figsize=(fw, ih + lh + 0.2))
    gs = GridSpec(2, 1, height_ratios=[ih, lh], hspace=0.04, left=0.075, right=0.985, top=0.995, bottom=0.085)
    ai = fig.add_subplot(gs[0]); al = fig.add_subplot(gs[1]); ai.axis("off"); im = ai.imshow(f0)
    al.errorbar(tb, yb, eb, c=st["data"], ls="", elinewidth=1.0, alpha=0.85, marker="o", ms=3.5, mew=0, label="Observed (g band)", zorder=3)
    al.plot(tm, ym, "-", c=st["model"], lw=2.4, zorder=4, label="Model")
    dot, = al.plot([], [], "o", c=st["dot"], ms=12, mec=st["edge"], mew=1.4, zorder=10, ls="")
    sp = ym.max() - ym.min(); al.set_xlim(0, 2); al.set_ylim(ym.min() - 0.10 * sp, ym.max() + 0.22 * sp)
    al.set_xlabel("Orbital phase"); al.set_ylabel("Relative brightness"); al.set_xticks([0, 0.5, 1, 1.5, 2])
    for s in ("top", "right"): al.spines[s].set_visible(False)
    al.grid(True, alpha=0.15, color=st["fg"]); al.legend(loc="upper right", ncol=2, frameon=False, fontsize=11)

    def upd(i):
        im.set_data(frame(d, i, st["bg"])); ph = i / N
        dot.set_data([ph], [np.interp(ph, lc["mph"], lc["mf"], period=1.0)])
        return im, dot

    out = os.path.join(W, "out", f"j1138_{theme}.mp4"); os.makedirs(os.path.dirname(out), exist_ok=True)
    animation.FuncAnimation(fig, upd, frames=N, blit=False).save(
        out, writer=animation.FFMpegWriter(fps=FPS, bitrate=5000, codec="h264", extra_args=["-pix_fmt", "yuv420p"]),
        dpi=120, savefig_kwargs={"facecolor": st["bg"]})
    plt.close(fig); print("wrote", out, flush=True)


if __name__ == "__main__":
    for t in ("dark", "light"):
        composite(t, render(t))
