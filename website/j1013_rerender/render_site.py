"""Render every J1013 animation used on the website, in a dark and a light variant, from one
script so they all share the same timing (N frames = one orbit, constant phase step, 20 fps).

  hero        edge-on; dark = emission skin + bloom, light = matte clay on white
  components  edge-on clay + light curve split into components
  sweep       bird's-eye, binary fixed, line of sight sweeps (one render per theme)
  spin        bird's-eye, line of sight fixed, binary turns

Run: python3 render_site.py [N]      (frames that already exist are skipped)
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
NPZ = os.environ.get("J1013_NPZ", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "j1013_lcurve_mesh.npz"))
LC = os.path.join(W, "lcurve")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
FPS = 20
SCALE, ORTHO = 8.0, 26.0
ST = {
    "dark":  dict(bg="#02030a", fg="white", data="#3ee05a", model="#ffb43a", dot="#ff3b6a", dotedge="white", los="#6fe3ff",
                  comp={"disc": "#e88c47", "star2": "#6fa0f0", "spot": "#e659d9", "star1": "#cfd6e6"}),
    "light": dict(bg="#ffffff", fg="#1a1c1f", data="#1e9e3c", model="#c96a00", dot="#d81b60", dotedge="#1a1c1f", los="#0a7ea4",
                  comp={"disc": "#c9661f", "star2": "#2f6fd6", "spot": "#b8239f", "star1": "#7d8799"}),
}
COMP_LABEL = [("disc", "Disc"), ("star2", "Donor"), ("spot", "Hot spot"), ("star1", "Accretor")]
# frame sets: name -> (env, number of frames, phase function)
SETS = {
    "skin_dark":   (dict(SAMPLES="32"), N),
    "clay_light":  (dict(SAMPLES="32", CLAY_MODE="1", LIGHT_BG="1"), N),
    "clay_dark":   (dict(SAMPLES="32", CLAY_MODE="1"), N),
    "spin_dark":   (dict(SAMPLES="32", CLAY_MODE="1", TOPDOWN="1", TOPDOWN_SPIN="1", TOPDOWN_SCALE="36"), N),
    "spin_light":  (dict(SAMPLES="32", CLAY_MODE="1", TOPDOWN="1", TOPDOWN_SPIN="1", LIGHT_BG="1", TOPDOWN_SCALE="36"), N),
    "sweep_dark":  (dict(SAMPLES="32", CLAY_MODE="1", TOPDOWN="1", TOPDOWN_SCALE="36"), 1),
    "sweep_light": (dict(SAMPLES="32", CLAY_MODE="1", TOPDOWN="1", LIGHT_BG="1", TOPDOWN_SCALE="36"), 1),
}


def render(name):
    env_extra, n = SETS[name]
    d = os.path.join(W, "frames_" + name); os.makedirs(d, exist_ok=True)
    env = dict(os.environ, **env_extra); t0 = time.time()
    for i in range(n):
        out = os.path.join(d, f"frame_{i:04d}.png")
        if os.path.exists(out):
            continue
        r = subprocess.run([BLENDER, "--background", "--python", SCRIPT, "--", str(i / N if n > 1 else 0.0), str(i), d],
                           capture_output=True, text=True, env=env)
        if not os.path.exists(out):
            print(r.stdout[-1500:], r.stderr[-1500:]); raise RuntimeError(f"{name} frame {i} failed")
        if i % 20 == 0:
            print(f"[{name}] {i + 1}/{n}  {time.time() - t0:.0f}s", flush=True)
    return d


def dbl(t, y):
    t2 = np.r_[t, t + 1]; y2 = np.r_[y, y]; o = np.argsort(t2); return t2[o], y2[o]


def load_lc():
    d = np.loadtxt(os.path.join(LC, "binned.dat")); m = np.loadtxt(os.path.join(LC, "good_model_g.dat"))
    comps = {k: dbl(*np.loadtxt(os.path.join(LC, f"good_model_g_{k}.dat"))[:, [0, 2]].T) for k, _ in COMP_LABEL}
    return dict(t=np.r_[d[:, 0], d[:, 0] + 1], y=np.r_[d[:, 2], d[:, 2]], e=np.r_[d[:, 3], d[:, 3]], mod=dbl(m[:, 0], m[:, 2]), comps=comps)


def composite(out_name, frames_dir, theme, components=False, los=None):
    """los: None (edge-on), 'sweep' or 'spin'."""
    st = ST[theme]; lc = load_lc(); tm, ym = lc["mod"]
    f0 = plt.imread(os.path.join(frames_dir, "frame_0000.png")); h, w = f0.shape[:2]
    plt.rcParams.update({"figure.facecolor": st["bg"], "axes.facecolor": st["bg"], "axes.edgecolor": st["fg"],
                         "axes.labelcolor": st["fg"], "text.color": st["fg"], "xtick.color": st["fg"], "ytick.color": st["fg"],
                         "font.size": 13, "axes.labelsize": 15, "savefig.facecolor": st["bg"]})
    fw = 12.0; ih = fw * h / w; lh = 3.0
    fig = plt.figure(figsize=(fw, ih + lh + 0.2))
    gs = GridSpec(2, 1, height_ratios=[ih, lh], hspace=0.04, left=0.075, right=0.985, top=0.995, bottom=0.085)
    ai = fig.add_subplot(gs[0]); al = fig.add_subplot(gs[1])
    im = ai.imshow(f0); ai.set_xlim(0, w); ai.set_ylim(h, 0); ai.axis("off")
    arts = [im]
    if los:
        cx, cy = w / 2.0, h / 2.0; R = float(np.hypot(w, h))
        line, = ai.plot([], [], ls=(0, (9, 6)), lw=2.2, color=st["los"], alpha=0.9, zorder=5)
        edot, = ai.plot([], [], marker="o", ms=11, mfc=st["los"], mec=st["dotedge"], mew=1.3, ls="", zorder=7)
        etxt = ai.text(0, 0, "to Earth\n(our line of sight)", color=st["los"], fontsize=11, fontweight="semibold", ha="center",
                       va="center", zorder=8, bbox=dict(boxstyle="round,pad=0.3", fc=st["bg"], ec=st["los"], alpha=0.8, lw=1.0))

        def place(theta):
            dx, dy = np.cos(theta), -np.sin(theta); px, py = -dy, dx
            line.set_data([cx - R * dx, cx + R * dx], [cy - R * dy, cy + R * dy])
            edot.set_data([cx + 0.93 * (w / 2) * dx], [cy + 0.93 * (h / 2) * dy])
            etxt.set_position((cx + 0.78 * (w / 2) * dx + 34 * px, cy + 0.78 * (h / 2) * dy + 34 * py))
        place(0.0); arts += [line, edot, etxt]
    al.errorbar(lc["t"], lc["y"], lc["e"], c=st["data"], ls="", elinewidth=1.0, alpha=0.85, marker="o", ms=3.5, mew=0,
                label="Observed (g band)", zorder=3)
    if components:
        for k, lab in COMP_LABEL:
            tc, yc = lc["comps"][k]
            al.plot(tc, yc, "-", c=st["comp"][k], lw=1.8, zorder=4, label=lab + (" (≈0)" if yc.max() < 1e-3 else ""))
    al.plot(tm, ym, "-", c=st["model"], lw=2.5, zorder=5, label="Model (total)" if components else "Model")
    dot, = al.plot([], [], "o", c=st["dot"], ms=12, mec=st["dotedge"], mew=1.4, zorder=10, ls="")
    sp = ym.max() - ym.min()
    al.set_xlim(0, 2); al.set_ylim(0.0 if components else ym.min() - 0.08 * sp, ym.max() + (0.75 if components else 0.14) * sp)
    al.set_xlabel("Orbital phase"); al.set_ylabel("Relative brightness"); al.set_xticks([0, 0.5, 1, 1.5, 2])
    for s in ("top", "right"): al.spines[s].set_visible(False)
    al.grid(True, alpha=0.15, color=st["fg"]); al.legend(loc="upper right", ncol=3 if components else 2, frameon=False, fontsize=11)

    def upd(i):
        ph = i / N
        if los == "sweep":
            place(-2 * np.pi * ph)     # Earth direction in the corotating frame is at -2 pi phi
        else:
            im.set_data(plt.imread(os.path.join(frames_dir, f"frame_{i:04d}.png")))
        k = int(np.argmin(np.abs(tm - ph))); dot.set_data([tm[k]], [ym[k]])
        return arts + [dot]

    out = os.path.join(W, "out", out_name + ".mp4"); os.makedirs(os.path.dirname(out), exist_ok=True)
    animation.FuncAnimation(fig, upd, frames=N, blit=False).save(
        out, writer=animation.FFMpegWriter(fps=FPS, bitrate=5000, codec="h264", extra_args=["-pix_fmt", "yuv420p"]),
        dpi=120, savefig_kwargs={"facecolor": st["bg"]})
    plt.close(fig); print("wrote", out, flush=True)


if __name__ == "__main__":
    D = {k: render(k) for k in ("skin_dark", "clay_light")}
    composite("hero_dark", D["skin_dark"], "dark"); composite("hero_light", D["clay_light"], "light")
    composite("components_light", D["clay_light"], "light", components=True)
    for k in ("sweep_dark", "sweep_light"):
        composite("topdown_" + k, render(k), k.split("_")[1], los="sweep")
    composite("components_dark", render("clay_dark"), "dark", components=True)
    for k in ("spin_dark", "spin_light"):
        composite("topdown_" + k, render(k), k.split("_")[1], los="spin")
