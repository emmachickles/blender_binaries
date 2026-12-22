"""
J1138 edge-on clay animation: honest lcurve mesh + phase-folded light curve.

Same recipe as ../j1013_animate_lcurve_clay.py (render N phases in Blender,
composite with the light curve, pink dot tracking phase), rebuilt for the
poster: one orbit, N = 120 frames at 10 fps (100 ms each, 12 s, seamless loop: frame N
would be phase 1 = frame 0), near-black background, and the light-curve
panel drawn at its physical poster size (FIG_W inches wide) so that the font
sizes below ARE the printed point sizes when the GIF is placed FIG_W wide.

Light-curve panel
  * data: ULTRACAM g (ATLASJ1138-5139/g.dat, the data g.mod was fit to),
    folded on g.mod's own t0 and period (no BJD conversion involved: the fit
    and the fold use the same time column), divided by g.mod's per-night
    polynomial trend (slope/quad/cube over the g.dat time range, exactly as
    lroche applies it), then binned to 100 phase bins.
  * model: C++ lroche rendering of g.mod (cpp_ref/v_full.out), the curve the
    honesty test reproduces from the render mesh, scaled to the data with the
    lroche scale factor.
  * both normalised to the model maximum; a residual panel (binned observed
    minus model) shares the phase axis, with a pink line at the current phase.

Usage:
  python j1138_animate_clay.py --render        # Blender frames (GPU, ~10 s each)
  python j1138_animate_clay.py --composite     # GIF + MP4 + still into the poster folder
"""
import argparse
import os
import subprocess
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES = os.path.join(HERE, "frames_edgeon")
COMP = os.path.join(HERE, "frames_composite")
BLENDER = "/snap/bin/blender"
POSTER = "/home/echickle/projects/ai-poster-2026/figures/poster_v4"
N, FPS = 120, 10     # 120 uniform phase steps of 1/120; 100 ms per frame -> 12 s orbit
FIG_W = 12.5          # inches: width the GIF is placed at on the board
DPI = 80              # -> 1000 px wide
CROP_Y = (215, 685)   # rows of the 1600x900 Blender frame that hold the binary at every phase
BG = "#030308"
DATA_C, MODEL_C, DOT_C = "#3ee05a", "#ffb43a", "#ff3b6a"   # J1013 panel colours


def render():
    os.makedirs(FRAMES, exist_ok=True)
    t0 = time.time()
    for i in range(N):
        out = os.path.join(FRAMES, f"frame_{i:04d}.png")
        if os.path.exists(out):
            continue
        r = subprocess.run([BLENDER, "-b", "-P", os.path.join(HERE, "j1138_render_clay.py"), "--",
                            repr(i / N), str(i), FRAMES], capture_output=True, text=True)
        if r.returncode or not os.path.exists(out):
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise RuntimeError(f"frame {i} failed")
        print(f"[{i + 1}/{N}] phase {i / N:.4f}  {time.time() - t0:.0f} s", flush=True)


def load_lc():
    REF = os.environ.get("J1138_REF", "cpp_ref")
    mod = open(os.path.join(HERE, REF, "g_published.mod")).read()
    gv = lambda k: float([l.split("=")[1].split()[0] for l in mod.splitlines() if l.split("=")[0].strip() == k][0])
    t0, P = gv("t0"), gv("period")
    d = np.loadtxt(os.path.join(HERE, REF, "g.dat"))
    t, y, e = d[:, 0], d[:, 2], d[:, 3]
    mid, rng = 0.5 * (t.min() + t.max()), 0.5 * (t.max() - t.min())
    fr = (t - mid) / rng
    trend = 1 + fr * (gv("slope") + fr * (gv("quad") + fr * gv("cube")))
    y, e = y / trend, e / trend
    ph = ((t - t0) / P) % 1.0
    # model (periodic, C++ lroche), on the same phase convention
    m = np.loadtxt(os.path.join(HERE, REF, "v_full.out"))
    mph = (m[:, 0] - t0) / P
    mph, mf = mph[:-1] % 1.0, m[:-1, 2]          # drop the duplicate end point
    o = np.argsort(mph); mph, mf = mph[o], mf[o]
    # one flux scale (weighted least squares), as lroche scale=yes
    mi = np.interp(ph, mph, mf, period=1.0)
    s = np.sum(y * mi / e**2) / np.sum(mi**2 / e**2)
    norm = s * mf.max()
    nb = 100
    edges = np.linspace(0, 1, nb + 1)
    idx = np.digitize(ph, edges) - 1
    bx, by, be = [], [], []
    for k in range(nb):
        w = idx == k
        if w.sum() == 0:
            continue
        ww = 1 / e[w]**2
        bx.append(0.5 * (edges[k] + edges[k + 1])); by.append(np.sum(ww * y[w]) / ww.sum()); be.append(ww.sum()**-0.5)
    return dict(mph=mph, mf=mf * s / norm, bx=np.array(bx), by=np.array(by) / norm, be=np.array(be) / norm)


def wrap(x, lo=-0.25):
    return (np.asarray(x) - lo) % 1.0 + lo


def composite():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import imageio_ffmpeg
    names = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(n for n in ("Arial", "Liberation Sans", "DejaVu Sans") if n in names)
    lc = load_lc()
    os.makedirs(COMP, exist_ok=True)
    f0 = Image.open(os.path.join(FRAMES, "frame_0000.png"))
    fw, fh = f0.size
    ch = CROP_Y[1] - CROP_Y[0]
    img_h = FIG_W * ch / fw
    lc_h, res_h, bot = 4.1, 1.9, 1.35       # inches: light curve, residuals, x-axis labels
    H = img_h + 0.2 + lc_h + 0.12 + res_h + bot
    fig = plt.figure(figsize=(FIG_W, H), dpi=DPI, facecolor=BG)
    ax_img = fig.add_axes([0, 1 - img_h / H, 1, img_h / H]); ax_img.axis("off")
    L, Wd = 0.17, 0.77
    ax = fig.add_axes([L, (bot + res_h + 0.12) / H, Wd, lc_h / H], facecolor=BG)
    ar = fig.add_axes([L, bot / H, Wd, res_h / H], facecolor=BG, sharex=ax)
    # light curve, x from -0.25 to 0.75 so both eclipses sit whole in the panel
    xs = wrap(lc["bx"]); o = np.argsort(xs)
    mod_at_bins = np.interp(lc["bx"], lc["mph"], lc["mf"], period=1.0)
    ax.errorbar(xs[o], lc["by"][o], lc["be"][o], fmt="o", ms=6, c=DATA_C, elinewidth=1.4, mew=0, alpha=0.9, zorder=3)
    ar.errorbar(xs[o], (lc["by"] - mod_at_bins)[o], lc["be"][o], fmt="o", ms=6, c=DATA_C, elinewidth=1.4, mew=0, alpha=0.9, zorder=3)
    ar.axhline(0, c=MODEL_C, lw=3, zorder=2)
    xm = wrap(lc["mph"]); o = np.argsort(xm)
    ax.plot(xm[o], lc["mf"][o], "-", c=MODEL_C, lw=4, zorder=5)
    dot, = ax.plot([], [], "o", ms=22, c=DOT_C, mec="white", mew=2.5, zorder=10)
    vline = ar.axvline(0, c=DOT_C, lw=4, zorder=6)
    ax.set_xlim(-0.25, 0.75)
    ax.set_ylim(0.6, 1.06)
    ar.set_ylim(-0.045, 0.045)
    ar.set_xticks([-0.25, 0, 0.25, 0.5, 0.75]); ar.set_xticklabels(["−0.25", "0", "0.25", "0.5", "0.75"])
    ax.set_yticks([0.7, 0.8, 0.9, 1.0]); ar.set_yticks([-0.03, 0, 0.03]); ar.set_yticklabels(["−0.03", "0", "0.03"])
    ax.tick_params(labelbottom=False)
    for a_ in (ax, ar):
        a_.tick_params(colors="white", labelsize=30, length=8, width=1.5)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a_.spines[sp].set_color("white"); a_.spines[sp].set_linewidth(1.5)
    ar.set_xlabel("Orbital phase", color="white", fontsize=34, labelpad=6)
    ax.set_ylabel("Brightness", color="white", fontsize=34, labelpad=10)
    ar.set_ylabel("Obs − model", color="white", fontsize=30, labelpad=4)
    ax.yaxis.set_label_coords(-0.135, 0.5); ar.yaxis.set_label_coords(-0.135, 0.5)
    ax.text(0.03, 0.06, "observed", color=DATA_C, fontsize=32, fontweight="bold", transform=ax.transAxes)
    ax.text(0.97, 0.06, "model", color=MODEL_C, fontsize=32, fontweight="bold", transform=ax.transAxes, ha="right")
    px_w, px_h = int(round(FIG_W * DPI)), int(round(img_h * DPI))     # render band pre-scaled to its exact pixel size
    im_art = ax_img.imshow(np.zeros((px_h, px_w, 3), np.uint8), aspect="auto", extent=(0, 1, 0, 1),
                           interpolation="none")
    ax_img.set_xlim(0, 1); ax_img.set_ylim(0, 1)
    bg_rgb = np.array([int(BG[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
    for i in range(N):
        out = os.path.join(COMP, f"c_{i:04d}.png")
        src_im = Image.open(os.path.join(FRAMES, f"frame_{i:04d}.png")).convert("RGBA")
        src_im = src_im.crop((0, CROP_Y[0], fw, CROP_Y[1])).resize((px_w, px_h), Image.LANCZOS)
        im = np.asarray(src_im, float) / 255
        a_ = np.where(im[..., 3:] < 2 / 255, 0.0, im[..., 3:])       # exact background where Blender left alpha ~0
        rgb = np.clip(im[..., :3] * a_ + bg_rgb * (1 - a_), 0, 1)
        rgb = np.round(rgb * 255).astype(np.uint8)
        im_art.set_data(rgb)
        ph = i / N
        x = wrap(ph)
        dot.set_data([x], [np.interp(ph, lc["mph"], lc["mf"], period=1.0)])
        vline.set_xdata([x, x])
        fig.savefig(out, dpi=DPI, facecolor=BG)
    plt.close(fig)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    src = os.path.join(COMP, "c_%04d.png")
    o = os.path.join(POSTER, "clay_j1138")
    run = lambda *a: subprocess.run([ff, "-y", "-loglevel", "error", *a], check=True)
    run("-framerate", str(FPS), "-i", src, "-filter_complex",
        "split[x][y];[x]palettegen=max_colors=128:stats_mode=full[p];[y][p]paletteuse=dither=bayer:bayer_scale=4",
        "-loop", "0", o + "_ff.gif")
    g = Image.open(o + "_ff.gif"); fr = []
    for k in range(g.n_frames):
        g.seek(k); fr.append(g.copy())
    fr[0].save(o + ".gif", save_all=True, append_images=fr[1:], duration=1000 // FPS, loop=0, disposal=1, optimize=False)
    os.remove(o + "_ff.gif")
    run("-framerate", str(FPS), "-i", src, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-crf", "20", o + ".mp4")
    Image.open(os.path.join(COMP, "c_0030.png")).convert("RGB").save(o + "_final.png")
    mb = os.path.getsize(o + ".gif") / 1e6
    print(f"{o}.gif {mb:.2f} MB, {o}.mp4 {os.path.getsize(o + '.mp4') / 1e6:.2f} MB")
    assert mb < 6, "GIF over 6 MB"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--composite", action="store_true")
    a = ap.parse_args()
    if a.render:
        render()
    if a.composite:
        composite()
