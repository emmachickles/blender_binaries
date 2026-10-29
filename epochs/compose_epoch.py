"""
Composite the epoch-specific J1013 clay renders into poster GIF/MP4s (slide 8): render (view from Earth) above
that epoch's own folded data, its own lcurve model, and the residuals (data - model), with a pink marker at
the frame's phase. Adapted from ../j1013_v2/compose_v2.py (same palette, fonts, encoder settings).

Identical across epochs: crop box (union over BOTH epochs' frames -> same pixel scale and framing), axes
limits, layout. Phase axis = model phase (t - t0)/P with each fit's own t0, i.e. the render's phase.

  ucam: ATLASJ101342.5-451656.8/results/lcurve/good/binned.dat + binned_model.dat (C++ lcurve, good.mod)
  ls  : results/lightspeed/good/binned.dat + good_model.dat (C++ lcurve, bin2.mod); the file holds 3 copies
        of 514 one-second phase bins with the fit's trend polynomial; we use the copy at 0 <= t < 1 and average
        adjacent pairs of bins (data and model alike) -> 257 bins for display.
The model line is the full fit (bright spot included); the render omits the stream and the spot.

Layout in inches for a 12.5-in-wide placement: pt sizes are printed sizes (ticks 28 pt, labels 30 pt).
Usage: python compose_epoch.py [ucam ls]
"""
import json, os, sys, glob, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import imageio_ffmpeg

HERE = "/home/echickle/projects/blender_astro/epochs"
OUTD = "/home/echickle/projects/ai-poster-2026/figures/poster_v4"
SRC = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/"
BG = np.array([2, 3, 10]) / 255.0; BGHEX = "#02030a"
DATA_C, MODEL_C, DOT_C = "#3ee05a", "#ffb43a", "#ff3b6a"
FPS, GIF_W, STILL_K = 10, 1224, 30
FF = imageio_ffmpeg.get_ffmpeg_exe()
TITLE = {"ucam": "ULTRACAM fit  (NTT, g, 473 nm)", "ls": "Lightspeed fit  (Magellan, g′, 477 nm)"}
OUTNAME = {"ucam": "epoch_j1013_ucam", "ls": "epoch_j1013_lightspeed"}
plt.rcParams.update({"figure.facecolor": BGHEX, "axes.facecolor": BGHEX, "savefig.facecolor": BGHEX,
                     "axes.edgecolor": "white", "axes.labelcolor": "white", "text.color": "white",
                     "xtick.color": "white", "ytick.color": "white", "font.size": 28,
                     "axes.linewidth": 2.0, "xtick.major.width": 2.0, "ytick.major.width": 2.0,
                     "xtick.major.size": 8, "ytick.major.size": 8, "font.family": "DejaVu Sans"})


def load_frames(ep):
    fd = os.path.join(HERE, f"frames_{ep}")
    man = []
    for m in sorted(glob.glob(os.path.join(fd, "manifest_*.json"))):
        man += json.load(open(m))["frames"]
    man.sort(key=lambda r: r["k"])
    return man, [os.path.join(fd, f"frame_{r['k']:04d}.png") for r in man]


def union_bbox(files, pad):
    lo = np.array([1e9, 1e9]); hi = np.array([-1e9, -1e9])
    for f in files:
        a = plt.imread(f)[..., 3]
        ys, xs = np.nonzero(a > 0.02)
        lo = np.minimum(lo, [xs.min(), ys.min()]); hi = np.maximum(hi, [xs.max(), ys.max()])
    return int(lo[0]) - pad, int(lo[1]) - pad, int(hi[0]) + pad, int(hi[1]) + pad


def over_bg(f, box):
    im = plt.imread(f)
    x0, y0, x1, y1 = box
    H, W = im.shape[:2]
    out = np.tile(BG, (y1 - y0, x1 - x0, 1)).astype(np.float32)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    sub = im[sy0:sy1, sx0:sx1]; a = sub[..., 3:4]
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = sub[..., :3] * a + BG * (1 - a)
    return np.clip(out, 0, 1)


def load_lc(ep):
    t0 = float(np.load(os.path.join(HERE, f"mesh_j1013_{ep}.npz"))["scalar_t0"])
    if ep == "ucam":
        d = np.loadtxt(SRC + "lcurve/good/binned.dat"); m = np.loadtxt(SRC + "lcurve/good/binned_model.dat")
        assert np.allclose(d[:, 0], m[:, 0])
        t, y, e, mod = d[:, 0], d[:, 2], d[:, 3], m[:, 2]
    else:
        d = np.loadtxt(SRC + "lightspeed/good/binned.dat"); m = np.loadtxt(SRC + "lightspeed/good/good_model.dat")
        assert np.allclose(d[:, 0], m[:, 0])
        s = (d[:, 0] >= 0) & (d[:, 0] < 1); d, m = d[s], m[s]
        assert len(d) == 514
        pr = lambda x: x.reshape(-1, 2).mean(1)
        t, y, mod = pr(d[:, 0]), pr(d[:, 2]), pr(m[:, 2]); e = np.sqrt((d[:, 3] ** 2).reshape(-1, 2).sum(1)) / 2
    ph = (t - t0) % 1.0
    o = np.argsort(ph)
    return ph[o], y[o], e[o], mod[o], (y - mod)[o]


def per(x, n=(-1, 0, 1)):
    return np.concatenate([x + k for k in n])


def encode(ep, cdir):
    o = os.path.join(OUTD, OUTNAME[ep]); pat = os.path.join(cdir, "frame_%04d.png")
    run = lambda *a: subprocess.run([FF, "-y", "-loglevel", "error", *a], check=True)
    run("-framerate", str(FPS), "-i", pat, "-filter_complex",
        f"scale={GIF_W}:-2:flags=lanczos,split[x][y];[x]palettegen=max_colors=160:stats_mode=full[p];"
        f"[y][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0", o + ".gif")
    run("-framerate", str(FPS), "-i", pat, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-crf", "18", "-r", str(FPS), o + ".mp4")
    run("-i", os.path.join(cdir, f"frame_{STILL_K:04d}.png"), "-frames:v", "1", "-update", "1", o + "_final.png")
    print(f"{o}.gif  {os.path.getsize(o + '.gif') / 1e6:.2f} MB")


def build(ep, box):
    man, files = load_frames(ep)
    cw, ch = box[2] - box[0], box[3] - box[1]
    ph, y, e, mod, res = load_lc(ep)
    W = 12.5; S = 1.5; dpi = GIF_W / W * S
    band, rend_h = 0.75, W * ch / cw
    lc_h, gap, rs_h, bot, left, right = 2.45, 0.1, 1.25, 1.05, 2.0, 0.25
    H = band + rend_h + 0.2 + lc_h + gap + rs_h + bot
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    fy = lambda top_in, h_in: (H - top_in - h_in) / H
    ax_r = fig.add_axes([0, fy(band, rend_h), 1, rend_h / H]); ax_r.axis("off")
    img = ax_r.imshow(over_bg(files[0], box), interpolation="lanczos", aspect="auto")
    fig.text(0.25 / W, 1 - 0.1 / H, TITLE[ep], fontsize=32, fontweight="semibold", va="top",
             color="white" if ep == "ucam" else "#6fe3ff")
    top_lc = band + rend_h + 0.2
    ax1 = fig.add_axes([left / W, fy(top_lc, lc_h), 1 - (left + right) / W, lc_h / H])
    ax2 = fig.add_axes([left / W, fy(top_lc + lc_h + gap, rs_h), 1 - (left + right) / W, rs_h / H], sharex=ax1)
    P, Y, E, M, R = per(ph), np.tile(y, 3), np.tile(e, 3), np.tile(mod, 3), np.tile(res, 3)
    o = np.argsort(P)
    eb = dict(ls="", marker="o", ms=4, mew=0, elinewidth=1.1, alpha=0.85, c=DATA_C, zorder=3)
    ax1.errorbar(P, Y, E, label="data", **eb)
    ax1.plot(P[o], M[o], c=MODEL_C, lw=3.0, zorder=5, label="model")
    sig = float(np.median(e))
    ax2.axhspan(-sig, sig, color="white", alpha=0.16, lw=0, zorder=1)
    ax2.axhline(0, c="white", lw=2.0, ls="--", alpha=0.9, zorder=2)
    ax2.errorbar(P, R, E, **eb)
    dot_kw = dict(marker="o", ms=17, c=DOT_C, mec="white", mew=2.0, ls="", zorder=10, clip_on=False)
    d1, = ax1.plot([], [], **dot_kw); d2, = ax2.plot([], [], **dot_kw)
    ax1.set_xlim(-0.15, 1.15); ax1.set_ylim(0.50, 1.15)      # same limits for both epochs
    ax1.set_yticks([0.6, 0.8, 1.0]); ax1.set_ylabel("Flux")
    ax2.set_ylim(-0.065, 0.065); ax2.set_yticks([-0.05, 0, 0.05]); ax2.set_yticklabels(["−0.05", "0", "0.05"])
    ax2.set_ylabel("Resid.")
    ax2.set_xticks([0, 0.5, 1.0]); ax2.set_xticklabels(["0", "0.5", "1"]); ax2.set_xlabel("Orbital phase")
    plt.setp(ax1.get_xticklabels(), visible=False)
    for a in (ax1, ax2):
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
        a.tick_params(labelsize=28); a.xaxis.label.set_size(30); a.yaxis.label.set_size(30)
    h, l = ax1.get_legend_handles_labels()
    h.append(Patch(fc="white", alpha=0.16, ec="none")); l.append("typical error")
    h, l = [h[0], h[2], h[1]], [l[0], l[2], l[1]]
    ax1.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=28, handlelength=1.1, columnspacing=1.2,
               handletextpad=0.4, labelspacing=0.25, bbox_to_anchor=(0.5, -0.04))
    ax1.yaxis.set_label_coords(-0.135, 0.5); ax2.yaxis.set_label_coords(-0.135, 0.5)
    cdir = os.path.join(HERE, f"comp_{ep}"); os.makedirs(cdir, exist_ok=True)
    rows = []
    for r, f in zip(man, files):
        phi = r["phase"] % 1.0
        img.set_data(over_bg(f, box))
        m1 = np.interp(phi, P[o], M[o])
        j = int(np.argmin(np.abs(ph - phi)))
        d1.set_data([phi], [m1]); d2.set_data([phi], [res[j]])
        fig.savefig(os.path.join(cdir, f"frame_{r['k']:04d}.png"), dpi=dpi)
        rows.append(dict(k=r["k"], phase=r["phase"], marker_x=phi, marker_model=m1, marker_resid=float(res[j])))
    axes_px = {n: list(a.get_window_extent().bounds) for n, a in (("lc", ax1), ("resid", ax2))}
    plt.close(fig)
    json.dump(dict(box=box, fig_in=(W, H), axes_px=axes_px, xlim=[-0.15, 1.15], marker_ms=17, dpi=dpi, frames=rows),
              open(os.path.join(cdir, "compose_manifest.json"), "w"), indent=1)
    print(f"{ep}: figure {W} x {H:.2f} in")
    encode(ep, cdir)


if __name__ == "__main__":
    eps = sys.argv[1:] or ["ucam", "ls"]
    allf = sum((load_frames(e)[1] for e in ("ucam", "ls")), [])
    box = union_bbox(allf, pad=24)            # one crop box for both epochs
    print("common crop box", box)
    for ep in eps:
        build(ep, box)
