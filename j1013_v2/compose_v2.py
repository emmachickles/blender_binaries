"""
Composite the v2 clay renders into poster GIF/MP4s.

  edgeon : render (view from Earth) above the folded g-band light curve and the residuals
           (data - model), sharing the phase axis; pink marker at the frame's phase in both panels.
  topdown: render only (view from above, fixed camera, binary rotating), cropped to the binary,
           with a fixed 'to Earth' arrow.

Model line and residuals use the full lcurve fit evaluated at the binned-data phases
(binned_model.dat, the fit including its flux scale; chi2/N = 1.31). The renders omit the
stream rod and the faint spot tail, but the light curve is NOT recomputed: it is the full fit.

Layout is in inches for a 12.5-in-wide placement of the edge-on GIF (slide 7; max 10.7 in tall), so
font sizes in pt are the printed sizes at that width (ticks/legend 28 pt, axis labels 30 pt).
Frames are drawn at 1.5x (1836 px) for the MP4/PNG and downscaled to 1224 px for the GIF.

Usage: python compose_v2.py edgeon|topdown|both
"""
import json, os, sys, glob, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import imageio_ffmpeg

HERE = "/home/echickle/projects/blender_astro/j1013_v2"
OUTD = os.environ.get("V2_OUT", "/home/echickle/projects/ai-poster-2026/figures/poster_v4")
LC = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good/"
BG = np.array([2, 3, 10]) / 255.0          # '#02030a', same near-black as the old clay renders
BGHEX = "#02030a"
DATA_C, MODEL_C, DOT_C = "#3ee05a", "#ffb43a", "#ff3b6a"   # as in ../j1013_lc_panel.py
FPS = 10
FF = imageio_ffmpeg.get_ffmpeg_exe()
GIF_W = 1224   # edge-on GIF width in px (98 px/in at 12.5 in)
STILL_K = int(os.environ.get("V2_STILL", 30))   # _final.png = frame at phase 0.30 (old stills were at t = 3 s of a 10-s orbit)

plt.rcParams.update({"figure.facecolor": BGHEX, "axes.facecolor": BGHEX, "savefig.facecolor": BGHEX,
                     "axes.edgecolor": "white", "axes.labelcolor": "white", "text.color": "white",
                     "xtick.color": "white", "ytick.color": "white", "font.size": 28,
                     "axes.linewidth": 2.0, "xtick.major.width": 2.0, "ytick.major.width": 2.0,
                     "xtick.major.size": 8, "ytick.major.size": 8, "font.family": "DejaVu Sans"})


def load_frames(view):
    fd = os.environ.get("V2_FRAMES_" + view.upper(), os.path.join(HERE, f"frames_{view}"))
    man = []
    for m in sorted(glob.glob(os.path.join(fd, "manifest_*.json"))):
        man += json.load(open(m))["frames"]
    man.sort(key=lambda r: r["k"])
    files = [os.path.join(fd, f"frame_{r['k']:04d}.png") for r in man]
    return man, files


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
    sub = im[sy0:sy1, sx0:sx1]
    a = sub[..., 3:4]
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = sub[..., :3] * a + BG * (1 - a)
    return np.clip(out, 0, 1)


def load_lc():
    d = np.loadtxt(LC + "binned.dat"); bm = np.loadtxt(LC + "binned_model.dat")
    assert np.allclose(d[:, 0], bm[:, 0])
    ph, y, e, mod = d[:, 0], d[:, 2], d[:, 3], bm[:, 2]
    return ph, y, e, mod, y - mod


def per(x, n=(-1, 0, 1)):
    return np.concatenate([x + k for k in n])


def encode(view, cdir, width):
    o = os.path.join(OUTD, f"clay_j1013_{view}")
    pat = os.path.join(cdir, "frame_%04d.png")
    ncol = 160 if view == "edgeon" else 128
    run = lambda *a: subprocess.run([FF, "-y", "-loglevel", "error", *a], check=True)
    run("-framerate", str(FPS), "-i", pat, "-filter_complex",
        f"scale={width}:-2:flags=lanczos,split[x][y];[x]palettegen=max_colors={ncol}:stats_mode=full[p];"
        f"[y][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0", o + ".gif")
    run("-framerate", str(FPS), "-i", pat, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-crf", "18", "-r", str(FPS), o + ".mp4")
    run("-i", os.path.join(cdir, f"frame_{STILL_K:04d}.png"), "-frames:v", "1", "-update", "1", o + "_final.png")
    print(f"{o}.gif  {os.path.getsize(o + '.gif') / 1e6:.2f} MB")


def build_edgeon():
    man, files = load_frames("edgeon")
    box = union_bbox(files, pad=24)
    cw, ch = box[2] - box[0], box[3] - box[1]
    ph, y, e, mod, res = load_lc()
    # Placed ~12.5 in wide (max 10.7 in tall) on slide 7: layout in inches at that size, so pt = printed pt.
    W = 12.5; S = 1.5; dpi = GIF_W / W * S
    band, rend_h = 0.62, W * ch / cw
    lc_h, gap, rs_h, bot, left, right = 2.85, 0.1, 1.45, 1.05, 2.0, 0.25
    H = band + rend_h + 0.25 + lc_h + gap + rs_h + bot
    assert H <= 10.7, H
    fig = plt.figure(figsize=(W, H), dpi=dpi)
    fy = lambda top_in, h_in: (H - top_in - h_in) / H
    ax_r = fig.add_axes([0, fy(band, rend_h), 1, rend_h / H]); ax_r.axis("off")
    img = ax_r.imshow(over_bg(files[0], box), interpolation="lanczos", aspect="auto")
    fig.text(0.25 / W, 1 - 0.1 / H, "View from Earth", fontsize=32, fontweight="semibold", va="top")
    top_lc = band + rend_h + 0.25
    ax1 = fig.add_axes([left / W, fy(top_lc, lc_h), 1 - (left + right) / W, lc_h / H])
    ax2 = fig.add_axes([left / W, fy(top_lc + lc_h + gap, rs_h), 1 - (left + right) / W, rs_h / H], sharex=ax1)
    P, Y, E, M, R = per(ph), np.tile(y, 3), np.tile(e, 3), np.tile(mod, 3), np.tile(res, 3)
    o = np.argsort(P)
    eb = dict(ls="", marker="o", ms=4, mew=0, elinewidth=1.1, alpha=0.85, c=DATA_C, zorder=3)
    ax1.errorbar(P, Y, E, label="data ($g$)", **eb)
    ax1.plot(P[o], M[o], c=MODEL_C, lw=3.0, zorder=5, label="model")
    sig = float(np.median(e))
    ax2.axhspan(-sig, sig, color="white", alpha=0.16, lw=0, zorder=1)
    ax2.axhline(0, c="white", lw=2.0, ls="--", alpha=0.9, zorder=2)
    ax2.errorbar(P, R, E, **eb)
    dot_kw = dict(marker="o", ms=17, c=DOT_C, mec="white", mew=2.0, ls="", zorder=10, clip_on=False)
    d1, = ax1.plot([], [], **dot_kw); d2, = ax2.plot([], [], **dot_kw)
    ax1.set_xlim(-0.15, 1.15)
    span = mod.max() - mod.min()
    ax1.set_ylim(mod.min() - 0.12 * span, mod.max() + 0.12 * span)
    ax1.set_yticks([0.6, 0.8, 1.0]); ax1.set_ylabel("Flux")
    rl = 0.055; ax2.set_ylim(-rl, rl); ax2.set_yticks([-0.04, 0, 0.04]); ax2.set_yticklabels(["−0.04", "0", "0.04"])
    ax2.set_ylabel("Resid.")
    ax2.set_xticks([0, 0.5, 1.0]); ax2.set_xticklabels(["0", "0.5", "1"]); ax2.set_xlabel("Orbital phase")
    plt.setp(ax1.get_xticklabels(), visible=False)
    for a in (ax1, ax2):
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
        a.tick_params(labelsize=28); a.xaxis.label.set_size(30); a.yaxis.label.set_size(30)
    from matplotlib.patches import Patch
    h, l = ax1.get_legend_handles_labels()
    h.append(Patch(fc="white", alpha=0.16, ec="none")); l.append("typical error")
    h, l = [h[0], h[2], h[1]], [l[0], l[2], l[1]]       # column-major: (model, typical error) | (data)
    ax1.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=28, handlelength=1.1, columnspacing=1.2,
               handletextpad=0.4, labelspacing=0.25, bbox_to_anchor=(0.5, -0.02))
    ax1.yaxis.set_label_coords(-0.135, 0.5); ax2.yaxis.set_label_coords(-0.135, 0.5)
    cdir = os.path.join(os.environ.get("V2_COMP", HERE), "comp_edgeon"); os.makedirs(cdir, exist_ok=True)
    rows = []
    only = os.environ.get("V2_ONLY")          # test hook: draw only these frame indices, no encoding
    for r, f in zip(man, files):
        if only and str(r["k"]) not in only.split(","):
            continue
        phi = r["phase"] % 1.0
        img.set_data(over_bg(f, box))
        m1 = np.interp(phi, P[o], M[o])
        j = int(np.argmin(np.abs(ph - phi)))       # nearest data bin for the residual marker
        d1.set_data([phi], [m1]); d2.set_data([phi], [res[j]])
        fig.savefig(os.path.join(cdir, f"frame_{r['k']:04d}.png"), dpi=dpi)
        rows.append(dict(k=r["k"], phase=r["phase"], marker_x=phi, marker_model=m1, marker_resid=float(res[j])))
    plt.close(fig)
    fig_px = (W * dpi, H * dpi)
    axes_px = {n: list(a.get_window_extent().bounds) for n, a in (("lc", ax1), ("resid", ax2))}   # x0, y0(bottom), w, h
    json.dump(dict(box=box, fig_px=fig_px, axes_px=axes_px, xlim=list(ax1.get_xlim()), marker_ms=17, dpi=dpi, frames=rows), open(os.path.join(cdir, "compose_manifest.json"), "w"), indent=1)
    if not only:
        encode("edgeon", cdir, width=GIF_W)


def build_topdown():
    man, files = load_frames("topdown")
    x0, y0, x1, y1 = union_bbox(files, pad=20)
    # square crop centred on the centre of mass (image centre)
    W0, H0 = plt.imread(files[0]).shape[1], plt.imread(files[0]).shape[0]
    half = max(W0 / 2 - x0, x1 - W0 / 2, H0 / 2 - y0, y1 - H0 / 2)
    box = (int(W0 / 2 - half), int(H0 / 2 - half), int(W0 / 2 + half), int(H0 / 2 + half))
    S = 1.5; dpi = 72 * S
    sq, band, strip = 12.0, 0.95, 3.0              # inches (layout units; label sizes assume ~11 in placement)
    Wi, Hi = sq + strip, sq + band
    fig = plt.figure(figsize=(Wi, Hi), dpi=dpi)
    ax = fig.add_axes([0, 0, sq / Wi, sq / Hi]); ax.axis("off")
    img = ax.imshow(over_bg(files[0], box), interpolation="lanczos", aspect="auto")
    fig.text(0.3 / Wi, 1 - 0.12 / Hi, "View from above", fontsize=42, fontweight="semibold", va="top")
    ax_s = fig.add_axes([sq / Wi, 0, strip / Wi, sq / Hi]); ax_s.axis("off"); ax_s.set_xlim(0, 1); ax_s.set_ylim(0, 1)
    ax_s.add_patch(FancyArrowPatch((0.05, 0.5), (0.95, 0.5), arrowstyle="-|>,head_length=1.2,head_width=0.7",
                                   lw=5, color="#6fe3ff", mutation_scale=20))
    ax_s.text(0.5, 0.56, "to Earth", ha="center", va="bottom", fontsize=42, color="#6fe3ff", fontweight="semibold")
    cdir = os.path.join(os.environ.get("V2_COMP", HERE), "comp_topdown"); os.makedirs(cdir, exist_ok=True)
    for r, f in zip(man, files):
        img.set_data(over_bg(f, box))
        fig.savefig(os.path.join(cdir, f"frame_{r['k']:04d}.png"), dpi=dpi)
    plt.close(fig)
    json.dump(dict(box=box, frames=[dict(k=r["k"], phase=r["phase"]) for r in man]),
              open(os.path.join(cdir, "compose_manifest.json"), "w"), indent=1)
    encode("topdown", cdir, width=1000)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("edgeon", "both"): build_edgeon()
    if which in ("topdown", "both"): build_topdown()
