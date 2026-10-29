"""
Slide 8 composite: ATLAS J1138-5139, one lcurve model per night (disc + spot free per night; base F1_opq0_v2).
Seven tiles (4 + 3) + one legend tile; each tile = that night's clay render (render_night.py, same camera/lighting/
scale for all nights) above that night's folded data, its own lcurve model and the residuals; pink marker at the
frame's phase. One combined GIF (60 frames x 100 ms, loop), MP4 and a still.

Data / model per night (j1138_orcd/freespot, copied from ORCD ~/j1138_timing/freespot; provenance
gaiawd_periodicity_search/experiments/analysis_review_2026-10-15/j1138_lcurve_freespot): <night>.dat and the fit's
C++ model at the data times, <night>_freespot_model.txt. Folded with each fit's own t0 and P (times used as given,
no BJD conversion); data and model divided by the fit's linear trend 1 + slope (t - mid)/half-range; data binned in
50 phase bins, error = scatter / sqrt(n) (the 2024-02-11 file has placeholder errors, so file errors are not used).

GIF writer: one global palette (160 colours, no dither), and every frame after the first stores only the pixels that
changed (others transparent), which keeps the 7-tile loop small.

Layout in inches for placement 39.4 in wide: font sizes are printed pt (>= 28).
"""
import json, os, glob, subprocess, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import imageio_ffmpeg
from tcolor import tcolor, LOGT_MIN, LOGT_MAX

HERE = os.path.dirname(os.path.abspath(__file__))
FS = os.path.join(HERE, "j1138_orcd", "freespot")
OUTD = "/home/echickle/projects/ai-poster-2026/figures/poster_v4"
OUT = os.path.join(OUTD, "epoch_j1138_nights")
NIGHTS = ["UC_2023-03-08", "UC_2023-03-10", "UC_2023-03-19", "UC_2024-02-06", "UC_2024-02-10", "UC_2024-02-11", "LS_2026-05-23"]
CSV = "/home/echickle/projects/gaiawd_periodicity_search/experiments/analysis_review_2026-10-15/j1138_lcurve_freespot/freespot_results.csv"
BG = np.array([2, 3, 10]) / 255.0; BGHEX = "#02030a"
DATA_C, MODEL_C, DOT_C, FLAG_C = "#3ee05a", "#ffb43a", "#ff3b6a", "#9a9a9a"
N, FPS, DPI = 60, 10, 62
FF = imageio_ffmpeg.get_ffmpeg_exe()
plt.rcParams.update({"figure.facecolor": BGHEX, "axes.facecolor": BGHEX, "savefig.facecolor": BGHEX,
                     "axes.edgecolor": "white", "axes.labelcolor": "white", "text.color": "white",
                     "xtick.color": "white", "ytick.color": "white", "font.size": 28, "font.family": "DejaVu Sans",
                     "axes.linewidth": 1.6, "xtick.major.width": 1.6, "ytick.major.width": 1.6,
                     "xtick.major.size": 6, "ytick.major.size": 6})


def fit_params(n):
    out = {}
    for ln in open(os.path.join(HERE, "mods", f"j1138n_{n}.mod")):
        p = ln.split()
        if len(p) >= 3 and p[1] == "=":
            out[p[0]] = p[2]
    return out


def flags(n, p):
    f = []
    if float(p["cfrac_spot"]) < 0: f.append("stream fraction < 0")
    if float(p["temp_disc"]) > 1e5: f.append(f"disc {float(p['temp_disc']):.0e} K".replace("e+0", "e").replace("e+", "e"))
    if float(p["temp_spot"]) > 1e5: f.append(f"spot {float(p['temp_spot']):.0e} K".replace("e+0", "e").replace("e+", "e"))
    if n == "UC_2024-02-11": f.append("file errors corrupt")
    return f


def fold(n, p, nb=50):
    d = np.loadtxt(os.path.join(FS, f"{n}.dat")); m = np.loadtxt(os.path.join(FS, f"{n}_freespot_model.txt"))
    assert np.allclose(d[:, 0], m[:, 0], atol=1e-7)
    t = d[:, 0]; t0, P, sl = float(p["t0"]), float(p["period"]), float(p["slope"])
    tr = 1 + (t - (t.min() + t.max()) / 2) / ((t.max() - t.min()) / 2) * sl
    ph = ((t - t0) / P + 0.5) % 1.0 - 0.5
    y, mm = d[:, 2] / tr, m[:, 2] / tr
    edges = np.linspace(-0.5, 0.5, nb + 1); c = 0.5 * (edges[1:] + edges[:-1]); ib = np.digitize(ph, edges) - 1
    yb, eb, mb = (np.full(nb, np.nan) for _ in range(3))
    for k in range(nb):
        s = ib == k
        if s.sum() >= 3:
            yb[k] = y[s].mean(); eb[k] = y[s].std(ddof=1) / np.sqrt(s.sum()); mb[k] = mm[s].mean()
    o = np.argsort(ph)
    return c, yb, eb, mb, ph[o], mm[o]


def frames_of(n, kind="frames"):
    fd = os.path.join(HERE, "nights", f"{kind}_{n}")
    man = json.load(open(glob.glob(os.path.join(fd, "manifest_*.json"))[0]))["frames"]
    man.sort(key=lambda r: r["k"])
    return man, [os.path.join(fd, f"frame_{r['k']:04d}.png") for r in man]


def union_bbox(files, pad):
    lo = np.array([1e9, 1e9]); hi = np.array([-1e9, -1e9])
    for f in files:
        a = np.asarray(Image.open(f))[..., 3]
        ys, xs = np.nonzero(a > 5)
        lo = np.minimum(lo, [xs.min(), ys.min()]); hi = np.maximum(hi, [xs.max(), ys.max()])
    return int(lo[0]) - pad, int(lo[1]) - pad, int(hi[0]) + pad, int(hi[1]) + pad


def over_bg(f, box):
    im = np.asarray(Image.open(f), dtype=np.float32) / 255
    x0, y0, x1, y1 = box; H, W = im.shape[:2]
    out = np.tile(BG, (y1 - y0, x1 - x0, 1)).astype(np.float32)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    sub = im[sy0:sy1, sx0:sx1]; a = sub[..., 3:4]
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = sub[..., :3] * a + BG * (1 - a)
    return np.clip(out, 0, 1)


def write_gif(pngs, path, ncol=160):
    ims = [Image.open(p).convert("RGB") for p in pngs]
    W, H = ims[0].size
    sample = Image.new("RGB", (W, H * 4))
    for j, k in enumerate(np.linspace(0, len(ims) - 1, 4).astype(int)):
        sample.paste(ims[k], (0, H * j))
    pal = sample.quantize(colors=ncol, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [np.asarray(im.quantize(palette=pal, dither=Image.Dither.NONE)) for im in ims]
    TR = ncol                                      # transparent index (unused by the palette)
    palette = pal.getpalette()[:3 * ncol] + [0, 0, 0] * (256 - ncol)
    out = []
    for k, a in enumerate(q):
        b = a.copy()
        if k > 0:
            b[a == q[k - 1]] = TR
        im = Image.fromarray(b.astype(np.uint8), "P"); im.putpalette(palette); out.append(im)
    out[0].save(path, save_all=True, append_images=out[1:], duration=1000 // FPS, loop=0, transparency=TR,
                disposal=1, optimize=False)
    return q


def main():
    P = {n: fit_params(n) for n in NIGHTS}
    rows = {r["night"]: r for r in csv.DictReader(open(CSV))}
    MAN = {n: frames_of(n) for n in NIGHTS}
    box = union_bbox(sum((MAN[n][1] for n in NIGHTS), []), pad=10)
    cw, ch = box[2] - box[0], box[3] - box[1]
    W, H = 39.4, 13.5
    tw = W / 4; lw = tw - 1.75                     # light-curve axes width
    lc_h, rs_h, tit = 1.75, 0.75, 0.55
    th = (H - 0.55) / 2
    rh = th - (tit + 0.12 + lc_h + 0.08 + rs_h + 0.45); rw = min(lw, rh * cw / ch); rh = rw * ch / cw
    assert 2 * th + 0.55 <= H + 1e-6, (th, H)
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    imgs, dots, xs = [], [], []
    for j, n in enumerate(NIGHTS + ["legend"]):
        col, row = j % 4, j // 4
        x0 = col * tw; top = row * th
        if n == "legend":
            ax = fig.add_axes([(x0 + 0.5) / W, (H - top - th) / H, (tw - 0.6) / W, th / H]); ax.axis("off")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            lt = np.linspace(LOGT_MIN, LOGT_MAX, 256)
            ax.imshow(np.array([[tcolor(10 ** v) for v in lt]]), extent=(0.0, 0.9, 0.70, 0.80), aspect="auto")
            for T, lab in ((3e3, "3k"), (1e4, "10k"), (3e4, "30k"), (1e5, "100k"), (1e6, "1M")):
                xx = 0.9 * (np.log10(T) - LOGT_MIN) / (LOGT_MAX - LOGT_MIN)
                ax.plot([xx, xx], [0.68, 0.70], c="white", lw=1.5); ax.text(xx, 0.66, lab, ha="center", va="top", fontsize=28)
            ax.text(0.0, 0.89, "Temperature (K): disc, spot", fontsize=28, fontweight="semibold", va="top")
            ax.text(0.0, 0.50, "Disc tinted by its fitted T(r).\nSpot: glowing patch at its light\ncentroid, size ∝ spot length.\n"
                    "No stream. Seen 25° above\nthe orbit (Earth: 89°).", fontsize=28, va="top", linespacing=1.15)
            continue
        man, files = MAN[n]
        ax_r = fig.add_axes([(x0 + 1.5 + (lw - rw) / 2) / W, (H - top - tit - rh) / H, rw / W, rh / H]); ax_r.axis("off")
        imgs.append((ax_r.imshow(over_bg(files[0], box), interpolation="lanczos", aspect="auto"), files, box))
        inst, date = n.split("_"); r = rows[n]
        lab = ("ULTRACAM " if inst == "UC" else "Lightspeed ") + date
        fig.text((x0 + 0.3) / W, (H - top - 0.02) / H, lab, fontsize=28, fontweight="bold", va="top",
                 color="white" if inst == "UC" else "#6fe3ff")
        fl = flags(n, P[n])
        chi = "" if n == "UC_2024-02-11" else f"χ²ν {float(r['chi2nu_frozen']):.1f}→{float(r['chi2nu_free']):.1f}"
        if chi:
            fig.text((x0 + tw - 0.4) / W, (H - top - 0.02) / H, chi, ha="right", va="top", fontsize=28, color=MODEL_C)
        if fl:
            ax_r.text(1.0, 0.0, "unphysical: " + fl[0] if fl[0] != "file errors corrupt" else fl[0], transform=ax_r.transAxes,
                      ha="right", va="bottom", fontsize=28, color=FLAG_C,
                      bbox=dict(boxstyle="round,pad=0.15", fc="#2a2a2a", ec="none"))
        c, yb, eb, mb, pm, mm = fold(n, P[n])
        ytop = top + tit + rh + 0.12
        a1 = fig.add_axes([(x0 + 1.5) / W, (H - ytop - lc_h) / H, lw / W, lc_h / H])
        a2 = fig.add_axes([(x0 + 1.5) / W, (H - ytop - lc_h - 0.08 - rs_h) / H, lw / W, rs_h / H], sharex=a1)
        a1.errorbar(c, yb, eb, ls="", marker="o", ms=4.5, mew=0, elinewidth=1.1, c=DATA_C, zorder=3)
        a1.plot(pm, mm, c=MODEL_C, lw=2.4, zorder=5)
        a2.axhline(0, c="white", lw=1.4, ls="--", alpha=0.8)
        a2.errorbar(c, yb - mb, eb, ls="", marker="o", ms=4, mew=0, elinewidth=1.0, c=DATA_C)
        dk = dict(marker="o", ms=13, c=DOT_C, mec="white", mew=1.6, ls="", zorder=10, clip_on=False)
        d1, = a1.plot([], [], **dk); d2, = a2.plot([], [], **dk)
        dots.append((d1, d2, pm, mm, c, yb - mb))
        a1.set_xlim(-0.5, 0.5); a1.set_ylim(0.62, 1.2); a1.set_yticks([0.8, 1.0]); a1.set_yticklabels(["0.8", "1"])
        a2.set_ylim(-0.12, 0.12); a2.set_yticks([-0.1, 0.1]); a2.set_yticklabels(["−0.1", "0.1"])
        a2.set_xticks([-0.5, 0, 0.5]); a2.set_xticklabels(["−0.5", "0", "0.5"] if row == 1 or j == 3 else [])
        plt.setp(a1.get_xticklabels(), visible=False)
        for a in (a1, a2):
            a.spines["top"].set_visible(False); a.spines["right"].set_visible(False); a.tick_params(labelsize=28)
        if col == 0:
            a1.set_ylabel("Flux", fontsize=28); a2.set_ylabel("Res.", fontsize=28)
            a1.yaxis.set_label_coords(-0.2, 0.5); a2.yaxis.set_label_coords(-0.2, 0.5)
        if row == 1:
            a2.set_xlabel("Orbital phase", fontsize=28, labelpad=2)
    cdir = os.path.join(HERE, "nights", "comp"); os.makedirs(cdir, exist_ok=True)
    rowsout = []
    for k in range(N):
        phases = []
        for (im, files, bx), (d1, d2, pm, mm, c, res), n in zip(imgs, dots, NIGHTS):
            r = MAN[n][0][k]; assert r["k"] == k
            im.set_data(over_bg(files[k], bx))
            x = (r["phase"] + 0.5) % 1.0 - 0.5
            d1.set_data([x], [np.interp(x, pm, mm)])
            jj = int(np.nanargmin(np.where(np.isfinite(res), np.abs(c - x), np.inf)))
            d2.set_data([x], [res[jj]]); phases.append(r["phase"])
        assert np.allclose(phases, phases[0])
        fig.savefig(os.path.join(cdir, f"frame_{k:04d}.png"), dpi=DPI)
        rowsout.append(dict(k=k, phase=phases[0]))
    plt.close(fig)
    json.dump(dict(box=box, fig_in=(W, H), dpi=DPI, frames=rowsout), open(os.path.join(cdir, "compose_manifest.json"), "w"), indent=1)
    pngs = [os.path.join(cdir, f"frame_{k:04d}.png") for k in range(N)]
    write_gif(pngs, OUT + ".gif")
    run = lambda *a: subprocess.run([FF, "-y", "-loglevel", "error", *a], check=True)
    run("-framerate", str(FPS), "-i", os.path.join(cdir, "frame_%04d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-r", str(FPS), OUT + ".mp4")
    Image.open(pngs[18]).save(OUT + "_final.png")
    print(f"{OUT}.gif {os.path.getsize(OUT + '.gif') / 1e6:.2f} MB, size {Image.open(pngs[0]).size}, tile h {th:.2f} in")


if __name__ == "__main__":
    main()
