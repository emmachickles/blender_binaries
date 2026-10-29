"""
Frame QA of the slide-8 J1138 per-night animation (nights/frames_<night>, nights/masks_<night>, nights/comp, and the
delivered epoch_j1138_nights.gif). Same checks as ../j1013_v2/qa_v2.py, adapted to seven tiles of 60 frames:
  1 phase   : every night's frame k has phase k/60; constant step incl. the loop seam; all tiles share the phase
  2 motion  : un-occluded donor silhouette centroid (Workbench masks) follows the projected donor centre, with a small
              cyclic 2nd difference; disc silhouette likewise smooth
  3 frames  : no blank raw frames, nothing touching the raw frame border (no clipping), no duplicate composite frames
  4 exposure: background patch and the legend tile (static) identical in every composite frame
  5 GIF     : 60 frames, all 100 ms, loop forever, < 5 MB, decoded frames match the composites (palette error only)
  6 no rod  : nothing rendered outside the (3-px dilated) donor/disc silhouettes and the accretor's projected circle except pixels that fit inside one spot-patch
              footprint (total area <= pi (r+4px)^2, overall extent <= 2r + 8 px)
Writes nights/qa/qa_report.txt and nights/qa/contact_sheet.png (every GIF frame).
"""
import json, os, glob, hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence
from scipy.ndimage import binary_dilation, label, find_objects

HERE = os.path.dirname(os.path.abspath(__file__))
ND = os.path.join(HERE, "nights"); QA = os.path.join(ND, "qa"); os.makedirs(QA, exist_ok=True)
GIF = "/home/echickle/projects/ai-poster-2026/figures/poster_v4/epoch_j1138_nights.gif"
NIGHTS = ["UC_2023-03-08", "UC_2023-03-10", "UC_2023-03-19", "UC_2024-02-06", "UC_2024-02-10", "UC_2024-02-11", "LS_2026-05-23"]
N = 60
lines, ok_all = [], True
def say(s): print(s); lines.append(s)

def man(n, kind):
    m = json.load(open(glob.glob(os.path.join(ND, f"{kind}_{n}", "manifest_*.json"))[0]))
    return m, sorted(m["frames"], key=lambda r: r["k"])

def centroid(m):
    ys, xs = np.nonzero(m); return np.array([xs.mean(), ys.mean()])

for n in NIGHTS:
    M, fr = man(n, "frames")
    ph = np.array([r["phase"] for r in fr]); steps = np.diff(np.r_[ph, ph[0] + 1])
    ok1 = [r["k"] for r in fr] == list(range(N)) and np.allclose(steps, 1 / N, atol=1e-12)
    raw = [np.asarray(Image.open(os.path.join(ND, f"frames_{n}", f"frame_{k:04d}.png")), dtype=np.float32) / 255 for k in range(N)]
    sil = {g: [np.asarray(Image.open(os.path.join(ND, f"masks_{n}", g, f"frame_{k:04d}.png")))[..., 3] > 128 for k in range(N)]
           for g in ("donor", "disc")}
    cd = np.array([centroid(m) for m in sil["donor"]]); ck = np.array([centroid(m) for m in sil["disc"]])
    pred = np.array([r["donor_px"][:2] for r in fr])
    st = np.diff(np.r_[cd, cd[:1]], axis=0); pst = np.diff(np.r_[pred, pred[:1]], axis=0)
    dev = np.linalg.norm(st - pst, axis=1).max()
    d2 = np.linalg.norm(np.diff(np.r_[st[-1:], st], axis=0), axis=1).max()
    stk = np.diff(np.r_[ck, ck[:1]], axis=0); d2k = np.linalg.norm(np.diff(np.r_[stk[-1:], stk], axis=0), axis=1).max()
    med = np.median(np.linalg.norm(st, axis=1)); thr = max(0.25 * med, 2.0)
    ok2 = dev < thr and d2 < thr and d2k < max(0.25 * np.median(np.linalg.norm(stk, axis=1)), 2.0)
    fg = np.array([(im[..., 3] > 0.5).mean() for im in raw])
    edge = max(int((im[[0, -1], :, 3] > 0.02).sum() + (im[:, [0, -1], 3] > 0.02).sum()) for im in raw)   # clipped by the frame?
    ok3 = fg.min() > 0.005 and edge == 0
    rp_px = M["spot_radius"] * 8.0 * M["res"][0] / 20.0 + 4
    worst_area, worst_aspect, ncomp = 0, 0.0, 0
    pxu = M["res"][0] / 20.0                                  # px per Blender unit (ortho_scale 20)
    r_acc = float(np.load(os.path.join(HERE, f"mesh_j1138n_{n}.npz"))["scalar_r1"]) * 8.0 * pxu + 4
    YY, XX = np.mgrid[0:raw[0].shape[0], 0:raw[0].shape[1]]
    for k, im in enumerate(raw):
        ax_, ay_ = fr[k]["accretor_px"][:2]
        acc = (XX - ax_) ** 2 + (YY - ay_) ** 2 <= r_acc ** 2      # accretor sphere (no Workbench mask for it)
        stray = (im[..., 3] > 0.1) & ~binary_dilation(sil["donor"][k] | sil["disc"][k], iterations=3) & ~acc
        # everything outside the stars + disc must fit inside one spot-patch footprint: total area <= pi rp^2 and
        # bounding box of ALL stray pixels <= 2 rp + 8 px on its long side (the patch may be split by the disc/donor edge)
        ncomp = max(ncomp, label(stray)[1])
        if stray.any():
            ys, xs = np.nonzero(stray)
            worst_area = max(worst_area, int(stray.sum()))
            worst_aspect = max(worst_aspect, max(np.ptp(ys), np.ptp(xs)) + 1)
    ok6 = worst_area <= np.pi * rp_px ** 2 and worst_aspect <= 2 * rp_px + 8
    ok = ok1 and ok2 and ok3 and ok6; ok_all &= ok
    say(f"[{n}] 1 phase {N} frames step {steps.min():.6f}/{steps.max():.6f} {'PASS' if ok1 else 'FAIL'} | 2 motion donor "
        f"|step-proj| max {dev:.2f}px, 2nd diff {d2:.2f}px, disc 2nd diff {d2k:.2f}px (thr {thr:.1f}) {'PASS' if ok2 else 'FAIL'} | "
        f"3 fg {fg.min():.2%}..{fg.max():.2%}, pixels on frame border {edge} {'PASS' if ok3 else 'FAIL'} | 6 outside stars/disc: {ncomp} pieces max, area max {worst_area}px "
        f"(patch footprint {np.pi * rp_px ** 2:.0f}), extent max {worst_aspect:.0f}px (patch {2 * rp_px + 8:.0f}) {'PASS' if ok6 else 'FAIL'}")

cm = json.load(open(os.path.join(ND, "comp", "compose_manifest.json")))
okp = np.allclose([r["phase"] for r in cm["frames"]], np.arange(N) / N)
comp = [np.asarray(Image.open(os.path.join(ND, "comp", f"frame_{k:04d}.png")).convert("RGB"), dtype=np.int16) for k in range(N)]
H, W = comp[0].shape[:2]
cdiff = np.array([np.abs(comp[(k + 1) % N] - comp[k]).mean() for k in range(N)])
uniq = len({hashlib.md5(c.tobytes()).hexdigest() for c in comp})
ok3c = okp and cdiff.min() > 0 and uniq == N
say(f"[composite] tiles share phase k/60 {okp}; min consecutive diff {cdiff.min():.3f}/255; {uniq} unique frames -> {'PASS' if ok3c else 'FAIL'}")
leg = (slice(int(H * 0.55), H - 5), slice(int(W * 0.77), W - 5))
bgp = (slice(int(H * 0.52), int(H * 0.52) + 10), slice(5, 40))
d_leg = max(int((np.abs(c[leg] - comp[0][leg]).sum(2) > 0).sum()) for c in comp)
d_bg = max(int((np.abs(c[bgp] - comp[0][bgp]).sum(2) > 0).sum()) for c in comp)
ok4 = d_leg == 0 and d_bg == 0
say(f"[4 exposure] changed pixels vs frame 0: legend tile {d_leg}, background patch {d_bg} -> {'PASS' if ok4 else 'FAIL'}")
g = Image.open(GIF); du, frames = [], []
for f in ImageSequence.Iterator(g):
    du.append(f.info.get("duration")); frames.append(np.asarray(f.convert("RGB"), dtype=np.int16))
mb = os.path.getsize(GIF) / 1e6
err = max(float(np.abs(a - b).mean()) for a, b in zip(frames, comp))
gd = np.array([np.abs(frames[(k + 1) % N] - frames[k]).mean() for k in range(len(frames))])
ok5 = len(frames) == N and set(du) == {100} and g.info.get("loop") == 0 and mb < 5 and err < 4
say(f"[5 GIF] {W}x{H}, {len(frames)} frames, durations {sorted(set(du))} ms, loop={g.info.get('loop')}, {mb:.2f} MB; mean |GIF - composite| "
    f"max over frames {err:.2f}/255; frame-diff median {np.median(gd):.2f}, max {gd.max():.2f} (seam {gd[-1]:.2f}) -> {'PASS' if ok5 else 'FAIL'}")
ok_all &= ok3c and ok4 and ok5
tw = 480; thh = int(tw * H / W)
sheet = Image.new("RGB", (6 * tw, 10 * (thh + 20)), (40, 40, 40)); dr = ImageDraw.Draw(sheet)
try: font = ImageFont.truetype("DejaVuSans.ttf", 15)
except Exception: font = ImageFont.load_default()
for k, f in enumerate(frames):
    x, y = (k % 6) * tw, (k // 6) * (thh + 20)
    sheet.paste(Image.fromarray(f.astype(np.uint8)).resize((tw, thh), Image.LANCZOS), (x, y + 20))
    dr.text((x + 4, y + 2), f"{k}  phase {k / N:.3f}", fill=(255, 255, 0), font=font)
sheet.save(os.path.join(QA, "contact_sheet.png"))
say("ALL PASS" if ok_all else "SOME CHECKS FAILED")
open(os.path.join(QA, "qa_report.txt"), "w").write("\n".join(lines) + "\n")
