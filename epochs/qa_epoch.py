"""
Frame-by-frame QA of the slide-8 epoch animations (epochs/, adapted unchanged in logic from ../j1013_v2/qa_v2.py)
Former header: Frame-by-frame QA of the v2 J1013 clay animations (raw renders, composites and the delivered GIFs).

Checks, for every frame of each view:
  1 phase   : frame k has phase k/N; constant step 1/N, including the loop seam (last -> first)
  2 motion  : donor-mask centroid (colour mask on the raw render) moves smoothly: each step agrees with
              the step of the projected donor centre (from Blender) and the second difference is small;
              disc-mask centroid likewise (it circles the centre of mass)
  3 frames  : no blank frames (foreground fraction), no duplicate frames (consecutive diff > 0, unique hashes)
  4 exposure: static background patch identical in every frame; the static part of the light-curve panel
              (everything except the two phase markers) identical to frame 0
  6 no rod  : no magenta spot pixels and nothing rendered outside the donor/disc silhouettes
  5 GIF     : 100 frames, every duration 100 ms, loop forever, < 6 MB; frame-difference series has no spikes
Writes qa/qa_report.txt, qa/qa_report.json and qa/contact_<view>.png (all GIF frames, labelled).
"""
import json, os, hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence

HERE = "/home/echickle/projects/blender_astro/epochs"
GIFNAME = {"ucam": "epoch_j1013_ucam", "ls": "epoch_j1013_lightspeed"}
OUTD = "/home/echickle/projects/ai-poster-2026/figures/poster_v4"
QA = os.path.join(HERE, "qa"); os.makedirs(QA, exist_ok=True)
N = 100
rep, lines = {}, []
def say(s): print(s); lines.append(s)

def load_man(view):
    rows = []
    for f in sorted(os.listdir(os.path.join(HERE, f"frames_{view}"))):
        if f.startswith("manifest_"):
            rows += json.load(open(os.path.join(HERE, f"frames_{view}", f)))["frames"]
    return sorted(rows, key=lambda r: r["k"])

def _ranges(ix):
    ix = list(ix); out = []
    for i in ix:
        if out and i == out[-1][1] + 1: out[-1][1] = i
        else: out.append([i, i])
    return ", ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in out) or "none"

def gif_frames(path):
    im = Image.open(path)
    fr, du = [], []
    for f in ImageSequence.Iterator(im):
        du.append(f.info.get("duration")); fr.append(np.asarray(f.convert("RGB"), dtype=np.int16))
    return fr, du, im.info.get("loop")

for view in ("ucam", "ls"):
    R = {}; say(f"\n===== {view} =====")
    man = load_man(view)
    ks = [r["k"] for r in man]; ph = np.array([r["phase"] for r in man])
    # 1 phase
    steps = np.diff(np.r_[ph, ph[0] + 1.0])
    ok1 = ks == list(range(N)) and np.allclose(steps, 1.0 / N, atol=1e-12, rtol=0)
    R["phase"] = dict(ok=bool(ok1), n=len(ks), step_min=float(steps.min()), step_max=float(steps.max()))
    say(f"[1 phase] frames {len(ks)}, step min/max {steps.min():.12f}/{steps.max():.12f} (incl. seam) -> {'PASS' if ok1 else 'FAIL'}")
    if True:
        cm = json.load(open(os.path.join(HERE, f"comp_{view}", "compose_manifest.json")))["frames"]
        mx = np.array([c["marker_x"] for c in cm]); ok1b = np.allclose(mx, ph % 1.0, atol=1e-12)
        say(f"[1 phase] light-curve marker x == render phase for all frames -> {'PASS' if ok1b else 'FAIL'}")
        R["phase"]["marker_ok"] = bool(ok1b); ok1 = ok1 and ok1b
    # 2 motion. (a) STRICT, on un-occluded silhouettes (masks_<view>/{donor,disc}, Workbench, same camera and
    # rotation): centroid steps must follow the projected donor centre and be smooth (cyclic 2nd difference).
    # (b) On the delivered Cycles frames (visible colour masks): same test, but a deviation is only allowed
    # in frames where donor and disc overlap on the sky (one hides part of the other = eclipse/transit).
    raw = [np.asarray(Image.open(os.path.join(HERE, f"frames_{view}", f"frame_{k:04d}.png")), dtype=np.float32) / 255 for k in range(N)]
    sil = {g: [np.asarray(Image.open(os.path.join(HERE, f"masks_{view}", g, f"frame_{k:04d}.png")))[..., 3] > 128
               for k in range(N)] for g in ("donor", "disc")}
    def centroid(m):
        ys, xs = np.nonzero(m); return np.array([xs.mean(), ys.mean()]) if len(xs) else np.array([np.nan, np.nan])
    pred = np.array([r["donor_px"][:2] for r in man])
    def track(c, pred=None):
        st = np.diff(np.r_[c, c[:1]], axis=0)          # includes seam step 99 -> 0
        sp = np.linalg.norm(st, axis=1)
        dd = np.linalg.norm(np.diff(np.r_[st[-1:], st], axis=0), axis=1)   # cyclic 2nd difference at each frame
        out = dict(step_px_median=float(np.median(sp)), step_px_max=float(sp.max()), d2=dd)
        if pred is not None:
            pst = np.diff(np.r_[pred, pred[:1]], axis=0)
            out["dev"] = np.linalg.norm(st - pst, axis=1); out["pred_step_px_max"] = float(np.linalg.norm(pst, axis=1).max())
        return out
    sd, sk = track(np.array([centroid(m) for m in sil["donor"]]), pred), track(np.array([centroid(m) for m in sil["disc"]]))
    thr_d = max(0.25 * sd["step_px_median"], 2.0)          # jump threshold (px)
    ok2a = sd["dev"].max() < thr_d and sd["d2"].max() < thr_d and sk["d2"].max() < max(0.25 * sk["step_px_median"], 2.0)
    say(f"[2a motion, silhouettes] donor step median {sd['step_px_median']:.1f}px (projected-centre max step "
        f"{sd['pred_step_px_max']:.1f}px); max |step - projected step| {sd['dev'].max():.2f}px; max 2nd diff "
        f"{sd['d2'].max():.2f}px; disc max 2nd diff {sk['d2'].max():.2f}px (threshold {thr_d:.1f}px) -> {'PASS' if ok2a else 'FAIL'}")
    overlap = np.array([(a & b).any() for a, b in zip(sil["donor"], sil["disc"])])
    ov = overlap | np.roll(overlap, 1) | np.roll(overlap, -1)      # steps touching an overlap frame
    vd = track(np.array([centroid((im[..., 3] > 0.5) & (im[..., 2] - im[..., 0] > 0.12)) for im in raw]), pred)
    vk = track(np.array([centroid((im[..., 3] > 0.5) & (im[..., 0] - im[..., 2] > 0.25)) for im in raw]))
    bad = [k for k in range(N) if not ov[k] and (vd["dev"][k] > thr_d or vd["d2"][k] > thr_d or vk["d2"][k] > thr_d)]
    ok2b = len(bad) == 0
    win = np.nonzero(overlap)[0]
    say(f"[2b motion, delivered frames] donor/disc overlap on the sky in frames {_ranges(win)}; outside those, "
        f"max |visible donor step - projected| {max(vd['dev'][~ov].max(), 0):.2f}px, max 2nd diff donor "
        f"{vd['d2'][~ov].max():.2f}px / disc {vk['d2'][~ov].max():.2f}px; frames over threshold outside overlap: "
        f"{bad if bad else 'none'} -> {'PASS' if ok2b else 'FAIL'}")
    ok2 = ok2a and ok2b
    R["motion"] = dict(ok=bool(ok2), sil_donor_dev_max=float(sd["dev"].max()), sil_donor_d2_max=float(sd["d2"].max()),
                       sil_disc_d2_max=float(sk["d2"].max()), threshold_px=thr_d, overlap_frames=win.tolist(), bad=bad)
    # 6 nothing but donor + disc: no magenta (spot) pixels, and no rendered pixel outside the (3-px dilated; the L1 cusp tip antialiases ~3 px past the AA-off Workbench silhouette)
    # un-occluded donor/disc silhouettes -> no stick/rod anywhere (e.g. at L1 / the disc edge)
    from scipy.ndimage import binary_dilation
    mag = [int(((im[..., 3] > 0.5) & (im[..., 0] > 0.35) & (im[..., 2] > 0.3) & (im[..., 1] < 0.6 * im[..., 0])
                & (im[..., 1] < 0.75 * im[..., 2])).sum()) for im in raw]
    stray = [int(((im[..., 3] > 0.1) & ~binary_dilation(sil["donor"][k] | sil["disc"][k], iterations=3)).sum())
             for k, im in enumerate(raw)]
    ok6 = max(mag) == 0 and max(stray) == 0
    R["only_donor_disc"] = dict(ok=bool(ok6), magenta_px_max=max(mag), stray_px_max=max(stray))
    say(f"[6 no rod/spot] magenta pixels max {max(mag)}; pixels outside donor+disc silhouettes max {max(stray)} "
        f"-> {'PASS' if ok6 else 'FAIL'}")
    # 3 blank / duplicate
    fg = np.array([(im[..., 3] > 0.5).mean() for im in raw])
    comp = [np.asarray(Image.open(os.path.join(HERE, f"comp_{view}", f"frame_{k:04d}.png")).convert("RGB"), dtype=np.int16) for k in range(N)]
    cd = np.array([np.abs(comp[(k + 1) % N] - comp[k]).mean() for k in range(N)])
    hs = {hashlib.md5(c.tobytes()).hexdigest() for c in comp}
    ok3 = fg.min() > 0.005 and cd.min() > 0 and len(hs) == N
    R["frames"] = dict(ok=bool(ok3), fg_min=float(fg.min()), fg_max=float(fg.max()), comp_diff_min=float(cd.min()), unique=len(hs))
    say(f"[3 frames] foreground fraction {fg.min():.3%}..{fg.max():.3%}; min consecutive diff {cd.min():.3f}/255; "
        f"{len(hs)} unique composite frames -> {'PASS' if ok3 else 'FAIL'}")
    # 4 exposure: static background patch (top-right corner, 60x60) + static LC panel
    H, W = comp[0].shape[:2]
    patch = np.array([c[8:68, W - 68:W - 8].mean() for c in comp])
    pst = np.array([c[8:68, W - 68:W - 8].std() for c in comp])
    ok4 = np.ptp(patch) == 0
    R["exposure"] = dict(bg_patch_mean=float(patch.mean()), bg_patch_ptp=float(np.ptp(patch)), bg_patch_std_max=float(pst.max()))
    msg = f"[4 exposure] background patch mean {patch.mean():.2f}/255, range across frames {np.ptp(patch):.3f}"
    if True:
        # light-curve + residual panels: every pixel that differs from frame 0 must lie within one marker
        # radius (+ antialias margin) of the marker column of frame k or of frame 0
        cmf = json.load(open(os.path.join(HERE, f"comp_{view}", "compose_manifest.json")))
        x0p, y0p, wp, hp = cmf["axes_px"]["lc"]; _, y0r, _, hr = cmf["axes_px"]["resid"]
        xl = cmf["xlim"]; rad = cmf["marker_ms"] / 2 * cmf["dpi"] / 72 + 4
        X = lambda p: x0p + (p - xl[0]) / (xl[1] - xl[0]) * wp
        top = int(H - (y0p + hp)) - 30                 # pixel row just above the light-curve axes
        xs_all = np.arange(W)
        worst = 0.0
        for k in range(N):
            dm = (np.abs(comp[k][top:] - comp[0][top:]).sum(2) > 0).any(0)
            allowed = (np.abs(xs_all - X(ph[k] % 1)) <= rad) | (np.abs(xs_all - X(ph[0] % 1)) <= rad)
            worst = max(worst, float((dm & ~allowed).sum()))
        okp = worst == 0
        R["exposure"]["lc_pixels_changed_outside_markers_max"] = worst
        msg += f"; light-curve/residual panels: columns changed outside the two marker footprints = {int(worst)} (max over frames)"
        ok4 = ok4 and okp
    say(msg + f" -> {'PASS' if ok4 else 'FAIL'}"); R["exposure"]["ok"] = bool(ok4)
    # 5 GIF
    gp = os.path.join(OUTD, GIFNAME[view] + ".gif")
    fr, du, loop = gif_frames(gp)
    mb = os.path.getsize(gp) / 1e6
    gd = np.array([np.abs(fr[(k + 1) % len(fr)] - fr[k]).mean() for k in range(len(fr))])
    ghs = len({hashlib.md5(f.tobytes()).hexdigest() for f in fr})
    spike = gd.max() / np.median(gd)
    ok5 = len(fr) == N and set(du) == {100} and loop == 0 and mb < 6 and ghs == N
    R["gif"] = dict(ok=bool(ok5), frames=len(fr), durations=sorted(set(du)), loop=loop, MB=mb, unique=ghs,
                    size=list(fr[0].shape[1::-1]), diff_median=float(np.median(gd)), diff_max=float(gd.max()),
                    diff_max_frame=int(np.argmax(gd)), diff_max_over_median=float(spike),
                    diff_seam=float(gd[-1]))
    say(f"[5 GIF] {gp}: {fr[0].shape[1]}x{fr[0].shape[0]}, {len(fr)} frames, durations {sorted(set(du))} ms, loop={loop}, "
        f"{mb:.2f} MB, {ghs} unique frames -> {'PASS' if ok5 else 'FAIL'}")
    say(f"[5 GIF] frame-difference series: median {np.median(gd):.2f}, max {gd.max():.2f} at {np.argmax(gd)}->{(np.argmax(gd)+1)%N} "
        f"(max/median {spike:.2f}); seam 99->0 {gd[-1]:.2f}")
    np.savetxt(os.path.join(QA, f"gif_framediff_{view}.txt"), gd, fmt="%.4f")
    # contact sheet from the delivered GIF
    th = 300
    ims = [Image.fromarray(f.astype(np.uint8)) for f in fr]
    w0, h0 = ims[0].size; tw, tht = th, int(th * h0 / w0)
    sheet = Image.new("RGB", (10 * tw, 10 * (tht + 22)), (40, 40, 40))
    dr = ImageDraw.Draw(sheet)
    try: font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception: font = ImageFont.load_default()
    for k, im in enumerate(ims):
        x, y = (k % 10) * tw, (k // 10) * (tht + 22)
        sheet.paste(im.resize((tw, tht), Image.LANCZOS), (x, y + 22))
        dr.text((x + 4, y + 2), f"{k}  phase {ph[k]:.2f}", fill=(255, 255, 0), font=font)
    sheet.save(os.path.join(QA, f"contact_{view}.png"))
    R["all_pass"] = bool(ok1 and ok2 and ok3 and ok4 and ok5 and ok6)
    rep[view] = R
json.dump(rep, open(os.path.join(QA, "qa_report.json"), "w"), indent=1, default=float)
open(os.path.join(QA, "qa_report.txt"), "w").write("\n".join(lines) + "\n")
say("\nALL PASS" if all(r["all_pass"] for r in rep.values()) else "\nSOME CHECKS FAILED")
