"""Website animations v2 (J1013 + J1138), oreo.

One matte style for both themes (frames rendered once with a transparent background, composited on
the page colour), tracking labels, one-orbit light curve with phone-sized text.

  python site_v2.py storyboard            a few stills per view, tiled, light | dark
  python site_v2.py render                all frames (N per set), composites, mp4 + jpg posters in out_v2/

Timing: N frames = one orbit, constant phase step, phase runs -0.25 -> 0.75, 20 fps.
"""
import json, os, subprocess, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patheffects as pe
from PIL import Image

W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(W, "j1138_rerender"))
BLENDER = os.environ.get("BLENDER", "/snap/bin/blender")
NORB = 2                           # Emma 2026-12-22: light curve and video show the fold twice (two orbits)
N, FPS, PH0 = 240, 20, -0.25      # Emma 2026-12-22: orbit twice as slow (12 s); 240 frames keeps 20 fps
SAMPLES = os.environ.get("SAMPLES", "64")
FILL = "0.08"                      # Emma 2026-12-22: Option B, deeper shading
J1013 = os.path.join(W, "j1013_rerender", "j1013_render_lcurve_kurz.py")
J1138 = os.path.join(W, "j1138_rerender", "j1138_render_clay.py")
LC13 = os.path.join(W, "j1013_rerender", "lcurve")
V13 = dict(CLAY_MODE="1", LIGHT_BG="1", LIGHT_FILL=FILL, FILM_TRANSPARENT="1", SPOT_GLOW="1", DONOR_HULL="1",
           STREAM_BEVEL="0.016", SPOT_INFLATE="2.0", LABEL_JSON="1", SPOT_RIM="1")
# Emma 2026-12-22: J1138 drawn from the q = 0.24 refit (jwst-accretion-stages b3_wd_q024), not the published g.mod (q = 0.43)
os.environ["J1138_REF"] = "cpp_ref_q024"
V38 = dict(V2="1", LIGHT_BG="1", LIGHT_FILL=FILL, LABEL_JSON="1", SPOT_RIM="1",
           J1138_NPZ=os.path.join(W, "j1138_rerender", "j1138_lcurve_mesh_q024.npz"))
# frame sets: script, env, crop (x0, y0, x1, y1) in render pixels
SETS = {
    "j1013_edge": (J1013, V13, (160, 160, 1120, 590)),
    "j1013_top":  (J1013, dict(V13, TOPDOWN="1", TOPDOWN_SPIN="1", TOPDOWN_SCALE="36"), (280, 0, 1000, 720)),
    "j1138_light": (J1138, V38, (0, 150, 1600, 775)),                          # accretor greyed for the white page
    "j1138_dark":  (J1138, dict(V38, ACC_COL="0.93,0.93,0.96"), (0, 150, 1600, 775)),
}
ST = {
    "dark":  dict(bg="#02030a", fg="#ffffff", data="#3ee05a", model="#ffb43a", dot="#ff3b6a", dotedge="#ffffff", los="#6fe3ff",
                  lab={"donor": "#9cc4ff", "disc": "#f0a468", "spot": "#ff6fe0", "accretor": "#e6e9f2", "stream": "#ffc23a"},
                  comp={"disc": "#e88c47", "star2": "#6fa0f0", "spot": "#e659d9", "star1": "#cfd6e6"}),
    "light": dict(bg="#ffffff", fg="#1a1c1f", data="#1e9e3c", model="#c96a00", dot="#d81b60", dotedge="#1a1c1f", los="#0a7ea4",
                  lab={"donor": "#1f5fc4", "disc": "#b4551a", "spot": "#b8239f", "accretor": "#565f70", "stream": "#a86a00"},
                  comp={"disc": "#c9661f", "star2": "#2f6fd6", "spot": "#b8239f", "star1": "#7d8799"}),
}
COMP_LABEL = [("disc", "Disc"), ("star2", "Donor"), ("spot", "Hot spot"), ("star1", "White dwarf")]
# videos: name -> (frame set per theme, kind, figure width in inches = final px / 100)
VIDEOS = {
    "j1013/hero":        (lambda th: "j1013_edge", "edge", 9.6),
    "j1013/components":  (lambda th: "j1013_edge", "edge_comp", 9.6),
    "j1013/topdown":     (lambda th: "j1013_top", "top", 7.2),
    "j1138/model":       (lambda th: "j1138_" + th, "edge", 9.6),
}


def phase(i):
    return PH0 + i / N


def fdir(setname, tag):
    return os.path.join(W, "frames_v2" if tag == "full" else "storyboards/v2_stills", setname)


def render(setname, idxs, tag="full"):
    script, env_extra, _ = SETS[setname]
    d = fdir(setname, tag); os.makedirs(d, exist_ok=True)
    env = dict(os.environ, SAMPLES=SAMPLES, **env_extra); t0 = time.time()
    for k, i in enumerate(idxs):
        out = os.path.join(d, f"frame_{i:04d}.png")
        if os.path.exists(out) and os.path.exists(out[:-4] + ".json"):
            continue
        r = subprocess.run([BLENDER, "--background", "--python", script, "--", repr(phase(i)), str(i), d],
                           capture_output=True, text=True, env=env)
        if not os.path.exists(out):
            print(r.stdout[-1500:], r.stderr[-1500:]); raise RuntimeError(f"{setname} frame {i} failed")
        if k % 20 == 0:
            print(f"[{setname}] {k + 1}/{len(idxs)}  {time.time() - t0:.0f}s", flush=True)
    return d


def wrap(ph):
    """phases in [0,1) -> [PH0, PH0+1)"""
    return (np.asarray(ph, float) - PH0) % 1.0 + PH0


def srt(t, *ys):
    o = np.argsort(t); return (t[o],) + tuple(y[o] for y in ys)


_LC = {}


def load_lc(obj):
    if obj in _LC:
        return _LC[obj]
    if obj == "j1013":
        d = np.loadtxt(os.path.join(LC13, "binned.dat")); m = np.loadtxt(os.path.join(LC13, "good_model_g.dat"))
        comps = {k: srt(wrap(c[:, 0]), c[:, 2]) for k, _ in COMP_LABEL
                 for c in [np.loadtxt(os.path.join(LC13, f"good_model_g_{k}.dat"))]}
        out = dict(d=srt(wrap(d[:, 0]), d[:, 2], d[:, 3]), m=srt(wrap(m[:, 0]), m[:, 2]), comps=comps)
    else:
        import j1138_animate_clay as A
        lc = A.load_lc()
        out = dict(d=srt(wrap(lc["bx"]), np.asarray(lc["by"]), np.asarray(lc["be"])), m=srt(wrap(lc["mph"]), lc["mf"]), comps={})
    _LC[obj] = out
    return out


def load_frame(d, i, crop, bg):
    im = Image.open(os.path.join(d, f"frame_{i:04d}.png")).convert("RGBA")
    base = Image.new("RGBA", im.size, bg); base.alpha_composite(im)
    lab = json.load(open(os.path.join(d, f"frame_{i:04d}.json")))
    x0, y0 = crop[0], crop[1]
    for v in lab.values():                       # to cropped pixel coordinates
        for k in ("x0", "x1", "cx"): v[k] -= x0
        for k in ("y0", "y1", "cy"): v[k] -= y0
    return np.asarray(base.convert("RGB").crop(crop)), lab


def ramp(x, a, b):
    return float(np.clip((x - a) / (b - a), 0.0, 1.0))


class Compositor:
    """One figure per (video, theme); draw(i) updates it for frame i."""

    def __init__(self, video, theme, tag="full"):
        setfn, kind, fw = VIDEOS[video]
        self.obj = video.split("/")[0]; self.kind = kind; self.theme = theme; self.st = st = ST[theme]
        self.set = setfn(theme); self.d = fdir(self.set, tag); self.crop = SETS[self.set][2]
        w, h = self.crop[2] - self.crop[0], self.crop[3] - self.crop[1]
        self.w, self.h = w, h
        self.u = w / (fw * 100.0)                 # render pixels per final-video pixel
        fs = 19 if fw > 8 else 16                 # pt; 1 pt = 100/72 final px
        self.fs = fs
        comp = kind == "edge_comp"
        ih = fw * h / w; lg = 0.95 if comp else 0.5; lh = 2.9 if fw > 8 else 2.5
        self.fig = fig = plt.figure(figsize=(fw, ih + lg + lh), facecolor=st["bg"])
        gs = GridSpec(3, 1, height_ratios=[ih, lg, lh], hspace=0.0, left=0.115 if fw > 8 else 0.15, right=0.955, top=1.0,
                      bottom=(0.78 if fw > 8 else 0.72) / (ih + lg + lh))
        ai = self.ai = fig.add_subplot(gs[0]); axl = fig.add_subplot(gs[1]); al = self.al = fig.add_subplot(gs[2])
        ai.set_position([0, 1 - ih / (ih + lg + lh), 1, ih / (ih + lg + lh)])
        for a in (ai, axl):
            a.axis("off"); a.set_facecolor(st["bg"])
        self.im = ai.imshow(np.zeros((h, w, 3), np.uint8)); ai.set_xlim(0, w); ai.set_ylim(h, 0)
        halo = [pe.withStroke(linewidth=3.5, foreground=st["bg"])]
        T = lambda key, txt, **kw: ai.text(0, 0, txt, color=st["lab"][key], fontsize=fs - 3, fontweight="bold", ha="center",
                                           va="center", zorder=9, path_effects=halo, **kw)
        self.t = dict(donor=T("donor", "Donor star"), disc=T("disc", "Accretion disc"), wd=T("accretor", "White dwarf"),
                      spot=T("spot", "Hot spot"))
        if self.obj == "j1013":
            self.t["stream"] = T("stream", "Gas stream")
        self.wdmark, = ai.plot([], [], marker="o", ms=8 if kind != "top" else 9, mfc="none", mec=st["lab"]["accretor"], mew=2.0, ls="", zorder=8)
        self.leads = {k: ai.plot([], [], "-", lw=1.6, color=st["lab"][c], zorder=8)[0]
                      for k, c in (("spot", "spot"), ("wd", "accretor"), ("stream", "stream"))}
        if kind == "top":
            cx, cy = w / 2.0, h / 2.0
            cy = h - 26 * self.u                              # bottom-right corner: the donor never passes there
            ai.annotate("", xy=(w - 8 * self.u, cy), xytext=(w - 150 * self.u, cy), zorder=7,
                        arrowprops=dict(arrowstyle="-|>", color=st["los"], lw=2.6, mutation_scale=22))
            ai.text(w - 12 * self.u, cy - 20 * self.u, "to Earth", color=st["los"], fontsize=fs - 3, fontweight="bold",
                    ha="right", va="bottom", zorder=9, path_effects=halo)
            ai.text(12 * self.u, 14 * self.u, "View from above the orbit", color=st["fg"], fontsize=fs - 3, ha="left", va="top",
                    alpha=0.85, zorder=9)
        # ---- light curve
        lc = load_lc(self.obj); td, yd, ed = lc["d"]; tm, ym = lc["m"]; self.tm, self.ym = tm, ym
        rep = lambda t, *ys: (np.concatenate([t + k for k in range(NORB)]),) + tuple(np.tile(y, NORB) for y in ys)   # repeat the fold
        td, yd, ed = rep(td, yd, ed); tm2, ym2 = rep(tm, ym)
        for k in ("axes.edgecolor", "axes.labelcolor", "text.color", "xtick.color", "ytick.color"):
            plt.rcParams[k] = st["fg"]
        al.set_facecolor(st["bg"])
        hd = al.errorbar(td, yd, ed, c=st["data"], ls="", elinewidth=1.0, alpha=0.85, marker="o", ms=4.0, mew=0, zorder=3)
        handles, labels = [hd], ["Observed"]
        if comp:
            for k, lab in COMP_LABEL:
                tc, yc = rep(*lc["comps"][k])
                hl, = al.plot(tc, yc, "-", c=st["comp"][k], lw=2.4, zorder=4)
                handles.append(hl); labels.append(lab + (" (≈0)" if yc.max() < 1e-3 else ""))
        hm, = al.plot(tm2, ym2, "-", c=st["model"], lw=3.0, zorder=5)
        handles.insert(1, hm); labels.insert(1, "Model (total)" if comp else "Model")
        self.dot, = al.plot([], [], "o", c=st["dot"], ms=15, mec=st["dotedge"], mew=1.6, zorder=10, ls="")
        self.vline = al.axvline(PH0, color=st["dot"], lw=1.4, alpha=0.55, zorder=2)
        sp = ym.max() - ym.min()
        al.set_xlim(PH0, PH0 + NORB); al.set_ylim(0.0 if comp else min(ym.min(), yd.min()) - 0.08 * sp, max(ym.max(), yd.max()) + 0.10 * sp)
        al.set_xticks([0, 0.5, 1, 1.5]); al.set_xticklabels(["0", "0.5", "1", "1.5"])
        al.locator_params(axis="y", nbins=4)
        al.tick_params(labelsize=fs - 3, length=5, width=1.2, colors=st["fg"])
        al.set_xlabel("Orbital phase", fontsize=fs, color=st["fg"]); al.set_ylabel("Brightness", fontsize=fs, color=st["fg"])
        for s in ("top", "right"): al.spines[s].set_visible(False)
        for s in ("left", "bottom"): al.spines[s].set_linewidth(1.2); al.spines[s].set_color(st["fg"])
        al.grid(True, alpha=0.15, color=st["fg"])
        axl.legend(handles, labels, loc="center", ncol=3 if comp else 2, frameon=False, fontsize=fs - 3, labelcolor=st["fg"],
                   handlelength=1.4, columnspacing=1.2, handletextpad=0.5, borderaxespad=0)

    def _place(self, key, x, y, alpha=1.0, **kw):
        t = self.t[key]; t.set_position((x, y)); t.set_alpha(alpha); t.set_visible(alpha > 0.02)
        for k, v in kw.items():
            getattr(t, "set_" + k)(v)

    def _lead(self, key, x0, y0, x1, y1, alpha=1.0):
        l = self.leads[key]; l.set_data([x0, x1], [y0, y1]); l.set_alpha(alpha); l.set_visible(alpha > 0.02)

    def draw(self, j):
        i = j % N                                            # render frame; j runs over NORB orbits
        img, L = load_frame(self.d, i, self.crop, self.st["bg"]); self.im.set_data(img)
        u = self.u; w, h = self.w, self.h; don, dsc, acc, spt = L["donor"], L["disc"], L["accretor"], L.get("spot")
        row = 26 * u                                         # one text row
        if self.kind == "top":
            c = np.array([acc["cx"], acc["cy"]]); dc = np.array([(don["x0"] + don["x1"]) / 2, (don["y0"] + don["y1"]) / 2])
            self._place("donor", dc[0], dc[1])               # on the star itself
            self.t["donor"].set_color("#0b1e44"); self.t["donor"].set_path_effects([])
            self._place("disc", c[0], c[1] + 3.2 * row); self.t["disc"].set_color("#5a2a08"); self.t["disc"].set_path_effects([])
            self._place("wd", c[0], c[1] - 1.5 * row); self.t["wd"].set_color("#3a3f4a"); self.t["wd"].set_path_effects([])
            self.wdmark.set_data([c[0]], [c[1]]); self.wdmark.set_markeredgecolor("#3a3f4a")
            self._lead("wd", 0, 0, 0, 0, 0.0)
            if spt:
                s = np.array([spt["cx"], spt["cy"]]); n = (s - c) / np.linalg.norm(s - c)
                tgt = n * 1.0; perp = np.array([-n[1], n[0]])
                # label off the rim, on the side away from the donor
                side = -np.sign(np.dot(dc - s, perp)) or 1.0
                p = s + n * 2.2 * row + perp * side * 3.4 * row
                p[0] = np.clip(p[0], 70 * u, w - 70 * u); p[1] = np.clip(p[1], 18 * u, h - 18 * u)
                self._place("spot", p[0], p[1]); self._lead("spot", s[0], s[1], p[0] - n[0] * 0.7 * row, p[1] - n[1] * 0.7 * row)
                # gas stream label: midway between the spot and the donor, offset to the other side
                mid = 0.5 * (s + (dc + (c - dc) / np.linalg.norm(c - dc) * 0.5 * (don["x1"] - don["x0"]) * 0.0))
                l1 = dc + (s - dc) * 0.82
                q = l1 - perp * side * 4.6 * row
                q[0] = np.clip(q[0], 80 * u, w - 80 * u); q[1] = np.clip(q[1], 18 * u, h - 18 * u)
                self._place("stream", q[0], q[1]); self._lead("stream", l1[0], l1[1], q[0] + perp[0] * side * 0.8 * row, q[1] + perp[1] * side * 0.8 * row)
        else:
            dx = (don["x0"] + don["x1"]) / 2; top = min(don["y0"], dsc["y0"], acc["y0"]); bot = max(don["y1"], dsc["y1"], acc["y1"])
            cx = acc["cx"]
            body_bot = max(dsc["y1"], acc["y1"])
            # how much the donor overlaps the disc/white dwarf in projection (0 = clear, 1 = on top of each other)
            sep = abs(dx - cx); clear = ramp(sep, 0.5 * (don["x1"] - don["x0"]) + 30 * u, 0.5 * (don["x1"] - don["x0"]) + 110 * u)
            ybelow = body_bot + 0.9 * row                     # under the disc; fades while the donor passes in front
            # Emma 2026-12-22: labels stay on at all times, also while their part is hidden from view
            self._place("disc", cx, ybelow)
            if self.obj == "j1013":                           # white dwarf is a point hidden inside the opaque disc
                self.wdmark.set_data([cx], [acc["cy"]])
                ywd = dsc["y0"] - 0.9 * row
                self._place("wd", cx, ywd); self._lead("wd", cx, ywd + 0.45 * row, cx, acc["cy"] - 7 * u)
            else:
                self.wdmark.set_data([], [])
                ywd = min(acc["y0"], dsc["y0"]) - 0.8 * row
                self._place("wd", cx, ywd); self._lead("wd", 0, 0, 0, 0, 0.0)
            yd = don["y0"] - 0.8 * row                       # donor label: above the star, lifted over the white dwarf label when they line up
            yd -= (1.0 - clear) * max(0.0, yd - (ywd - 1.05 * row))
            self._place("donor", np.clip(dx, 80 * u, w - 80 * u), max(yd, 0.6 * row))
            if spt:
                sx, sy = spt["cx"], spt["cy"]
                yl = body_bot + 0.9 * row
                self._place("spot", np.clip(sx, 60 * u, w - 60 * u), yl + 1.15 * row); self._lead("spot", sx, sy + 5 * u, sx, yl + 0.7 * row)
            if "stream" in self.t:
                self._place("stream", 0, 0, 0.0); self._lead("stream", 0, 0, 0, 0, 0.0)
        ph = PH0 + j / N; y = float(np.interp(ph, self.tm, self.ym, period=1.0))
        self.dot.set_data([ph], [y]); self.vline.set_xdata([ph, ph])

    def save(self, i, path, dpi=150):
        self.draw(i); self.fig.savefig(path, dpi=dpi, facecolor=self.st["bg"])

    def close(self):
        plt.close(self.fig)


def storyboard():
    rows = [("j1013/hero", [int(round((p - PH0) * N)) for p in (0.0, 0.2)]),
            ("j1013/components", [int(round((0.6 - PH0) * N))]),
            ("j1013/topdown", [int(round((p - PH0) * N)) for p in (0.2,)]),
            ("j1138/model", [int(round((p - PH0) * N)) for p in (0.0, 0.2, 0.5)])]
    need = {}
    for v, idxs in rows:
        for th in ("light", "dark"):
            need.setdefault(VIDEOS[v][0](th), set()).update(idxs)
    for s, idxs in need.items():
        render(s, sorted(idxs), tag="sb")
    sd = os.path.join(W, "storyboards", "v2_tiles"); os.makedirs(sd, exist_ok=True)
    tiles = []
    for v, idxs in rows:
        cs = {th: Compositor(v, th, tag="sb") for th in ("light", "dark")}
        for i in idxs:
            pair = []
            for th in ("light", "dark"):
                p = os.path.join(sd, f"{v.replace('/', '_')}_{i:04d}_{th}.png"); cs[th].save(i, p, dpi=100); pair.append(p)
            tiles.append((f"{v.split('/')[0].upper()} {v.split('/')[1]}, phase {phase(i):.2f}".replace("J1013", "J1013").replace("-0.00", "0.00"), pair))
        for c in cs.values(): c.close()
    from PIL import ImageDraw, ImageFont
    font = lambda sz, b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), sz)
    # phone board: each tile at ~phone video width (2x for sharpness); one board per theme + a combined side-by-side
    for name, cols, CW in (("light", [0], 780), ("dark", [1], 780), ("both", [0, 1], 640)):
        pad = 14; bg = "#ffffff" if name != "dark" else "#02030a"; fg = "#1a1c1f" if name != "dark" else "#ffffff"
        ims = [[Image.open(p[c]).convert("RGB") for c in cols] for _, p in tiles]
        ims = [[im.resize((CW, round(im.size[1] * CW / im.size[0])), Image.LANCZOS) for im in r] for r in ims]
        H = 70 + sum(r[0].size[1] + 34 + pad for r in ims) + pad; Wd = pad + len(cols) * (CW + pad)
        cv = Image.new("RGB", (Wd, H), bg); d = ImageDraw.Draw(cv)
        d.text((pad, 16), "Storyboard v2" + ("" if name == "both" else f" ({name} theme)"), fill=fg, font=font(30, True)); y = 70
        for (lab, _), r in zip(tiles, ims):
            d.text((pad + 4, y + 4), lab, fill=fg, font=font(20)); y += 34
            for k, im in enumerate(r):
                cv.paste(im, (pad + k * (CW + pad), y))
            y += r[0].size[1] + pad
        out = os.path.join(W, "storyboards", f"storyboard_v2_{name}_phone.png"); cv.save(out); print(out, cv.size)


def full():
    for s in SETS:
        render(s, range(N))
    out = os.path.join(W, "out_v2")
    for v, (setfn, kind, fw) in VIDEOS.items():
        for th in ("dark", "light"):
            c = Compositor(v, th); tmp = os.path.join(W, "frames_v2", "comp_" + v.replace("/", "_") + "_" + th); os.makedirs(tmp, exist_ok=True)
            for i in range(NORB * N):
                c.save(i, os.path.join(tmp, f"c_{i:04d}.png"), dpi=150)
            c.close()
            dst = os.path.join(out, v + "_" + th); os.makedirs(os.path.dirname(dst), exist_ok=True)
            px = int(round(fw * 100))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "c_%04d.png"), "-an",
                            "-vf", f"scale={px}:-2", "-c:v", "libx264", "-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", dst + ".mp4"], check=True)
            im = Image.open(os.path.join(tmp, "c_0000.png")).convert("RGB")
            im.resize((px, round(im.size[1] * px / im.size[0])), Image.LANCZOS).save(dst + ".jpg", quality=88)
            print("wrote", dst + ".mp4", flush=True)


if __name__ == "__main__":
    {"storyboard": storyboard, "render": full}[sys.argv[1]]()
