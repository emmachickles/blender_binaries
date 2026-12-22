"""Hot-spot comparison stills: lcurve's line of emitters (as in the v2 render) vs the same spot drawn on the disc rim (SPOT_RIM)."""
import os, sys
import site_v2 as S
from PIL import Image, ImageDraw, ImageFont
for k in list(S.SETS):
    sc, env, crop = S.SETS[k]
    S.SETS[k + "_rim"] = (sc, dict(env, SPOT_RIM="1"), crop)
for v in list(S.VIDEOS):
    fn, kind, w = S.VIDEOS[v]
    S.VIDEOS[v + "_rim"] = ((lambda f: (lambda th: f(th) + "_rim"))(fn), kind, w)
ix = lambda p: int(round((p - S.PH0) * S.N)) % S.N
ROWS = [("j1013/hero", [ix(0.85), ix(0.15), ix(0.30)]), ("j1013/topdown", [ix(0.20)]), ("j1138/model", [ix(0.85), ix(0.15)])]
if sys.argv[1] == "render":
    setname = sys.argv[2]
    idxs = sorted({i for v, I in ROWS for th in ("light", "dark") if S.VIDEOS[v + "_rim"][0](th) == setname for i in I})
    S.render(setname, idxs, tag="sb")
else:
    out = os.path.join(S.W, "storyboards", "spot_tiles"); os.makedirs(out, exist_ok=True)
    font = lambda sz, b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), sz)
    for th in ("light", "dark"):
        tiles = []
        for v, I in ROWS:
            co, cn = S.Compositor(v, th, tag="full"), S.Compositor(v + "_rim", th, tag="sb")
            for i in I:
                po = os.path.join(out, f"{v.replace('/', '_')}_{i:04d}_{th}_line.png"); co.save(i, po, dpi=100)
                pn = os.path.join(out, f"{v.replace('/', '_')}_{i:04d}_{th}_rim.png"); cn.save(i, pn, dpi=100)
                tiles.append((f"{v.split('/')[0].upper()} {v.split('/')[1]}, phase {S.phase(i) % 1:.2f}", po, pn))
            co.close(); cn.close()
        CW, pad = 640, 14; bg, fg = ("#ffffff", "#1a1c1f") if th == "light" else ("#02030a", "#ffffff")
        ims = [[Image.open(p).convert("RGB") for p in t[1:]] for t in tiles]
        ims = [[im.resize((CW, round(im.size[1] * CW / im.size[0])), Image.LANCZOS) for im in r] for r in ims]
        H = 110 + sum(max(im.size[1] for im in r) + 34 + pad for r in ims) + pad
        cv = Image.new("RGB", (pad + 2 * (CW + pad), H), bg); d = ImageDraw.Draw(cv)
        d.text((pad, 14), "Hot spot: two ways to draw it", fill=fg, font=font(30, True))
        d.text((pad, 66), "LEFT  lcurve's line of emitters (current)", fill=fg, font=font(21, True))
        d.text((pad + CW + pad, 66), "RIGHT  same spot drawn on the rim", fill=fg, font=font(21, True)); y = 110
        for (lab, _, _), r in zip(tiles, ims):
            d.text((pad + 4, y + 4), lab, fill=fg, font=font(20)); y += 34
            for k, im in enumerate(r):
                cv.paste(im, (pad + k * (CW + pad), y))
            y += max(im.size[1] for im in r) + pad
        o = os.path.join(S.W, "storyboards", f"hotspot_compare_{th}_phone.png"); cv.save(o); print(o, cv.size)
