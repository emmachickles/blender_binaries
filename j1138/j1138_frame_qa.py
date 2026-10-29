"""
Frame QA for the poster GIF clay_j1138.gif (run after j1138_animate_clay.py --composite).

Checks every frame of the encoded GIF:
  * frame count and equal durations (100 ms);
  * the pink phase marker moves by one constant step per frame, monotonically,
    wrapping exactly once (uniform phase steps, single clean orbit);
  * the donor's centroid moves smoothly (no jumps: second difference small
    against the frame-to-frame motion), and the step from the last frame back
    to the first matches the others (seamless loop);
  * no blank frames, no duplicate consecutive frames in the render band;
  * constant background (corner patches identical in every frame).
Also writes a contact sheet of all frames, j1138_contact_sheet.jpg.
"""
import os
import sys

import numpy as np
from PIL import Image

GIF = sys.argv[1] if len(sys.argv) > 1 else "/home/echickle/projects/ai-poster-2026/figures/poster_v4/clay_j1138.gif"
HERE = os.path.dirname(os.path.abspath(__file__))
g = Image.open(GIF)
frames, durs = [], []
for k in range(g.n_frames):
    g.seek(k)
    durs.append(g.info.get("duration"))
    frames.append(np.asarray(g.convert("RGB"), dtype=np.int16))
F = np.stack(frames)
n, h, w, _ = F.shape
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


check("frame count", n == 120, f"n={n}, size {w}x{h}")
check("equal durations", len(set(durs)) == 1 and durs[0] == 100, f"durations={sorted(set(durs))} ms")

# render band = top rows until the first light-curve pixel; find it from the image layout
band = int(round(h * 3.67 / (3.67 + 0.2 + 4.1 + 0.12 + 1.9 + 1.35)))
R = F[:, :band]

# pink marker: dot colour #ff3b6a in the light-curve/residual area
lcF = F[:, band:]
pink = (lcF[..., 0] > 220) & (lcF[..., 1] < 100) & (lcF[..., 2] > 70) & (lcF[..., 2] < 140)
xs = np.array([np.median(np.where(p)[1]) if p.any() else np.nan for p in pink])
check("marker found in every frame", np.all(np.isfinite(xs)))
dx = np.diff(xs)
wraps = np.where(dx < 0)[0]
step = np.median(dx[dx > 0])
fwd = dx[dx > 0]
check("marker wraps exactly once", len(wraps) == 1, f"at frame {wraps + 1}")
check("constant marker step", np.max(np.abs(fwd - step)) <= 1.5, f"step {step:.2f} px, max dev {np.max(np.abs(fwd - step)):.2f} px")

# donor centroid (clay blue: B > R + 30)
blue = (R[..., 2] > R[..., 0] + 30) & (R[..., 2] > 80)
cx = np.array([np.mean(np.where(b)[1]) if b.any() else np.nan for b in blue])
area = blue.sum(axis=(1, 2))
check("donor visible in every frame", np.all(area > 1000), f"min area {area.min()} px")
cxl = np.concatenate([cx, cx[:1]])        # include the loop seam
d1 = np.diff(cxl)
d2 = np.abs(np.diff(np.concatenate([d1, d1[:1]])))
check("smooth donor motion incl. loop seam", d2.max() < 0.6 * np.abs(d1).max() + 3,
      f"max |Δx| {np.abs(d1).max():.1f} px/frame, max |Δ²x| {d2.max():.1f} px, seam Δx {d1[-1]:.1f}")

diff = np.array([np.abs(R[(i + 1) % n] - R[i]).mean() for i in range(n)])
check("no duplicate consecutive frames", diff.min() > 0.05, f"min mean |Δ| {diff.min():.3f}, seam {diff[-1]:.3f}, median {np.median(diff):.3f}")
check("no blank frames", np.all(R.reshape(n, -1).std(axis=1) > 5))
corners = np.stack([F[:, :8, :8], F[:, :8, -8:], F[:, band - 8:band, :8]]).reshape(3, n, -1)
check("constant background", np.all(corners.max(axis=1) - corners.min(axis=1) <= 2),
      f"corner RGB {F[0, 2, 2].tolist()}")

# contact sheet
cols = 12
th_w = 250
th_h = int(h * th_w / w)
sheet = Image.new("RGB", (cols * th_w, int(np.ceil(n / cols)) * th_h), (60, 60, 60))
for i in range(n):
    im = Image.fromarray(F[i].astype(np.uint8)).resize((th_w - 4, th_h - 4))
    sheet.paste(im, ((i % cols) * th_w + 2, (i // cols) * th_h + 2))
out = os.path.join(HERE, "j1138_contact_sheet.jpg")
sheet.save(out, quality=85)
print("contact sheet:", out)
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
