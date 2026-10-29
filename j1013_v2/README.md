# j1013_v2: clay animations for MGAIC ePoster slide 7 (2026-10-29)

Renders one orbit at 100 uniform phases (0, 0.01, ..., 0.99) for two views: edge-on (from Earth, orthographic, i = 83.5 deg) and top-down (fixed camera, binary rotating). Plays at 10 fps with exactly 100 ms per GIF frame and loops seamlessly.

Changes from the v1 clay renders (`../j1013_animate_lcurve_clay*.py`):
- **Stream rod and bright spot not drawn (render only).** The old `MassStream` tube (a ballistic L1-to-disc NURBS curve) is gone. lcurve has no stream component, so it contributed zero model flux. The lcurve bright spot is also omitted from the render (Emma, 2026-10-29: its magenta stick at the disc rim read as a stream "rod"). In the model the spot is **5.2% of the g-band flux on average and 14.6% at most** (`stream_flux_check.py`). The light curve and residuals shown are the **full lcurve model, spot included**. Drawn: donor, accretor, disc and rim. QA check 6 confirms no magenta pixels and nothing rendered outside the donor/disc silhouettes in any frame.
- **No phase mirroring.** The binary rotates by +2πφ under a fixed camera, which matches lcurve's `earth(φ) = (sin i cos 2πφ, −sin i sin 2πφ, cos i)`. v1 orbited the camera to +2πφ, so it was mirrored. See `qa/phase_convention.txt`.
- **No temporal aliasing.** There is no camera spin, and every frame uses the same seed, OptiX denoising, transparent film and a constant near-black background.
- **Residual panel added.** Edge-on shows the light curve plus residuals (data − `binned_model.dat`, the fit at the data phases), with a zero line, a ±median-error band and the pink marker. The light curve is the full lcurve fit; nothing removed from the render is removed from the model.

Run:
```
./render_all.sh                                   # both views, ~5 min wall on the RTX 5070 (concurrent)
for v in edgeon topdown; do QA_MASKS=1 /snap/bin/blender -b -P render_clay_v2.py -- $v 100 masks_$v 1; done
PY=~/miniforge3-fresh/envs/wd-periodicity/bin/python
$PY compose_v2.py both                            # -> ai-poster-2026/figures/poster_v4/clay_j1013_{edgeon,topdown}.{gif,mp4}, _final.png
$PY qa_v2.py                                      # frame QA -> qa/qa_report.txt, qa/contact_*.png
$PY phase_convention_check.py; $PY stream_flux_check.py
```
Status: delivered 2026-10-29 and all QA checks pass. `build_poster_v4.py` still has to be switched to these files; the slide-7 owner does that.
