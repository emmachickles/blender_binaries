# epochs/: lcurve fits that change between epochs (MGAIC ePoster, Epochs slide), 2026-10-29

**On the poster (slide 9, "Epochs"):** `ai-poster-2026/figures/poster_v4/epoch_j1138_nights.{gif,mp4}` and `_final.png`.
ATLAS J1138−5139 has one lcurve model per night: 6 ULTRACAM nights plus the Lightspeed night 2026-05-23. Each
night's fit has the disc and spot free (`j1138_orcd/freespot/`, copied from ORCD `~/j1138_timing/freespot`;
provenance and caveats in `gaiawd_periodicity_search/experiments/analysis_review_2026-10-15/j1138_lcurve_freespot/README.md`).
Seven clay tiles and a legend. Each tile shows the night's render, the folded data, the fit's own C++ model and the
residuals. The GIF is 60 frames × 100 ms, loops, 2442×837 px, 2.5 MB.

Drawing convention (also in `render_night.py`):
- Stars: the fit's lcurve meshes in fixed clay colours.
- Disc: see-through, because opaque = 0. Each face is tinted by T(r) = temp_disc·(r/r_disc)^texp_disc using `tcolor.py`. The rim is neutral clay.
- Spot: a round glowing patch at the |flux|-weighted centroid of the fit's spot elements. Its radius is 0.015 a + 0.12·length_spot (capped at 0.06 a) and its tint comes from temp_spot. It is not drawn as the element line, so there is no rod.
- No stream is drawn.
- The camera sits 25° above the orbital plane (i_view = 65°); Earth sees the system at i = 89.2°. Camera, lighting and scale are the same for every night.

Results:
- Honesty (`honesty_nights_summary.txt`): the re-integrated mesh equals lcurve_gpu to < 1e-4 %. lcurve_gpu vs each fit's C++ model file has a median difference of 0.2–0.6 % and a max of 0.4–2.1 % (2.1 % is 2023-03-19).
- Light shares: the spot supplies ≤ 1 % of the light and the disc 5–14 %.
- QA (`nights/qa/qa_report.txt`, `contact_sheet.png`): ALL PASS. Checks: phase k/60 with the seam included; smooth donor and disc motion from the masks; no blank or duplicate frames; no frame-border clipping; static legend and background; GIF timing and size; nothing outside the stars and disc except one spot-patch footprint.

**Made, not placed:**
- J1013 ULTRACAM (good.mod) vs Lightspeed (bin2.mod) epoch GIFs: `epoch_j1013_{ucam,lightspeed}.gif`, with `render_epoch.py`, `compose_epoch.py`, `qa_epoch.py` (ALL PASS) and `honesty.py`.
  - Honesty: ULTRACAM max 0.28 %, Lightspeed max 2.1 %, with an opaque flared-disc occulter.
  - `diskspot.mod` is bin2.mod with t1 = t2 = 500 K. It is a disc+spot component render, not a fit.
- The J1138 stacked-data trio: published geometry, adopted F1_opq0_v2, and opaque-disc F2_opq1_v2 (rejected). Meshes and `honesty_j1138.py` are here, but nothing was rendered.
  - χ² on the 6-night stack: 5984 / 4640 / 4706.
  - Opaque model: matching C++ needs the disc to self-occult (now in `honesty.integrate(self_occult=True)`). With it, the median difference is 0.2 % and the max 1.0 %.

Run order: `export_mesh.py` → `honesty*.py` → `nights/render_all.sh` → `compose_nights.py` → `qa_nights.py`.
Blender: `/snap/bin/blender -b -P`. Python: `~/miniforge3-fresh/envs/wd-periodicity/bin/python`.
