# ATLAS J1138−5139 clay render (lcurve mesh + light curve)

Edge-on clay animation of the 27.7-minute eclipsing double white dwarf ATLAS J1138−5139
(Chickles et al. 2025, ApJ 987, 206), made the same way as the J1013 renders in the parent
folder: **the rendered geometry is the lcurve fit's own mesh, and summing that mesh reproduces
the model light curve.** Built 2026-10-29 for slide 7 of the MGAIC ePoster
(`~/projects/ai-poster-2026`, `figures/poster_v4/clay_j1138.{gif,mp4}`).

## Which model

`~/projects/ATLASJ1138-5139/g.mod` (copied to `cpp_ref/g_published.mod`): the ULTRACAM g-band
lcurve fit from the 2025 paper work. It is the model the J1138 timing analysis calls "the
published Roche geometry" and renders as its template, and the source of the band templates in
`EphemerisRefit/data/lcurve_model/` (identical file). The other top-level files are variants:
`b.mod` = the u-band (350 nm) companion fit; `g_fixed.mod` = g.mod with a different t0 only;
`g_acc.mod` = an alternative (q 0.443, disc 2.6 kK, no trend polynomial); `g_ellip.mod` = a
point-mass ellipsoidal toy (q = 1, eclipses, disc and spot off). The later refit
`EphemerisRefit/work/refit/out/F1_opq0_v2.fit` (r1 0.087, i 89.20°) fits the six-night stack
better (Δχ² = −1344) but is unpublished, so it is not used here.

Caveats carried by g.mod (from the wiki system card and the lcurve-modeling skill):
q = 0.432 and i = 89.02° come from photometry only (the paper's masses give q ≈ 0.235 from RVs
plus Roche filling); `opaque = 0`, so the disc never blocks light from either star;
the disc (12.5 kK, r = r1…0.35 a) and the spot parameters are fixed, not fitted, yet the disc
supplies 7.9 % of the g-band light; the spot supplies ≈ 0.01 %. χ² of g.mod against g.dat =
2900 for 450 points (C++ lroche, `cpp_ref/g_published_vs_gdat.log`).

## Pipeline

1. `cpp_ref/make_variants.py`: g.mod with the per-night trend polynomial off (`v_full.mod`), plus
   `add_disc`/`add_spot` toggles. `cpp_ref/run_lroche_orcd.py`: C++ lroche renders of these on
   orcd-login (401 phases over one orbit, `v_*.out`) and χ² against g.dat.
2. `j1138_export_lcurve_mesh.py`: builds the grids with Kevin Burdge's lcurve_gpu (copied
   read-only from hypernova:/data/ZTFJ1539/New_LCURVE/lcurve-gpu into `lcurve-gpu/`, not
   committed) exactly as `light_curve_comp` does, and dumps per-face position, normal, area,
   flux and eclipse windows to `j1138_lcurve_mesh.npz` (accretor 825, donor 30 466, disc 6493,
   rim 1512, spot 200 faces). Run with `~/miniforge3-fresh/envs/wd-periodicity/bin/python`
   (CuPy 14 on the RTX 5070).
3. `j1138_honesty_test.py`: re-integrates the mesh face by face (integrator imported unchanged
   from `../j1013_honesty_test.py`) → `j1138_honesty_test.png`, `j1138_honesty_summary.txt`.
4. `j1138_render_clay.py` (Blender 5.2, `blender -b -P`): clay port of
   `../j1013_render_lcurve_kurz.py` (same quads, palette, world fill, sun lamp). Camera along
   lcurve's earth vector (cos 2πφ, −sin 2πφ); disc drawn partly see-through because opaque = 0;
   transparent film composited on near-black.
5. `j1138_animate_clay.py --render --composite`: 120 uniform phase steps → GIF with every frame
   100 ms (12 s, seamless loop) + MP4; light curve and residual panel (binned observed − model,
   pink phase line) drawn at poster size (12.5 in wide, labels 30–34 pt; ≥ 29 pt as placed,
   12.1 in wide). GIF 4.4 MB, 1000 × 907. Data = g.dat folded on g.mod's
   own t0/P (no BJD conversion), divided by g.mod's trend polynomial, 100 phase bins; model =
   C++ lroche `v_full.out`.

6. `j1138_frame_qa.py`: checks every GIF frame (count, equal 100 ms durations, constant
   phase-marker step with one wrap, smooth donor motion across the loop seam, no blank or
   duplicate frames, constant background) and writes `j1138_contact_sheet.jpg`. All pass.

## Honesty test result

See `j1138_honesty_summary.txt`. Mesh re-integration vs lcurve_gpu: identical to < 10⁻⁶.
Vs C++ lroche (one free scale): median 0.002 %, **max 0.59 %**; the whole residual is the bright
spot, which lcurve_gpu draws visible over a smaller phase range than C++ (stars and disc agree
to ≤ 0.08 % of the total at every phase).

## Note on the J1013 renders

`../j1013_render_lcurve_kurz.py` puts the camera at azimuth +2πφ, while lcurve's (and the
J1013 honesty test's) earth vector is at −2πφ: the J1013 animations are the mirror image in
phase (the hot spot faces the camera at φ ≈ 0.44 instead of 0.56). Eclipses are unaffected.
Not changed here.
