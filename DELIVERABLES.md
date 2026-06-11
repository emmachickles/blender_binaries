# J1013 visualisation — deliverables

## TL;DR

We built a 3D animation of the AM CVn binary ATLAS J1013$-$4516 whose
**rendered geometry and per-face brightness come directly from the same
lcurve fit that produced the published light curve**, then verified
self-consistency by re-integrating the mesh in Python and comparing
against the C++ `lcurve` output.

## Headline plots / animations

| File | What it shows |
|---|---|
| `j1013_animation_lcurve.mp4` (~10 MB) | 200-phase animation: lcurve_gpu-exported mesh, per-face flux drives emission, mass-transfer stream from L1 to disc, phase-folded LC panel with tracker dot. |
| `j1013_animation_lcurve.gif` (~60 MB) | Same animation as GIF. |
| `j1013_honesty_test.png` | Our re-integration vs. lcurve_gpu vs. C++ lcurve. |
| `j1013_honesty_per_component.png` | Per-component agreement (donor, accretor, disc, spot) against C++ output files. |
| `j1013_geometry_diagram.png` | Top-down schematic with scale bar in lcurve units. |
| `j1013_comparison.png` | Procedural Roche + procedural materials vs. lcurve-honest mesh, side-by-side. |
| `j1013_summary.png` | Single-page article-ready figure (geometry + render + honesty). |

## Numbers

- 65 301 donor faces, 31 560 disc faces, 15 096 edge faces, 12 724
  accretor faces, 200 bright-spot faces. **123 081 lcurve faces total.**
- Honesty: our integration of the lcurve_gpu mesh reproduces lcurve_gpu's
  per-component output to **< 10⁻⁴ relative error** at every phase.
- vs. published C++ `lcurve` (`good_model_g.dat`): **2% median residual,
  ~8% peak** — limited by the disc-opacity treatment.
- Per-component vs. C++: **donor 3.7%, disc 1.5%, spot 5.7%, accretor 1.4%**
  median residuals.

## What's "real" in the render

All of these come straight from the lcurve fit:

- Mass ratio q = 0.1535, inclination i = 83.55°, r1, r2 (Roche-filling).
- Donor's actual Roche lobe surface (L1 cusp visible).
- Disc's true outer radius (0.541 a) and flaring law h(r) = h0·rᵝ.
- Per-face brightness with gravity darkening (T ∝ gᵝ), irradiation by
  the companion, Doppler beaming (β₂ = -40.6 — relativistic donor),
  Claret-4 limb darkening.
- Bright-spot impact location (angle 152°) and brightness profile.
- Mass-transfer stream trajectory from restricted-3-body + Coriolis.
- Light curve in the panel: real g-band binned data + C++ lcurve fit.

## What's artistic (called out in PIPELINE.md)

- Component colour palettes (donor cool-cyan vs. disc warm-gold) —
  inverted from the actual blackbody temperatures for visual contrast.
- Compositor *Fog Glow* bloom.
- Indigo gradient world background.
- 50 background stars at random positions, camera-parented.
- Per-face quads slightly inflated to look connected.

## Code

```
j1013_export_lcurve_mesh.py        run on hypernova; dumps the NPZ
j1013_lcurve_mesh.npz              mesh + per-face flux from lcurve_gpu
j1013_honesty_test.py              integrator + comparison plot (matplotlib)
j1013_honesty_per_component.py     per-component honesty plot
j1013_render_lcurve_kurz.py        Blender script (one phase)
j1013_animate_lcurve_kurz.py       driver (200 phases + composite)
j1013_geometry_diagram.py          top-down 2D schematic
j1013_comparison_figure.py         procedural vs. honest side-by-side
j1013_summary_figure.py            single-page article composite
PIPELINE.md                        full technical description
DELIVERABLES.md                    this file
```

## Reproducing from scratch

```bash
# 1. Export the mesh on hypernova
ssh hypernova
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lcurve_gpu
python /tmp/j1013_export_lcurve_mesh.py    # one-time, 30 s
exit

# 2. Pull NPZ down
scp hypernova:/tmp/j1013_lcurve_mesh.npz .

# 3. Verify honesty
python3 j1013_honesty_test.py
python3 j1013_honesty_per_component.py

# 4. Render animation (~12 min CPU)
python3 j1013_animate_lcurve_kurz.py --n 200
```

## Known gaps / next moves

- The C++ `lcurve` includes the disc as an opaque occulter for the
  donor when `opaque=1`. We've implemented a thin-z-plane approximation
  (`USE_OPAQUE_DISC=1` default) that closes ~25 % of the residual.
  Implementing the FLARED disc (h(r) > 0) as the occulter would close
  another chunk.
- We're at i = 83.5° (the real inclination). For an article hero shot
  a slightly elevated camera (40-50° elevation) shows the disc face
  better; we render this on demand via `BLENDER_TOPDOWN=1` for the
  Kurzgesagt scene.
- Multi-band: `good_model_{u,r,i}.dat` exist; rendering colour-band-
  weighted versions is one re-export away.
