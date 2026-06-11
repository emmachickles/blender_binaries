# blender_binaries

**Physically faithful [Blender](https://www.blender.org/) visualizations of interacting compact binary stars, driven directly by [`lcurve`](https://github.com/trmrsh/cpp-lcurve) model fits.**

The geometry you see is *not* an artist's impression — it is the **same mesh that produces the model light curve**. Each surface element from the `lcurve` fit (Roche-lobe–filling donor, accretor, accretion disc, gas stream, and bright spot) is built into Blender, then rendered two ways: a bare **"clay"** model (matte, sun-lit — what is *really* there) and an artistic **"skin"** (emission + bloom — what it might *look* like). The render is composited with the phase-folded light curve so you can watch geometry and brightness in lockstep.

Showcase system: **ATLAS J1013−4516**, an eclipsing **8.56-minute** mass-transferring binary (mass ratio _q_ ≈ 0.15, inclination _i_ ≈ 83.5°) — Chickles et al. 2026, ApJ.

---

## Gallery

**Edge-on clay render + phase-folded light curve.** The honest `lcurve` mesh under a single sun lamp — Roche-lobe donor (blue), accretion disc (orange), compact accretor, gas stream, and the non-luminous magenta hot spot at the impact point. The pink dot tracks orbital phase; the deep dip is the eclipse.

![edge-on clay](media/edgeon_clay.gif)

**Bird's-eye views.** Two ways to read orbital phase from above. *Left:* the binary is fixed (corotating frame) and the dashed **line of sight to Earth sweeps** around — eclipse happens when it aligns with the donor→accretor axis. *Right:* the line of sight is **fixed** (observer frame) and the **binary spins**.

| sweeping line of sight | spinning binary |
| --- | --- |
| ![top-down sweep](media/topdown_sweep.gif) | ![top-down spin](media/topdown_spin.gif) |

**Light-curve decomposition.** The same animation with the model broken into its components — disc (dominant), donor, hot spot (the phase ≈ 0.6–0.8 hump), and accretor (≈ 0 in _g_).

![components](media/edgeon_components.gif)

Full-resolution MP4s live in the repo root (`j1013_animation_lcurve_clay*.mp4`).

---

## How it works

![geometry](media/geometry_diagram.png)

1. **Mesh** — `lcurve` (via `lcurve_gpu`) emits per-face position, normal, area, and flux for every component. `j1013_render_lcurve_kurz.py` rebuilds each face as a small Blender quad, so the rendered surface *is* the model surface. Per-face flux drives emission intensity in the artistic skin (gravity darkening, irradiation, and the bright spot all show up).
2. **Gas stream** — a ballistic trajectory integrated from L1 in the corotating Roche potential (Coriolis + synodic terms), matching where `lcurve` places the bright spot.
3. **Two render modes** —
   - *Skin* (default): emission shaders + a Fog-Glow bloom compositor, Kurzgesagt-style.
   - *Clay* (`CLAY_MODE=1`): matte Principled BSDF + one sun lamp, no bloom — the diagnostic "what's real" view. The bright spot is trimmed to its compact high-flux patch and shown as a distinct **non-luminous** color.
4. **Camera** — edge-on at the true inclination with azimuth = orbital phase; or a top-down orthographic `TOPDOWN` view (`TOPDOWN_SPIN=1` rolls it with phase so the binary appears to orbit).
5. **Composite** — `matplotlib` stacks the render over the phase-folded _g_-band light curve (data + `lcurve` model, optionally decomposed into components) with a synced phase tracker, and encodes to MP4.

---

## Repository layout

| Path | Purpose |
| --- | --- |
| `j1013_render_lcurve_kurz.py` | Build & render one frame from the `lcurve` mesh (skin or `CLAY_MODE`; edge-on or `TOPDOWN`). |
| `j1013_animate_lcurve_clay.py` | Edge-on driver: render N phases → composite with the light curve (`--components`). |
| `j1013_animate_lcurve_clay_topdown.py` | Bird's-eye driver, `--mode {sweep,spin}` + line-of-sight overlay (`--components`). |
| `j1013_lc_panel.py` | Shared light-curve panel (total model, data, and per-component decomposition). |
| `j1013_render_lcurve_mesh.py` | Convert an `lcurve` solution into the per-face mesh `.npz`. |
| `j1013_*.py` | Earlier physics / ballistic / geometry-diagram experiments. |
| `media/` | Preview GIFs and stills used above. |
| `*.npz`, `roche_verts.json` | Mesh + model data products used by the renders. |
| `PIPELINE.md`, `DELIVERABLES.md` | Notes on the pipeline and outputs. |

## Running it

Requires **Blender ≥ 5.0** on `PATH` and a Python environment with `numpy`, `matplotlib`, and `imageio-ffmpeg` (for encoding). A CUDA/OptiX GPU is used automatically when available (`BLENDER_FORCE_CPU=1` to disable).

```bash
# Edge-on clay animation + light curve (renders frames, then composites)
python j1013_animate_lcurve_clay.py --n 200 --fps 20 --output edgeon.mp4
python j1013_animate_lcurve_clay.py --n 200 --skip-render --components --output edgeon_components.mp4

# Bird's-eye: spinning binary (fixed line of sight) / sweeping line of sight (fixed binary)
python j1013_animate_lcurve_clay_topdown.py --mode spin  --n 200 --output topdown_spin.mp4
python j1013_animate_lcurve_clay_topdown.py --mode sweep --n 200 --output topdown_sweep.mp4

# A single frame directly from Blender (clay, top-down):
CLAY_MODE=1 TOPDOWN=1 blender --background --python j1013_render_lcurve_kurz.py -- 0.25 0 frames/
```

> Note: the scripts currently use absolute paths to the `lcurve` model/data products from the research setup. Point `LCURVE_DIR` / the `.npz` paths at your own `lcurve` outputs (see the published data repo below) to reproduce.

## Data & citation

Light-curve data and the `lcurve` solution for ATLAS J1013−4516 come from the published analysis:

- **Chickles et al. 2026, ApJ** — eclipsing 8.56-min mass-transferring binary.
- Data & pipeline: https://github.com/emmachickles/atlasj101342.5-451656.8-data

## License

MIT — see `LICENSE`.
