# Website animations (emmachickles.github.io object pages)

Code that produced the J1013 and J1138 animations and the J1013 scale diagram on
https://emmachickles.github.io/j1013/ and /j1138/ (site commit 920ad7b, 2026-12-22).
Rendered with Blender 5.3.1 (Cycles, OptiX) and composited with matplotlib.

    python site_v2.py storyboard     # a few tiled test frames
    python site_v2.py render         # all frames, composites, mp4 + jpg posters in out_v2/

## What is drawn

- **Geometry is the lcurve mesh.** Stars, disc and rim are lcurve's own surface elements
  (`../j1013_lcurve_mesh.npz`, `j1138_rerender/j1138_lcurve_mesh_q024.npz`). The donor is the
  convex hull through lcurve's face centres, which lies on those points to rounding error and on
  the Roche lobe (potential spread about 0.01 % of the radius).
- **Hot spot (`SPOT_RIM=1`).** lcurve's bright spot is not a surface: it is a straight line of
  point emitters in the orbital plane through the stream impact point
  (`set_bright_spot_grid.cc`). Drawn literally it looks like a rod. Here it is drawn as a thin
  band on lcurve's rim wall over the azimuths where the line, projected radially onto the rim,
  is brighter than half of its peak (J1013: 37 deg of rim; J1138: about 2 deg, widened to a
  minimum arc of 0.05 a so it can be seen). `SPOT_RIM=0` gives the line version.
- **Gas stream** is a ballistic trajectory, drawn as a tube of radius 0.016 a (enlarged).
- **Colours, shading and labels are artistic.**

## Models

- **J1013:** the mesh at the repository root (paper g-band model).
- **J1138:** `j1138_rerender/cpp_ref_q024/g_published.mod` is, despite the filename (kept so
  the `cpp_ref` scripts run unchanged), a refit with q fixed at the published 0.24, a
  white-dwarf-sized accretor (r1 = 0.0233 a) and an opaque disc. On the 450-point ULTRACAM g
  night lroche gives chi2 = 2707.5 for it and 2899.9 for the published `g.mod` (whose own q is
  0.432, `../j1138/cpp_ref/`). The same family with q = 0.43 fits better still; this refit is
  not published.

## Timing

240 frames per orbit at a constant phase step, 20 fps (12 s per orbit); each video shows two
orbits (phase -0.25 to 1.75), with the light curve folded twice.

## Not included

Photometry is not in this repository: `j1013_rerender/lcurve/*.dat` (binned g-band data and
model curves, see `../PIPELINE.md`) and `j1138_rerender/cpp_ref_q024/g.dat` (ULTRACAM g).
The compositing step needs them.

## Options added to the render scripts (environment variables, defaults unchanged)

`SPOT_RIM`, `SPOT_RIM_FRAC`, `SPOT_RIM_MINARC`, `SPOT_GLOW`, `DONOR_HULL`, `FILM_TRANSPARENT`,
`LABEL_JSON`, `STREAM_BEVEL`, `SPOT_INFLATE` (J1013); `V2`, `ACC_COL`, `SPOT_RIM`, `LABEL_JSON`,
`J1138_NPZ` (J1138); `J1138_REF` (light-curve reference folder for `j1138_animate_clay.py`).
