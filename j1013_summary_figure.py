"""
Single-page summary figure for the astrobites article:
  • upper-left:  geometry diagram (top-down schematic)
  • upper-right: rendered Kurzgesagt scene at phase 0.25
  • lower full:  honesty test (our integration vs. lcurve_gpu vs. C++ lcurve)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT = "/home/echickle/projects/blender_astro/j1013_summary.png"
GEOM_PNG = "/home/echickle/projects/blender_astro/j1013_geometry_diagram.png"
HONEST_PNG = "/home/echickle/projects/blender_astro/j1013_honesty_test.png"
RENDER_PNG = "/home/echickle/projects/blender_astro/frames_lcurve_kurz/frame_0050.png"

for f in [GEOM_PNG, HONEST_PNG, RENDER_PNG]:
    if not os.path.exists(f):
        print(f"WARNING: missing {f}")

plt.rcParams.update({
    'figure.facecolor': '#02030a', 'axes.facecolor': '#02030a',
    'text.color': 'white', 'savefig.facecolor': '#02030a',
})

fig = plt.figure(figsize=(15, 13))
gs = GridSpec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1.05],
               hspace=0.06, wspace=0.06)

ax_geom = fig.add_subplot(gs[0, 0]); ax_geom.axis('off')
ax_render = fig.add_subplot(gs[0, 1]); ax_render.axis('off')
ax_honest = fig.add_subplot(gs[1, :]); ax_honest.axis('off')

ax_geom.imshow(plt.imread(GEOM_PNG))
ax_render.imshow(plt.imread(RENDER_PNG))
ax_honest.imshow(plt.imread(HONEST_PNG))

ax_geom.set_title('Binary geometry to scale (lcurve fit values)',
                   color='white', fontsize=13, pad=8)
ax_render.set_title('Honest 3D render (lcurve_gpu mesh + per-face flux)',
                     color='white', fontsize=13, pad=8)

fig.suptitle('ATLAS J1013$-$4516  |  Visualization pipeline + honesty audit',
             color='white', fontsize=17, fontweight='semibold', y=0.985)

fig.savefig(OUT, dpi=140, facecolor='#02030a', bbox_inches='tight')
print(f"Saved {OUT}")
