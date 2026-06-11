"""Side-by-side comparison: artistic-procedural Roche mesh vs.
the lcurve_gpu-honest mesh, with per-face flux visible on the right."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT_PNG = "/home/echickle/projects/blender_astro/j1013_comparison.png"

# Candidate images
proc_img = "/home/echickle/projects/blender_astro/frames_public/frame_0050.png"
hon_img  = "/home/echickle/projects/blender_astro/frames_lcurve_kurz/frame_0050.png"

if not os.path.exists(proc_img) or not os.path.exists(hon_img):
    print("Missing one of the input images; check that both renders exist:")
    print(f"  proc: {proc_img} ({'OK' if os.path.exists(proc_img) else 'MISSING'})")
    print(f"  hon:  {hon_img}  ({'OK' if os.path.exists(hon_img) else 'MISSING'})")
    raise SystemExit(1)

plt.rcParams.update({
    'figure.facecolor': '#02030a', 'axes.facecolor': '#02030a',
    'axes.edgecolor': '0.6', 'axes.labelcolor': 'white',
    'text.color': 'white', 'xtick.color': '0.7', 'ytick.color': '0.7',
    'font.size': 13, 'savefig.facecolor': '#02030a',
})

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
proc = plt.imread(proc_img); hon = plt.imread(hon_img)
axes[0].imshow(proc); axes[0].axis('off')
axes[1].imshow(hon);  axes[1].axis('off')

axes[0].set_title('Artistic Roche mesh + procedural skin\n'
                   '("public" version of the same system)',
                   color='white', fontsize=14, pad=8)
axes[1].set_title('Honest lcurve_gpu mesh + per-face flux\n'
                   '(gravity darkening and irradiation visible)',
                   color='white', fontsize=14, pad=8)

# Subtle caption at bottom
fig.text(0.5, 0.02,
         "Same scene, same camera, same orbital phase (0.25). Left: 80-vertex Roche-lobe approximation + "
         "procedural color gradients. Right: 65 301 lcurve faces with per-face brightness from lcurve_gpu's "
         "gravity-darkening + irradiation kernel. The cusp-side bulge on the donor is brighter "
         "in the honest render because it is being illuminated by the accretor.",
         color='0.7', ha='center', fontsize=10, wrap=True)

fig.suptitle('ATLAS J1013$-$4516  |  procedural vs. lcurve-driven 3D',
             color='white', fontsize=16, fontweight='semibold', y=0.99)

fig.subplots_adjust(top=0.86, bottom=0.10, left=0.02, right=0.98, wspace=0.04)
fig.savefig(OUT_PNG, dpi=140, facecolor='#02030a')
print(f"Saved {OUT_PNG}")
