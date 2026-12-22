"""Export the lcurve mesh of the q = 0.24 refit (cpp_ref_q024/g_published.mod = jwst-accretion-stages b3_wd_q024) with
../../epochs/export_mesh.py (imported read-only; output redirected here)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "epochs"))
import export_mesh as em
em.HERE = HERE
em.MODS["j1138_q024"] = os.path.join(HERE, "cpp_ref_q024", "g_published.mod")
em.OUTNAME = lambda ep: "j1138_lcurve_mesh_q024.npz"
em.export("j1138_q024")
