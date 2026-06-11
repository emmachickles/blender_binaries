"""
ATLAS J1013-4516: PUBLIC-FACING per-phase render (for astrobites article).

Differences from j1013_render_phase.py:
  - Hot spot (bright-spot patches at disk rim) removed.
  - Punchier disk color gradient (saturated blue inner → vivid orange outer)
    and slightly warmer donor for a more colorful look.
  - Otherwise identical: stationary glow-y stars, phase-driven camera, same
    Roche-lobe geometry and ballistic stream.

Invocation:
    blender --background --python j1013_render_phase_public.py -- <phase> <frame_idx> [out_dir]

Phase 0 = primary eclipse (donor between accretor and observer).
"""

import bpy
import bmesh
import math
import random
import os
import sys
import re
import json
from mathutils import Vector, Matrix

random.seed(42)

# ---------------------------------------------------------------------------
# Parse CLI args after the "--" separator
# ---------------------------------------------------------------------------
argv = sys.argv
if "--" in argv:
    user_args = argv[argv.index("--") + 1:]
else:
    user_args = []

if len(user_args) < 2:
    print("Usage: blender --background --python j1013_render_phase.py -- <phase> <frame_idx> [out_dir]")
    sys.exit(1)

PHASE = float(user_args[0])
FRAME_IDX = int(user_args[1])
OUT_DIR = user_args[2] if len(user_args) > 2 else "/home/echickle/projects/blender_astro/frames_kurz"

os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, f"frame_{FRAME_IDX:04d}.png")

MOD_FILE = "/home/echickle/projects/ATLASJ101342.5-451656.8/results/lcurve/good/good.mod"
SCENE_DATA_DIR = "/home/echickle/projects/blender_astro"

print(f"\n=== Rendering frame {FRAME_IDX} at phase {PHASE:.4f} ===")
print(f"    Output: {OUT_PATH}")

# ===================================================================
# PART 1: Parse lcurve model file
# ===================================================================

def read_mod(file_path, param_names):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    params = {}
    for pname in param_names:
        pattern = re.compile(rf'^{re.escape(pname)}\s*=\s*([^\s]+)')
        for line in lines:
            m = pattern.match(line)
            if m:
                try:
                    params[pname] = float(m.group(1))
                except ValueError:
                    params[pname] = m.group(1)
                break
    return params

PARAM_NAMES = [
    'q', 'iangle', 'r1', 'r2', 'spin1', 'spin2',
    't1', 't2',
    'height_disc', 'beta_disc', 'temp_disc', 'texp_disc', 'temp_edge',
    'radius_spot', 'length_spot', 'angle_spot', 'temp_spot',
    'tilt_spot', 'cfrac_spot', 'expon_spot', 'epow_spot',
    'rdisc1', 'rdisc2',
    'add_disc', 'add_spot',
]
P = read_mod(MOD_FILE, PARAM_NAMES)

q = P['q']
mu = q / (1 + q)
IANGLE = P['iangle']

# ===================================================================
# PART 2: Roche geometry helpers
# ===================================================================

def find_L1(q, tol=1e-12):
    mu2 = q / (1 + q)
    mu1 = 1 - mu2
    def grad_x(x):
        r1 = abs(x); r2 = abs(x - 1)
        if r1 < 1e-15 or r2 < 1e-15:
            return 1e30
        return mu1 / x**2 - mu2 / (1 - x)**2 - (1 + q) * x + q / (1 + q)
    a, b = 0.01, 0.99
    for _ in range(200):
        mid = (a + b) / 2
        if grad_x(mid) > 0:
            a = mid
        else:
            b = mid
        if b - a < tol:
            break
    return (a + b) / 2

L1 = find_L1(q)

R1_TRUE = P['r1']
R1_VIS = R1_TRUE   # no exaggeration; sub-pixel and hidden by the disk anyway

# ===================================================================
# PART 3: Ballistic stream from L1
# ===================================================================

R_DISK_INNER = R1_TRUE if P['rdisc1'] < 0 else P['rdisc1']
R_DISK_OUTER = P['radius_spot'] if P['rdisc2'] < 0 else P['rdisc2']
R_DISK_OUTER_PHYS = R_DISK_OUTER

# --- Geometric scale diagnostic ---
_SCALE_DIAG = 8.0   # must match SCALE used later in the scene build
print("\n=== GEOMETRIC SCALE CHECK ===")
print(f"  Convention: 1 lcurve unit = binary separation a = {_SCALE_DIAG:.1f} Blender units (BU)")
print(f"  Mass ratio q = {q:.4f}  →  μ1 = {1/(1+q):.4f}, μ2 = {q/(1+q):.4f}")
print(f"  ── Accretor (primary WD, M1) ──")
print(f"     r1_true (from fit):   {R1_TRUE:.5f} a  =  {R1_TRUE*_SCALE_DIAG:.4f} BU  (sub-pixel)")
print(f"     r1_visualized:        {R1_VIS:.5f} a  =  {R1_VIS*_SCALE_DIAG:.4f} BU  ({R1_VIS/R1_TRUE:.1f}× exaggerated, but hidden inside the disk)")
print(f"  ── Donor (secondary WD, M2, Roche-lobe filling) ──")
print(f"     Eggleton vol-eq r2:   ~{0.49*q**(2/3)/(0.6*q**(2/3)+math.log(1+q**(1/3))):.4f} a")
print(f"     (true mesh sizes printed after generation, see below)")
print(f"  ── Disk ──")
print(f"     r_inner (= r1):       {R_DISK_INNER:.5f} a  =  {R_DISK_INNER*_SCALE_DIAG:.4f} BU")
print(f"     r_outer (=radius_spot):{R_DISK_OUTER:.4f} a  =  {R_DISK_OUTER*_SCALE_DIAG:.4f} BU")
print(f"     diameter:             {2*R_DISK_OUTER:.4f} a  =  {2*R_DISK_OUTER*_SCALE_DIAG:.4f} BU")
print(f"     h(r_outer):           {P['height_disc']*R_DISK_OUTER**P['beta_disc']:.4f} a  (flaring half-height)")
print(f"  ── Lagrange / separations ──")
print(f"     Separation:           1.0000 a  =  {_SCALE_DIAG:.4f} BU  (M1@0, M2@{_SCALE_DIAG:.1f})")
print(f"     L1 distance from M1:  {L1:.4f} a  =  {L1*_SCALE_DIAG:.4f} BU")
print(f"     Gap (disk rim → L1):  {L1 - R_DISK_OUTER:.4f} a  =  {(L1-R_DISK_OUTER)*_SCALE_DIAG:.4f} BU")
# Sanity / textbook references:
tidal_trunc = 0.60 / math.sqrt(1.0 + q)
print(f"  ── Sanity refs (textbook) ──")
print(f"     Tidal trunc radius:   ~{tidal_trunc:.4f} a  (theoretical max disk size)")
print(f"     Disk fills {R_DISK_OUTER/tidal_trunc*100:.1f}% of tidal-trunc limit")
print("===========================\n")

def stream_trajectory(q, L1_x, n_steps=4000, dt=0.0003):
    mu2 = q / (1 + q)
    mu1 = 1 - mu2
    omega = 1.0

    def accel(x, y, vx, vy):
        r1 = math.sqrt(x**2 + y**2)
        r2 = math.sqrt((x - 1)**2 + y**2)
        if r1 < 1e-10 or r2 < 1e-10:
            return 0, 0
        ax = -mu1 * x / r1**3 - mu2 * (x - 1) / r2**3 + (1 + q) * x - q / (1 + q)
        ay = -mu1 * y / r1**3 - mu2 * y / r2**3 + (1 + q) * y
        ax += 2 * omega * vy
        ay -= 2 * omega * vx
        return ax, ay

    x, y = L1_x - 0.001, 0.0
    vx, vy = -0.05, 0.0
    points = [(x, y)]
    for _ in range(n_steps):
        ax, ay = accel(x, y, vx, vy)
        vx_half = vx + 0.5 * dt * ax
        vy_half = vy + 0.5 * dt * ay
        x += dt * vx_half
        y += dt * vy_half
        ax2, ay2 = accel(x, y, vx_half, vy_half)
        vx = vx_half + 0.5 * dt * ax2
        vy = vy_half + 0.5 * dt * ay2
        r_from_primary = math.sqrt(x**2 + y**2)
        if r_from_primary < R_DISK_OUTER_PHYS:
            points.append((x, y))
            break
        if r_from_primary < 0.01:
            break
        points.append((x, y))
    return points

stream_pts = stream_trajectory(q, L1)

# ===================================================================
# PART 4: Disk geometry
# ===================================================================

HEIGHT_DISC = P['height_disc']
BETA_DISC = P['beta_disc']

def disk_height(r):
    return HEIGHT_DISC * r**BETA_DISC

# ===================================================================
# PART 5: Blackbody colors
# ===================================================================

def blackbody_rgb(T):
    T = max(1000, min(T, 100000))
    if T < 6600:
        r = 1.0
    else:
        x = T / 100 - 55
        r = max(0, min(1, 1.292936186 * x**(-0.1332047592)))
    if T < 6600:
        x = T / 100 - 2
        g = 0.3900815788 * math.log(x) - 0.6318414438 if x > 0 else 0
    else:
        x = T / 100 - 50
        g = 1.129890861 * x**(-0.0755148492)
    g = max(0, min(1, g))
    if T >= 6600:
        b = 1.0
    elif T <= 1900:
        b = 0.0
    else:
        x = T / 100 - 10
        b = 0.5432067891 * math.log(x) - 1.19625408 if x > 0 else 0
        b = max(0, min(1, b))
    return (r, g, b)

COLOR_ACCRETOR = blackbody_rgb(P['t1'])
COLOR_DONOR = blackbody_rgb(P['t2'])
COLOR_DISK = blackbody_rgb(P['temp_disc'])
COLOR_DISK_EDGE = blackbody_rgb(P['temp_edge'])
COLOR_SPOT = blackbody_rgb(P['temp_spot'])

# ===================================================================
# PART 6: Build Blender scene
# ===================================================================

SCALE = 8.0

# --- Clear scene ---
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
for mat in bpy.data.materials:
    bpy.data.materials.remove(mat)
for c in bpy.data.curves:
    bpy.data.curves.remove(c)
for m in bpy.data.meshes:
    bpy.data.meshes.remove(m)

# Kurzgesagt-style world background: deep indigo→navy gradient (not pure
# black). Built with a Gradient texture mapped through a ColorRamp.
world = bpy.data.worlds["World"]
world.use_nodes = True
w_nodes = world.node_tree.nodes
w_links = world.node_tree.links
for n in list(w_nodes):
    w_nodes.remove(n)
w_tc = w_nodes.new("ShaderNodeTexCoord")
w_map = w_nodes.new("ShaderNodeMapping")
w_grad = w_nodes.new("ShaderNodeTexGradient")
w_grad.gradient_type = 'SPHERICAL'
w_links.new(w_tc.outputs["Generated"], w_map.inputs["Vector"])
w_links.new(w_map.outputs["Vector"], w_grad.inputs["Vector"])
w_ramp = w_nodes.new("ShaderNodeValToRGB")
w_ramp.color_ramp.interpolation = 'EASE'
w_ramp.color_ramp.elements[0].position = 0.0
w_ramp.color_ramp.elements[0].color = (0.005, 0.005, 0.02, 1)   # near-black core
w_ramp.color_ramp.elements[1].position = 1.0
w_ramp.color_ramp.elements[1].color = (0.04, 0.025, 0.10, 1)    # deep indigo edges
w_links.new(w_grad.outputs["Color"], w_ramp.inputs["Fac"])
w_bg = w_nodes.new("ShaderNodeBackground")
w_bg.inputs["Strength"].default_value = 1.0
w_links.new(w_ramp.outputs["Color"], w_bg.inputs["Color"])
w_out = w_nodes.new("ShaderNodeOutputWorld")
w_links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

def make_temp_mat(name, T, strength):
    r, g, b = blackbody_rgb(T)
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    em = nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (r, g, b, 1.0)
    em.inputs["Strength"].default_value = strength
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat

# --- Donor (true Roche-lobe mesh, computed on the fly) ---
# We deliberately do NOT use the json file — it's a symmetric oblate
# ellipsoid, not a real Roche lobe (verified: L1-side and far-side cap
# distances are equal). Generate the proper teardrop here.

def _roche_phi(x, y, z, q, _mu1=None, _mu2=None):
    """
    Standard normalised Roche (synodic) potential, origin at M1,
    M2 at (1,0,0), units of separation a, total mass = 1, Omega = 1.
    Centrifugal term is about the centre of mass at x = mu2.
    Phi is negative; the Roche lobe of M2 is bounded by phi = phi(L1).
    """
    mu2 = q / (1 + q) if _mu2 is None else _mu2
    mu1 = 1 - mu2 if _mu1 is None else _mu1
    r1 = math.sqrt(x*x + y*y + z*z)
    r2 = math.sqrt((x-1)**2 + y*y + z*z)
    if r1 < 1e-12 or r2 < 1e-12:
        return -1e30
    dx_cm = x - mu2
    return -(mu1/r1 + mu2/r2 + 0.5*(dx_cm*dx_cm + y*y))


def _find_L1_correct(q, tol=1e-12):
    """Find L1 where dPhi/dx = 0 along y=z=0 with the standard potential."""
    mu2 = q / (1 + q)
    mu1 = 1 - mu2
    def grad(x):
        # d/dx [-mu1/x - mu2/(1-x) - 0.5*(x-mu2)^2]
        # = mu1/x^2 - mu2/(1-x)^2 - (x - mu2)
        return mu1/(x*x) - mu2/((1-x)**2) - (x - mu2)
    lo, hi = 0.01, 0.99
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if grad(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)

def generate_roche_lobe_mesh(q, L1_x, phi_L1, n_theta=80, n_phi=64):
    """
    Sample the donor's Roche-lobe equipotential phi(r) = phi_L1.
    Phi is non-monotonic in r (drops again past L2 due to centrifugal),
    so we step outward in small increments to find the FIRST crossing
    and then bisect to refine.
    """
    mu2 = q / (1 + q)
    mu1 = 1 - mu2
    distance_to_L1 = 1.0 - L1_x
    # Maximum sensible r is just under the L2 distance — but we don't
    # bother computing L2 exactly; 0.50 a is more than the Roche lobe
    # for any q in [0, 1] and well below L2.
    R_SEARCH_MAX = 0.50
    R_STEP = 0.005     # coarse step → ~100 evaluations per direction
    verts = []
    for i in range(n_theta):
        theta = math.pi * i / (n_theta - 1)
        sin_t = math.sin(theta); cos_t = math.cos(theta)
        for j in range(n_phi):
            lon = 2 * math.pi * j / n_phi
            dx = sin_t * math.cos(lon)
            dy = sin_t * math.sin(lon)
            dz = cos_t
            # In the L1 direction, clip the search so it can't overshoot L1.
            r_cap = min(R_SEARCH_MAX,
                        distance_to_L1 * (1 - 1e-5)) if dx < -1e-6 else R_SEARCH_MAX
            # Step outward to find first r where phi >= phi_L1.
            r_in = 1e-4  # always inside the lobe (singular at r=0)
            r_out = None
            r = r_in + R_STEP
            while r <= r_cap:
                x = 1 + r*dx; y = r*dy; z = r*dz
                ph = _roche_phi(x, y, z, q, mu1, mu2)
                if ph >= phi_L1:
                    r_out = r
                    break
                r_in = r
                r += R_STEP
            if r_out is None:
                # Direction never crossed phi_L1 within cap — pin to cap
                # (happens for the exact L1 direction).
                r = r_cap
            else:
                # Bisect between r_in (inside) and r_out (outside) to refine.
                lo, hi = r_in, r_out
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    x = 1 + mid*dx; y = mid*dy; z = mid*dz
                    ph = _roche_phi(x, y, z, q, mu1, mu2)
                    if ph < phi_L1:
                        lo = mid
                    else:
                        hi = mid
                r = 0.5 * (lo + hi)
            verts.append((1 + r*dx, r*dy, r*dz))
    return verts, n_theta, n_phi

# Recompute L1 with the corrected potential (existing find_L1 uses a
# different normalisation whose root doesn't match the physical L1).
L1_phys = _find_L1_correct(q)
PHI_L1 = _roche_phi(L1_phys, 0.0, 0.0, q)
print(f"Generating Roche-lobe mesh: q={q:.4f}, L1_phys={L1_phys:.4f}, "
      f"Phi_L1={PHI_L1:.4f}")
donor_verts, n_theta_r, n_phi_r = generate_roche_lobe_mesh(q, L1_phys, PHI_L1)
print(f"  {len(donor_verts)} vertices generated")
_dx = [v[0] for v in donor_verts]
_dy = [v[1] for v in donor_verts]
_dz = [v[2] for v in donor_verts]
# Measure caps relative to M2 (x=1) — the donor's point-mass position.
_l1_cap  = 1.0 - min(_dx)        # distance from M2 to the L1-pointing cap
_far_cap = max(_dx) - 1.0        # distance from M2 to the opposite cap
print(f"  L1-side cap distance from M2:  {_l1_cap:.4f}  (L1 at {1-L1_phys:.4f})")
print(f"  Far-side cap distance from M2: {_far_cap:.4f}")
print(f"  Perpendicular y/z extents:     {max(_dy):.4f} / {max(_dz):.4f}")
print(f"  Asymmetry (L1/far): {_l1_cap / _far_cap:.3f}")

donor_faces = []
for i in range(n_theta_r - 1):
    for j in range(n_phi_r):
        i0 = i * n_phi_r + j
        i1 = i * n_phi_r + (j + 1) % n_phi_r
        i2 = (i + 1) * n_phi_r + (j + 1) % n_phi_r
        i3 = (i + 1) * n_phi_r + j
        donor_faces.append((i0, i1, i2, i3))

mesh_donor = bpy.data.meshes.new("DonorMesh")
bm = bmesh.new()
for v in donor_verts:
    bm.verts.new((v[0] * SCALE, v[1] * SCALE, v[2] * SCALE))
bm.verts.ensure_lookup_table()
for f in donor_faces:
    try:
        bm.faces.new([bm.verts[i] for i in f])
    except ValueError:
        pass
bm.to_mesh(mesh_donor)
bm.free()
donor_obj = bpy.data.objects.new("Donor", mesh_donor)
bpy.context.collection.objects.link(donor_obj)

# Kurzgesagt-style donor: flat saturated jewel-tone, no granulation noise,
# subtle Fresnel rim brightening (lifted limb, not darkened — the "edge
# glow" look you see in their celestial objects).
donor_mat = bpy.data.materials.new(name="DonorMat")
donor_mat.use_nodes = True
dn = donor_mat.node_tree.nodes
dl = donor_mat.node_tree.links
dn.clear()

# Fresnel-driven gradient: jewel cyan center → bright cyan-white rim
dlw = dn.new("ShaderNodeLayerWeight")
dlw.inputs["Blend"].default_value = 0.30
dramp = dn.new("ShaderNodeValToRGB")
dramp.color_ramp.interpolation = 'EASE'
dramp.color_ramp.elements[0].position = 0.0
dramp.color_ramp.elements[0].color = (0.10, 0.45, 0.95, 1.0)  # deep saturated cyan-blue
dramp.color_ramp.elements[1].position = 1.0
dramp.color_ramp.elements[1].color = (0.65, 0.95, 1.0, 1.0)   # bright rim
dl.new(dlw.outputs["Facing"], dramp.inputs["Fac"])

# Subtle limb DARKENING dialed back — Kurzgesagt prefers the rim to glow
# rather than fade out. Multiplier stays high across the surface.
dlimb = dn.new("ShaderNodeValToRGB")
dlimb.color_ramp.interpolation = 'EASE'
dlimb.color_ramp.elements[0].position = 0.0
dlimb.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
dlimb.color_ramp.elements[1].position = 1.0
dlimb.color_ramp.elements[1].color = (0.60, 0.60, 0.60, 1.0)
dl.new(dlw.outputs["Facing"], dlimb.inputs["Fac"])

dmult = dn.new("ShaderNodeMix")
dmult.data_type = 'RGBA'
dmult.blend_type = 'MULTIPLY'
dmult.inputs["Factor"].default_value = 1.0
dl.new(dramp.outputs["Color"], dmult.inputs[6])
dl.new(dlimb.outputs["Color"], dmult.inputs[7])

dem = dn.new("ShaderNodeEmission")
dem.inputs["Strength"].default_value = 3.0
dl.new(dmult.outputs[2], dem.inputs["Color"])
dout = dn.new("ShaderNodeOutputMaterial")
dl.new(dem.outputs["Emission"], dout.inputs["Surface"])
donor_obj.data.materials.append(donor_mat)

bpy.context.view_layer.objects.active = donor_obj
donor_obj.select_set(True)
bpy.ops.object.shade_smooth()
donor_obj.select_set(False)

# Donor corona — separate larger sphere centered on the donor with Fresnel-
# transparent glow at the limb. Creates the soft halo that reads as "star".
donor_center = ((min(v[0] for v in donor_verts) + max(v[0] for v in donor_verts)) / 2,
                (min(v[1] for v in donor_verts) + max(v[1] for v in donor_verts)) / 2,
                (min(v[2] for v in donor_verts) + max(v[2] for v in donor_verts)) / 2)
donor_extent = max(max(v[0] for v in donor_verts) - min(v[0] for v in donor_verts),
                   max(v[1] for v in donor_verts) - min(v[1] for v in donor_verts))
# Kurzgesagt-style halo: broad, soft, matched colour. We use the donor's
# Roche mesh (not a sphere) scaled up so the halo silhouette also has
# the teardrop — preserves shape while adding a wide outer glow.
ENABLE_DONOR_CORONA = True
if ENABLE_DONOR_CORONA:
    corona_scale = 1.6
    mesh_corona = bpy.data.meshes.new("CoronaMesh")
    bm_c = bmesh.new()
    cx, cy, cz = donor_center
    for v in donor_verts:
        bm_c.verts.new(((cx + (v[0]-cx)*corona_scale) * SCALE,
                        (cy + (v[1]-cy)*corona_scale) * SCALE,
                        (cz + (v[2]-cz)*corona_scale) * SCALE))
    bm_c.verts.ensure_lookup_table()
    for f in donor_faces:
        try:
            bm_c.faces.new([bm_c.verts[i] for i in f])
        except ValueError:
            pass
    bm_c.to_mesh(mesh_corona)
    bm_c.free()
    corona_obj = bpy.data.objects.new("DonorCorona", mesh_corona)
    bpy.context.collection.objects.link(corona_obj)
    bpy.context.view_layer.objects.active = corona_obj
    corona_obj.select_set(True)
    bpy.ops.object.shade_smooth()
    corona_obj.select_set(False)

    corona_mat = bpy.data.materials.new(name="DonorCoronaMat")
    corona_mat.use_nodes = True
    cn = corona_mat.node_tree.nodes
    cl = corona_mat.node_tree.links
    cn.clear()
    clw = cn.new("ShaderNodeLayerWeight")
    clw.inputs["Blend"].default_value = 0.55
    c_invert = cn.new("ShaderNodeInvert")
    c_invert.inputs["Fac"].default_value = 1.0
    cl.new(clw.outputs["Facing"], c_invert.inputs["Color"])
    c_ramp = cn.new("ShaderNodeValToRGB")
    c_ramp.color_ramp.interpolation = 'EASE'
    c_ramp.color_ramp.elements[0].position = 0.0
    c_ramp.color_ramp.elements[0].color = (0, 0, 0, 1)
    c_ramp.color_ramp.elements[1].position = 0.90   # very gradual; broad soft halo
    c_ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    cl.new(c_invert.outputs["Color"], c_ramp.inputs["Fac"])
    c_emit = cn.new("ShaderNodeEmission")
    c_emit.inputs["Color"].default_value = (0.18, 0.55, 1.0, 1.0)   # matched cyan-blue
    c_emit.inputs["Strength"].default_value = 2.5
    c_transp = cn.new("ShaderNodeBsdfTransparent")
    c_mix = cn.new("ShaderNodeMixShader")
    cl.new(c_ramp.outputs["Color"], c_mix.inputs["Fac"])
    cl.new(c_transp.outputs["BSDF"], c_mix.inputs[1])
    cl.new(c_emit.outputs["Emission"], c_mix.inputs[2])
    c_out = cn.new("ShaderNodeOutputMaterial")
    cl.new(c_mix.outputs["Shader"], c_out.inputs["Surface"])
    corona_obj.data.materials.append(corona_mat)

# --- Accretor ---
bpy.ops.mesh.primitive_uv_sphere_add(
    radius=R1_VIS * SCALE, location=(0, 0, 0),
    segments=48, ring_count=24)
accretor_obj = bpy.context.active_object
accretor_obj.name = "Accretor"

acc_mat = bpy.data.materials.new(name="AccretorMat")
acc_mat.use_nodes = True
an = acc_mat.node_tree.nodes
al = acc_mat.node_tree.links
an.clear()
alw = an.new("ShaderNodeLayerWeight")
alw.inputs["Blend"].default_value = 0.3
ar, ag, ab = COLOR_ACCRETOR
aramp = an.new("ShaderNodeValToRGB")
aramp.color_ramp.elements[0].position = 0.0
aramp.color_ramp.elements[0].color = (ar, ag, ab, 1.0)
aramp.color_ramp.elements[1].position = 1.0
aramp.color_ramp.elements[1].color = (ar * 0.6, ag * 0.7, ab * 1.0, 1.0)
al.new(alw.outputs["Facing"], aramp.inputs["Fac"])
aem = an.new("ShaderNodeEmission")
aem.inputs["Strength"].default_value = 10.0
al.new(aramp.outputs["Color"], aem.inputs["Color"])
aout = an.new("ShaderNodeOutputMaterial")
al.new(aem.outputs["Emission"], aout.inputs["Surface"])
accretor_obj.data.materials.append(acc_mat)

# --- Accretion disk ---
mesh_disk = bpy.data.meshes.new("DiskMesh")
bm = bmesh.new()
N_AZIMUTH = 200
N_RADIAL = 60
for i in range(N_AZIMUTH):
    angle = 2 * math.pi * i / N_AZIMUTH
    for j in range(N_RADIAL + 1):
        frac = j / N_RADIAL
        r = R_DISK_INNER + frac * (R_DISK_OUTER - R_DISK_INNER)
        h = disk_height(r)
        x = r * math.cos(angle) * SCALE
        y = r * math.sin(angle) * SCALE
        z = h * SCALE
        bm.verts.new((x, y, z))
bm.verts.ensure_lookup_table()
for i in range(N_AZIMUTH):
    i_next = (i + 1) % N_AZIMUTH
    for j in range(N_RADIAL):
        v1 = i * (N_RADIAL + 1) + j
        v2 = i * (N_RADIAL + 1) + j + 1
        v3 = i_next * (N_RADIAL + 1) + j + 1
        v4 = i_next * (N_RADIAL + 1) + j
        try:
            bm.faces.new([bm.verts[v1], bm.verts[v2], bm.verts[v3], bm.verts[v4]])
        except ValueError:
            pass
offset = len(bm.verts)
for i in range(N_AZIMUTH):
    angle = 2 * math.pi * i / N_AZIMUTH
    for j in range(N_RADIAL + 1):
        frac = j / N_RADIAL
        r = R_DISK_INNER + frac * (R_DISK_OUTER - R_DISK_INNER)
        h = disk_height(r)
        x = r * math.cos(angle) * SCALE
        y = r * math.sin(angle) * SCALE
        z = -h * SCALE
        bm.verts.new((x, y, z))
bm.verts.ensure_lookup_table()
for i in range(N_AZIMUTH):
    i_next = (i + 1) % N_AZIMUTH
    for j in range(N_RADIAL):
        v1 = offset + i * (N_RADIAL + 1) + j
        v2 = offset + i * (N_RADIAL + 1) + j + 1
        v3 = offset + i_next * (N_RADIAL + 1) + j + 1
        v4 = offset + i_next * (N_RADIAL + 1) + j
        try:
            bm.faces.new([bm.verts[v4], bm.verts[v3], bm.verts[v2], bm.verts[v1]])
        except ValueError:
            pass
offset2 = len(bm.verts)
for i in range(N_AZIMUTH):
    angle = 2 * math.pi * i / N_AZIMUTH
    r = R_DISK_OUTER
    h = disk_height(r)
    x = r * math.cos(angle) * SCALE
    y = r * math.sin(angle) * SCALE
    bm.verts.new((x, y, h * SCALE))
    bm.verts.new((x, y, -h * SCALE))
bm.verts.ensure_lookup_table()
for i in range(N_AZIMUTH):
    i_next = (i + 1) % N_AZIMUTH
    v1 = offset2 + i * 2
    v2 = offset2 + i * 2 + 1
    v3 = offset2 + i_next * 2 + 1
    v4 = offset2 + i_next * 2
    try:
        bm.faces.new([bm.verts[v1], bm.verts[v4], bm.verts[v3], bm.verts[v2]])
    except ValueError:
        pass
bm.to_mesh(mesh_disk)
bm.free()
disk_obj = bpy.data.objects.new("AccretionDisk", mesh_disk)
bpy.context.collection.objects.link(disk_obj)

disk_mat = bpy.data.materials.new(name="DiskMat")
disk_mat.use_nodes = True
dkn = disk_mat.node_tree.nodes
dkl = disk_mat.node_tree.links
dkn.clear()
tc = dkn.new("ShaderNodeTexCoord")
sep = dkn.new("ShaderNodeSeparateXYZ")
dkl.new(tc.outputs["Object"], sep.inputs["Vector"])
pow_x = dkn.new("ShaderNodeMath"); pow_x.operation = 'POWER'
pow_x.inputs[1].default_value = 2.0
dkl.new(sep.outputs["X"], pow_x.inputs[0])
pow_y = dkn.new("ShaderNodeMath"); pow_y.operation = 'POWER'
pow_y.inputs[1].default_value = 2.0
dkl.new(sep.outputs["Y"], pow_y.inputs[0])
add_xy = dkn.new("ShaderNodeMath"); add_xy.operation = 'ADD'
dkl.new(pow_x.outputs[0], add_xy.inputs[0])
dkl.new(pow_y.outputs[0], add_xy.inputs[1])
sqrt_r = dkn.new("ShaderNodeMath"); sqrt_r.operation = 'POWER'
sqrt_r.inputs[1].default_value = 0.5
dkl.new(add_xy.outputs[0], sqrt_r.inputs[0])
map_range = dkn.new("ShaderNodeMapRange")
map_range.inputs["From Min"].default_value = R_DISK_INNER * SCALE
map_range.inputs["From Max"].default_value = R_DISK_OUTER * SCALE
dkl.new(sqrt_r.outputs[0], map_range.inputs["Value"])
# Interstellar-Gargantua-style warm gradient: hot near-white inner →
# golden mid → amber → deep orange outer. Monochromatic in temperature
# but very rich in warm tones; pairs well with a cool blue donor for
# visual contrast.
disk_cramp = dkn.new("ShaderNodeValToRGB")
# Kurzgesagt jewel-tone palette: bright cyan inner (complementary to disk
# warm tones) → magenta-pink mid → vivid orange → deep crimson outer.
# Strong color separation reads cleanly even at thumbnail size.
disk_cramp.color_ramp.elements[0].position = 0.0
disk_cramp.color_ramp.elements[0].color = (0.85, 0.95, 1.0, 1.0)   # near-white cyan inner
el_magenta = disk_cramp.color_ramp.elements.new(0.30)
el_magenta.color = (1.0, 0.45, 0.85, 1.0)                           # vivid magenta-pink
el_amber = disk_cramp.color_ramp.elements.new(0.65)
el_amber.color = (1.0, 0.50, 0.15, 1.0)                             # vivid orange
disk_cramp.color_ramp.elements[1].position = 1.0
disk_cramp.color_ramp.elements[1].color = (0.85, 0.10, 0.18, 1.0)   # deep crimson outer
dkl.new(map_range.outputs["Result"], disk_cramp.inputs["Fac"])
# Public version: much shallower brightness falloff so the outer colors
# survive the radial dimming and the gradient actually reads.
str_ramp = dkn.new("ShaderNodeValToRGB")
str_ramp.color_ramp.elements[0].position = 0.0
str_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
str_ramp.color_ramp.elements[1].position = 1.0
str_ramp.color_ramp.elements[1].color = (0.55, 0.55, 0.55, 1.0)
dkl.new(map_range.outputs["Result"], str_ramp.inputs["Fac"])
disk_mult = dkn.new("ShaderNodeMix")
disk_mult.data_type = 'RGBA'
disk_mult.blend_type = 'MULTIPLY'
disk_mult.inputs["Factor"].default_value = 1.0
dkl.new(disk_cramp.outputs["Color"], disk_mult.inputs[6])
dkl.new(str_ramp.outputs["Color"], disk_mult.inputs[7])

# Procedural "dust streams" texture: a fine noise overlaid on a coarser
# Voronoi network, so the disk reads as a fluid of glowing filaments and
# clumps rather than a uniform plate. Mapped in object-local space so the
# pattern is fixed relative to the disk (not the camera).
# Polar-coordinate transform so the texture varies primarily in the
# azimuthal direction → reads as orbital dust streams rather than blobs.
disk_sep = dkn.new("ShaderNodeSeparateXYZ")
dkl.new(tc.outputs["Object"], disk_sep.inputs["Vector"])

# r = sqrt(x² + y²)
d_x2 = dkn.new("ShaderNodeMath"); d_x2.operation = 'POWER'
d_x2.inputs[1].default_value = 2.0
dkl.new(disk_sep.outputs["X"], d_x2.inputs[0])
d_y2 = dkn.new("ShaderNodeMath"); d_y2.operation = 'POWER'
d_y2.inputs[1].default_value = 2.0
dkl.new(disk_sep.outputs["Y"], d_y2.inputs[0])
d_r2sum = dkn.new("ShaderNodeMath"); d_r2sum.operation = 'ADD'
dkl.new(d_x2.outputs[0], d_r2sum.inputs[0])
dkl.new(d_y2.outputs[0], d_r2sum.inputs[1])
d_r = dkn.new("ShaderNodeMath"); d_r.operation = 'SQRT'
dkl.new(d_r2sum.outputs[0], d_r.inputs[0])

# theta = atan2(y, x)
d_theta = dkn.new("ShaderNodeMath"); d_theta.operation = 'ARCTAN2'
dkl.new(disk_sep.outputs["Y"], d_theta.inputs[0])
dkl.new(disk_sep.outputs["X"], d_theta.inputs[1])

# Scale: moderate angular cycles → recognisable streams. Modest radial
# variation. Modest z component — each rim quad samples ~1-2 vertical
# cells, breaking bars without averaging the streams to mush.
d_theta_s = dkn.new("ShaderNodeMath"); d_theta_s.operation = 'MULTIPLY'
d_theta_s.inputs[1].default_value = 2.4
dkl.new(d_theta.outputs[0], d_theta_s.inputs[0])

d_r_s = dkn.new("ShaderNodeMath"); d_r_s.operation = 'MULTIPLY'
d_r_s.inputs[1].default_value = 1.6
dkl.new(d_r.outputs[0], d_r_s.inputs[0])

d_z_s = dkn.new("ShaderNodeMath"); d_z_s.operation = 'MULTIPLY'
d_z_s.inputs[1].default_value = 4.0
dkl.new(disk_sep.outputs["Z"], d_z_s.inputs[0])

disk_polar = dkn.new("ShaderNodeCombineXYZ")
dkl.new(d_theta_s.outputs[0], disk_polar.inputs["X"])
dkl.new(d_r_s.outputs[0], disk_polar.inputs["Y"])
dkl.new(d_z_s.outputs[0], disk_polar.inputs["Z"])

# Kurzgesagt-style disk texture: clean concentric ring bands (a Wave
# texture fed the radial coord) with a *very* gentle angular noise
# distortion to keep them from looking perfectly mathematical. No
# turbulent "dust" — just elegant graphic-design rings.
d_rvec_zero = dkn.new("ShaderNodeValue")
d_rvec_zero.outputs[0].default_value = 0.0
r_vec = dkn.new("ShaderNodeCombineXYZ")
dkl.new(d_r.outputs[0], r_vec.inputs["X"])
dkl.new(d_rvec_zero.outputs[0], r_vec.inputs["Y"])
dkl.new(d_rvec_zero.outputs[0], r_vec.inputs["Z"])

d_wave = dkn.new("ShaderNodeTexWave")
d_wave.wave_type = 'BANDS'
d_wave.bands_direction = 'X'
d_wave.wave_profile = 'SIN'
d_wave.inputs["Scale"].default_value = 9.0
d_wave.inputs["Distortion"].default_value = 0.6
d_wave.inputs["Detail"].default_value = 2.0
dkl.new(r_vec.outputs[0], d_wave.inputs["Vector"])

# Gentle contrast remap — softer than the dust version, more "ring band"
# than "filament". Min 0.55 so even the dim bands keep some glow.
tex_remap = dkn.new("ShaderNodeMapRange")
tex_remap.inputs["From Min"].default_value = 0.0
tex_remap.inputs["From Max"].default_value = 1.0
tex_remap.inputs["To Min"].default_value = 0.55
tex_remap.inputs["To Max"].default_value = 1.45
dkl.new(d_wave.outputs["Color"], tex_remap.inputs["Value"])

# Multiply the base disk color by the texture
disk_textured = dkn.new("ShaderNodeMix")
disk_textured.data_type = 'RGBA'
disk_textured.blend_type = 'MULTIPLY'
disk_textured.inputs["Factor"].default_value = 1.0
dkl.new(disk_mult.outputs[2], disk_textured.inputs[6])
dkl.new(tex_remap.outputs["Result"], disk_textured.inputs[7])

disk_em = dkn.new("ShaderNodeEmission")
disk_em.inputs["Strength"].default_value = 6.0
dkl.new(disk_textured.outputs[2], disk_em.inputs["Color"])

# Dusty outer edge: the disk is fully emissive inside ~60% radius, but
# from there outward we fade to transparent — and the fade is modulated
# by the same noise+voronoi texture so only the bright filaments survive
# at the rim. The result reads as orbital dust breaking up into wisps.
#
# alpha = clamp(1 - falloff * (1 - texture_brightness), 0, 1)
# Fac for mix shader is 1 - alpha → 0 inside (emission), 1 at gaps (transparent).

# Kurzgesagt-style outer edge: a clean smooth fade-out (no dust-filament
# alpha mask). The disk goes from opaque inside to fully transparent at
# the outer radius via a gentle smoothstep — gives a soft glowing rim
# rather than ragged dust.
transp_floor = dkn.new("ShaderNodeValToRGB")
transp_floor.color_ramp.interpolation = 'EASE'
transp_floor.color_ramp.elements[0].position = 0.55
transp_floor.color_ramp.elements[0].color = (0, 0, 0, 1)   # opaque inside
transp_floor.color_ramp.elements[1].position = 1.0
transp_floor.color_ramp.elements[1].color = (0.85, 0.85, 0.85, 1)  # nearly fully transparent at rim
dkl.new(map_range.outputs["Result"], transp_floor.inputs["Fac"])

disk_transp = dkn.new("ShaderNodeBsdfTransparent")
disk_mix = dkn.new("ShaderNodeMixShader")
dkl.new(transp_floor.outputs["Color"], disk_mix.inputs["Fac"])
dkl.new(disk_em.outputs["Emission"], disk_mix.inputs[1])
dkl.new(disk_transp.outputs["BSDF"], disk_mix.inputs[2])
disk_out = dkn.new("ShaderNodeOutputMaterial")
dkl.new(disk_mix.outputs["Shader"], disk_out.inputs["Surface"])
disk_obj.data.materials.append(disk_mat)

bpy.context.view_layer.objects.active = disk_obj
disk_obj.select_set(True)
bpy.ops.object.shade_smooth()
disk_obj.select_set(False)

# --- Mass-transfer stream ---
curve_data = bpy.data.curves.new("StreamCurve", type='CURVE')
curve_data.dimensions = '3D'
curve_data.bevel_depth = 0.008 * SCALE
curve_data.bevel_resolution = 4
step = max(1, len(stream_pts) // 120)
sampled = stream_pts[::step]
stream_points = [(sx * SCALE, sy * SCALE, 0, 1) for sx, sy in sampled]
spline = curve_data.splines.new('NURBS')
spline.points.add(len(stream_points) - 1)
for i, pt in enumerate(stream_points):
    spline.points[i].co = pt
spline.use_endpoint_u = True
spline.order_u = 4
stream_obj = bpy.data.objects.new("MassStream", curve_data)
bpy.context.collection.objects.link(stream_obj)
stream_mat = make_temp_mat("StreamMat", 15000, 50.0)
stream_obj.data.materials.append(stream_mat)

# --- Bright spot intentionally omitted for the public-facing render ---
# (The disk fit places a hot impact region at the stream-disk crash point;
# we hide it here to keep the visual clean and let the disk colors carry
# the eye.)

# ---------------------------------------------------------------
# Spacetime grid (rubber-sheet) + gravitational-wave ripples
# ---------------------------------------------------------------
# Plane in z<0 dipped by the binary's masses (1/r softening), with a
# sinusoidal ripple emanating from the centre of mass and propagating
# outward at a chosen visual speed. Ripple phase advances at 2× the
# orbital frequency (GW frequency = 2 * f_orb for circular binaries).
ENABLE_GRID = os.environ.get("BLENDER_TOPDOWN", "0") != "1"
if ENABLE_GRID:
    GRID_SPAN     = 80.0          # full extent in Blender units (±40)
    GRID_RES      = 240           # subdivisions per side
    GRID_Z_BASE   = -1.5          # baseline plane below the orbital plane
    A_DIP         = 4.0           # rubber-sheet dip strength
    A_WAVE        = 1.8           # ripple amplitude
    LAMBDA_WAVE   = 9.0           # ripple wavelength (Blender units)
    SOFT          = 0.6 ** 2      # softening to avoid 1/0 at masses
    T_WAVE        = 2.0 * PHASE   # GW wave phase (×2 orbital)
    
    M1_X = 0.0
    M2_X = 1.0 * SCALE
    GW_mu1 = 1.0 / (1.0 + q)
    GW_mu2 = q / (1.0 + q)
    
    def _grid_z(x, y):
        dx1 = x - M1_X; dx2 = x - M2_X
        r1 = math.sqrt(dx1*dx1 + y*y + SOFT)
        r2 = math.sqrt(dx2*dx2 + y*y + SOFT)
        z_dip = -A_DIP * (GW_mu1 / r1 + GW_mu2 / r2)
        r_com = math.sqrt(x*x + y*y + SOFT)
        # GW amplitude falls off as 1/r in the wave zone; we use 1/(1 + r/16)
        # so ripples stay visible across most of the visible grid.
        z_wave = (A_WAVE * math.sin(2 * math.pi * (T_WAVE - r_com / LAMBDA_WAVE))
                  / (1.0 + r_com / 16.0))
        return GRID_Z_BASE + z_dip + z_wave
    
    print(f"Building spacetime grid: span={GRID_SPAN}, res={GRID_RES}, T_wave={T_WAVE:.4f}")
    mesh_grid = bpy.data.meshes.new("SpacetimeGrid")
    bm = bmesh.new()
    half = GRID_SPAN / 2.0
    for i in range(GRID_RES + 1):
        x = -half + GRID_SPAN * i / GRID_RES
        for j in range(GRID_RES + 1):
            y = -half + GRID_SPAN * j / GRID_RES
            bm.verts.new((x, y, _grid_z(x, y)))
    bm.verts.ensure_lookup_table()
    for i in range(GRID_RES):
        for j in range(GRID_RES):
            v00 = i * (GRID_RES + 1) + j
            v01 = i * (GRID_RES + 1) + (j + 1)
            v11 = (i + 1) * (GRID_RES + 1) + (j + 1)
            v10 = (i + 1) * (GRID_RES + 1) + j
            bm.faces.new([bm.verts[v00], bm.verts[v01], bm.verts[v11], bm.verts[v10]])
    bm.to_mesh(mesh_grid)
    bm.free()
    grid_obj = bpy.data.objects.new("SpacetimeGrid", mesh_grid)
    bpy.context.collection.objects.link(grid_obj)
    bpy.context.view_layer.objects.active = grid_obj
    grid_obj.select_set(True)
    bpy.ops.object.shade_smooth()
    grid_obj.select_set(False)
    
    # Shader-based grid lines (no actual edge geometry, just colored stripes
    # where the world-space x or y coordinate is near an integer multiple
    # of the cell size).
    grid_mat = bpy.data.materials.new(name="SpacetimeGridMat")
    grid_mat.use_nodes = True
    gn = grid_mat.node_tree.nodes
    gl = grid_mat.node_tree.links
    gn.clear()
    g_tc = gn.new("ShaderNodeTexCoord")
    g_sep = gn.new("ShaderNodeSeparateXYZ")
    gl.new(g_tc.outputs["Object"], g_sep.inputs["Vector"])
    GRID_CELL = 3.0   # one grid line every 3 Blender units
    LINE_HALF = 0.06  # half-width of a line as a fraction of the cell
    
    def _axis_line_distance(axis_output):
        # distance from the nearest grid line for one axis (in cells, 0..0.5)
        div = gn.new("ShaderNodeMath"); div.operation = 'DIVIDE'
        div.inputs[1].default_value = GRID_CELL
        gl.new(axis_output, div.inputs[0])
        fr = gn.new("ShaderNodeMath"); fr.operation = 'FRACT'
        gl.new(div.outputs[0], fr.inputs[0])
        one_minus = gn.new("ShaderNodeMath"); one_minus.operation = 'SUBTRACT'
        one_minus.inputs[0].default_value = 1.0
        gl.new(fr.outputs[0], one_minus.inputs[1])
        mn = gn.new("ShaderNodeMath"); mn.operation = 'MINIMUM'
        gl.new(fr.outputs[0], mn.inputs[0])
        gl.new(one_minus.outputs[0], mn.inputs[1])
        return mn.outputs[0]
    
    xd = _axis_line_distance(g_sep.outputs["X"])
    yd = _axis_line_distance(g_sep.outputs["Y"])
    grid_min = gn.new("ShaderNodeMath"); grid_min.operation = 'MINIMUM'
    gl.new(xd, grid_min.inputs[0])
    gl.new(yd, grid_min.inputs[1])
    on_line = gn.new("ShaderNodeMath"); on_line.operation = 'LESS_THAN'
    on_line.inputs[1].default_value = LINE_HALF
    gl.new(grid_min.outputs[0], on_line.inputs[0])
    
    g_emit = gn.new("ShaderNodeEmission")
    g_emit.inputs["Color"].default_value = (0.20, 0.55, 1.0, 1.0)
    g_emit.inputs["Strength"].default_value = 4.0
    g_transp = gn.new("ShaderNodeBsdfTransparent")
    g_invert = gn.new("ShaderNodeMath"); g_invert.operation = 'SUBTRACT'
    g_invert.inputs[0].default_value = 1.0
    gl.new(on_line.outputs[0], g_invert.inputs[1])
    g_mix = gn.new("ShaderNodeMixShader")
    gl.new(g_invert.outputs[0], g_mix.inputs["Fac"])
    gl.new(g_emit.outputs["Emission"], g_mix.inputs[1])
    gl.new(g_transp.outputs["BSDF"], g_mix.inputs[2])
    g_out = gn.new("ShaderNodeOutputMaterial")
    gl.new(g_mix.outputs["Shader"], g_out.inputs["Surface"])
    grid_obj.data.materials.append(grid_mat)

# ---------------------------------------------------------------
# Camera at system inclination — azimuth driven by orbital phase
# ---------------------------------------------------------------
# For this prototype, override the inclination to a steeper viewing angle
# so the bent grid + ripples are visible. Real fit is 83.5° (edge-on),
# which would render the grid as a near-line.
if os.environ.get("BLENDER_TOPDOWN", "0") == "1":
    # Sanity-check view: camera straight overhead, no perspective distortion.
    cam_dist = 18.0
    cam_elev = math.radians(89.5)   # not exactly 90 so up-vector stays defined
    cam_azimuth = 0.0
else:
    incl_rad = math.radians(55)
    cam_dist = 50.0
    cam_elev = math.pi / 2 - incl_rad
    cam_azimuth = 2 * math.pi * PHASE

cam_x = cam_dist * math.cos(cam_elev) * math.cos(cam_azimuth)
cam_y = cam_dist * math.cos(cam_elev) * math.sin(cam_azimuth)
cam_z = cam_dist * math.sin(cam_elev)

com_x = SCALE * q / (1 + q)
bpy.ops.object.camera_add(location=(cam_x, cam_y, cam_z))
cam = bpy.context.active_object
cam.name = "Camera"
target = Vector((com_x, 0, 0))
direction = target - cam.location
rot_quat = direction.to_track_quat('-Z', 'Y')
cam.rotation_euler = rot_quat.to_euler()
cam.data.lens = 28
bpy.context.scene.camera = cam

# ---------------------------------------------------------------
# Background starfield — parented to the camera so it stays put
# across phases (sky doesn't rotate with the binary).
# Higher size/brightness variety and stronger emission than the
# still-frame version, for a glow-ier look through the compositor.
# ---------------------------------------------------------------
random.seed(42)  # deterministic per frame; identical sky every render
star_types = [
    (2800,  (1.0, 0.45, 0.20)),  # M-type, deep orange
    (3800,  (1.0, 0.65, 0.35)),  # K/M boundary
    (5000,  (1.0, 0.85, 0.60)),  # K-type
    (5800,  (1.0, 0.95, 0.80)),  # G-type (sun-like)
    (7200,  (0.95, 0.95, 0.95)), # F-type, near-white
    (9500,  (0.85, 0.92, 1.0)),  # A-type
    (14000, (0.70, 0.80, 1.0)),  # B-type
    (25000, (0.55, 0.70, 1.0)),  # O/B-type, deep blue
]
weights = [16, 22, 25, 22, 14, 9, 5, 2]
N_BG_STARS = 55   # Kurzgesagt-style: sparse, deliberate stars rather than dense field

for i in range(N_BG_STARS):
    # Camera-local spherical coords (theta, phi over full 4pi, since we
    # parent to camera the local axes follow the camera).
    theta = random.uniform(0, 2 * math.pi)
    phi = math.acos(random.uniform(-1, 1))   # uniform on sphere
    r = random.uniform(60, 140)

    # Size distribution: skewed so most are small, a handful are big.
    base = random.uniform(0.03, 0.18)
    spike = random.random() ** 4 * 0.6        # rare large stars
    size = base + spike

    # Brightness: scale with size so big stars also glow brighter.
    brightness = 4.0 + size * 80.0 + random.random() * 4.0

    idx = random.choices(range(len(star_types)), weights=weights, k=1)[0]
    temp, color = star_types[idx]
    # Slight per-star color jitter for variety.
    jitter = 0.08
    color = tuple(max(0.0, min(1.0, c + random.uniform(-jitter, jitter)))
                  for c in color)

    local_x = r * math.sin(phi) * math.cos(theta)
    local_y = r * math.sin(phi) * math.sin(theta)
    local_z = r * math.cos(phi)

    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=size, location=(0, 0, 0), segments=8, ring_count=6)
    star_obj = bpy.context.active_object
    star_obj.name = f"BgStar_{i}"
    star_obj.parent = cam
    star_obj.matrix_parent_inverse = Matrix()
    star_obj.location = (local_x, local_y, local_z)

    mat = bpy.data.materials.new(name=f"BgStarMat_{i}")
    mat.use_nodes = True
    n_n = mat.node_tree.nodes; l_l = mat.node_tree.links; n_n.clear()
    em = n_n.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = brightness
    out = n_n.new("ShaderNodeOutputMaterial")
    l_l.new(em.outputs["Emission"], out.inputs["Surface"])
    star_obj.data.materials.append(mat)

# --- Lighting ---
# Single accretor light; no spot light since the hot spot is hidden in the
# public-facing version. We compensate slightly with a soft cyan fill so
# the disk's inner edge remains visually punchy.
bpy.ops.object.light_add(type='POINT', location=(0, 0, 0))
light1 = bpy.context.active_object
light1.name = "AccretorLight"
light1.data.energy = 80
ar, ag, ab = COLOR_ACCRETOR
light1.data.color = (ar, ag, ab)

bpy.ops.object.light_add(type='POINT', location=(0, 0, 2.0))
fill = bpy.context.active_object
fill.name = "FillLight"
fill.data.energy = 35
fill.data.color = (0.55, 0.85, 1.0)

# --- Render settings ---
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 128
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.filepath = OUT_PATH
scene.render.image_settings.file_format = 'PNG'

force_cpu = os.environ.get("BLENDER_FORCE_CPU", "0") == "1"
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.refresh_devices()
if force_cpu:
    prefs.compute_device_type = 'NONE'
else:
    for device_type in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = device_type
            break
        except TypeError:
            continue
    else:
        prefs.compute_device_type = 'NONE'
for d in prefs.devices:
    d.use = True
scene.cycles.device = 'GPU' if prefs.compute_device_type != 'NONE' else 'CPU'
print(f"    Render device: {scene.cycles.device}")

scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 1
scene.cycles.glossy_bounces = 2
scene.cycles.transmission_bounces = 2

# --- Compositor (bloom) ---
scene.use_nodes = True
comp_tree = bpy.data.node_groups.new(f"Compositor_{FRAME_IDX}", "CompositorNodeTree")
scene.compositing_node_group = comp_tree
comp_nodes = comp_tree.nodes
comp_links = comp_tree.links
render_layers = comp_nodes.new("CompositorNodeRLayers")
glare = comp_nodes.new("CompositorNodeGlare")
glare.inputs["Type"].default_value = "Fog Glow"
glare.inputs["Quality"].default_value = "High"
glare.inputs["Threshold"].default_value = 0.8
glare.inputs["Size"].default_value = 0.92    # broader soft halo
glare.inputs["Strength"].default_value = 1.4
group_out = comp_nodes.new("NodeGroupOutput")
comp_tree.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')
comp_links.new(render_layers.outputs["Image"], glare.inputs["Image"])
comp_links.new(glare.outputs["Image"], group_out.inputs["Image"])

# ---------------------------------------------------------------
# PURE_MESH mode: strip all artistic skin and re-render the bare
# geometry with matte Principled BSDF materials under a single sun
# lamp. Lets us see exactly what's "real" mesh vs what's bloom and
# emission tricks.
# ---------------------------------------------------------------
if os.environ.get("PURE_MESH", "0") == "1":
    print("\n=== PURE_MESH mode ===")

    # Delete decorative objects (corona, grid, background stars).
    for obj_name in list(bpy.data.objects.keys()):
        if (obj_name.startswith("BgStar_")
                or obj_name == "DonorCorona"
                or obj_name == "SpacetimeGrid"):
            bpy.data.objects.remove(bpy.data.objects[obj_name], do_unlink=True)

    # Matte material assignments per object (rough Principled BSDF).
    matte_colors = {
        "Donor":         (0.40, 0.65, 0.95, 1.0),   # cool blue
        "Accretor":      (0.92, 0.92, 0.92, 1.0),   # near-white
        "AccretionDisk": (0.90, 0.55, 0.30, 1.0),   # warm orange
        "MassStream":    (0.95, 0.85, 0.45, 1.0),   # warm yellow
    }
    # Also catch bright-spot patches if any (in case we re-enable spot)
    for name in list(bpy.data.objects.keys()):
        if name.startswith("SpotElem_"):
            matte_colors[name] = (0.85, 0.85, 1.0, 1.0)

    def _make_matte(name, color):
        m = bpy.data.materials.new(name + "_PureMatte")
        m.use_nodes = True
        for n in list(m.node_tree.nodes):
            m.node_tree.nodes.remove(n)
        bsdf = m.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = 0.55
        out = m.node_tree.nodes.new("ShaderNodeOutputMaterial")
        m.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return m

    for obj_name, color in matte_colors.items():
        if obj_name not in bpy.data.objects:
            continue
        obj = bpy.data.objects[obj_name]
        if hasattr(obj.data, "materials"):
            obj.data.materials.clear()
            obj.data.materials.append(_make_matte(obj_name, color))

    # Reset world to uniform dim background.
    if scene.world and scene.world.use_nodes:
        for n in list(scene.world.node_tree.nodes):
            scene.world.node_tree.nodes.remove(n)
        b = scene.world.node_tree.nodes.new("ShaderNodeBackground")
        b.inputs["Color"].default_value = (0.04, 0.04, 0.06, 1.0)
        b.inputs["Strength"].default_value = 0.6
        o = scene.world.node_tree.nodes.new("ShaderNodeOutputWorld")
        scene.world.node_tree.links.new(b.outputs["Background"], o.inputs["Surface"])

    # Remove existing lights (the script doesn't add any explicit ones,
    # but in case any sneaked in) and add one sun.
    for obj in list(bpy.data.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.object.light_add(type='SUN', location=(25, -25, 35))
    sun = bpy.context.active_object
    sun.data.energy = 4.0
    sun.data.angle = math.radians(2.0)
    # Point sun toward origin
    from mathutils import Vector as _V
    sun_dir = _V((0, 0, 0)) - sun.location
    sun.rotation_euler = sun_dir.to_track_quat('-Z', 'Y').to_euler()

    # Disable the compositor bloom — no Fog Glow in pure-mesh mode.
    scene.use_nodes = False

    # Tag the output filename so we don't clobber the skinned version.
    new_out = OUT_PATH.replace(".png", "_pure.png")
    scene.render.filepath = new_out
    print(f"    Re-rendering to {new_out} with matte materials, no bloom")

# --- Render ---
bpy.ops.render.render(write_still=True)
print(f"\nFrame {FRAME_IDX} (phase={PHASE:.4f}) saved to {scene.render.filepath}")
