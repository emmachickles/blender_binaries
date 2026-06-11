"""
ATLAS J1013-4516: per-phase physics-based render for orbital animation.

Identical scene to j1013_lcurve_fit.py, but parameterized by orbital phase
so it can be called 200x to build an animation. Phase drives the camera
azimuth around the binary (corotating-frame convention — geometry is fixed,
the camera orbits).

Invocation:
    blender --background --python j1013_render_phase.py -- <phase> <frame_idx> [out_dir]

  phase     : float in [0, 1)
  frame_idx : integer, used to name the output file frame_NNNN.png
  out_dir   : optional, defaults to ./frames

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
OUT_DIR = user_args[2] if len(user_args) > 2 else "/home/echickle/projects/blender_astro/frames"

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
R1_VIS = max(R1_TRUE * 8, 0.012)

# ===================================================================
# PART 3: Ballistic stream from L1
# ===================================================================

R_DISK_INNER = R1_TRUE if P['rdisc1'] < 0 else P['rdisc1']
R_DISK_OUTER = P['radius_spot'] if P['rdisc2'] < 0 else P['rdisc2']
R_DISK_OUTER_PHYS = R_DISK_OUTER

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

world = bpy.data.worlds["World"]
world.use_nodes = True
bg_node = world.node_tree.nodes["Background"]
bg_node.inputs["Color"].default_value = (0, 0, 0, 1)
bg_node.inputs["Strength"].default_value = 0.0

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

# --- Donor (Roche lobe mesh) ---
ROCHE_FILE = os.path.join(SCENE_DATA_DIR, "roche_verts.json")
with open(ROCHE_FILE) as f:
    roche_data = json.load(f)
donor_verts = [tuple(v) for v in roche_data['verts']]
n_theta_r = roche_data['n_theta']
n_phi_r = roche_data['n_phi']
donor_faces = []
for i in range(n_theta_r):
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

donor_mat = bpy.data.materials.new(name="DonorMat")
donor_mat.use_nodes = True
dn = donor_mat.node_tree.nodes
dl = donor_mat.node_tree.links
dn.clear()
dlw = dn.new("ShaderNodeLayerWeight")
dlw.inputs["Blend"].default_value = 0.3
dr, dg, db = COLOR_DONOR
dramp = dn.new("ShaderNodeValToRGB")
dramp.color_ramp.elements[0].position = 0.0
dramp.color_ramp.elements[0].color = (dr, dg, db, 1.0)
dramp.color_ramp.elements[1].position = 1.0
dramp.color_ramp.elements[1].color = (dr * 0.4, dg * 0.3, db * 0.25, 1.0)
dl.new(dlw.outputs["Facing"], dramp.inputs["Fac"])
dlimb = dn.new("ShaderNodeValToRGB")
dlimb.color_ramp.elements[0].position = 0.0
dlimb.color_ramp.elements[0].color = (0.05, 0.05, 0.05, 1.0)
dlimb.color_ramp.elements[1].position = 0.5
dlimb.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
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
disk_cramp = dkn.new("ShaderNodeValToRGB")
er, eg, eb = COLOR_DISK_EDGE
dr2, dg2, db2 = blackbody_rgb(5000)
disk_cramp.color_ramp.elements[0].position = 0.0
disk_cramp.color_ramp.elements[0].color = (er, eg, eb, 1.0)
el_mid = disk_cramp.color_ramp.elements.new(0.3)
r_m, g_m, b_m = COLOR_DISK
el_mid.color = (r_m, g_m, b_m, 1.0)
disk_cramp.color_ramp.elements[1].position = 1.0
disk_cramp.color_ramp.elements[1].color = (dr2, dg2, db2, 1.0)
dkl.new(map_range.outputs["Result"], disk_cramp.inputs["Fac"])
str_ramp = dkn.new("ShaderNodeValToRGB")
str_ramp.color_ramp.elements[0].position = 0.0
str_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
str_ramp.color_ramp.elements[1].position = 1.0
str_ramp.color_ramp.elements[1].color = (0.04, 0.04, 0.04, 1.0)
dkl.new(map_range.outputs["Result"], str_ramp.inputs["Fac"])
disk_mult = dkn.new("ShaderNodeMix")
disk_mult.data_type = 'RGBA'
disk_mult.blend_type = 'MULTIPLY'
disk_mult.inputs["Factor"].default_value = 1.0
dkl.new(disk_cramp.outputs["Color"], disk_mult.inputs[6])
dkl.new(str_ramp.outputs["Color"], disk_mult.inputs[7])
disk_em = dkn.new("ShaderNodeEmission")
disk_em.inputs["Strength"].default_value = 5.0
dkl.new(disk_mult.outputs[2], disk_em.inputs["Color"])
disk_transp = dkn.new("ShaderNodeBsdfTransparent")
disk_mix = dkn.new("ShaderNodeMixShader")
disk_mix.inputs["Fac"].default_value = 0.15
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

# --- Bright spot ---
spot_r = P['radius_spot']
spot_angle0 = math.radians(P['angle_spot'])
spot_length = P['length_spot']
spot_expon = P['expon_spot']
spot_epow = P['epow_spot']
spot_temp = P['temp_spot']
h_at_spot = HEIGHT_DISC * spot_r**BETA_DISC
N_SPOT_ELEMENTS = 60
s_max = spot_length * 4.0
spot_elements = []
for i in range(N_SPOT_ELEMENTS):
    frac = i / (N_SPOT_ELEMENTS - 1)
    s = -s_max * 0.2 + frac * s_max
    if s < 0:
        brightness = 0.0
    else:
        s_norm = s / spot_length
        brightness = s_norm**spot_expon * math.exp(-s_norm**spot_epow) if s_norm > 0 else 0.0
    angle = spot_angle0 + s / spot_r
    spot_elements.append((angle, brightness))
max_bright = max(b for _, b in spot_elements)
if max_bright > 0:
    spot_elements = [(a, b / max_bright) for a, b in spot_elements]
spot_sr, spot_sg, spot_sb = blackbody_rgb(spot_temp)
for idx, (angle, brightness) in enumerate(spot_elements):
    if brightness < 0.01:
        continue
    d_angle = (s_max / N_SPOT_ELEMENTS) / spot_r
    a0 = angle - d_angle / 2
    a1 = angle + d_angle / 2
    h_top = h_at_spot * SCALE
    h_bot = -h_at_spot * SCALE
    verts_quad = [
        (spot_r * math.cos(a0) * SCALE, spot_r * math.sin(a0) * SCALE, h_top),
        (spot_r * math.cos(a1) * SCALE, spot_r * math.sin(a1) * SCALE, h_top),
        (spot_r * math.cos(a1) * SCALE, spot_r * math.sin(a1) * SCALE, h_bot),
        (spot_r * math.cos(a0) * SCALE, spot_r * math.sin(a0) * SCALE, h_bot),
    ]
    mesh = bpy.data.meshes.new(f"SpotMesh_{idx}")
    bm_spot = bmesh.new()
    bm_verts = [bm_spot.verts.new(v) for v in verts_quad]
    bm_spot.faces.new(bm_verts)
    bm_spot.to_mesh(mesh)
    bm_spot.free()
    elem = bpy.data.objects.new(f"SpotElem_{idx}", mesh)
    bpy.context.collection.objects.link(elem)
    strength = brightness * 30.0
    mat = bpy.data.materials.new(name=f"SpotMat_{idx}")
    mat.use_nodes = True
    nd = mat.node_tree.nodes; lk = mat.node_tree.links; nd.clear()
    em = nd.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (spot_sr, spot_sg, spot_sb, 1.0)
    em.inputs["Strength"].default_value = strength
    out = nd.new("ShaderNodeOutputMaterial")
    lk.new(em.outputs["Emission"], out.inputs["Surface"])
    elem.data.materials.append(mat)

# ---------------------------------------------------------------
# Camera at system inclination — azimuth driven by orbital phase
# ---------------------------------------------------------------
# Convention: phase 0 = primary eclipse = camera looks from +x direction
# (donor at +x is between observer and accretor). Phase increases CCW.
incl_rad = math.radians(IANGLE)
cam_dist = 28.0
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
N_BG_STARS = 140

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
bpy.ops.object.light_add(type='POINT', location=(0, 0, 0))
light1 = bpy.context.active_object
light1.name = "AccretorLight"
light1.data.energy = 50
ar, ag, ab = COLOR_ACCRETOR
light1.data.color = (ar, ag, ab)

bpy.ops.object.light_add(type='POINT', location=(
    spot_r * math.cos(spot_angle0) * SCALE,
    spot_r * math.sin(spot_angle0) * SCALE, 0))
light2 = bpy.context.active_object
light2.name = "SpotLight"
light2.data.energy = 30
sr, sg, sb = COLOR_SPOT
light2.data.color = (sr, sg, sb)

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
glare.inputs["Size"].default_value = 0.7
glare.inputs["Strength"].default_value = 1.2
group_out = comp_nodes.new("NodeGroupOutput")
comp_tree.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')
comp_links.new(render_layers.outputs["Image"], glare.inputs["Image"])
comp_links.new(glare.outputs["Image"], group_out.inputs["Image"])

# --- Render ---
bpy.ops.render.render(write_still=True)
print(f"\nFrame {FRAME_IDX} (phase={PHASE:.4f}) saved to {OUT_PATH}")
