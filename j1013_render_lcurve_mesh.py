"""
Render J1013 using the actual lcurve_gpu-computed mesh and per-face flux.

Reads j1013_lcurve_mesh.npz (exported by j1013_export_lcurve_mesh.py on
hypernova) and builds Blender meshes with one quad per lcurve face,
emitting with brightness proportional to the lcurve-computed flux.

Invocation:
    blender --background --python j1013_render_lcurve_mesh.py -- \\
        <phase> <frame_idx> [out_dir]

Phase is the orbital phase; it drives the camera azimuth, same convention
as the other scripts.
"""

import bpy
import bmesh
import math
import os
import sys
import json
import numpy as np
from mathutils import Vector

# --------------------------- args ---------------------------

argv = sys.argv
user_args = argv[argv.index("--") + 1:] if "--" in argv else []
PHASE = float(user_args[0]) if len(user_args) >= 1 else 0.25
FRAME_IDX = int(user_args[1]) if len(user_args) >= 2 else 0
OUT_DIR = user_args[2] if len(user_args) > 2 else "/home/echickle/projects/blender_astro/frames_lcurve"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, f"frame_{FRAME_IDX:04d}.png")

NPZ_FILE = "/home/echickle/projects/blender_astro/j1013_lcurve_mesh.npz"
SCALE = 8.0   # 1 lcurve unit = 8 Blender units (matches other scripts)

print(f"\n=== lcurve mesh render: phase {PHASE:.4f}, frame {FRAME_IDX} ===")
print(f"  Loading {NPZ_FILE}")
data = np.load(NPZ_FILE)
print(f"  star1 n = {int(data['star1_n'])}")
print(f"  star2 n = {int(data['star2_n'])}")
print(f"  disc  n = {int(data['disc_n'])}")
print(f"  edge  n = {int(data['edge_n'])}")

q       = float(data['scalar_q'])
IANGLE  = float(data['scalar_iangle'])
RDISC2  = float(data['scalar_rdisc_outer'])
if RDISC2 < 0:  # lcurve sentinel: -1 means "use radius_spot"
    RDISC2 = float(data['scalar_radius_spot'])

# --------------------------- scene reset ---------------------------

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
for blk in (bpy.data.materials, bpy.data.curves, bpy.data.meshes):
    for x in list(blk):
        blk.remove(x)

world = bpy.data.worlds["World"]
world.use_nodes = True
for n in list(world.node_tree.nodes):
    world.node_tree.nodes.remove(n)
bg = world.node_tree.nodes.new("ShaderNodeBackground")
bg.inputs["Color"].default_value = (0.005, 0.005, 0.02, 1.0)
bg.inputs["Strength"].default_value = 0.4
out = world.node_tree.nodes.new("ShaderNodeOutputWorld")
world.node_tree.links.new(bg.outputs["Background"], out.inputs["Surface"])


# --------------------------- mesh builder ---------------------------

def build_face_quads(name, posns, dirns, areas, brightness):
    """
    Build a Blender mesh with one small quad per face. Each quad is centred
    at posn, normal = dirn, side length = sqrt(area). A vertex-color
    attribute named 'lcurve_flux' carries the per-face brightness so the
    shader can read it.
    """
    n = posns.shape[0]
    if n == 0:
        return None
    posns  = posns.astype(np.float64) * SCALE
    dirns  = dirns.astype(np.float64)
    sides  = np.sqrt(areas.astype(np.float64)) * SCALE * 0.5

    # Two perpendicular in-plane vectors per face — pick a "safe" reference.
    ref = np.where(np.abs(dirns[:, 2:3]) < 0.9,
                   np.array([[0.0, 0.0, 1.0]]),
                   np.array([[1.0, 0.0, 0.0]]))
    u = np.cross(dirns, ref)
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-30
    v = np.cross(dirns, u)
    # Half-edge offsets
    u *= sides[:, None]
    v *= sides[:, None]
    c00 = posns + ( u + v)
    c01 = posns + ( u - v)
    c10 = posns + (-u - v)
    c11 = posns + (-u + v)

    mesh = bpy.data.meshes.new(name)
    # Build flat arrays for vertices and faces
    verts = np.concatenate([c00, c01, c10, c11], axis=0)  # (4N, 3)
    # Vertex layout: c00[0..N-1], c01[0..N-1], c10[0..N-1], c11[0..N-1]
    f_a = np.arange(n)
    f_b = n + np.arange(n)
    f_c = 2 * n + np.arange(n)
    f_d = 3 * n + np.arange(n)
    faces = np.stack([f_a, f_b, f_c, f_d], axis=1)  # (N, 4)

    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    # Per-face color attribute (domain=CORNER, type=COLOR). One color per
    # face vertex (same value at all 4 corners of a face).
    bnorm = brightness.astype(np.float32)
    # Normalise relative to the 99th percentile so dim faces remain
    # visible and we don't blow out from a few hot pixels.
    p99 = float(np.nanpercentile(bnorm, 99.0))
    if p99 <= 0 or not np.isfinite(p99):
        p99 = float(np.nanmax(bnorm[np.isfinite(bnorm)]) or 1.0)
    bnorm = np.where(np.isfinite(bnorm), bnorm / max(p99, 1e-30), 0.0)
    bnorm = np.clip(bnorm, 0.0, 1.0).astype(np.float32)

    # Each quad has 4 loops; assign the same colour to each.
    col_attr = mesh.color_attributes.new(name="lcurve_flux",
                                          type='FLOAT_COLOR',
                                          domain='CORNER')
    # Loop layout from from_pydata: loop[i] for face i covers loops [4i, 4i+4]
    loop_vals = np.empty((4 * n, 4), dtype=np.float32)
    loop_vals[:, 0:3] = bnorm.repeat(4)[:, None]   # store flux in RGB
    loop_vals[:, 3]   = 1.0
    col_attr.data.foreach_set("color", loop_vals.ravel())

    return obj


def make_emission_mat(name, base_color, strength_scale=1.0):
    """Emission shader: colour = base_color * vertex-attribute flux; strength
    scales the result. The 'lcurve_flux' attribute is read from the mesh."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nd = mat.node_tree.nodes; lk = mat.node_tree.links
    for n in list(nd):
        nd.remove(n)
    attr = nd.new("ShaderNodeVertexColor")
    attr.layer_name = "lcurve_flux"
    # Multiply attribute (grayscale flux) by base colour
    base_color_node = nd.new("ShaderNodeRGB")
    base_color_node.outputs["Color"].default_value = (*base_color, 1.0)
    mix = nd.new("ShaderNodeMix"); mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs["Factor"].default_value = 1.0
    lk.new(base_color_node.outputs["Color"], mix.inputs[6])
    lk.new(attr.outputs["Color"], mix.inputs[7])
    em = nd.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = strength_scale
    lk.new(mix.outputs[2], em.inputs["Color"])
    out_n = nd.new("ShaderNodeOutputMaterial")
    lk.new(em.outputs["Emission"], out_n.inputs["Surface"])
    return mat


# --------------------------- build the three meshes ---------------------------

# DONOR
print("Building donor mesh from lcurve grid...")
donor_obj = build_face_quads(
    "Donor_Lcurve",
    data["star2_posn"], data["star2_dirn"],
    data["star2_area"], data["star2_flux"])
if donor_obj is not None:
    donor_obj.data.materials.append(
        make_emission_mat("DonorLcurveMat", (0.45, 0.75, 1.0), strength_scale=12.0))

# ACCRETOR
print("Building accretor mesh from lcurve grid...")
acc_obj = build_face_quads(
    "Accretor_Lcurve",
    data["star1_posn"], data["star1_dirn"],
    data["star1_area"], data["star1_flux"])
if acc_obj is not None:
    acc_obj.data.materials.append(
        make_emission_mat("AccretorLcurveMat", (0.85, 0.92, 1.0), strength_scale=12.0))

# DISC — flux is NaN in the NPZ, recompute the same law locally so we keep
# everything driven by lcurve parameters (just bypassing the NaN bug).
print("Building disc mesh from lcurve grid (flux recomputed locally)...")
disc_posn  = data["disc_posn"]
disc_r     = np.sqrt(disc_posn[:, 0]**2 + disc_posn[:, 1]**2)
texp_disc  = float(data["scalar_texp_disc"])
disc_brightness = (disc_r / RDISC2) ** texp_disc * data["disc_area"]
disc_obj = build_face_quads(
    "Disc_Lcurve",
    disc_posn, data["disc_dirn"],
    data["disc_area"], disc_brightness)
if disc_obj is not None:
    disc_obj.data.materials.append(
        make_emission_mat("DiscLcurveMat", (1.0, 0.55, 0.20), strength_scale=8.0))

# DISC EDGE (the rim) — use its lcurve-computed flux directly.
print("Building disc edge mesh from lcurve grid...")
edge_obj = build_face_quads(
    "DiscEdge_Lcurve",
    data["edge_posn"], data["edge_dirn"],
    data["edge_area"], data["edge_flux"])
if edge_obj is not None:
    edge_obj.data.materials.append(
        make_emission_mat("EdgeLcurveMat", (1.0, 0.85, 0.35), strength_scale=8.0))


# --------------------------- camera ---------------------------

incl_rad = math.radians(IANGLE)
cam_dist = 28.0
cam_elev = math.pi / 2 - incl_rad   # honest inclination for this script
cam_azimuth = 2 * math.pi * PHASE

cam_x = cam_dist * math.cos(cam_elev) * math.cos(cam_azimuth)
cam_y = cam_dist * math.cos(cam_elev) * math.sin(cam_azimuth)
cam_z = cam_dist * math.sin(cam_elev)
com_x = SCALE * q / (1 + q)

bpy.ops.object.camera_add(location=(cam_x, cam_y, cam_z))
cam = bpy.context.active_object
direction = Vector((com_x, 0, 0)) - cam.location
cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
cam.data.lens = 32
bpy.context.scene.camera = cam


# --------------------------- render settings ---------------------------

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 64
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
    for dt in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = dt
            break
        except TypeError:
            continue
    else:
        prefs.compute_device_type = 'NONE'
for d in prefs.devices:
    d.use = True
scene.cycles.device = 'GPU' if prefs.compute_device_type != 'NONE' else 'CPU'
print(f"  Render device: {scene.cycles.device}")
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 1
scene.cycles.glossy_bounces = 2
scene.cycles.transmission_bounces = 2

# Compositor: small bloom, but the goal here is mostly the bare mesh.
scene.use_nodes = True
comp_tree = bpy.data.node_groups.new(f"Comp_{FRAME_IDX}", "CompositorNodeTree")
scene.compositing_node_group = comp_tree
cn = comp_tree.nodes
cl = comp_tree.links
rl = cn.new("CompositorNodeRLayers")
glare = cn.new("CompositorNodeGlare")
glare.inputs["Type"].default_value = "Fog Glow"
glare.inputs["Quality"].default_value = "High"
glare.inputs["Threshold"].default_value = 1.4
glare.inputs["Size"].default_value = 0.7
glare.inputs["Strength"].default_value = 0.4
go = cn.new("NodeGroupOutput")
comp_tree.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')
cl.new(rl.outputs["Image"], glare.inputs["Image"])
cl.new(glare.outputs["Image"], go.inputs["Image"])

print("\nRendering...")
bpy.ops.render.render(write_still=True)
print(f"Saved {OUT_PATH}")
