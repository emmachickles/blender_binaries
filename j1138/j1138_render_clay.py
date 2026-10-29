"""
J1138 clay render of the lcurve mesh, one orbital phase per call.

A clay-only port of ../j1013_render_lcurve_kurz.py (CLAY_MODE=1 path): the
SAME per-face quad builder, the same matte Principled-BSDF component colours
(donor blue, accretor near-white, disc/rim orange, hot spot magenta), the same
dim world fill and single sun lamp above the camera, no emission, no bloom,
no decorative stars. Geometry = j1138_lcurve_mesh.npz, exported by lcurve_gpu
from the published g.mod (see j1138_export_lcurve_mesh.py), nothing added:
no ballistic stream is drawn because the J1138 lcurve model has none.

Differences from the J1013 script (deliberate):
  * Camera direction = lcurve's own earth vector,
        e(phi) = (sin i cos 2 pi phi, -sin i sin 2 pi phi, cos i),
    i.e. the direction the honesty-test integrator uses. (The J1013 script
    puts the camera at azimuth +2 pi phi, the mirror image.)
  * Disc and rim drawn partly see-through (DISC_ALPHA), because the fit has
    opaque = 0 (J1013's fit had opaque = 1, so its disc was drawn solid).
  * 55 mm lens (J1013: 35 mm) so the binary fills more of the frame.
  * film_transparent: the background is left transparent and composited on
    near-black by the driver; the world colour still provides the same fill
    light as J1013's clay renders.

Invocation:
    blender -b -P j1138_render_clay.py -- <phase> <frame_idx> <out_dir>
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv
ua = argv[argv.index("--") + 1:] if "--" in argv else []
PHASE = float(ua[0]) if ua else 0.25
FRAME_IDX = int(ua[1]) if len(ua) > 1 else 0
OUT_DIR = ua[2] if len(ua) > 2 else os.path.join(HERE, "frames_edgeon")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, f"frame_{FRAME_IDX:04d}.png")
NPZ_FILE = os.path.join(HERE, "j1138_lcurve_mesh.npz")
SCALE = 8.0
RES_X = int(os.environ.get("RES_X", "1600"))
RES_Y = int(os.environ.get("RES_Y", "900"))
SAMPLES = int(os.environ.get("SAMPLES", "96"))
LENS = float(os.environ.get("LENS", "55"))

data = np.load(NPZ_FILE, allow_pickle=True)
q = float(data["scalar_q"])
IANGLE = float(data["scalar_iangle"])
print(f"=== J1138 clay phase={PHASE:.4f} frame={FRAME_IDX}  q={q:.4f} i={IANGLE:.3f}")

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
for blk in (bpy.data.materials, bpy.data.curves, bpy.data.meshes):
    for x in list(blk):
        blk.remove(x)


def build_face_quads(name, posns, dirns, areas, quad_inflate=1.7):
    """One small quad per lcurve face (identical to the J1013 builder)."""
    n = posns.shape[0]
    if n == 0:
        return None
    posns = posns.astype(np.float64) * SCALE
    dirns = dirns.astype(np.float64)
    sides = np.sqrt(areas.astype(np.float64)) * SCALE * 0.5 * quad_inflate
    ref = np.where(np.abs(dirns[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    u = np.cross(dirns, ref)
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-30
    v = np.cross(dirns, u)
    u *= sides[:, None]
    v *= sides[:, None]
    verts = np.concatenate([posns + (u + v), posns + (u - v), posns + (-u - v), posns + (-u + v)], axis=0)
    faces = np.stack([np.arange(n), n + np.arange(n), 2 * n + np.arange(n), 3 * n + np.arange(n)], axis=1)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def make_clay(nm, col, alpha=1.0):
    m = bpy.data.materials.new(nm + "_Clay")
    m.use_nodes = True
    for nd in list(m.node_tree.nodes):
        m.node_tree.nodes.remove(nd)
    bsdf = m.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = col
    bsdf.inputs["Roughness"].default_value = 0.6
    bsdf.inputs["Alpha"].default_value = alpha
    o = m.node_tree.nodes.new("ShaderNodeOutputMaterial")
    m.node_tree.links.new(bsdf.outputs["BSDF"], o.inputs["Surface"])
    return m


CLAY = {  # identical to the J1013 clay palette
    "Donor": (0.40, 0.62, 0.95, 1.0),
    "Accretor": (0.93, 0.93, 0.96, 1.0),
    "Disc": (0.92, 0.55, 0.28, 1.0),
    "Edge": (0.85, 0.45, 0.22, 1.0),
    "Spot": (0.90, 0.30, 0.78, 1.0),
}
# g.mod has opaque = 0: in the fit the disc does not block light from either
# star. Drawing it as solid clay would hide part of the accretor that the
# light curve sees, so the disc and rim are drawn partly see-through.
DISC_ALPHA = float(os.environ.get("DISC_ALPHA", "0.55"))
# quad_inflate values as in the J1013 script (accretor raised because J1138's
# star-1 grid is coarse: nlat1 = 25 -> 825 faces)
parts = [("Donor", "star2", 1.55), ("Accretor", "star1", 2.6), ("Disc", "disc", 1.6), ("Edge", "edge", 1.5)]
for nm, key, infl in parts:
    if int(data[f"{key}_n"]) == 0:
        continue
    ob = build_face_quads(nm, data[f"{key}_posn"], data[f"{key}_dirn"], data[f"{key}_area"], quad_inflate=infl)
    ob.data.materials.append(make_clay(nm, CLAY[nm], DISC_ALPHA if nm in ("Disc", "Edge") else 1.0))
if int(data["spot_n"]) > 0:
    f = data["spot_flux"].astype(float)
    keep = f > 0.10 * f.max() if f.max() > 0 else np.ones(len(f), bool)   # compact patch, as for J1013
    ob = build_face_quads("Spot", data["spot_posn"][keep], data["spot_dirn"][keep], data["spot_area"][keep], 1.6)
    ob.data.materials.append(make_clay("Spot", CLAY["Spot"]))
    print(f"  spot: {int(keep.sum())}/{len(f)} faces")

# ---- camera along lcurve's earth vector
inc = math.radians(IANGLE)
rp = 2 * math.pi * PHASE
earth = Vector((math.sin(inc) * math.cos(rp), -math.sin(inc) * math.sin(rp), math.cos(inc)))
com = Vector((SCALE * q / (1 + q), 0, 0))
CAM_DIST = float(os.environ.get("CAM_DIST", "28.0"))
cam_loc = com + CAM_DIST * earth
bpy.ops.object.camera_add(location=cam_loc)
cam = bpy.context.active_object
cam.rotation_euler = (com - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.lens = LENS
bpy.context.scene.camera = cam

scene = bpy.context.scene
world = scene.world or bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
for nd in list(world.node_tree.nodes):
    world.node_tree.nodes.remove(nd)
bg = world.node_tree.nodes.new("ShaderNodeBackground")
bg.inputs["Color"].default_value = (0.035, 0.035, 0.05, 1.0)   # J1013 clay fill
bg.inputs["Strength"].default_value = 0.5
wo = world.node_tree.nodes.new("ShaderNodeOutputWorld")
world.node_tree.links.new(bg.outputs["Background"], wo.inputs["Surface"])

bpy.ops.object.light_add(type="SUN")
sun = bpy.context.active_object
sun.data.energy = 4.0
sun.data.angle = math.radians(2.0)
sun.location = cam_loc + Vector((0, 0, 12.0))
sun.rotation_euler = (com - sun.location).to_track_quat("-Z", "Y").to_euler()

scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.render.resolution_x = RES_X
scene.render.resolution_y = RES_Y
scene.render.film_transparent = True
scene.render.filepath = OUT_PATH
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.refresh_devices()
if os.environ.get("BLENDER_FORCE_CPU", "0") == "1":
    prefs.compute_device_type = "NONE"
else:
    for dt in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dt
            break
        except TypeError:
            continue
    else:
        prefs.compute_device_type = "NONE"
for d in prefs.devices:
    d.use = True
scene.cycles.device = "GPU" if prefs.compute_device_type != "NONE" else "CPU"
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 1
scene.cycles.glossy_bounces = 2
scene.cycles.transmission_bounces = 2
print(f"  device {scene.cycles.device} ({prefs.compute_device_type})")
bpy.ops.render.render(write_still=True)
print(f"Saved {OUT_PATH}")
