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
NPZ_FILE = os.environ.get("J1138_NPZ", os.path.join(HERE, "j1138_lcurve_mesh.npz"))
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


CLAY = {  # identical to the J1013 clay palette (accretor greyed on the light variant below)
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
if os.environ.get("LIGHT_BG", "0") == "1":
    CLAY["Accretor"] = (0.62, 0.64, 0.70, 1.0)     # near-white would vanish on a white page
if os.environ.get("ACC_COL"):
    CLAY["Accretor"] = tuple(float(v) for v in os.environ["ACC_COL"].split(",")) + (1.0,)


def build_hull(name, posns):
    """v2: accretor as the convex hull of the lcurve face centres, smooth shaded (same points, no facets)."""
    import bmesh
    bm = bmesh.new()
    for p in posns.astype(float) * SCALE:
        bm.verts.new(p)
    bmesh.ops.convex_hull(bm, input=bm.verts)
    print(f"  {name} hull: {sum(1 for v in bm.verts if v.link_faces)}/{len(bm.verts)} lcurve points on the hull")
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh); bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_disc_surface(name, posns):
    """v2: disc top surface as ONE connected sheet through the lcurve face centres (Delaunay in x, y; the
    central hole is cut out), so the see-through disc has no overlapping-quad streaks."""
    from mathutils.geometry import delaunay_2d_cdt
    P = posns.astype(float) * SCALE
    r = np.hypot(P[:, 0], P[:, 1]); rin = r.min()
    res = delaunay_2d_cdt([Vector((x, y)) for x, y in P[:, :2]], [], [], 0, 1e-9)
    v2, faces, orig = res[0], res[2], res[3]
    z = np.array([P[o[0], 2] if len(o) else 0.0 for o in orig])
    verts = [(v.x, v.y, zz) for v, zz in zip(v2, z)]
    keep = []
    for f in faces:
        c = np.mean([[v2[i].x, v2[i].y] for i in f], axis=0)
        if np.hypot(*c) > 0.98 * rin:
            keep.append(list(f))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], keep); mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_rim_surface(name, posns):
    """v2: disc rim as one connected band (regular theta, z grid of lcurve face centres); None if not regular."""
    P = posns.astype(float) * SCALE
    th = np.round(np.arctan2(P[:, 1], P[:, 0]), 5); zz = np.round(P[:, 2], 5)
    ut, uz = np.unique(th), np.unique(zz)
    if len(ut) * len(uz) != len(P):
        return None
    idx = {(a, b): k for k, (a, b) in enumerate(zip(th, zz))}
    faces = []
    for i in range(len(ut)):
        a, b = ut[i], ut[(i + 1) % len(ut)]
        for j in range(len(uz) - 1):
            faces.append([idx[(a, uz[j])], idx[(b, uz[j])], idx[(b, uz[j + 1])], idx[(a, uz[j + 1])]])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(P.tolist(), [], faces); mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_spot_rim(name, edge_posn, spot_posn, spot_flux, frac=0.5, eps=0.03):
    """SPOT_RIM: draw the hot spot as the stretch of the lcurve disc rim wall lit by lcurve's
    bright-spot line. lcurve's spot is a straight line of point emitters in the orbital plane
    (set_bright_spot_grid.cc), peaking where the stream meets the rim; it has no surface of its
    own. Each line element is projected radially onto the rim; the rim azimuths whose element
    is brighter than frac * peak (contiguous run about the peak) are drawn as a thin slab hugging
    the rim (radius R..R(1+eps), full rim height). Returns (object, anchor points in units of a)."""
    e = edge_posn.astype(float); p = spot_posn.astype(float); f = spot_flux.astype(float)
    R = float(np.hypot(e[:, 0], e[:, 1]).mean()); H = float(np.abs(e[:, 2]).max())
    if len(p) > 1 and np.allclose(p[0::2], p[1::2]):     # lcurve's two coincident strips (tilted + parallel): add them
        p, f = p[0::2], f[0::2] + f[1::2]
    k = int(np.argmax(f)); lo = hi = k
    while lo > 0 and f[lo - 1] >= frac * f[k]: lo -= 1
    while hi < len(f) - 1 and f[hi + 1] >= frac * f[k]: hi += 1
    az = np.unwrap(np.arctan2(p[lo:hi + 1, 1], p[lo:hi + 1, 0]))
    a0, a1 = float(az.min()), float(az.max())
    amin = float(os.environ.get("SPOT_RIM_MINARC", "0.05")) / R      # minimum drawn arc length (a), so a point-like spot is visible
    if a1 - a0 < amin:
        mid = 0.5 * (a0 + a1); a0, a1 = mid - 0.5 * amin, mid + 0.5 * amin
    nseg = max(4, int(np.ceil(np.degrees(a1 - a0) / 0.5)))
    th = np.linspace(a0, a1, nseg + 1)
    ri, ro, h = R * 0.998, R * (1.0 + eps), H * 1.04
    V = []
    for t in th:
        c, s = np.cos(t), np.sin(t)
        V += [(ri * c, ri * s, -h), (ro * c, ro * s, -h), (ro * c, ro * s, h), (ri * c, ri * s, h)]
    F = []
    for i in range(nseg):
        a, b = 4 * i, 4 * (i + 1)
        F += [[a + 1, b + 1, b + 2, a + 2], [a + 2, b + 2, b + 3, a + 3], [a, a + 1, b + 1, b], [a + 3, b + 3, b, a]]
    F += [[0, 1, 2, 3], [4 * nseg + 3, 4 * nseg + 2, 4 * nseg + 1, 4 * nseg]]
    V = np.array(V)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((V * SCALE).tolist(), [], F); mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    print(f"  spot on rim: az {np.degrees(a0):.1f}..{np.degrees(a1):.1f} deg ({np.degrees(a1-a0):.1f} deg of rim), "
          f"R={R:.4f} a, half-height {H:.4f} a, {hi-lo+1}/{len(f)} line elements >= {frac} peak")
    return obj, V


V2 = os.environ.get("V2", "0") == "1"
parts = [("Donor", "star2", 1.55), ("Accretor", "star1", 2.6), ("Disc", "disc", 1.6), ("Edge", "edge", 1.5)]
for nm, key, infl in parts:
    if int(data[f"{key}_n"]) == 0:
        continue
    ob = None
    if V2 and nm in ("Accretor", "Donor"):
        ob = build_hull(nm, data[f"{key}_posn"])
    elif V2 and nm == "Disc":
        ob = build_disc_surface(nm, data[f"{key}_posn"])
    elif V2 and nm == "Edge":
        ob = build_rim_surface(nm, data[f"{key}_posn"])
        print("  rim: connected band" if ob else "  rim: grid not regular, using quads")
    if ob is None:
        ob = build_face_quads(nm, data[f"{key}_posn"], data[f"{key}_dirn"], data[f"{key}_area"], quad_inflate=infl)
    ob.data.materials.append(make_clay(nm, CLAY[nm], DISC_ALPHA if nm in ("Disc", "Edge") else 1.0))
if int(data["spot_n"]) > 0:
    f = data["spot_flux"].astype(float)
    keep = f > 0.10 * f.max() if f.max() > 0 else np.ones(len(f), bool)   # compact patch, as for J1013
    if os.environ.get("SPOT_RIM", "0") == "1":
        ob, SPOT_KEPT = build_spot_rim("Spot", data["edge_posn"], data["spot_posn"], data["spot_flux"],
                                       float(os.environ.get("SPOT_RIM_FRAC", "0.5")))
    else:
        ob = build_face_quads("Spot", data["spot_posn"][keep], data["spot_dirn"][keep], data["spot_area"][keep],
                              float(os.environ.get("SPOT_INFLATE", "1.6")))
        SPOT_KEPT = data["spot_posn"][keep]
    if V2:      # flat saturated colour, no cast shadow
        m = bpy.data.materials.new("Spot_Flat"); m.use_nodes = True
        for nd in list(m.node_tree.nodes):
            m.node_tree.nodes.remove(nd)
        e = m.node_tree.nodes.new("ShaderNodeEmission"); e.inputs["Color"].default_value = (0.95, 0.10, 0.70, 1.0)
        o = m.node_tree.nodes.new("ShaderNodeOutputMaterial"); m.node_tree.links.new(e.outputs["Emission"], o.inputs["Surface"])
        ob.data.materials.append(m); ob.visible_shadow = False
    else:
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
if os.environ.get("LIGHT_BG", "0") == "1":      # light-theme variant: white ambient fill
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = float(os.environ.get("LIGHT_FILL", "0.22"))   # dim fill: film is transparent
    scene.view_settings.view_transform = "Standard"
else:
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
    for dt in ("METAL", "OPTIX", "CUDA"):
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
LABEL_PTS = {"donor": data["star2_posn"] * SCALE, "accretor": data["star1_posn"] * SCALE,
             "disc": np.concatenate([data["disc_posn"], data["edge_posn"]]) * SCALE,
             "spot": (SPOT_KEPT * SCALE) if "SPOT_KEPT" in globals() else np.zeros((0, 3))}

# ---- v2: projected label anchors (pixels, origin top-left) for the compositing step
if os.environ.get("LABEL_JSON", "0") == "1":
    import json
    from bpy_extras.object_utils import world_to_camera_view
    bpy.context.view_layer.update()
    _sc = bpy.context.scene
    _rx, _ry = _sc.render.resolution_x, _sc.render.resolution_y

    def _bbox(P):
        P = np.asarray(P, float).reshape(-1, 3)
        P = P[:: max(1, len(P) // 1500)]
        px = []
        for p in P:
            co = world_to_camera_view(_sc, _sc.camera, Vector(p))
            px.append((co.x * _rx, (1.0 - co.y) * _ry, co.z))
        px = np.array(px)
        return dict(x0=float(px[:, 0].min()), x1=float(px[:, 0].max()), y0=float(px[:, 1].min()), y1=float(px[:, 1].max()),
                    cx=float(px[:, 0].mean()), cy=float(px[:, 1].mean()), z=float(px[:, 2].mean()))
    _lab = {k: _bbox(v) for k, v in LABEL_PTS.items() if len(v)}
    with open(os.path.splitext(OUT_PATH)[0] + ".json", "w") as fh:
        json.dump(_lab, fh)

bpy.ops.render.render(write_still=True)
print(f"Saved {OUT_PATH}")
