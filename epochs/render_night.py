"""
J1138 per-night clay render (slide 8): edge-on view from Earth of one night's lcurve fit (disc + spot free per night,
base F1_opq0_v2), N uniform phases; camera, lighting, scale and star colours IDENTICAL for every night.
Adapted from render_epoch.py (same quads, world fill, OptiX denoising, transparent film, fixed seed, QA_MASKS mode).

Drawing convention (state it in the caption):
  * donor and accretor: the fit's own lcurve meshes in fixed clay colours (same as every other clay render);
  * disc + rim: the fit's lcurve meshes, drawn partly see-through (opaque = 0 in the fit); each disc face is tinted
    by the fitted temperature law T(r) = temp_disc (r / r_disc)^texp_disc (tcolor.py ramp); rim in neutral clay;
  * camera 25 deg above the orbital plane (i_view = 65 deg) so the disc face is visible; Earth sees i = 89.2 deg;
  * bright spot: NOT the lcurve line of spot elements (no rod/stick). A compact round glowing patch at the
    |flux|-weighted centroid of the fit's spot elements, radius 0.015 a + 0.12 length_spot (capped at 0.06 a),
    tinted by temp_spot. angle_spot (orientation) and cfrac_spot are not drawn;
  * no mass-transfer stream.
The light curves next to the render are the fit's full lcurve model.

Usage: /snap/bin/blender -b -P render_night.py -- <night e.g. UC_2023-03-08> <N> <out_dir> [samples]
"""
import bpy, math, os, sys, json, time
import numpy as np
from mathutils import Vector, Matrix
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
EPOCH = argv[0] if len(argv) > 0 else "UC_2023-03-08"
VIEW = "edgeon"
N = int(argv[1]) if len(argv) > 1 else 100
OUT = argv[2] if len(argv) > 2 else f"/home/echickle/projects/blender_astro/epochs/nights/frames_{EPOCH}"
SAMPLES = int(argv[3]) if len(argv) > 3 else 64
K0, K1 = 0, N
PHASE0 = 0.0
os.makedirs(OUT, exist_ok=True)

NPZ = f"/home/echickle/projects/blender_astro/epochs/mesh_j1138n_{EPOCH}.npz"
sys.path.insert(0, "/home/echickle/projects/blender_astro/epochs")
from tcolor import tcolor
SCALE = 8.0
d = np.load(NPZ, allow_pickle=True)
q = float(d["scalar_q"]); IANGLE = float(d["scalar_iangle"])
COM_X = SCALE * q / (1 + q)

# ---- reset scene
bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete()
for blk in (bpy.data.materials, bpy.data.curves, bpy.data.meshes, bpy.data.lights, bpy.data.cameras):
    for x in list(blk):
        blk.remove(x)
scene = bpy.context.scene

def build_face_quads(name, posns, dirns, areas, quad_inflate):
    n = posns.shape[0]
    posns = posns.astype(np.float64) * SCALE
    dirns = dirns.astype(np.float64)
    sides = np.sqrt(areas.astype(np.float64)) * SCALE * 0.5 * quad_inflate
    ref = np.where(np.abs(dirns[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    u = np.cross(dirns, ref); u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-30
    v = np.cross(dirns, u)
    u *= sides[:, None]; v *= sides[:, None]
    verts = np.concatenate([posns + u + v, posns + u - v, posns - u - v, posns - u + v], axis=0)
    faces = np.stack([np.arange(n), n + np.arange(n), 2 * n + np.arange(n), 3 * n + np.arange(n)], axis=1)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist()); mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj

def clay(nm, col):
    m = bpy.data.materials.new(nm + "_Clay"); m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = col
    b.inputs["Roughness"].default_value = 0.6
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])
    return m

COMPS = [  # (object name, npz key, inflate, colour, pass index)
    ("Donor",    "star2", 1.55, (0.40, 0.62, 0.95, 1.0), 1),
    ("Accretor", "star1", 2.2,  (0.93, 0.93, 0.96, 1.0), 2),
    ("Disc",     "disc",  1.6,  None, 3),
    ("Edge",     "edge",  1.5,  (0.62, 0.52, 0.46, 1.0), 3),   # rim: neutral clay (lcurve rim = temp_edge 1000 K + irradiation; no single T)
]
DISC_ALPHA = 0.55          # opaque = 0 in every per-night fit: the disc blocks no light, so draw it see-through
assert float(d["scalar_opaque"]) == 0.0

def disc_material(nm, alpha):
    m = bpy.data.materials.new(nm + "_TClay"); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "Tcol"
    b = nt.nodes.new("ShaderNodeBsdfPrincipled"); b.inputs["Roughness"].default_value = 0.6; b.inputs["Alpha"].default_value = alpha
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(at.outputs["Color"], b.inputs["Base Color"]); nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])
    return m

pivot = bpy.data.objects.new("Pivot", None)
scene.collection.objects.link(pivot)
pivot.location = (COM_X, 0.0, 0.0)
bpy.context.view_layer.update()
RD = float(d["scalar_rdisc_outer"]); TD = float(d["scalar_temp_disc"]); TX = float(d["scalar_texp_disc"])
for nm, key, infl, col, pidx in COMPS:
    p, dn, a = d[f"{key}_posn"], d[f"{key}_dirn"], d[f"{key}_area"]
    ob = build_face_quads(nm, p, dn, a, infl)
    if nm == "Disc":
        r = np.sqrt((p.astype(float) ** 2).sum(1))
        T = TD * (r / RD) ** TX
        rgb = np.array([tcolor(t) for t in T])
        ca = ob.data.color_attributes.new("Tcol", "FLOAT_COLOR", "CORNER")
        cols = np.ones((len(ob.data.loops), 4)); fi = np.repeat(np.arange(len(p)), 4)   # 4 corners per quad, faces in order
        cols[:, :3] = rgb[fi]
        ca.data.foreach_set("color", cols.ravel())
        ob.data.materials.append(disc_material(nm, DISC_ALPHA))
        print(f"  disc T range {T.min():.3g}..{T.max():.3g} K")
    else:
        mat = clay(nm, col)
        if nm == "Edge":
            mat.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = DISC_ALPHA
        ob.data.materials.append(mat)
    ob.pass_index = pidx
    if nm == "Donor":
        ob.visible_shadow = False     # quad-mesh self-shadow sliver (see render_epoch.py)
    ob.parent = pivot
    ob.matrix_parent_inverse = pivot.matrix_world.inverted()

# compact glowing spot patch (not the lcurve element line)
sf = np.abs(d["spot_flux"].astype(float)); sp = d["spot_posn"].astype(float)
cen = (sp * sf[:, None]).sum(0) / sf.sum()
RP = min(0.015 + 0.12 * float(d["scalar_length_spot"]), 0.06)
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0, location=tuple(cen * SCALE))
spot = bpy.context.active_object; spot.name = "SpotPatch"
spot.scale = (RP * SCALE, RP * SCALE, 0.6 * RP * SCALE)
em = bpy.data.materials.new("SpotGlow"); em.use_nodes = True; nt = em.node_tree
for n in list(nt.nodes):
    nt.nodes.remove(n)
e = nt.nodes.new("ShaderNodeEmission"); e.inputs["Color"].default_value = tcolor(float(d["scalar_temp_spot"])) + (1.0,)
e.inputs["Strength"].default_value = 1.6
o = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
spot.data.materials.append(em); spot.visible_shadow = False
bpy.context.view_layer.update()
spot.parent = pivot; spot.matrix_parent_inverse = pivot.matrix_world.inverted()
print(f"  spot patch at r = {np.hypot(cen[0], cen[1]):.3f} a, z = {cen[2]:.4f} a, radius {RP:.3f} a, T_spot {float(d['scalar_temp_spot']):.3g} K")
print("  built:", [o.name for o in scene.objects])
assert "MassStream" not in bpy.data.objects and "Spot" not in bpy.data.objects

# ---- world: dim uniform ambient (film is transparent; this only fills shadows)
world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
scene.world = world; world.use_nodes = True
for n in list(world.node_tree.nodes):
    world.node_tree.nodes.remove(n)
bg = world.node_tree.nodes.new("ShaderNodeBackground")
bg.inputs["Color"].default_value = (0.035, 0.035, 0.05, 1.0); bg.inputs["Strength"].default_value = 0.5
wo = world.node_tree.nodes.new("ShaderNodeOutputWorld")
world.node_tree.links.new(bg.outputs["Background"], wo.inputs["Surface"])

# ---- fixed camera + fixed sun
# View from 25 deg above the orbital plane (i_view = 65 deg), NOT from Earth (i = 89.2 deg, where the disc is a thin
# line and its temperature tint and the spot cannot be seen). Azimuth follows lcurve's earth(phase) exactly.
I_VIEW = 65.0
inc = math.radians(I_VIEW)
com = Vector((COM_X, 0.0, 0.0))
TGT = Vector((COM_X, 0.0, 0.0))                 # same q every night -> same target
INC_REF = math.radians(I_VIEW)                  # common sun direction for every night
camd = bpy.data.cameras.new("Cam"); cam = bpy.data.objects.new("Cam", camd)
scene.collection.objects.link(cam); scene.camera = cam
sund = bpy.data.lights.new("Sun", type="SUN"); sund.energy = 4.0; sund.angle = math.radians(2.0)
sun = bpy.data.objects.new("Sun", sund); scene.collection.objects.link(sun)
if VIEW == "edgeon":
    # Orthographic: we view the binary from effectively infinite distance, so no perspective
    # size change as the donor swings toward/away from us (the old edge-on render used a
    # 35-mm perspective camera at 3.5 a, which inflated the near-side donor by ~1.7x).
    RES = (900, 440)   # tall enough for the 25-deg-elevated view (donor swings 3.4 units below centre)
    cam.location = TGT + 40.0 * Vector((math.sin(inc), 0.0, math.cos(inc)))   # along this fit's earth(phase=0)
    cam.rotation_euler = (TGT - cam.location).to_track_quat("-Z", "Y").to_euler()
    camd.type = "ORTHO"; camd.ortho_scale = 20.0
    sun.location = TGT + 28.0 * Vector((math.sin(INC_REF), 0.0, math.cos(INC_REF))) + Vector((0, 0, 12.0))  # same for all epochs
else:
    RES = (1000, 1000)
    camd.type = "ORTHO"; camd.ortho_scale = 20.5
    cam.location = (COM_X, 0.0, 60.0); cam.rotation_euler = (0.0, 0.0, 0.0)   # +x right, +y up
    sun.location = Vector((18.0, -18.0, 40.0))              # same key light as old clay top-down
sun.rotation_euler = (TGT - sun.location).to_track_quat("-Z", "Y").to_euler()
camd.clip_end = 500

# ---- render settings
scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.seed = 0; scene.cycles.use_animated_seed = False
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 4; scene.cycles.diffuse_bounces = 1
scene.cycles.glossy_bounces = 2; scene.cycles.transmission_bounces = 2
scene.render.resolution_x, scene.render.resolution_y = RES
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"   # same look as before (AgX would wash colours)
scene.use_nodes = False
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.refresh_devices()
for dt in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = dt; break
    except TypeError:
        continue
for dv in prefs.devices:
    dv.use = True
scene.cycles.device = "GPU" if prefs.compute_device_type != "NONE" else "CPU"
# OptiX denoiser runs on the GPU (OIDN is CPU-bound and crawls when oreo's CPUs are busy)
scene.cycles.denoiser = "OPTIX" if prefs.compute_device_type == "OPTIX" else "OPENIMAGEDENOISE"
print(f"  device {scene.cycles.device} ({prefs.compute_device_type}), view={VIEW}, res={RES}, N={N}")

def px(world_pt):
    c = world_to_camera_view(scene, cam, world_pt)
    return [c.x * RES[0], (1.0 - c.y) * RES[1], c.z]

QA_MASKS = os.environ.get("QA_MASKS", "0") == "1"
if QA_MASKS:
    # Frame-QA pass: un-occluded silhouettes of the donor and of the disc (+rim) rendered ALONE
    # (Workbench, flat white on transparent), same camera / same rotation per frame.
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "FLAT"; scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (1, 1, 1)
    scene.display.render_aa = "OFF"
    GROUPS = {"donor": ["Donor"], "disc": ["Disc", "Edge"]}
    for g in GROUPS:
        os.makedirs(os.path.join(OUT, g), exist_ok=True)
for _nm in [x for x in os.environ.get("HIDE", "").split(",") if x]:   # diagnostics only: hide components
    bpy.data.objects[_nm].hide_render = True
if os.environ.get("K_ONLY"):
    K0 = int(os.environ["K_ONLY"]); K1 = K0 + 1
man_path = os.path.join(OUT, f"manifest_{K0:04d}_{K1:04d}.json")
rows = []
t_all = time.time()
for k in range(K0, K1):
    phase = PHASE0 + k / N
    pivot.rotation_euler = (0.0, 0.0, 2.0 * math.pi * phase)
    bpy.context.view_layer.update()
    mw = pivot.matrix_world @ pivot.children[0].matrix_parent_inverse   # body -> world
    donor_c = mw @ Vector((SCALE * 1.0, 0, 0)); acc_c = mw @ Vector((0, 0, 0))
    # sanity: the fixed camera direction seen in the body frame == lcurve earth(phase)
    e_body = (mw.inverted().to_3x3() @ (cam.location - TGT)).normalized()
    e_lc = Vector((math.sin(inc) * math.cos(2 * math.pi * phase), -math.sin(inc) * math.sin(2 * math.pi * phase), math.cos(inc)))
    err = (e_body - e_lc).length if VIEW == "edgeon" else 0.0
    t0 = time.time()
    if QA_MASKS:
        for g, names in GROUPS.items():
            for nm, *_ in COMPS:
                bpy.data.objects[nm].hide_render = nm not in names
            bpy.data.objects["SpotPatch"].hide_render = True
            scene.render.filepath = os.path.join(OUT, g, f"frame_{k:04d}.png")
            bpy.ops.render.render(write_still=True)
    else:
        scene.render.filepath = os.path.join(OUT, f"frame_{k:04d}.png")
        bpy.ops.render.render(write_still=True)
    dt_ = time.time() - t0
    rows.append(dict(k=k, phase=phase, rot_deg=math.degrees(2 * math.pi * phase), donor_px=px(donor_c),
                     accretor_px=px(acc_c), earth_dir_err=err, render_s=dt_))
    print(f"[{VIEW}] frame {k} phase {phase:.4f} {dt_:.1f}s earth_err={err:.2e}", flush=True)
json.dump(dict(i_view=I_VIEW, epoch=EPOCH, npz=NPZ, q=q, spot_center=cen.tolist(), spot_radius=RP, view=VIEW, N=N, phase0=PHASE0, res=RES, samples=SAMPLES, iangle=IANGLE,
               total_s=time.time() - t_all, frames=rows), open(man_path, "w"), indent=1)
print("done", man_path, f"{time.time() - t_all:.1f}s")
