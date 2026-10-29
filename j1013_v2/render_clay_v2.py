"""
J1013 clay render v2 — one Blender process renders a full uniform-phase orbit.

Differences from ../j1013_render_lcurve_kurz.py (CLAY_MODE):
  * NO mass-transfer stream rod. The old renders drew a ballistic L1->disc
    NURBS tube ("MassStream"); it is not part of the lcurve model (lcurve has
    no stream component, so it contributed zero model flux) and is dropped.
  * The camera and sun are FIXED; the binary itself rotates about its centre
    of mass by +2*pi*phase about +z. This is exactly the lcurve observer
    convention earth(phase) = (sin i cos 2pi phase, -sin i sin 2pi phase, cos i)
    expressed in the corotating frame (the old edge-on driver orbited the
    camera at +2pi*phase, i.e. the mirror image of the lcurve convention).
  * Uniform phases phase_k = PHASE0 + k/N, k = 0..N-1 (seamless loop).
  * Transparent film (composited onto a constant near-black later), OIDN
    denoising, fixed seed -> no background noise / exposure flicker.
  * Edge-on camera is orthographic (true view from Earth; no perspective inflation).
  * QA_MASKS=1: instead renders un-occluded donor / disc silhouettes (Workbench) for frame QA.
  * Writes a manifest.json with each frame's phase and the projected pixel
    position of the donor and accretor centres (for frame QA).

Kept exactly as in the fit: donor Roche lobe, accretor, disc, disc rim.
NOT drawn: the stream rod and the lcurve bright spot (render only; the light curve is the full model).

Usage:
  /snap/bin/blender -b -P render_clay_v2.py -- <view: edgeon|topdown> <N> <out_dir> [samples] [k0 k1]
"""
import bpy, math, os, sys, json, time
import numpy as np
from mathutils import Vector, Matrix
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
VIEW = argv[0] if len(argv) > 0 else "edgeon"
N = int(argv[1]) if len(argv) > 1 else 100
OUT = argv[2] if len(argv) > 2 else f"/home/echickle/projects/blender_astro/j1013_v2/frames_{VIEW}"
SAMPLES = int(argv[3]) if len(argv) > 3 else 128
K0 = int(argv[4]) if len(argv) > 4 else 0
K1 = int(argv[5]) if len(argv) > 5 else N
PHASE0 = 0.0
os.makedirs(OUT, exist_ok=True)

NPZ = "/home/echickle/projects/blender_astro/j1013_lcurve_mesh.npz"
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

# Same component colours / quad inflation as the earlier clay renders.
COMPS = [  # (object name, npz key, inflate, colour, pass index)
    ("Donor",    "star2", 1.55, (0.40, 0.62, 0.95, 1.0), 1),
    ("Accretor", "star1", 2.2,  (0.93, 0.93, 0.96, 1.0), 2),
    ("Disc",     "disc",  1.6,  (0.92, 0.55, 0.28, 1.0), 3),
    ("Edge",     "edge",  1.5,  (0.85, 0.45, 0.22, 1.0), 3),
]
# The lcurve bright spot is NOT drawn (Emma, 2026-10-29: the magenta stick at the disc rim read as a
# stream "rod"). Render only: the light curve shown is still the full lcurve model including the spot
# (5.2% of the model flux on average, 14.6% at most).
pivot = bpy.data.objects.new("Pivot", None)
scene.collection.objects.link(pivot)
pivot.location = (COM_X, 0.0, 0.0)
bpy.context.view_layer.update()
for nm, key, infl, col, pidx in COMPS:
    p, dn, a = d[f"{key}_posn"], d[f"{key}_dirn"], d[f"{key}_area"]
    if key == "spot":
        f = d["spot_flux"].astype(float)
        keep = f > 0.10 * f.max()
        p, dn, a = p[keep], dn[keep], a[keep]
        print(f"  spot: compact patch {int(keep.sum())}/{len(f)} faces")
    ob = build_face_quads(nm, p, dn, a, infl)
    ob.data.materials.append(clay(nm, col))
    ob.pass_index = pidx
    if nm == "Spot":
        # the spot is a thin emitting patch in lcurve, not a solid body: don't let it cast a clay
        # shadow onto the donor (it showed as a faint grey rectangle on the donor's face)
        ob.visible_shadow = False
    ob.parent = pivot
    ob.matrix_parent_inverse = pivot.matrix_world.inverted()
print("  built:", [o.name for o in scene.objects])
assert "MassStream" not in bpy.data.objects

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
inc = math.radians(IANGLE)
com = Vector((COM_X, 0.0, 0.0))
camd = bpy.data.cameras.new("Cam"); cam = bpy.data.objects.new("Cam", camd)
scene.collection.objects.link(cam); scene.camera = cam
sund = bpy.data.lights.new("Sun", type="SUN"); sund.energy = 4.0; sund.angle = math.radians(2.0)
sun = bpy.data.objects.new("Sun", sund); scene.collection.objects.link(sun)
if VIEW == "edgeon":
    # Orthographic: we view the binary from effectively infinite distance, so no perspective
    # size change as the donor swings toward/away from us (the old edge-on render used a
    # 35-mm perspective camera at 3.5 a, which inflated the near-side donor by ~1.7x).
    RES = (1800, 600)
    cam.location = com + 40.0 * Vector((math.sin(inc), 0.0, math.cos(inc)))   # along earth(phase=0)
    cam.rotation_euler = (com - cam.location).to_track_quat("-Z", "Y").to_euler()
    camd.type = "ORTHO"; camd.ortho_scale = 20.0
    sun.location = com + 28.0 * Vector((math.sin(inc), 0.0, math.cos(inc))) + Vector((0, 0, 12.0))  # same key-light direction as old clay edge-on
else:
    RES = (1000, 1000)
    camd.type = "ORTHO"; camd.ortho_scale = 20.5
    cam.location = (COM_X, 0.0, 60.0); cam.rotation_euler = (0.0, 0.0, 0.0)   # +x right, +y up
    sun.location = Vector((18.0, -18.0, 40.0))              # same key light as old clay top-down
sun.rotation_euler = (com - sun.location).to_track_quat("-Z", "Y").to_euler()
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
    e_body = (mw.inverted().to_3x3() @ (cam.location - com)).normalized()
    e_lc = Vector((math.sin(inc) * math.cos(2 * math.pi * phase), -math.sin(inc) * math.sin(2 * math.pi * phase), math.cos(inc)))
    err = (e_body - e_lc).length if VIEW == "edgeon" else 0.0
    t0 = time.time()
    if QA_MASKS:
        for g, names in GROUPS.items():
            for nm, *_ in COMPS:
                bpy.data.objects[nm].hide_render = nm not in names
            scene.render.filepath = os.path.join(OUT, g, f"frame_{k:04d}.png")
            bpy.ops.render.render(write_still=True)
    else:
        scene.render.filepath = os.path.join(OUT, f"frame_{k:04d}.png")
        bpy.ops.render.render(write_still=True)
    dt_ = time.time() - t0
    rows.append(dict(k=k, phase=phase, rot_deg=math.degrees(2 * math.pi * phase), donor_px=px(donor_c),
                     accretor_px=px(acc_c), earth_dir_err=err, render_s=dt_))
    print(f"[{VIEW}] frame {k} phase {phase:.4f} {dt_:.1f}s earth_err={err:.2e}", flush=True)
json.dump(dict(view=VIEW, N=N, phase0=PHASE0, res=RES, samples=SAMPLES, iangle=IANGLE,
               total_s=time.time() - t_all, frames=rows), open(man_path, "w"), indent=1)
print("done", man_path, f"{time.time() - t_all:.1f}s")
