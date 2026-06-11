"""
J1013 render: honest lcurve_gpu mesh + Kurzgesagt-style skin.

Reads j1013_lcurve_mesh.npz (per-face position, normal, area, flux from
lcurve_gpu) and builds Blender meshes with one small quad per lcurve
face. Per-face flux drives the emission INTENSITY (so gravity darkening,
irradiation, and the bright spot are visible in the render). Component
colors (donor cool-cyan, disc warm-gold, spot blue-white) come from
artistic choice on top.

Invocation:
    blender --background --python j1013_render_lcurve_kurz.py -- \
        <phase> <frame_idx> [out_dir]
"""

import bpy
import bmesh
import math
import os
import sys
import random
import numpy as np
from mathutils import Vector

random.seed(42)

CLAY_MODE = os.environ.get("CLAY_MODE", "0") == "1"

# --------------------------- args ---------------------------

argv = sys.argv
user_args = argv[argv.index("--") + 1:] if "--" in argv else []
PHASE = float(user_args[0]) if len(user_args) >= 1 else 0.25
FRAME_IDX = int(user_args[1]) if len(user_args) >= 2 else 0
OUT_DIR = user_args[2] if len(user_args) > 2 else "/home/echickle/projects/blender_astro/frames_lcurve_kurz"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, f"frame_{FRAME_IDX:04d}.png")

NPZ_FILE = "/home/echickle/projects/blender_astro/j1013_lcurve_mesh.npz"
SCALE = 8.0

print(f"\n=== lcurve_kurz phase={PHASE:.4f} frame={FRAME_IDX} ===")
data = np.load(NPZ_FILE, allow_pickle=True)
q       = float(data['scalar_q'])
IANGLE  = float(data['scalar_iangle'])
print(f"  q={q:.4f}  i={IANGLE:.2f}°")
print(f"  star1={int(data['star1_n'])}  star2={int(data['star2_n'])}  "
      f"disc={int(data['disc_n'])}  edge={int(data['edge_n'])}  spot={int(data.get('spot_n', 0))}")

# --------------------------- scene reset ---------------------------

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
for blk in (bpy.data.materials, bpy.data.curves, bpy.data.meshes):
    for x in list(blk):
        blk.remove(x)

# --------------------------- world: indigo gradient ---------------------------

world = bpy.data.worlds["World"]
world.use_nodes = True
wn = world.node_tree.nodes; wl = world.node_tree.links
for n in list(wn):
    wn.remove(n)
w_tc = wn.new("ShaderNodeTexCoord")
w_grad = wn.new("ShaderNodeTexGradient")
w_grad.gradient_type = 'SPHERICAL'
wl.new(w_tc.outputs["Generated"], w_grad.inputs["Vector"])
w_ramp = wn.new("ShaderNodeValToRGB")
w_ramp.color_ramp.interpolation = 'EASE'
w_ramp.color_ramp.elements[0].position = 0.0
w_ramp.color_ramp.elements[0].color = (0.003, 0.003, 0.018, 1)
w_ramp.color_ramp.elements[1].position = 1.0
w_ramp.color_ramp.elements[1].color = (0.035, 0.020, 0.090, 1)
wl.new(w_grad.outputs["Color"], w_ramp.inputs["Fac"])
w_bg = wn.new("ShaderNodeBackground")
w_bg.inputs["Strength"].default_value = 1.0
wl.new(w_ramp.outputs["Color"], w_bg.inputs["Color"])
w_out = wn.new("ShaderNodeOutputWorld")
wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

# --------------------------- mesh builder ---------------------------

def build_face_quads(name, posns, dirns, areas, brightness,
                      quad_inflate=1.7):
    """Build a Blender mesh: one small quad per lcurve face. quad_inflate
    makes the quads slightly larger than sqrt(area) so neighbours overlap
    and the surface reads as connected even though faces are separate."""
    n = posns.shape[0]
    if n == 0:
        return None
    posns = posns.astype(np.float64) * SCALE
    dirns = dirns.astype(np.float64)
    sides = np.sqrt(areas.astype(np.float64)) * SCALE * 0.5 * quad_inflate

    ref = np.where(np.abs(dirns[:, 2:3]) < 0.9,
                   np.array([[0.0, 0.0, 1.0]]),
                   np.array([[1.0, 0.0, 0.0]]))
    u = np.cross(dirns, ref)
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-30
    v = np.cross(dirns, u)
    u *= sides[:, None]
    v *= sides[:, None]
    c00 = posns + ( u + v)
    c01 = posns + ( u - v)
    c10 = posns + (-u - v)
    c11 = posns + (-u + v)

    mesh = bpy.data.meshes.new(name)
    verts = np.concatenate([c00, c01, c10, c11], axis=0)
    f_a = np.arange(n); f_b = n + np.arange(n)
    f_c = 2 * n + np.arange(n); f_d = 3 * n + np.arange(n)
    faces = np.stack([f_a, f_b, f_c, f_d], axis=1)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    # Per-face brightness as vertex-color attribute.
    bnorm = brightness.astype(np.float32).copy()
    bnorm = np.where(np.isfinite(bnorm), bnorm, 0.0)
    # Convert to per-unit-area surface brightness (more physical than
    # flux*area), then normalise relative to the 99th percentile so we
    # don't blow out from a few hot outliers.
    bnorm = bnorm / (areas.astype(np.float32) + 1e-30)
    p99 = float(np.nanpercentile(bnorm[bnorm > 0], 99.0)) if np.any(bnorm > 0) else 1.0
    if not np.isfinite(p99) or p99 <= 0:
        p99 = float(np.nanmax(bnorm)) or 1.0
    bnorm = np.clip(bnorm / max(p99, 1e-30), 0.0, 1.0).astype(np.float32)

    col = mesh.color_attributes.new(name="lcurve_bright",
                                     type='FLOAT_COLOR', domain='CORNER')
    loop_vals = np.empty((4 * n, 4), dtype=np.float32)
    loop_vals[:, 0:3] = bnorm.repeat(4)[:, None]
    loop_vals[:, 3] = 1.0
    col.data.foreach_set("color", loop_vals.ravel())
    return obj


def make_two_tone_emission(name, cool_color, hot_color, strength_scale):
    """Emission material whose color interpolates from `cool_color` (dim
    faces) to `hot_color` (bright faces) via the 'lcurve_bright' vertex
    attribute. Strength = scale * brightness (so hot faces are brighter)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nd = mat.node_tree.nodes; lk = mat.node_tree.links
    for n in list(nd):
        nd.remove(n)
    attr = nd.new("ShaderNodeVertexColor")
    attr.layer_name = "lcurve_bright"
    # Color ramp: cool at 0 → hot at 1
    ramp = nd.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = 'EASE'
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*cool_color, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (*hot_color, 1.0)
    lk.new(attr.outputs["Color"], ramp.inputs["Fac"])
    # Emission strength: scale * brightness
    strength_math = nd.new("ShaderNodeMath"); strength_math.operation = 'MULTIPLY'
    strength_math.inputs[1].default_value = strength_scale
    lk.new(attr.outputs["Color"], strength_math.inputs[0])
    em = nd.new("ShaderNodeEmission")
    lk.new(ramp.outputs["Color"], em.inputs["Color"])
    lk.new(strength_math.outputs[0], em.inputs["Strength"])
    out = nd.new("ShaderNodeOutputMaterial")
    lk.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


# --------------------------- build meshes ---------------------------

print("Building donor mesh ...")
donor = build_face_quads(
    "Donor", data["star2_posn"], data["star2_dirn"],
    data["star2_area"], data["star2_flux"], quad_inflate=1.55)
if donor:
    donor.data.materials.append(
        make_two_tone_emission("DonorMat",
                                cool_color=(0.05, 0.12, 0.50),  # deep blue (dim faces)
                                hot_color =(0.65, 0.92, 1.00),  # bright cyan (irradiated faces)
                                strength_scale=18.0))

print("Building accretor mesh ...")
acc = build_face_quads(
    "Accretor", data["star1_posn"], data["star1_dirn"],
    data["star1_area"], data["star1_flux"], quad_inflate=2.2)
if acc:
    acc.data.materials.append(
        make_two_tone_emission("AccretorMat",
                                cool_color=(0.4, 0.5, 0.7),
                                hot_color =(1.0, 1.0, 1.0),
                                strength_scale=14.0))

print("Building disc mesh ...")
disc = build_face_quads(
    "Disc", data["disc_posn"], data["disc_dirn"],
    data["disc_area"], data["disc_flux"], quad_inflate=1.6)
if disc:
    disc.data.materials.append(
        make_two_tone_emission("DiscMat",
                                cool_color=(0.50, 0.10, 0.05),  # crimson (cool outer)
                                hot_color =(1.00, 0.85, 0.45),  # gold (hot inner)
                                strength_scale=14.0))

print("Building disc edge mesh ...")
edge = build_face_quads(
    "Edge", data["edge_posn"], data["edge_dirn"],
    data["edge_area"], data["edge_flux"], quad_inflate=1.5)
if edge:
    edge.data.materials.append(
        make_two_tone_emission("EdgeMat",
                                cool_color=(0.45, 0.10, 0.05),
                                hot_color =(1.0, 0.55, 0.18),
                                strength_scale=10.0))

if 'spot_n' in data.files and int(data['spot_n']) > 0:
    print("Building bright spot mesh ...")
    sp_posn = data["spot_posn"]; sp_dirn = data["spot_dirn"]
    sp_area = data["spot_area"]; sp_flux = data["spot_flux"]
    if CLAY_MODE:
        # lcurve strings the "spot" along the whole gas-stream trajectory
        # with flux tapering to ~0. For the clay model keep only the compact
        # high-flux patch at the disc rim (the actual bright spot); drop the
        # faint tail that would otherwise show as a long stray line.
        f = sp_flux.astype(float)
        keep = f > 0.10 * f.max() if f.max() > 0 else np.ones(len(f), bool)
        sp_posn, sp_dirn = sp_posn[keep], sp_dirn[keep]
        sp_area, sp_flux = sp_area[keep], sp_flux[keep]
        print(f"  clay: compact spot = {int(keep.sum())}/{len(f)} faces")
    spot = build_face_quads(
        "Spot", sp_posn, sp_dirn, sp_area, sp_flux, quad_inflate=1.6)
    if spot:
        spot.data.materials.append(
            make_two_tone_emission("SpotMat",
                                    cool_color=(0.10, 0.30, 1.0),
                                    hot_color =(0.85, 0.95, 1.0),
                                    strength_scale=12.0))


# --------------------------- mass-transfer stream ---------------------------
# Restricted 3-body ballistic integration in the corotating frame, with the
# corrected synodic Roche potential. The L1 point and stream physics here
# match what lcurve uses internally to place the bright spot.

def _find_L1_correct(q, tol=1e-12):
    mu2 = q / (1 + q); mu1 = 1 - mu2
    def grad(x):
        return mu1/(x*x) - mu2/((1-x)**2) - (x - mu2)
    lo, hi = 0.01, 0.99
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if grad(mid) > 0: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def _stream_trajectory(q, L1_x, r_disk_outer, n_steps=4000, dt=0.0003):
    """Integrate ballistic stream from L1 in the corotating frame.
    Uses the same equations as lcurve_gpu/roche.py (Coriolis + Roche)."""
    mu2 = q / (1 + q); mu1 = 1 - mu2
    omega = 1.0
    def accel(x, y, vx, vy):
        r1 = math.sqrt(x*x + y*y); r2 = math.sqrt((x-1)**2 + y*y)
        if r1 < 1e-10 or r2 < 1e-10:
            return 0.0, 0.0
        ax = -mu1*x/r1**3 - mu2*(x-1)/r2**3 + (1+q)*x - q/(1+q)
        ay = -mu1*y/r1**3 - mu2*y/r2**3 + (1+q)*y
        ax += 2*omega*vy; ay -= 2*omega*vx
        return ax, ay
    x, y, vx, vy = L1_x - 0.001, 0.0, -0.05, 0.0
    pts = [(x, y)]
    for _ in range(n_steps):
        ax, ay = accel(x, y, vx, vy)
        vxh = vx + 0.5*dt*ax; vyh = vy + 0.5*dt*ay
        x += dt*vxh; y += dt*vyh
        ax2, ay2 = accel(x, y, vxh, vyh)
        vx = vxh + 0.5*dt*ax2; vy = vyh + 0.5*dt*ay2
        pts.append((x, y))
        r = math.sqrt(x*x + y*y)
        if r < r_disk_outer:  # impacts the disc
            break
        if r < 0.01: break
    return pts

if os.environ.get("NO_STREAM", "0") == "1":
    print("Skipping mass-transfer stream (NO_STREAM=1)")
else:
    print("Building mass-transfer stream ...")
    RDISC_OUT = float(data['scalar_rdisc_outer'])
    if RDISC_OUT < 0:
        RDISC_OUT = float(data['scalar_radius_spot'])
    L1 = _find_L1_correct(float(data['scalar_q']))
    stream_pts = _stream_trajectory(float(data['scalar_q']), L1, RDISC_OUT)
    print(f"  L1 = {L1:.4f} a, stream impacts disc at "
          f"({stream_pts[-1][0]:.3f}, {stream_pts[-1][1]:.3f})")

    # Build the stream as a glowing curve in Blender, with thin bevel.
    sample_step = max(1, len(stream_pts) // 100)
    sampled = stream_pts[::sample_step]
    stream_pts_world = [(sx * SCALE, sy * SCALE, 0, 1) for sx, sy in sampled]

    curve_data = bpy.data.curves.new("StreamCurve", type='CURVE')
    curve_data.dimensions = '3D'
    curve_data.bevel_depth = 0.01 * SCALE   # thin glowing tube
    curve_data.bevel_resolution = 4
    spline = curve_data.splines.new('NURBS')
    spline.points.add(len(stream_pts_world) - 1)
    for i, pt in enumerate(stream_pts_world):
        spline.points[i].co = pt
    spline.use_endpoint_u = True; spline.order_u = 4

    stream_obj = bpy.data.objects.new("MassStream", curve_data)
    bpy.context.collection.objects.link(stream_obj)

    # Stream material — warm glowing tube. Brightness tapers along the curve
    # (cooler at L1, hotter at impact) via vertex-based gradient... for now,
    # just a constant emission.
    stream_mat = bpy.data.materials.new(name="StreamMat")
    stream_mat.use_nodes = True
    for n in list(stream_mat.node_tree.nodes):
        stream_mat.node_tree.nodes.remove(n)
    em = stream_mat.node_tree.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.85, 0.45, 1.0)
    em.inputs["Strength"].default_value = 18.0
    out_n = stream_mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    stream_mat.node_tree.links.new(em.outputs["Emission"], out_n.inputs["Surface"])
    stream_obj.data.materials.append(stream_mat)

# --------------------------- camera ---------------------------

incl_rad = math.radians(IANGLE)
cam_dist = 28.0
cam_elev = math.pi / 2 - incl_rad   # honest inclination (near edge-on)
cam_azimuth = 2 * math.pi * PHASE

cam_x = cam_dist * math.cos(cam_elev) * math.cos(cam_azimuth)
cam_y = cam_dist * math.cos(cam_elev) * math.sin(cam_azimuth)
cam_z = cam_dist * math.sin(cam_elev)
com_x = SCALE * q / (1 + q)

bpy.ops.object.camera_add(location=(cam_x, cam_y, cam_z))
cam = bpy.context.active_object
direction = Vector((com_x, 0, 0)) - cam.location
cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
cam.data.lens = 35
bpy.context.scene.camera = cam

# TOPDOWN: override to an orthographic bird's-eye camera looking straight
# down the orbital z-axis, centred on the centre of mass. The geometry is
# static in the corotating frame, so phase plays no role here — the driver
# overlays a rotating line-of-sight to convey orbital phase.
if os.environ.get("TOPDOWN", "0") == "1":
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = float(os.environ.get("TOPDOWN_SCALE", "26.0"))
    cam.location = (com_x, 0.0, 60.0)
    # Roll the camera about the view axis by the phase angle when SPIN mode
    # is on: the binary then appears to orbit under a FIXED line of sight.
    # (Geometry is static in the corotating frame, so a camera roll is an
    # exact stand-in for the binary rotating.) Default roll=0 = sweep mode.
    roll = 2.0 * math.pi * PHASE if os.environ.get("TOPDOWN_SPIN", "0") == "1" else 0.0
    cam.rotation_euler = (0.0, 0.0, roll)   # look down -Z, +X right, +Y up
    print(f"  TOPDOWN ortho camera (scale={cam.data.ortho_scale}, "
          f"centre x={com_x:.3f}, roll={math.degrees(roll):.1f}deg)")

# --------------------------- sparse glow-y stars ---------------------------
# Parented to the camera so the sky doesn't rotate.

print("Building stars ...")
random.seed(42)
N_BG_STARS = 50
star_types = [
    (2800, (1.0, 0.45, 0.20)), (3800, (1.0, 0.65, 0.35)),
    (5000, (1.0, 0.85, 0.60)), (6500, (1.0, 0.95, 0.85)),
    (9500, (0.85, 0.92, 1.0)), (14000, (0.70, 0.80, 1.0)),
    (25000, (0.55, 0.70, 1.0)),
]
weights = [22, 22, 22, 15, 10, 6, 3]
from mathutils import Matrix
for i in range(N_BG_STARS):
    theta = random.uniform(0, 2 * math.pi)
    phi   = math.acos(random.uniform(-1, 1))
    r     = random.uniform(70, 140)
    base  = random.uniform(0.04, 0.22)
    spike = random.random() ** 4 * 0.5
    size  = base + spike
    brightness = 4.0 + size * 80.0 + random.random() * 4.0
    idx = random.choices(range(len(star_types)), weights=weights, k=1)[0]
    _, color = star_types[idx]
    jitter = 0.08
    color = tuple(max(0, min(1, c + random.uniform(-jitter, jitter))) for c in color)
    lx = r * math.sin(phi) * math.cos(theta)
    ly = r * math.sin(phi) * math.sin(theta)
    lz = r * math.cos(phi)
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=size, location=(0, 0, 0), segments=8, ring_count=6)
    s = bpy.context.active_object
    s.name = f"BgStar_{i}"
    s.parent = cam
    s.matrix_parent_inverse = Matrix()
    s.location = (lx, ly, lz)
    m = bpy.data.materials.new(name=f"BgStarMat_{i}")
    m.use_nodes = True
    for n in list(m.node_tree.nodes):
        m.node_tree.nodes.remove(n)
    em = m.node_tree.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = brightness
    out = m.node_tree.nodes.new("ShaderNodeOutputMaterial")
    m.node_tree.links.new(em.outputs["Emission"], out.inputs["Surface"])
    s.data.materials.append(m)

# --------------------------- render settings ---------------------------

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 96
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

# Bloom (Kurzgesagt-style coloured halo)
scene.use_nodes = True
comp_tree = bpy.data.node_groups.new(f"Comp_{FRAME_IDX}", "CompositorNodeTree")
scene.compositing_node_group = comp_tree
cn = comp_tree.nodes; cl = comp_tree.links
rl = cn.new("CompositorNodeRLayers")
glare = cn.new("CompositorNodeGlare")
glare.inputs["Type"].default_value = "Fog Glow"
glare.inputs["Quality"].default_value = "High"
glare.inputs["Threshold"].default_value = 0.9
glare.inputs["Size"].default_value = 0.85
glare.inputs["Strength"].default_value = 1.2
go = cn.new("NodeGroupOutput")
comp_tree.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')
cl.new(rl.outputs["Image"], glare.inputs["Image"])
cl.new(glare.outputs["Image"], go.inputs["Image"])

# ---------------------------------------------------------------
# CLAY_MODE: strip the artistic skin and re-light the SAME lcurve
# mesh with matte Principled BSDF materials under a single sun lamp.
# No emission, no bloom, no decorative stars — just the honest
# geometry that produces the light curve, shown as a clay model.
# ---------------------------------------------------------------
if os.environ.get("CLAY_MODE", "0") == "1":
    print("\n=== CLAY_MODE ===")

    # Remove decorative background stars. The "Spot" mesh is kept (it was
    # trimmed to its compact high-flux patch at the disc rim above) and given
    # a distinct, NON-luminous matte colour so the hot spot reads as its own
    # component rather than glowing emission.
    for name in list(bpy.data.objects.keys()):
        if name.startswith("BgStar_"):
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

    # Matte color per component (rough Principled BSDF, no emission).
    clay_colors = {
        "Donor":      (0.40, 0.62, 0.95, 1.0),   # cool blue
        "Accretor":   (0.93, 0.93, 0.96, 1.0),   # near-white
        "Disc":       (0.92, 0.55, 0.28, 1.0),   # warm orange
        "Edge":       (0.85, 0.45, 0.22, 1.0),   # deeper orange
        "Spot":       (0.90, 0.30, 0.78, 1.0),   # magenta — hot spot
        "MassStream": (0.95, 0.85, 0.45, 1.0),   # warm yellow
    }

    def _make_clay(nm, col):
        m = bpy.data.materials.new(nm + "_Clay")
        m.use_nodes = True
        for n in list(m.node_tree.nodes):
            m.node_tree.nodes.remove(n)
        bsdf = m.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = col
        bsdf.inputs["Roughness"].default_value = 0.6
        o = m.node_tree.nodes.new("ShaderNodeOutputMaterial")
        m.node_tree.links.new(bsdf.outputs["BSDF"], o.inputs["Surface"])
        return m

    for nm, col in clay_colors.items():
        if nm in bpy.data.objects:
            ob = bpy.data.objects[nm]
            if hasattr(ob.data, "materials"):
                ob.data.materials.clear()
                ob.data.materials.append(_make_clay(nm, col))

    # Flatten the world to a uniform dim background.
    if scene.world and scene.world.use_nodes:
        for n in list(scene.world.node_tree.nodes):
            scene.world.node_tree.nodes.remove(n)
        cbg = scene.world.node_tree.nodes.new("ShaderNodeBackground")
        cbg.inputs["Color"].default_value = (0.035, 0.035, 0.05, 1.0)
        cbg.inputs["Strength"].default_value = 0.5
        cwo = scene.world.node_tree.nodes.new("ShaderNodeOutputWorld")
        scene.world.node_tree.links.new(cbg.outputs["Background"],
                                        cwo.inputs["Surface"])

    # Single sun key-light placed above the current camera so the
    # observer-facing side of the geometry is always lit, pointing at
    # the binary's centre of mass.
    bpy.ops.object.light_add(type='SUN')
    sun = bpy.context.active_object
    sun.data.energy = 4.0
    sun.data.angle = math.radians(2.0)
    if os.environ.get("TOPDOWN", "0") == "1":
        # Fixed key-light (phase-independent) so lighting stays stable while
        # the binary spins under the bird's-eye camera.
        sun.location = Vector((18.0, -18.0, 40.0))
    else:
        sun.location = Vector((cam_x, cam_y, cam_z)) + Vector((0, 0, 12.0))
    sun_dir = Vector((com_x, 0, 0)) - sun.location
    sun.rotation_euler = sun_dir.to_track_quat('-Z', 'Y').to_euler()

    # Kill the bloom compositor — clay mode shows raw shaded geometry.
    scene.use_nodes = False
    print("  matte materials + sun lamp, bloom disabled")

print("\nRendering ...")
bpy.ops.render.render(write_still=True)
print(f"Saved {OUT_PATH}")
