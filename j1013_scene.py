"""
ATLAS J1013-4516: 8.56-minute eclipsing AM CVn binary visualization.
Accreting WD (~0.87 Msun) + He WD donor (~0.10 Msun), i~85 deg.
Run with: blender --background --python j1013_scene.py
"""

import bpy
import bmesh
import math
import random

random.seed(42)

OUT_PATH = "/home/echickle/projects/blender_astro/j1013_render.png"

# ---------------------------------------------------------------------------
# Physical parameters (visualization-scaled, not to literal WD radii)
# ---------------------------------------------------------------------------
SEPARATION = 6.0          # orbital separation (Blender units)
Q = 0.115                 # mass ratio m_donor / m_accretor
M1 = 0.87                 # accretor mass (solar)
M2 = 0.10                 # donor mass (solar)

# Visualization radii (exaggerated so WDs are visible)
R_ACCRETOR = 0.35
R_DONOR = 0.55            # donor is lower mass but Roche-lobe filling → larger
R_DISK_INNER = 0.5
R_DISK_OUTER = 2.2

# Positions: accretor at origin, donor along +X
POS_ACCRETOR = (0, 0, 0)
POS_DONOR = (SEPARATION, 0, 0)

INCLINATION = 85.0        # degrees — nearly edge-on

# ---------------------------------------------------------------------------
# 1. Clear scene
# ---------------------------------------------------------------------------
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
for mat in bpy.data.materials:
    bpy.data.materials.remove(mat)
for c in bpy.data.curves:
    bpy.data.curves.remove(c)
for m in bpy.data.meshes:
    bpy.data.meshes.remove(m)

# ---------------------------------------------------------------------------
# 2. Black background
# ---------------------------------------------------------------------------
world = bpy.data.worlds["World"]
world.use_nodes = True
bg_node = world.node_tree.nodes["Background"]
bg_node.inputs["Color"].default_value = (0, 0, 0, 1)
bg_node.inputs["Strength"].default_value = 0.0

# ---------------------------------------------------------------------------
# Helper: create emission material
# ---------------------------------------------------------------------------
def make_emission_mat(name, color, strength):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    em = nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = strength
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat

# ---------------------------------------------------------------------------
# 3. Accreting white dwarf (hot, blue-white)
# ---------------------------------------------------------------------------
bpy.ops.mesh.primitive_uv_sphere_add(radius=R_ACCRETOR, location=POS_ACCRETOR,
                                      segments=64, ring_count=32)
accretor = bpy.context.active_object
accretor.name = "Accretor"

acc_mat = bpy.data.materials.new(name="AccretorMat")
acc_mat.use_nodes = True
an = acc_mat.node_tree.nodes
al = acc_mat.node_tree.links
an.clear()

# Limb-darkened blue-white emission
lw = an.new("ShaderNodeLayerWeight")
lw.inputs["Blend"].default_value = 0.3

ramp = an.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.0
ramp.color_ramp.elements[0].color = (0.85, 0.92, 1.0, 1.0)   # blue-white center
ramp.color_ramp.elements[1].position = 1.0
ramp.color_ramp.elements[1].color = (0.4, 0.55, 0.9, 1.0)    # bluer at limb
al.new(lw.outputs["Facing"], ramp.inputs["Fac"])

em = an.new("ShaderNodeEmission")
em.inputs["Strength"].default_value = 15.0
al.new(ramp.outputs["Color"], em.inputs["Color"])

out = an.new("ShaderNodeOutputMaterial")
al.new(em.outputs["Emission"], out.inputs["Surface"])
accretor.data.materials.append(acc_mat)

# ---------------------------------------------------------------------------
# 4. He WD donor (cooler, slightly elongated toward L1)
# ---------------------------------------------------------------------------
bpy.ops.mesh.primitive_uv_sphere_add(radius=R_DONOR, location=POS_DONOR,
                                      segments=48, ring_count=24)
donor = bpy.context.active_object
donor.name = "Donor"

# Elongate toward accretor (Roche-lobe distortion)
donor.scale = (1.3, 0.9, 0.85)
bpy.ops.object.transform_apply(scale=True)

donor_mat = bpy.data.materials.new(name="DonorMat")
donor_mat.use_nodes = True
dn = donor_mat.node_tree.nodes
dl = donor_mat.node_tree.links
dn.clear()

# Cooler reddish-white with limb darkening
dlw = dn.new("ShaderNodeLayerWeight")
dlw.inputs["Blend"].default_value = 0.4

dramp = dn.new("ShaderNodeValToRGB")
dramp.color_ramp.elements[0].position = 0.0
dramp.color_ramp.elements[0].color = (1.0, 0.85, 0.7, 1.0)   # warm white center
dramp.color_ramp.elements[1].position = 1.0
dramp.color_ramp.elements[1].color = (0.9, 0.5, 0.3, 1.0)    # orange-red limb
dl.new(dlw.outputs["Facing"], dramp.inputs["Fac"])

# Limb darkening strength
limb = dn.new("ShaderNodeValToRGB")
limb.color_ramp.elements[0].position = 0.0
limb.color_ramp.elements[0].color = (0.1, 0.1, 0.1, 1.0)
limb.color_ramp.elements[1].position = 0.5
limb.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
dl.new(dlw.outputs["Facing"], limb.inputs["Fac"])

mult = dn.new("ShaderNodeMix")
mult.data_type = 'RGBA'
mult.blend_type = 'MULTIPLY'
mult.inputs["Factor"].default_value = 1.0
dl.new(dramp.outputs["Color"], mult.inputs[6])
dl.new(limb.outputs["Color"], mult.inputs[7])

dem = dn.new("ShaderNodeEmission")
dem.inputs["Strength"].default_value = 4.0
dl.new(mult.outputs[2], dem.inputs["Color"])

dout = dn.new("ShaderNodeOutputMaterial")
dl.new(dem.outputs["Emission"], dout.inputs["Surface"])
donor.data.materials.append(donor_mat)

# ---------------------------------------------------------------------------
# 5. Accretion disk (flattened torus around accretor)
# ---------------------------------------------------------------------------
# Create annular disk mesh
mesh = bpy.data.meshes.new("DiskMesh")
bm = bmesh.new()

DISK_SEGMENTS = 128
DISK_RADIAL = 20
DISK_THICKNESS = 0.06

for i in range(DISK_SEGMENTS):
    angle = 2 * math.pi * i / DISK_SEGMENTS
    for j in range(DISK_RADIAL + 1):
        frac = j / DISK_RADIAL
        r = R_DISK_INNER + frac * (R_DISK_OUTER - R_DISK_INNER)
        # Flare: disk gets slightly thicker at outer edge
        z_amp = DISK_THICKNESS * (0.3 + 0.7 * frac)
        x = r * math.cos(angle)
        y = r * math.sin(angle)
        bm.verts.new((x, y, z_amp * 0.5))

bm.verts.ensure_lookup_table()

# Create faces
for i in range(DISK_SEGMENTS):
    i_next = (i + 1) % DISK_SEGMENTS
    for j in range(DISK_RADIAL):
        v1 = i * (DISK_RADIAL + 1) + j
        v2 = i * (DISK_RADIAL + 1) + j + 1
        v3 = i_next * (DISK_RADIAL + 1) + j + 1
        v4 = i_next * (DISK_RADIAL + 1) + j
        bm.faces.new([bm.verts[v1], bm.verts[v2], bm.verts[v3], bm.verts[v4]])

# Mirror for bottom surface
for i in range(DISK_SEGMENTS):
    for j in range(DISK_RADIAL + 1):
        frac = j / DISK_RADIAL
        r = R_DISK_INNER + frac * (R_DISK_OUTER - R_DISK_INNER)
        z_amp = DISK_THICKNESS * (0.3 + 0.7 * frac)
        angle = 2 * math.pi * i / DISK_SEGMENTS
        x = r * math.cos(angle)
        y = r * math.sin(angle)
        bm.verts.new((x, y, -z_amp * 0.5))

bm.verts.ensure_lookup_table()

offset = DISK_SEGMENTS * (DISK_RADIAL + 1)
for i in range(DISK_SEGMENTS):
    i_next = (i + 1) % DISK_SEGMENTS
    for j in range(DISK_RADIAL):
        v1 = offset + i * (DISK_RADIAL + 1) + j
        v2 = offset + i * (DISK_RADIAL + 1) + j + 1
        v3 = offset + i_next * (DISK_RADIAL + 1) + j + 1
        v4 = offset + i_next * (DISK_RADIAL + 1) + j
        bm.faces.new([bm.verts[v4], bm.verts[v3], bm.verts[v2], bm.verts[v1]])

bm.to_mesh(mesh)
bm.free()

disk = bpy.data.objects.new("AccretionDisk", mesh)
bpy.context.collection.objects.link(disk)
disk.location = POS_ACCRETOR

# Disk material: hot blue-white inner → cooler orange outer, gradient by radius
disk_mat = bpy.data.materials.new(name="DiskMat")
disk_mat.use_nodes = True
dkn = disk_mat.node_tree.nodes
dkl = disk_mat.node_tree.links
dkn.clear()

# Use object-space coordinates to get radial distance
tc = dkn.new("ShaderNodeTexCoord")
sep = dkn.new("ShaderNodeSeparateXYZ")
dkl.new(tc.outputs["Object"], sep.inputs["Vector"])

# sqrt(x^2 + y^2) for radial distance
pow_x = dkn.new("ShaderNodeMath")
pow_x.operation = 'POWER'
pow_x.inputs[1].default_value = 2.0
dkl.new(sep.outputs["X"], pow_x.inputs[0])

pow_y = dkn.new("ShaderNodeMath")
pow_y.operation = 'POWER'
pow_y.inputs[1].default_value = 2.0
dkl.new(sep.outputs["Y"], pow_y.inputs[0])

add_xy = dkn.new("ShaderNodeMath")
add_xy.operation = 'ADD'
dkl.new(pow_x.outputs[0], add_xy.inputs[0])
dkl.new(pow_y.outputs[0], add_xy.inputs[1])

sqrt_r = dkn.new("ShaderNodeMath")
sqrt_r.operation = 'POWER'
sqrt_r.inputs[1].default_value = 0.5
dkl.new(add_xy.outputs[0], sqrt_r.inputs[0])

# Map radius to 0-1 range
map_range = dkn.new("ShaderNodeMapRange")
map_range.inputs["From Min"].default_value = R_DISK_INNER
map_range.inputs["From Max"].default_value = R_DISK_OUTER
dkl.new(sqrt_r.outputs[0], map_range.inputs["Value"])

# Color ramp: hot inner → cool outer
disk_color = dkn.new("ShaderNodeValToRGB")
disk_color.color_ramp.elements[0].position = 0.0
disk_color.color_ramp.elements[0].color = (0.8, 0.9, 1.0, 1.0)   # blue-white (hot inner)
el_mid = disk_color.color_ramp.elements.new(0.4)
el_mid.color = (1.0, 0.8, 0.4, 1.0)                               # yellow-white
disk_color.color_ramp.elements[1].position = 1.0
disk_color.color_ramp.elements[1].color = (0.8, 0.25, 0.05, 1.0)  # deep orange-red (cool outer)
dkl.new(map_range.outputs["Result"], disk_color.inputs["Fac"])

# Emission strength also varies: brighter inner, dimmer outer
str_ramp = dkn.new("ShaderNodeValToRGB")
str_ramp.color_ramp.elements[0].position = 0.0
str_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)     # bright inner
str_ramp.color_ramp.elements[1].position = 1.0
str_ramp.color_ramp.elements[1].color = (0.15, 0.15, 0.15, 1.0)  # dim outer
dkl.new(map_range.outputs["Result"], str_ramp.inputs["Fac"])

# Combine color and brightness
disk_mult = dkn.new("ShaderNodeMix")
disk_mult.data_type = 'RGBA'
disk_mult.blend_type = 'MULTIPLY'
disk_mult.inputs["Factor"].default_value = 1.0
dkl.new(disk_color.outputs["Color"], disk_mult.inputs[6])
dkl.new(str_ramp.outputs["Color"], disk_mult.inputs[7])

disk_em = dkn.new("ShaderNodeEmission")
disk_em.inputs["Strength"].default_value = 20.0
dkl.new(disk_mult.outputs[2], disk_em.inputs["Color"])

disk_out = dkn.new("ShaderNodeOutputMaterial")
dkl.new(disk_em.outputs["Emission"], disk_out.inputs["Surface"])

disk.data.materials.append(disk_mat)

# ---------------------------------------------------------------------------
# 6. Mass-transfer stream (Bezier curve from donor L1 → disk edge)
# ---------------------------------------------------------------------------
curve_data = bpy.data.curves.new("StreamCurve", type='CURVE')
curve_data.dimensions = '3D'
curve_data.bevel_depth = 0.06
curve_data.bevel_resolution = 6

spline = curve_data.splines.new('BEZIER')
# 4 control points: L1 on donor → ballistic arc → impact on disk
spline.bezier_points.add(3)  # total 4 points

# L1 point (near donor, toward accretor)
L1_x = SEPARATION - R_DONOR * 1.3
pts = spline.bezier_points

pts[0].co = (L1_x, 0, 0)
pts[0].handle_left = (L1_x + 0.3, -0.5, 0)
pts[0].handle_right = (L1_x - 0.5, 0.5, 0)

# Stream arcs due to Coriolis — curves in the direction of orbital motion
pts[1].co = (SEPARATION * 0.5, 1.2, 0.02)
pts[1].handle_left = (SEPARATION * 0.65, 0.6, 0.01)
pts[1].handle_right = (SEPARATION * 0.35, 1.5, 0.02)

pts[2].co = (1.0, 1.8, 0.01)
pts[2].handle_left = (1.8, 1.9, 0.02)
pts[2].handle_right = (0.3, 1.5, 0.0)

# Impact point on disk (bright spot)
pts[3].co = (R_DISK_OUTER * 0.7, R_DISK_OUTER * 0.7, 0)
pts[3].handle_left = (0.0, 1.2, 0)
pts[3].handle_right = (R_DISK_OUTER * 0.8, R_DISK_OUTER * 0.5, 0)

stream_obj = bpy.data.objects.new("MassStream", curve_data)
bpy.context.collection.objects.link(stream_obj)

# Stream material: glowing, hot
stream_mat = make_emission_mat("StreamMat", (1.0, 0.7, 0.3, 1.0), 10.0)
stream_obj.data.materials.append(stream_mat)

# ---------------------------------------------------------------------------
# 7. Hot spot at disk impact point
# ---------------------------------------------------------------------------
hotspot_pos = (R_DISK_OUTER * 0.7, R_DISK_OUTER * 0.7, 0)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.15, location=hotspot_pos,
                                      segments=16, ring_count=8)
hotspot = bpy.context.active_object
hotspot.name = "HotSpot"
hotspot.scale = (1.0, 1.0, 0.4)  # flatten
bpy.ops.object.transform_apply(scale=True)
hs_mat = make_emission_mat("HotSpotMat", (0.9, 0.95, 1.0, 1.0), 30.0)
hotspot.data.materials.append(hs_mat)

# ---------------------------------------------------------------------------
# 8. Background starfield
# ---------------------------------------------------------------------------
for i in range(120):
    theta = random.uniform(0, 2 * math.pi)
    phi = random.uniform(0, math.pi)
    r = random.uniform(30, 50)
    x = r * math.sin(phi) * math.cos(theta)
    y = r * math.sin(phi) * math.sin(theta)
    z = r * math.cos(phi)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=random.uniform(0.03, 0.08),
                                          location=(x, y, z), segments=8, ring_count=6)
    bpy.context.active_object.name = f"BgStar_{i}"

bg_mat = make_emission_mat("BgStarMat", (0.9, 0.9, 1.0, 1.0), 4.0)
for obj in bpy.data.objects:
    if obj.name.startswith("BgStar_"):
        obj.data.materials.append(bg_mat)

# ---------------------------------------------------------------------------
# 9. Camera — nearly edge-on (i ~ 85 deg)
# ---------------------------------------------------------------------------
# Place camera to see the system nearly edge-on
# System is in the XY plane, so edge-on means camera near Z=0
cam_dist = 18.0
cam_elev = math.radians(90 - INCLINATION)  # 5 degrees above midplane
cam_azimuth = math.radians(-60)  # viewing angle to see stream nicely

cam_x = cam_dist * math.cos(cam_elev) * math.cos(cam_azimuth)
cam_y = cam_dist * math.cos(cam_elev) * math.sin(cam_azimuth)
cam_z = cam_dist * math.sin(cam_elev)

# Point camera at system center of mass
com_x = SEPARATION * M2 / (M1 + M2)
cam_target = (com_x, 0, 0)

bpy.ops.object.camera_add(location=(cam_x, cam_y, cam_z))
cam = bpy.context.active_object
cam.name = "Camera"

from mathutils import Vector
direction = Vector(cam_target) - cam.location
rot_quat = direction.to_track_quat('-Z', 'Y')
cam.rotation_euler = rot_quat.to_euler()
cam.data.lens = 50

bpy.context.scene.camera = cam

# ---------------------------------------------------------------------------
# 10. Lighting — point light at accretor to illuminate donor
# ---------------------------------------------------------------------------
bpy.ops.object.light_add(type='POINT', location=POS_ACCRETOR)
light = bpy.context.active_object
light.name = "AccretorLight"
light.data.energy = 500
light.data.color = (0.8, 0.85, 1.0)

# Softer fill from disk region
bpy.ops.object.light_add(type='POINT', location=(0, 0, 2))
fill = bpy.context.active_object
fill.name = "FillLight"
fill.data.energy = 100
fill.data.color = (1.0, 0.8, 0.6)

# ---------------------------------------------------------------------------
# 11. Render settings
# ---------------------------------------------------------------------------
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 256
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.render.filepath = OUT_PATH
scene.render.image_settings.file_format = 'PNG'

# GPU if available
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.refresh_devices()
for device_type in ('OPTIX', 'CUDA', 'OPENCL'):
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

# ---------------------------------------------------------------------------
# 12. Compositor: bloom/glare
# ---------------------------------------------------------------------------
scene.use_nodes = True
comp_tree = bpy.data.node_groups.new("Compositor", "CompositorNodeTree")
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

# ---------------------------------------------------------------------------
# 13. Render
# ---------------------------------------------------------------------------
bpy.ops.render.render(write_still=True)
print(f"\nRender saved to {scene.render.filepath}")
