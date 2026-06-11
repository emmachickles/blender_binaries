"""Debug render: just accretor + donor + disk, no stars, minimal setup."""
import bpy
import bmesh
import math
from mathutils import Vector

SCALE = 8.0
q = 0.153

# Clear
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
for mat in bpy.data.materials:
    bpy.data.materials.remove(mat)

# Black background
world = bpy.data.worlds["World"]
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0, 0, 0, 1)
bg.inputs["Strength"].default_value = 0.0

def make_emission(name, color, strength):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    n = mat.node_tree.nodes; l = mat.node_tree.links; n.clear()
    em = n.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = strength
    out = n.new("ShaderNodeOutputMaterial")
    l.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat

# Accretor: small blue-white sphere at origin
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.15, location=(0, 0, 0), segments=32, ring_count=16)
acc = bpy.context.active_object
acc.name = "Accretor"
acc.data.materials.append(make_emission("AccMat", (0.75, 0.82, 1.0, 1.0), 10.0))

# Donor: at x = SCALE (= 8 BU)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.23 * SCALE, location=(SCALE, 0, 0), segments=32, ring_count=16)
don = bpy.context.active_object
don.name = "Donor"
don.scale = (1.3, 0.9, 0.85)
bpy.ops.object.transform_apply(scale=True)
don.data.materials.append(make_emission("DonMat", (0.77, 0.84, 1.0, 1.0), 3.0))

# Simple disk: flat annulus
bpy.ops.mesh.primitive_circle_add(radius=0.541 * SCALE, vertices=64, fill_type='NGON', location=(0, 0, 0))
disk = bpy.context.active_object
disk.name = "Disk"
disk.data.materials.append(make_emission("DiskMat", (0.8, 0.7, 0.4, 1.0), 5.0))

# Camera at inclination 83.5 deg
incl = math.radians(83.5)
cam_dist = 20.0
cam_elev = math.pi / 2 - incl  # ~6.5 deg above midplane
cam_az = math.radians(-50)

cx = cam_dist * math.cos(cam_elev) * math.cos(cam_az)
cy = cam_dist * math.cos(cam_elev) * math.sin(cam_az)
cz = cam_dist * math.sin(cam_elev)

com_x = SCALE * q / (1 + q)
bpy.ops.object.camera_add(location=(cx, cy, cz))
cam = bpy.context.active_object
cam.name = "Camera"
target = Vector((com_x, 0, 0))
direction = target - cam.location
rot_quat = direction.to_track_quat('-Z', 'Y')
cam.rotation_euler = rot_quat.to_euler()
cam.data.lens = 35
bpy.context.scene.camera = cam

# Render
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 64
scene.cycles.max_bounces = 4
scene.cycles.diffuse_bounces = 0
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.render.filepath = "/home/echickle/projects/blender_astro/j1013_debug.png"
scene.render.image_settings.file_format = 'PNG'

# GPU
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.refresh_devices()
for dt in ('OPTIX', 'CUDA'):
    try:
        prefs.compute_device_type = dt
        break
    except TypeError:
        continue
for d in prefs.devices:
    d.use = True
scene.cycles.device = 'GPU'

print(f"Camera at: ({cx:.1f}, {cy:.1f}, {cz:.1f})")
print(f"Looking at COM: ({com_x:.1f}, 0, 0)")
print(f"Donor at: ({SCALE}, 0, 0)")
print(f"Disk radius: {0.541 * SCALE:.1f} BU")

bpy.ops.render.render(write_still=True)
print("Debug render saved.")
