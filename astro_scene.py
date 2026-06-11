"""
Astronomy-inspired Blender scene: a glowing star with orbiting planets.
Run with: blender --background --python astro_scene.py
"""

import bpy
import math

# ---------------------------------------------------------------------------
# 1. Clear default scene
# ---------------------------------------------------------------------------
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# Remove default materials / worlds
for mat in bpy.data.materials:
    bpy.data.materials.remove(mat)

# ---------------------------------------------------------------------------
# 2. Black background (space)
# ---------------------------------------------------------------------------
world = bpy.data.worlds["World"]
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0, 0, 0, 1)
bg.inputs["Strength"].default_value = 0.0

# ---------------------------------------------------------------------------
# 3. Glowing star (realistic: surface texture, limb darkening, color gradient)
# ---------------------------------------------------------------------------
bpy.ops.mesh.primitive_uv_sphere_add(radius=1.5, location=(0, 0, 0), segments=64, ring_count=32)
star = bpy.context.active_object
star.name = "Star"

star_mat = bpy.data.materials.new(name="StarGlow")
star_mat.use_nodes = True
nodes = star_mat.node_tree.nodes
links = star_mat.node_tree.links
nodes.clear()

# --- Surface granulation texture ---
tex_coord = nodes.new("ShaderNodeTexCoord")
noise = nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 30.0       # granulation cell size
noise.inputs["Detail"].default_value = 6.0
noise.inputs["Roughness"].default_value = 0.6
links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

# --- Color gradient: hot white-yellow core → cooler orange at limb ---
layer_weight = nodes.new("ShaderNodeLayerWeight")
layer_weight.inputs["Blend"].default_value = 0.3

color_ramp = nodes.new("ShaderNodeValToRGB")
color_ramp.color_ramp.elements[0].position = 0.0
color_ramp.color_ramp.elements[0].color = (1.0, 0.95, 0.8, 1.0)   # hot white-yellow (center)
color_ramp.color_ramp.elements[1].position = 1.0
color_ramp.color_ramp.elements[1].color = (1.0, 0.4, 0.05, 1.0)   # deep orange (limb)
links.new(layer_weight.outputs["Facing"], color_ramp.inputs["Fac"])

# Mix base color with noise texture for surface detail
mix_color = nodes.new("ShaderNodeMix")
mix_color.data_type = 'RGBA'
mix_color.inputs["Factor"].default_value = 0.15   # subtle texture
links.new(color_ramp.outputs["Color"], mix_color.inputs[6])   # A
links.new(noise.outputs["Color"], mix_color.inputs[7])         # B

# --- Limb darkening: reduce emission strength at edges ---
limb_ramp = nodes.new("ShaderNodeValToRGB")
limb_ramp.color_ramp.elements[0].position = 0.0
limb_ramp.color_ramp.elements[0].color = (0.15, 0.15, 0.15, 1.0)  # dim at limb
limb_ramp.color_ramp.elements[1].position = 0.6
limb_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)     # full at center
links.new(layer_weight.outputs["Facing"], limb_ramp.inputs["Fac"])

# Multiply color by limb darkening
multiply = nodes.new("ShaderNodeMix")
multiply.data_type = 'RGBA'
multiply.blend_type = 'MULTIPLY'
multiply.inputs["Factor"].default_value = 1.0
links.new(mix_color.outputs[2], multiply.inputs[6])    # A = textured color
links.new(limb_ramp.outputs["Color"], multiply.inputs[7])  # B = limb mask

# --- Emission shader ---
emission = nodes.new("ShaderNodeEmission")
emission.inputs["Strength"].default_value = 14.0
links.new(multiply.outputs[2], emission.inputs["Color"])

output = nodes.new("ShaderNodeOutputMaterial")
links.new(emission.outputs["Emission"], output.inputs["Surface"])

star.data.materials.append(star_mat)

# ---------------------------------------------------------------------------
# 3b. Corona / stellar atmosphere (larger transparent glowing shell)
# ---------------------------------------------------------------------------
bpy.ops.mesh.primitive_uv_sphere_add(radius=2.2, location=(0, 0, 0), segments=64, ring_count=32)
corona = bpy.context.active_object
corona.name = "Corona"

corona_mat = bpy.data.materials.new(name="CoronaMat")
corona_mat.use_nodes = True
cn = corona_mat.node_tree.nodes
cl = corona_mat.node_tree.links
cn.clear()

# Fresnel-driven transparency: mostly transparent, glows at edges
clw = cn.new("ShaderNodeLayerWeight")
clw.inputs["Blend"].default_value = 0.5

# Invert so edges glow, center is transparent
invert = cn.new("ShaderNodeInvert")
invert.inputs["Fac"].default_value = 1.0
cl.new(clw.outputs["Facing"], invert.inputs["Color"])

corona_ramp = cn.new("ShaderNodeValToRGB")
corona_ramp.color_ramp.elements[0].position = 0.0
corona_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
corona_ramp.color_ramp.elements[1].position = 0.7
corona_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
cl.new(invert.outputs["Color"], corona_ramp.inputs["Fac"])

c_emit = cn.new("ShaderNodeEmission")
c_emit.inputs["Color"].default_value = (1.0, 0.7, 0.3, 1.0)
c_emit.inputs["Strength"].default_value = 3.0

c_transp = cn.new("ShaderNodeBsdfTransparent")

c_mix = cn.new("ShaderNodeMixShader")
cl.new(corona_ramp.outputs["Color"], c_mix.inputs["Fac"])
cl.new(c_transp.outputs["BSDF"], c_mix.inputs[1])
cl.new(c_emit.outputs["Emission"], c_mix.inputs[2])

c_out = cn.new("ShaderNodeOutputMaterial")
cl.new(c_mix.outputs["Shader"], c_out.inputs["Surface"])

corona.data.materials.append(corona_mat)

# ---------------------------------------------------------------------------
# 4. Orbiting planets
# ---------------------------------------------------------------------------
planets = [
    {"name": "Planet1", "radius": 0.3, "dist": 4.0,  "angle": 0,        "color": (0.2, 0.5, 1.0, 1.0)},   # blue
    {"name": "Planet2", "radius": 0.45, "dist": 6.5, "angle": math.pi/3, "color": (0.8, 0.3, 0.2, 1.0)},   # red
    {"name": "Planet3", "radius": 0.2, "dist": 9.0,  "angle": math.pi,   "color": (0.6, 0.9, 0.6, 1.0)},   # green
]

for p in planets:
    x = p["dist"] * math.cos(p["angle"])
    y = p["dist"] * math.sin(p["angle"])
    bpy.ops.mesh.primitive_uv_sphere_add(radius=p["radius"], location=(x, y, 0), segments=32, ring_count=16)
    obj = bpy.context.active_object
    obj.name = p["name"]

    mat = bpy.data.materials.new(name=f'{p["name"]}_Mat')
    mat.use_nodes = True
    n = mat.node_tree.nodes
    l = mat.node_tree.links
    n.clear()

    # Principled BSDF for a matte planet look
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = p["color"]
    bsdf.inputs["Roughness"].default_value = 0.8

    out = n.new("ShaderNodeOutputMaterial")
    l.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    obj.data.materials.append(mat)

# ---------------------------------------------------------------------------
# 5. Starfield (tiny emissive spheres scattered around)
# ---------------------------------------------------------------------------
import random
random.seed(42)

for i in range(80):
    theta = random.uniform(0, 2 * math.pi)
    phi = random.uniform(0, math.pi)
    r = random.uniform(25, 40)
    x = r * math.sin(phi) * math.cos(theta)
    y = r * math.sin(phi) * math.sin(theta)
    z = r * math.cos(phi)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.06, location=(x, y, z), segments=8, ring_count=6)
    dot = bpy.context.active_object
    dot.name = f"BgStar_{i}"

bg_star_mat = bpy.data.materials.new(name="BgStarGlow")
bg_star_mat.use_nodes = True
ns = bg_star_mat.node_tree.nodes
ls = bg_star_mat.node_tree.links
ns.clear()
em = ns.new("ShaderNodeEmission")
em.inputs["Color"].default_value = (0.9, 0.9, 1.0, 1.0)
em.inputs["Strength"].default_value = 5.0
ou = ns.new("ShaderNodeOutputMaterial")
ls.new(em.outputs["Emission"], ou.inputs["Surface"])

for obj in bpy.data.objects:
    if obj.name.startswith("BgStar_"):
        obj.data.materials.append(bg_star_mat)

# ---------------------------------------------------------------------------
# 6. Camera
# ---------------------------------------------------------------------------
bpy.ops.object.camera_add(location=(14, -10, 6))
cam = bpy.context.active_object
cam.name = "Camera"

# Point camera at the star
direction = star.location - cam.location
rot_quat = direction.to_track_quat('-Z', 'Y')
cam.rotation_euler = rot_quat.to_euler()

bpy.context.scene.camera = cam

# ---------------------------------------------------------------------------
# 7. Subtle fill light so planets aren't pure black on the far side
# ---------------------------------------------------------------------------
bpy.ops.object.light_add(type='POINT', location=(0, 0, 0))
light = bpy.context.active_object
light.name = "StarLight"
light.data.energy = 800
light.data.color = (1.0, 0.85, 0.6)

# ---------------------------------------------------------------------------
# 8. Render settings
# ---------------------------------------------------------------------------
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 128
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.render.filepath = "/home/echickle/projects/blender_astro/astro_render.png"
scene.render.image_settings.file_format = 'PNG'

# Use GPU if available, fall back to CPU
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
# 9. Compositor glare/bloom for realistic star glow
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
glare.inputs["Threshold"].default_value = 1.0      # only bloom bright emissive surfaces
glare.inputs["Size"].default_value = 0.8            # spread of the glow
glare.inputs["Strength"].default_value = 1.5

group_out = comp_nodes.new("NodeGroupOutput")
comp_tree.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')

comp_links.new(render_layers.outputs["Image"], glare.inputs["Image"])
comp_links.new(glare.outputs["Image"], group_out.inputs["Image"])

# ---------------------------------------------------------------------------
# 10. Render
# ---------------------------------------------------------------------------
bpy.ops.render.render(write_still=True)
print(f"\nRender saved to {scene.render.filepath}")
