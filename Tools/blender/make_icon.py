"""Renders the HuskyFight app icon: an original husky emblem in layered, bevelled shapes with a snow swirl.

Blender --background --factory-startup --python Tools/blender/make_icon.py -- out.png [size]
"""
import math
import random
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
OUT, SIZE = argv[0], int(argv[1]) if len(argv) > 1 else 1024

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def material(name, color, rough=0.5, metal=0.0, emit=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    return m


def smooth_closed(points, tension=0.5, sharp=()):
    """Bezier handles for a closed outline; indices in sharp stay as corners."""
    n, out = len(points), []
    for i, p in enumerate(points):
        a, b = points[i - 1], points[(i + 1) % n]
        if i in sharp:
            out.append((p, p, p, "VECTOR"))
            continue
        t = ((b[0] - a[0]) * tension / 3, (b[1] - a[1]) * tension / 3)
        out.append((p, (p[0] - t[0], p[1] - t[1]), (p[0] + t[0], p[1] + t[1]), "FREE"))
    return out


def shape(name, points, z, depth, bevel, mat, sharp=(), tension=1.0, mirror=False):
    """Extruded, bevelled filled curve. mirror adds the reflected copy."""
    for side in ((1, -1) if mirror else (1,)):
        pts = [(x * side, y) for x, y in points]
        # The bevel offset depends on the winding, so make every outline counter-clockwise.
        if sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1] for i in range(len(pts))) < 0:
            pts = pts[::-1]
        c = bpy.data.curves.new(name, "CURVE")
        c.dimensions, c.fill_mode = "2D", "BOTH"
        c.extrude, c.bevel_depth, c.bevel_resolution, c.resolution_u = depth, bevel, 6, 24
        c.offset = -bevel
        s = c.splines.new("BEZIER")
        s.bezier_points.add(len(pts) - 1)
        s.use_cyclic_u = True
        for bp, (p, l, r, kind) in zip(s.bezier_points, smooth_closed(pts, tension, sharp)):
            bp.handle_left_type = bp.handle_right_type = kind
            bp.co, bp.handle_left, bp.handle_right = (*p, 0), (*l, 0), (*r, 0)
        o = bpy.data.objects.new(name, c)
        o.location.z = z
        c.materials.append(mat)
        scene.collection.objects.link(o)


def sym(right):
    """Closes an outline given its right half, from top centre to bottom centre."""
    return right + [(-x, y) for x, y in reversed(right) if abs(x) > 1e-6]


CHARCOAL = material("charcoal", (0.028, 0.030, 0.038), 0.42, coat=0.25)
SLATE = material("slate", (0.12, 0.13, 0.155), 0.45, coat=0.2)
WHITE = material("white", (0.93, 0.94, 0.96), 0.4, coat=0.2)
SHADE = material("shade", (0.66, 0.70, 0.77), 0.5)
INNER = material("ear", (0.55, 0.06, 0.09), 0.5)
NOSE = material("nose", (0.012, 0.012, 0.016), 0.18, coat=1.0)
ICE = material("ice", (0.16, 0.62, 1.0), 0.15, emit=1.3, coat=1.0)
PUPIL = material("pupil", (0.004, 0.006, 0.012), 0.1, coat=1.0)
GLINT = material("glint", (1, 1, 1), 0.2, emit=3.0)
SNOW = material("snow", (0.95, 0.97, 1.0), 0.5, emit=0.35)
RIM = material("rim", (0.72, 0.015, 0.045), 0.3, coat=0.6)

# Backdrop: full-bleed red with a soft radial lift behind the head.
bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -0.9))
bg = bpy.context.object
m = bpy.data.materials.new("backdrop")
m.use_nodes = True
nt = m.node_tree
b = nt.nodes["Principled BSDF"]
b.inputs["Roughness"].default_value = 1.0
b.inputs["Specular IOR Level"].default_value = 0.0
tc, mp = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMapping")
gr, cr = nt.nodes.new("ShaderNodeTexGradient"), nt.nodes.new("ShaderNodeValToRGB")
gr.gradient_type = "SPHERICAL"
mp.inputs["Scale"].default_value = (0.36, 0.36, 0.36)
mp.inputs["Location"].default_value = (0, -0.1, 0.9 * 0.36)
nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
nt.links.new(mp.outputs["Vector"], gr.inputs["Vector"])
nt.links.new(gr.outputs["Fac"], cr.inputs["Fac"])
cr.color_ramp.elements[0].color = (0.085, 0.002, 0.012, 1)
cr.color_ramp.elements[1].color = (0.80, 0.022, 0.050, 1)
e = cr.color_ramp.elements.new(0.45)
e.color = (0.40, 0.006, 0.026, 1)
nt.links.new(cr.outputs["Color"], b.inputs["Base Color"])
bg.data.materials.append(m)

# Storm swirl: tapered arcs behind the head.
for k, (r0, a0, sweep, w) in enumerate([(1.62, 200, 120, 0.075), (1.78, 20, 105, 0.06), (1.95, 118, 90, 0.05), (1.95, 300, 80, 0.045), (1.50, 330, 70, 0.04)]):
    c = bpy.data.curves.new("swirl", "CURVE")
    c.dimensions, c.bevel_depth, c.bevel_resolution, c.use_fill_caps = "3D", w, 6, True
    s = c.splines.new("POLY")
    n = 72
    s.points.add(n)
    for i in range(n + 1):
        t = i / n
        a = math.radians(a0 + sweep * t)
        r = r0 + 0.22 * t
        s.points[i].co = (r * math.cos(a), r * math.sin(a) - 0.02, -0.62 + 0.05 * k, 1)
        s.points[i].radius = max(0.02, math.sin(math.pi * t) ** 0.8)
    c.materials.append(SNOW)
    scene.collection.objects.link(bpy.data.objects.new("swirl", c))

# Head, from back to front.
ear = [(0.34, 0.78), (0.70, 1.62), (0.86, 1.66), (1.10, 0.98), (1.06, 0.38), (0.62, 0.42)]
shape("ear", ear, -0.10, 0.10, 0.05, CHARCOAL, sharp=(), tension=0.55, mirror=True)
shape("ear_in", [(0.56, 0.86), (0.76, 1.38), (0.92, 0.94), (0.88, 0.62)], 0.06, 0.03, 0.03, INNER, tension=0.6, mirror=True)

head = sym([(0, 1.00), (0.42, 0.98), (0.84, 0.72), (1.08, 0.24), (1.34, -0.22), (1.12, -0.34), (1.16, -0.66), (0.88, -0.70), (0.62, -1.06), (0.30, -1.36), (0, -1.46)])
shape("rim", [(x * 1.075, y * 1.07 + 0.01) for x, y in head], -0.16, 0.10, 0.06, RIM, tension=0.72)
shape("head", head, 0.02, 0.13, 0.08, CHARCOAL, tension=0.72)
shape("brow", sym([(0, 0.92), (0.20, 0.70), (0.13, 0.30), (0, 0.10)]), 0.16, 0.04, 0.04, SLATE, tension=0.7)

# White mask: cheeks and muzzle, plus the eyebrow spots.
mask = sym([(0, 0.24), (0.15, 0.34), (0.32, 0.58), (0.50, 0.52), (0.42, 0.20), (0.74, 0.06), (0.98, -0.16), (0.92, -0.46), (0.66, -0.74), (0.40, -1.10), (0, -1.28)])
shape("mask", mask, 0.17, 0.06, 0.05, WHITE, tension=0.75)
shape("muzzle", sym([(0, 0.02), (0.22, -0.10), (0.40, -0.40), (0.44, -0.72), (0.24, -0.98), (0, -1.04)]), 0.29, 0.10, 0.10, WHITE, tension=0.95)
# One continuous tube, so both sides of the mouth match.
c = bpy.data.curves.new("mouth", "CURVE")
c.dimensions, c.bevel_depth, c.bevel_resolution, c.resolution_u, c.use_fill_caps = "3D", 0.030, 8, 32, True
sp = c.splines.new("BEZIER")
line = [(-0.37, -0.735, 0.35), (-0.21, -0.815, 1.0), (0, -0.67, 1.0), (0.21, -0.815, 1.0), (0.37, -0.735, 0.35)]
sp.bezier_points.add(len(line) - 1)
for bp, (x, y, r) in zip(sp.bezier_points, line):
    bp.co, bp.radius = (x, y, 0.485), r
    bp.handle_left_type = bp.handle_right_type = "AUTO"
c.materials.append(NOSE)
scene.collection.objects.link(bpy.data.objects.new("mouth", c))
shape("philtrum", sym([(0, -0.42), (0.022, -0.46), (0.022, -0.66), (0, -0.70)]), 0.475, 0.012, 0.010, NOSE, tension=0.5)
shape("nose", sym([(0, -0.16), (0.20, -0.18), (0.25, -0.28), (0.13, -0.42), (0, -0.48)]), 0.44, 0.07, 0.07, NOSE, tension=0.95)
shape("nose_glint", [(-0.13, -0.225), (-0.04, -0.205), (-0.05, -0.245), (-0.12, -0.262)], 0.565, 0.006, 0.008, GLINT, tension=0.9)

# Determined eyes: slanted lids over ice blue.
eye = [(0.27, 0.085), (0.42, 0.20), (0.67, 0.27), (0.65, 0.12), (0.50, 0.00), (0.34, -0.005)]
shape("lid", [(0.21, 0.075), (0.38, 0.25), (0.74, 0.345), (0.71, 0.10), (0.52, -0.055), (0.31, -0.06)], 0.27, 0.03, 0.03, NOSE, tension=0.7, mirror=True)
shape("eye", eye, 0.32, 0.03, 0.03, ICE, tension=0.7, mirror=True)
for side in (1, -1):
    for r, z, mat, dx, dy in ((0.066, 0.375, PUPIL, 0.485, 0.120), (0.021, 0.440, GLINT, 0.485 + 0.028 * side, 0.152)):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=48, ring_count=24, location=(dx * side if mat is PUPIL else dx * side, dy, z))
        o = bpy.context.object
        o.scale.z = 0.35
        o.data.materials.append(mat)
        bpy.ops.object.shade_smooth()

random.seed(11)
for _ in range(46):
    a, r = random.uniform(0, 2 * math.pi), random.uniform(1.35, 2.35)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=random.choice([0.022, 0.03, 0.042, 0.055]), location=(r * math.cos(a), r * math.sin(a), random.uniform(-0.5, 0.35)))
    bpy.context.object.data.materials.append(SNOW)
    bpy.ops.object.shade_smooth()


def area(loc, size, power, color):
    l = bpy.data.lights.new("a", "AREA")
    l.size, l.energy, l.color = size, power, color
    o = bpy.data.objects.new("a", l)
    o.location = loc
    scene.collection.objects.link(o)
    c = o.constraints.new("TRACK_TO")
    c.target, c.track_axis, c.up_axis = bg, "TRACK_NEGATIVE_Z", "UP_Y"


area((-2.6, 3.6, 5.2), 2.6, 520, (1.0, 0.97, 0.93))
area((3.8, 1.0, 3.6), 2.0, 150, (0.75, 0.86, 1.0))
area((0.0, -4.4, 3.2), 3.0, 110, (1.0, 0.62, 0.62))
w = bpy.data.worlds.new("w")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.35, 0.40, 0.5, 1)
w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35
scene.world = w

cam = bpy.data.cameras.new("c")
cam.lens = 92
co = bpy.data.objects.new("c", cam)
co.location = (0, 0.10, 10.0)
scene.collection.objects.link(co)
scene.camera = co

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"  # a minute at most, and the graphics chip stays free for a running game
scene.render.threads_mode, scene.render.threads = "FIXED", 5
scene.cycles.samples = 192
scene.cycles.use_denoising = True
scene.view_settings.view_transform = "Khronos PBR Neutral"
scene.view_settings.exposure = 0.15
scene.render.resolution_x = scene.render.resolution_y = SIZE
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = OUT
bpy.ops.render.render(write_still=True)
