"""Eye-level previews of an interior in Blender with flat material colours. Called by interior_tools.py view.

    Blender --background --factory-startup --python interior_blender.py -- dump.npz out_prefix [samples] [width]
"""
import json
import math
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import hfa  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
dump, prefix = args[0], args[1]
samples = int(args[2]) if len(args) > 2 else 48
width = int(args[3]) if len(args) > 3 else 1100

COLOR = {
    "drywall_white": (.80, .79, .76), "drywall_grey": (.45, .46, .47), "drywall_red": (.5, .04, .05), "drywall_blue": (.05, .15, .38), "drywall_yellow": (.75, .5, .08),
    "cmu_painted": (.74, .73, .68), "plaster_cream": (.78, .73, .62), "wood_panel_oak": (.45, .27, .13), "wood_panel_walnut": (.2, .11, .06), "acoustic_tile": (.82, .82, .80),
    "ceiling_exposed": (.12, .12, .13), "terrazzo_light": (.62, .59, .54), "terrazzo_dark": (.2, .2, .2), "vct_beige": (.6, .54, .43), "vct_grey": (.45, .46, .46),
    "carpet_grey": (.13, .13, .14), "carpet_red": (.28, .03, .04), "carpet_blue": (.04, .08, .2), "wood_floor_maple": (.62, .42, .22), "wood_floor_oak": (.42, .26, .13),
    "tile_white": (.75, .76, .76), "tile_subway": (.75, .76, .74), "rubber_floor": (.06, .06, .065), "concrete_polished": (.38, .38, .37), "marble_light": (.72, .7, .67),
    "wood_oak": (.45, .28, .14), "wood_dark": (.13, .07, .04), "wood_ply": (.55, .4, .24), "metal_brushed": (.55, .55, .56), "metal_black": (.03, .03, .03), "metal_white": (.75, .75, .75),
    "metal_red": (.45, .03, .03), "metal_grey": (.28, .29, .3), "metal_galvanized": (.5, .52, .54), "chrome": (.7, .7, .72), "brass": (.6, .43, .16), "plastic_black": (.025, .025, .025),
    "plastic_white": (.78, .78, .77), "plastic_red": (.5, .03, .03), "plastic_blue": (.04, .13, .45), "plastic_grey": (.3, .3, .31), "rubber_black": (.02, .02, .02),
    "fabric_grey": (.2, .2, .21), "fabric_red": (.38, .03, .04), "fabric_navy": (.02, .04, .13), "fabric_tan": (.45, .34, .2), "leather_black": (.03, .03, .03), "leather_brown": (.17, .08, .04),
    "paper_white": (.8, .8, .78), "cardboard": (.4, .26, .14), "book_spines": (.3, .16, .1), "whiteboard": (.85, .86, .87), "road_marking_white": (.8, .8, .8), "brick_red": (.3, .1, .07),
    "leaves_hedge": (.05, .15, .04), "int_text_white": (.85, .85, .85), "int_text_accent": (.6, .05, .05), "int_text_black": (.03, .03, .03), "limestone": (.6, .56, .48)}
EMIT = {"light_panel": 9, "light_warm": 7, "sign_exit": 3, "screen_on": 1.6, "led_blue": 3, "led_red": 3}
try:
    LIB = {}
    for d, _, fs in os.walk(os.path.join(ROOT, "Assets")):
        if "materials.json" in fs:
            LIB.update(json.load(open(os.path.join(d, "materials.json"))))
except (OSError, ValueError):
    LIB = {}

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
mats = {}


def material(name):
    if name in mats:
        return mats[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    d = LIB.get(name, {})
    c = COLOR.get(name) or d.get("averageAlbedo") or (d.get("baseColor") or [.5, .5, .5])[:3]
    b.inputs["Base Color"].default_value = (*[float(x) for x in c[:3]], 1)
    b.inputs["Roughness"].default_value = float(d.get("roughness", 0.6 if "metal" not in name else 0.35))
    if name in ("chrome", "metal_brushed", "metal_galvanized", "brass"):
        b.inputs["Metallic"].default_value = 0.9
    if name == "mirror":
        b.inputs["Metallic"].default_value, b.inputs["Roughness"].default_value = 1.0, 0.02
    if name in EMIT:
        b.inputs["Emission Color"].default_value = (1, .93, .84, 1) if name != "sign_exit" else (1, .05, .03, 1)
        b.inputs["Emission Strength"].default_value = EMIT[name] * 0.4
    if name.startswith("glass"):
        out = nt.nodes["Material Output"]
        t = nt.nodes.new("ShaderNodeBsdfTransparent")
        g = nt.nodes.new("ShaderNodeBsdfGlossy")
        g.inputs["Roughness"].default_value = 0.02
        mx = nt.nodes.new("ShaderNodeMixShader")
        mx.inputs[0].default_value = 0.06 if "frost" not in name else 0.35
        nt.links.new(t.outputs[0], mx.inputs[1])
        nt.links.new(g.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs[0])
    if "text" in name:
        im = glyphs()
        if im:
            tx = nt.nodes.new("ShaderNodeTexImage")
            tx.image = im
            nt.links.new(tx.outputs["Color"], b.inputs["Alpha"])
    mats[name] = m
    return m


_gl = [None]


def glyphs():
    p = os.path.join(os.path.dirname(dump), "glyphs.png")
    if _gl[0] is None and os.path.exists(p):
        _gl[0] = bpy.data.images.load(p)
        _gl[0].colorspace_settings.name = "Non-Color"
    return _gl[0]


def mesh(name, pos, uv, parts):
    """parts: [(material, index array)]"""
    me = bpy.data.meshes.new(name)
    p = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], 1).astype(np.float32)
    idx = np.concatenate([i for _, i in parts]).astype(np.int32)
    me.vertices.add(len(p))
    me.vertices.foreach_set("co", p.ravel())
    me.loops.add(len(idx))
    me.loops.foreach_set("vertex_index", idx)
    n = len(idx) // 3
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(n, dtype=np.int32) * 3)
    me.polygons.foreach_set("loop_total", np.full(n, 3, np.int32))
    k = np.concatenate([np.full(len(i) // 3, j, np.int32) for j, (_, i) in enumerate(parts)])
    for m, _ in parts:
        me.materials.append(material(m))
    me.polygons.foreach_set("material_index", k)
    if uv is not None:
        l = me.uv_layers.new(name="uv")
        u = uv[idx]
        l.data.foreach_set("uv", np.stack([u[:, 0], 1 - u[:, 1]], 1).astype(np.float32).ravel())
    me.update()
    return me


Z = np.load(dump, allow_pickle=True)
info = json.loads(str(Z["info"]))
for i, s in enumerate(info["meshes"]):
    me = mesh(f"m{i}", Z[f"p{i}"], Z[f"u{i}"], [(s, Z[f"i{i}"])])
    sc.collection.objects.link(bpy.data.objects.new(me.name, me))
prop = {}
for name, x, y, z, yaw, sx, sy, sz in info["props"]:
    if name not in prop:
        try:
            kind, meta, a = hfa.read(os.path.join(ROOT, "Assets/props", name + ".hfa"))
            prop[name] = mesh(name, a["position"], None, [(q["material"], a["index"][q["indexOffset"]:q["indexOffset"] + q["indexCount"]]) for q in meta["lods"][0]["submeshes"]])
        except (OSError, KeyError):
            print("missing prop", name)
            prop[name] = None
    if prop[name] is None:
        continue
    o = bpy.data.objects.new(name, prop[name])
    o.location, o.rotation_euler, o.scale = (x, -z, y), (0, 0, -yaw), (sx, sz, sy)
    sc.collection.objects.link(o)
for x, y, z, kind, dx, dy, dz, rng, r, g, b, k, w, d in info["lights"]:
    L = bpy.data.lights.new("l", "AREA" if kind == 2 else "POINT")
    L.color = (r, g, b)
    # illuminance 1 m in front: a small lambertian panel of radiance B gives E = B A; Blender watts P = pi A B
    if kind == 2:
        L.shape, L.size, L.size_y = "RECTANGLE", w, d
        L.energy = k * math.pi * 1.0
    else:
        L.energy = k * 4 * math.pi * 0.8
        L.shadow_soft_size = 0.12
    o = bpy.data.objects.new("l", L)
    o.location = (x, -z, y - 0.02)
    sc.collection.objects.link(o)
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (.62, .74, .95, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = info.get("sky", 2.2)
sc.render.engine = "CYCLES"
sc.cycles.samples = samples
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 5
# processor only: nothing here may touch the graphics chip (see the GPU rules in docs/ARCHITECTURE.md)
bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "NONE"
sc.cycles.device = "CPU"
sc.cycles.denoiser = "OPENIMAGEDENOISE"
if hasattr(sc.cycles, "denoising_use_gpu"):
    sc.cycles.denoising_use_gpu = False
sc.render.threads_mode, sc.render.threads = "FIXED", 6
sc.view_settings.view_transform = "AgX"
sc.view_settings.exposure = info.get("exposure", 0.3)
sc.render.resolution_x, sc.render.resolution_y = width, int(width * 0.58)
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 88
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
for i, (name, p, t, fov) in enumerate(info["views"]):
    cam.data.angle = math.radians(fov)
    cam.data.clip_start = 0.05
    a, b = np.array([p[0], -p[2], p[1]]), np.array([t[0], -t[2], t[1]])
    v = b - a
    cam.location = a
    cam.rotation_euler = (math.atan2(math.hypot(v[0], v[1]), -v[2]), 0, math.atan2(v[1], v[0]) - math.pi / 2)
    sc.render.filepath = f"{prefix}{i:02d}.jpg"
    bpy.ops.render.render(write_still=True)
