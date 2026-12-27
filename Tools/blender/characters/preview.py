"""Studio renders used to check characters and clips. Import inside Blender."""
import math
import os

import bpy
import numpy as np
from mathutils import Vector


def studio(samples=24, res=(900, 900), background=(0.36, 0.38, 0.42), floor=True, key=1.0):
    """Empty scene with three soft lights. Characters face +Y."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    pr = bpy.context.preferences.addons["cycles"].preferences
    pr.compute_device_type = "METAL"
    pr.get_devices()
    for d in pr.devices:
        d.use = d.type == "METAL"
    sc.cycles.device = "GPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 5
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Khronos PBR Neutral"
    w = bpy.data.worlds.new("studio")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*background, 1)
    bg.inputs["Strength"].default_value = 0.75
    for loc, size, power, col in (((-2.6, 3.4, 3.6), 2.2, 190 * key, (1, 0.96, 0.90)), ((3.2, 2.6, 1.9), 2.4, 70 * key, (0.80, 0.88, 1.0)),
                                  ((0.8, -3.4, 3.2), 2.0, 150 * key, (0.92, 0.96, 1.0))):
        l = bpy.data.lights.new("key", "AREA")
        l.size, l.energy, l.color = size, power, col
        o = bpy.data.objects.new("key", l)
        o.location = loc
        o.rotation_euler = (Vector((0, 0, 1.05)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(o)
    cam = bpy.data.cameras.new("cam")
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    if floor:
        m = bpy.data.materials.new("floor")
        m.use_nodes = True
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.33, 0.35, 0.38, 1)
        m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
        mesh("floor", [(-30, -30, 0), (30, -30, 0), (30, 30, 0), (-30, 30, 0)], [(0, 1, 2, 3)], m, smooth=False)
    return sc


def flat(name, color, rough=0.6, metal=0.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m


def vertex_color_material(name="vcol", attribute="col", rough=0.6):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_name = attribute
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
    return m


def mesh(name, verts, faces, material=None, smooth=True, colors=None, collection=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, float).tolist(), [], [tuple(int(i) for i in f if i >= 0) for f in faces])
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    if colors is not None:
        a = me.color_attributes.new("col", "FLOAT_COLOR", "POINT")
        c = np.ones((len(verts), 4), np.float32)
        c[:, :3] = colors
        a.data.foreach_set("color", c.ravel())
    if material:
        me.materials.append(material)
    o = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(o)
    return o


def shot(path, eye, target, lens=70, res=None, ortho=None):
    sc = bpy.context.scene
    co = sc.camera
    co.location = eye
    co.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    co.data.type = "ORTHO" if ortho else "PERSP"
    if ortho:
        co.data.ortho_scale = ortho
    co.data.lens = lens
    if res:
        sc.render.resolution_x, sc.render.resolution_y = res
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return path


def orbit(angle, distance, height, target):
    """Camera position. angle 0 looks at the front of a character that faces +Y."""
    a = math.radians(angle)
    return (target[0] + distance * math.sin(a), target[1] + distance * math.cos(a), target[2] + height)


def sheet(paths, out, columns, labels=None, scale=1.0):
    """Contact sheet. Uses Blender's image API so that it needs no extra packages."""
    imgs = []
    for p in paths:
        im = bpy.data.images.load(p, check_existing=False)
        w, h = im.size
        a = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(a)
        a = a.reshape(h, w, 4)[::-1]
        bpy.data.images.remove(im)
        if scale != 1.0:
            k = int(round(1 / scale))
            a = a[: h // k * k, : w // k * k].reshape(h // k, k, w // k, k, 4).mean((1, 3))
        imgs.append(a)
    rows = (len(imgs) + columns - 1) // columns
    h, w = imgs[0].shape[:2]
    canvas = np.ones((rows * h, columns * w, 4), np.float32)
    for i, a in enumerate(imgs):
        canvas[(i // columns) * h:(i // columns) * h + h, (i % columns) * w:(i % columns) * w + w] = a
    im = bpy.data.images.new("sheet", columns * w, rows * h)
    im.pixels.foreach_set(canvas[::-1].ravel())
    im.filepath_raw, im.file_format = out, "PNG"
    im.save()
    bpy.data.images.remove(im)
    return out
