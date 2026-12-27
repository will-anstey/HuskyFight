"""Previews of exported item meshes in Blender: contact-sheet tiles and inventory icons.

Blender --background --factory-startup --python Tools/blender/items_render.py -- sheet <texture PNG folder> <out folder> [--size WxH] [name ...]
Blender --background --factory-startup --python Tools/blender/items_render.py -- icons <texture PNG folder> <out folder> [--missing 1] [name ...]

Blender --background --factory-startup --python Tools/blender/items_render.py -- backfaces <texture PNG folder> <out folder> [--lods 0,1,2] name ...

It reads Assets/props/*.hfa back, so it shows exactly what the game loads. Materials are approximations: item materials
come from materials_items/materials.json, shared ones from the table below.
"""
import json
import math
import os
import struct
import sys
import tempfile
import time
import zlib

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "Tools")]
import hfa

# name: (sRGB colour, roughness, metallic) or with emission strength
SHARED = {
    "metal_black": ((38, 39, 43), 0.42, 0.55), "metal_brushed": ((186, 188, 190), 0.32, 1.0), "rubber_floor": ((42, 44, 46), 0.8, 0.0), "metal_red": ((196, 18, 44), 0.34, 0.0), "metal_white": ((226, 227, 226), 0.4, 0.1),
    "metal_grey": ((120, 124, 130), 0.45, 0.6), "metal_galvanized": ((170, 174, 178), 0.5, 0.9), "chrome": ((230, 232, 235), 0.08, 1.0), "brass": ((200, 160, 80), 0.28, 1.0),
    "plastic_black": ((28, 29, 32), 0.45, 0.0), "plastic_white": ((232, 232, 228), 0.42, 0.0), "plastic_red": ((196, 20, 44), 0.38, 0.0), "plastic_blue": ((40, 90, 170), 0.4, 0.0), "plastic_grey": ((128, 132, 138), 0.45, 0.0),
    "rubber_black": ((26, 26, 27), 0.8, 0.0), "fabric_grey": ((118, 120, 124), 0.95, 0.0), "fabric_red": ((176, 22, 40), 0.95, 0.0), "fabric_navy": ((34, 42, 70), 0.95, 0.0), "fabric_tan": ((190, 160, 120), 0.95, 0.0),
    "leather_black": ((32, 30, 30), 0.5, 0.0), "leather_brown": ((110, 70, 44), 0.5, 0.0), "paper_white": ((240, 239, 233), 0.85, 0.0), "cardboard": ((178, 138, 94), 0.9, 0.0), "wood_oak": ((184, 136, 84), 0.55, 0.0),
    "wood_dark": ((84, 54, 36), 0.5, 0.0), "wood_ply": ((206, 170, 120), 0.6, 0.0), "wood_panel_oak": ((180, 132, 84), 0.5, 0.0), "wood_panel_walnut": ((104, 70, 46), 0.5, 0.0), "ice_blue": ((150, 206, 236), 0.12, 0.0), "ice_frost": ((206, 230, 240), 0.5, 0.0), "snow": ((240, 244, 248), 0.8, 0.0),
    "glass_clear": ((225, 238, 240), 0.03, 0.0), "glass_tinted": ((90, 110, 110), 0.03, 0.0), "glass_frosted": ((220, 232, 234), 0.6, 0.0), "screen_on": ((60, 140, 200), 0.2, 0.0, 1.2), "screen_off": ((12, 13, 16), 0.12, 0.0), "led_blue": ((90, 190, 255), 0.4, 0.0, 6.0),
    "led_red": ((255, 40, 40), 0.4, 0.0, 6.0), "light_panel": ((250, 252, 255), 0.5, 0.0, 4.0), "light_warm": ((255, 210, 150), 0.5, 0.0, 4.0), "book_spines": ((130, 60, 50), 0.8, 0.0), "mirror": ((240, 240, 240), 0.02, 1.0), "window_frame_dark": ((40, 42, 46), 0.45, 0.4),
}
LOCAL = json.load(open(os.path.join(ROOT, "Assets/props/materials_items/materials.json")))
TEX = ""
_mats = {}


def lin(c):
    return tuple(v / 255 / 12.92 if v <= 10 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in c)


def image(name, srgb):
    p = os.path.join(TEX, name + ".png")
    im = bpy.data.images.load(p, check_existing=True)
    im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    return im


def material(name, ao=0.75):
    if name in _mats:
        return _mats[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    new, link = nt.nodes.new, nt.links.new
    d = LOCAL.get(name)
    if d and not os.path.exists(os.path.join(TEX, d.get("albedo", "prop_items") + ".png")):   # borrows the maps of a shared material
        d = {k: v for k, v in d.items() if k not in ("albedo", "normal", "orm")}
        d["baseColor"] = [*d["averageAlbedo"], 1.0]
        d["roughness"] = min(d["roughness"], 0.5)
    if d is None:
        s = SHARED.get(name)
        if s is None:
            print("no preview for material", name)
            s = ((255, 0, 255), 0.5, 0.0)
        d = {"baseColor": [*lin(s[0]), 1.0], "roughness": s[1], "metallic": s[2]}
        if len(s) > 3:
            d["emissive"] = [v * s[3] for v in lin(s[0])]
        if name.startswith("glass_c") or name.startswith("glass_t"):
            d["flags"], d["baseColor"] = ["glass"], [*lin(s[0]), 0.16]
    flags = d.get("flags", [])
    uv = new("ShaderNodeUVMap").outputs[0]
    mp = new("ShaderNodeMapping")
    k = 1 / d["tileSize"] if "metricUV" in flags and "tileSize" in d else 1
    mp.inputs["Scale"].default_value = (k, -k, 1)  # v = 0 is the top of the image
    mp.inputs["Location"].default_value = (0, 1, 0)
    link(uv, mp.inputs["Vector"])

    def tex(key, srgb):
        t = new("ShaderNodeTexImage")
        t.image = image(d[key], srgb)
        link(mp.outputs[0], t.inputs["Vector"])
        return t
    c = d.get("baseColor", [1, 1, 1, 1])
    base = new("ShaderNodeMix")
    base.data_type, base.blend_type = "RGBA", "MULTIPLY"
    base.inputs["Factor"].default_value = 1
    base.inputs["A"].default_value = (*c[:3], 1)
    base.inputs["B"].default_value = (1, 1, 1, 1)
    alpha = None
    if "albedo" in d:
        t = tex("albedo", True)
        link(t.outputs["Color"], base.inputs["B"])
        alpha = t.outputs["Alpha"]
    vc = new("ShaderNodeVertexColor")
    vc.layer_name = "color"
    sep = new("ShaderNodeSeparateColor")
    link(vc.outputs["Color"], sep.inputs[0])
    # As in Shaders/Geometry.metal: G darkens and roughens, A shifts the brightness. Occlusion stands in for ambient light.
    def mul(a, b_):
        q = new("ShaderNodeMath")
        q.operation = "MULTIPLY"
        link(a, q.inputs[0]), link(b_, q.inputs[1])
        return q.outputs[0]

    def ramp(src, lo, hi):
        q = new("ShaderNodeMapRange")
        q.inputs["To Min"].default_value, q.inputs["To Max"].default_value = lo, hi
        link(src, q.inputs["Value"])
        return q.outputs[0]
    k = mul(mul(ramp(sep.outputs[0], 1 - ao, 1), ramp(sep.outputs[1], 1, 0.55)), ramp(vc.outputs["Alpha"], 0.9, 1.1))
    q = new("ShaderNodeMix")
    q.data_type, q.blend_type = "RGBA", "MULTIPLY"
    q.inputs["Factor"].default_value = 1
    link(base.outputs["Result"], q.inputs["A"]), link(k, q.inputs["B"])
    col = q.outputs["Result"]
    link(col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = d.get("roughness", 0.5), d.get("metallic", 0.0)
    if "orm" in d:
        t = tex("orm", False)
        s2 = new("ShaderNodeSeparateColor")
        link(t.outputs["Color"], s2.inputs[0])
        link(s2.outputs[1], b.inputs["Roughness"])
    if "normal" in d:
        t = tex("normal", False)
        n = new("ShaderNodeNormalMap")
        link(t.outputs["Color"], n.inputs["Color"])
        link(n.outputs[0], b.inputs["Normal"])
    if "emissive" in d:
        e = new("ShaderNodeMix")
        e.data_type, e.blend_type = "RGBA", "MULTIPLY"
        e.inputs["Factor"].default_value = 1
        e.inputs["A"].default_value = (*d["emissive"], 1)
        e.inputs["B"].default_value = (1, 1, 1, 1)
        if "emissiveMap" in d:
            link(tex("emissiveMap", True).outputs["Color"], e.inputs["B"])
        link(e.outputs["Result"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = 0.55  # the scene here is brighter than the game's indoor level
    if "alphaTest" in flags and alpha:
        g = new("ShaderNodeMath")
        g.operation = "GREATER_THAN"
        g.inputs[1].default_value = 0.45
        link(alpha, g.inputs[0])
        link(g.outputs[0], b.inputs["Alpha"])
    if "glass" in flags:
        # Fresnel-weighted film: clear in the middle, bright at grazing angles.
        lw = new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.35
        r = new("ShaderNodeMapRange")
        r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = c[3] * 0.7, min(1, c[3] * 0.7 + 0.6)
        link(lw.outputs["Facing"], r.inputs["Value"])
        link(r.outputs[0], b.inputs["Alpha"])
        m.surface_render_method = "BLENDED"
        m.show_transparent_back = True
    m.use_backface_culling = "twoSided" not in flags
    _mats[name] = m
    return m


def load(name, lod=0, ao=0.75):
    kind, meta, a = hfa.read(os.path.join(ROOT, "Assets/props", name + ".hfa"))
    lod = min(lod, len(meta["lods"]) - 1)
    subs = meta["lods"][lod]["submeshes"]
    idx = np.concatenate([a["index"][s["indexOffset"]:s["indexOffset"] + s["indexCount"]] for s in subs]).reshape(-1, 3)
    used, inv = np.unique(idx, return_inverse=True)
    F = inv.reshape(-1, 3)
    P, N, UV, C = a["position"][used], a["normal"][used], a["uv"][used], a["color"][used] / 255.0
    to_b = lambda v: np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(P)), me.loops.add(F.size), me.polygons.add(len(F))
    me.vertices.foreach_set("co", to_b(P).astype(np.float32).ravel())
    me.loops.foreach_set("vertex_index", F.ravel().astype(np.int32))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, 3, dtype=np.int32))
    uvl = me.uv_layers.new(name="uv")
    uvl.data.foreach_set("uv", UV[F.ravel()].astype(np.float32).ravel())
    ca = me.color_attributes.new("color", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", C.astype(np.float32).ravel())
    mi, k = np.zeros(len(F), np.int32), 0
    for i, s in enumerate(subs):
        me.materials.append(material(s["material"], ao))
        n = s["indexCount"] // 3
        mi[k:k + n] = i
        k += n
    me.polygons.foreach_set("material_index", mi)
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.normals_split_custom_set_from_vertices(to_b(N).astype(np.float32).tolist())
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o, meta, len(F)


def area(loc, target, size, power, color=(1, 1, 1), size_y=None):
    l = bpy.data.lights.new("a", "AREA")
    l.energy, l.color, l.size = power, color, size
    if size_y:
        l.shape, l.size_y = "RECTANGLE", size_y
    o = bpy.data.objects.new("a", l)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(o)
    return o


def world(strength=0.6, top=(0.75, 0.82, 0.95), low=(0.10, 0.10, 0.12)):
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    nt = w.node_tree
    tc, sx, cr = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeSeparateXYZ"), nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(tc.outputs["Generated"], sx.inputs[0])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -1
    nt.links.new(sx.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs[0], cr.inputs["Fac"])
    cr.color_ramp.elements[0].color, cr.color_ramp.elements[1].color = (*low, 1), (*top, 1)
    cr.color_ramp.elements[0].position, cr.color_ramp.elements[1].position = 0.42, 0.72
    nt.links.new(cr.outputs[0], nt.nodes["Background"].inputs["Color"])
    nt.nodes["Background"].inputs["Strength"].default_value = strength
    bpy.context.scene.world = w


def aim(cam, pts, direction, fov=24.0, margin=1.08, aspect=1.0, rise=None, lean=0.0):
    """Places the camera along `direction` (game space) so that all points fit.

    rise turns the picture until the forward axis of the item climbs to the right by that many degrees, lean just turns it
    clockwise."""
    d = Vector((direction[0], -direction[2], direction[1])).normalized()
    rot = (-d).to_track_quat("-Z", "Y") if abs(d.z) < 0.999 else Matrix.Identity(3).to_quaternion()
    if rise is not None:
        f = np.array(rot.to_matrix()).T @ np.array([0, 1.0, 0])
        lean = math.degrees(math.atan2(f[1], f[0])) - rise
    if lean:
        rot = rot @ Quaternion((0, 0, 1), math.radians(lean))
    R = np.array(rot.to_matrix())
    q = pts @ R  # camera space: x right, y up, z towards the viewer
    th = math.tan(math.radians(fov) / 2)
    tx, ty = th * min(1, aspect), th / max(1, aspect) if aspect > 1 else th
    if aspect > 1:
        tx, ty = th, th / aspect
    c = (q.min(0) + q.max(0)) / 2
    for _ in range(12):
        r = q - c
        dist = max((np.abs(r[:, 0]) * margin / tx + r[:, 2]).max(), (np.abs(r[:, 1]) * margin / ty + r[:, 2]).max())
        z = dist - r[:, 2]
        sx, sy = r[:, 0] / z, r[:, 1] / z
        c = c + np.array([(sx.max() + sx.min()) / 2 * dist, (sy.max() + sy.min()) / 2 * dist, 0])
    cam.data.sensor_fit = "HORIZONTAL" if aspect >= 1 else "VERTICAL"  # before the angle, which depends on it
    cam.data.angle = 2 * math.atan(th)
    cam.location = Vector(R @ (c + np.array([0, 0, dist])))
    cam.rotation_euler = rot.to_euler()
    cam.data.clip_start, cam.data.clip_end = max(dist * 0.02, 1e-3), dist * 10
    return dist


def setup(engine, w, h, samples):
    s = bpy.context.scene
    s.render.engine = engine
    if engine == "CYCLES":
        # On the CPU, see "GPU safety" in docs/ARCHITECTURE.md.
        s.cycles.device, s.cycles.samples, s.cycles.use_denoising = "CPU", samples, True
        s.cycles.max_bounces, s.cycles.transparent_max_bounces = 6, 16
    else:
        s.eevee.taa_render_samples = samples
        s.eevee.use_raytracing = True
    s.render.resolution_x, s.render.resolution_y = w, h
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.render.image_settings.file_format = "PNG"
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    s.collection.objects.link(cam)
    s.camera = cam
    return cam


def points(o):
    p = np.zeros(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", p)
    return p.reshape(-1, 3).astype(np.float64)


VIEWS = {"right": (1, 0.02, 0), "left": (-1, 0.02, 0), "fr": (0.72, 0.42, -0.80), "fl": (-0.72, 0.42, -0.80), "rr": (0.50, 0.55, 0.95), "rl": (-0.55, 0.50, 0.90), "front": (0, 0.05, -1), "back": (0, 0.05, 1), "top": (0.02, 1, 0.05), "low": (0.7, -0.45, -0.75)}


def shoot(path):
    """Renders a picture. Another program can make the GPU reset, so it tries again a few times."""
    bpy.context.scene.render.filepath = path
    for attempt in range(4):
        try:
            bpy.ops.render.render(write_still=True)
            return
        except RuntimeError as e:
            print(f"render failed (attempt {attempt + 1}): {str(e).splitlines()[0]}", flush=True)
            time.sleep(3 * (attempt + 1))
    sys.exit(f"giving up on {path}")


def sheet(out, names, size, views, lods, engine="BLENDER_EEVEE", samples=24):
    w, h = size
    cam = setup(engine, w, h, samples)
    world(0.55)
    info = {}
    for name in names:
        lights = []
        tiles = [(v, 0) for v in views] + [(views[min(1, len(views) - 1)], l) for l in lods]
        cur, obj = None, None
        for v, l in tiles:
            if l != cur:
                if obj:
                    bpy.data.objects.remove(obj)
                obj, meta, tris = load(name, l)
                cur = l
                pts = points(obj)
                info.setdefault(name, []).append(tris)
            if not lights:
                R = np.linalg.norm(pts - pts.mean(0), axis=1).max()
                c = tuple(pts.mean(0))
                k = R * R
                at = lambda x, y, z: (c[0] + x * R, c[1] + y * R, c[2] + z * R)
                lights = [area(at(3.2, -2.2, 3.6), c, R * 2.2, 260 * k), area(at(-3.6, -1.0, 1.8), c, R * 2.0, 90 * k, (0.75, 0.86, 1.0)), area(at(0.6, 4.0, 2.6), c, R * 2.0, 200 * k, (1.0, 0.94, 0.88)), area(at(0, 0.2, -4.0), c, R * 3.0, 34 * k)]
            aim(cam, pts, VIEWS[v], aspect=w / h)
            shoot(os.path.join(out, f"{name}__{v}_{l}.png"))
        bpy.data.objects.remove(obj)
        for x in lights:
            bpy.data.objects.remove(x)
    json.dump(info, open(os.path.join(out, "tris.json"), "w"))


# ---------------------------------------------------------------- back faces

def backface_material(name):
    """Grey in front and magenta behind. Glass is left out, two-sided cloth has no wrong side."""
    key = "check:" + ("clear" if "glass" in name or name in ("prop_clear", "prop_items_decal") else "two" if "twoSided" in LOCAL.get(name, {}).get("flags", []) else "one")
    m = bpy.data.materials.get(key)
    if m:
        return m
    m = bpy.data.materials.new(key)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out, mix = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeMixShader")
    a, b = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeEmission")
    a.inputs["Color"].default_value, b.inputs["Color"].default_value = (0.2, 0.2, 0.2, 1), (1, 0, 1, 1)
    if key == "check:clear":
        nt.links.new(nt.nodes.new("ShaderNodeBsdfTransparent").outputs[0], out.inputs["Surface"])
        m.surface_render_method = "BLENDED"
        return m
    if key == "check:one":
        nt.links.new(nt.nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"], mix.inputs[0])
    else:
        mix.inputs[0].default_value = 0
    nt.links.new(a.outputs[0], mix.inputs[1]), nt.links.new(b.outputs[0], mix.inputs[2]), nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def backfaces(out, names, size=(320, 260), lods=(0, 1, 2)):
    """Shows where the wrong side of a surface can be seen, and prints the share of such pixels in every view."""
    cam = setup("BLENDER_EEVEE", *size, 1)
    s = bpy.context.scene
    s.view_settings.view_transform, s.view_settings.look = "Standard", "None"
    world(0.0)
    s.render.film_transparent = True
    for name in names:
        for lod in lods:
            obj, meta, _ = load(name, lod)
            if lod >= len(meta["lods"]):
                bpy.data.objects.remove(obj)
                continue
            me, pts, found = obj.data, points(obj), []
            for i, slot in enumerate(obj.material_slots):
                me.materials[i] = backface_material(slot.material.name)
            # Sheets modelled as two faces back to back have no wrong side either.
            tri = np.empty(len(me.polygons) * 3, np.int32)
            me.loops.foreach_get("vertex_index", tri)
            q = np.round(pts[tri].reshape(-1, 3, 3) * 2e4).astype(np.int64)
            q = np.take_along_axis(q, np.lexsort((q[..., 2], q[..., 1], q[..., 0]), axis=1)[..., None], 1).reshape(-1, 9)
            _, inv, count = np.unique(q, axis=0, return_inverse=True, return_counts=True)
            me.materials.append(backface_material("prop_canopy_red"))
            idx = np.empty(len(me.polygons), np.int32)
            me.polygons.foreach_get("material_index", idx)
            idx[count[inv.reshape(-1)] > 1] = len(me.materials) - 1
            me.polygons.foreach_set("material_index", idx)
            for v, d in VIEWS.items():
                aim(cam, pts, d, aspect=size[0] / size[1])
                p = os.path.join(out, f"{name}__{v}_{lod}.png")
                shoot(p)
                im = bpy.data.images.load(p)
                q = np.empty(size[0] * size[1] * 4, np.float32)
                im.pixels.foreach_get(q)
                bpy.data.images.remove(im)
                q = q.reshape(-1, 4)
                solid = q[:, 3] > 0.5
                bad = (solid & (q[:, 0] > 0.6) & (q[:, 1] < 0.3)).sum() / max(solid.sum(), 1)
                if bad > 0.001:
                    found.append((bad, v))
                else:
                    os.remove(p)
            if found:
                print(f"back faces {name} LOD {lod}: " + " ".join(f"{v} {b:.1%}" for b, v in sorted(found, reverse=True)), flush=True)
            bpy.data.objects.remove(obj)


# ---------------------------------------------------------------- icons

# name: (direction to the camera in game space, field of view, turn). Weapons and other long things climb to the right by
# `rise` degrees, everything else leans clockwise by `lean`. LIFT brightens the darks, all-black items need more of it.
LIFT = {"hockeyStick": 0.64, "pucks": 0.80, "parka": 0.82}
SIDE, FRONT = (1.0, 0.34, -0.50), (0.50, 0.38, -0.88)
ICONS = {
    "hockeyStick": ((0.72, 0.34, -1.10), 40, dict(rise=44)),
    "frostbite": (SIDE, 22, dict(rise=22)), "flurry": (SIDE, 22, dict(rise=26)), "blizzard": (SIDE, 22, dict(rise=32)),
    "snowblower": (SIDE, 22, dict(rise=24)), "slapshot": (SIDE, 22, dict(rise=30)), "icicle": (SIDE, 22, dict(rise=34)),
    "teeCannon": (SIDE, 22, dict(rise=28)),
    "slushBomb": ((0.03, 0.20, -0.98), 22, dict(lean=9)), "steamCan": ((0.10, 0.32, -0.95), 22, dict(lean=12)), "squeakyToy": ((0.62, 0.95, -0.55), 24, dict(rise=48)),
    "icedCoffee": ((0.95, 0.34, -0.22), 22, dict(lean=8)), "pizzaSlice": ((0.55, 1.05, -0.42), 26, dict(rise=-28)), "carePackage": ((0.42, 0.55, -0.88), 24, {}), "handWarmers": ((0.22, 0.12, -0.95), 22, {}),
    "hoodie": ((0.24, 0.85, -0.70), 24, {}), "parka": ((0.24, 0.80, -0.72), 24, {}), "goaliePads": ((0.34, 0.24, -0.95), 24, {}),
    "pellets": ((0.93, 0.40, -0.42), 22, {}), "slush": (FRONT, 22, {}), "pucks": (FRONT, 22, {}), "icicles": ((0.55, 0.80, -0.80), 24, dict(lean=-22)), "shirts": ((0.85, 0.50, -0.62), 24, {}),
}


def write_png(path, rgba):
    """8-bit RGBA picture from an (h, w, 4) array."""
    h, w = rgba.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgba.reshape(h, -1)], 1).tobytes()
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + chunk(b"sRGB", b"\0") + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def blur(a, r):
    """Gaussian blur of a single channel."""
    x = np.arange(-math.ceil(3 * r), math.ceil(3 * r) + 1)
    k = np.exp(-x * x / (2 * r * r))
    k /= k.sum()
    for ax in (0, 1):
        a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, len(k) // 2, mode="constant"), k, "valid"), ax, a)
    return a


def finish(path, out, side=256, lift=0.86, glow=0.42):
    """Reduces a render to the icon size in linear light, brightens the darks and puts a faint cold halo behind it."""
    im = bpy.data.images.load(path)
    im.colorspace_settings.name, im.alpha_mode = "Non-Color", "CHANNEL_PACKED"
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    a = a.reshape(h, w, 4)[::-1].astype(np.float64)
    c, al = a[..., :3], a[..., 3:]
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    k = w // side
    box = lambda q: q[: side * k, : side * k].reshape(side, k, side, k, -1).mean((1, 3))
    p, al = box(c * al), np.clip(box(al), 0, 1)
    c = p / np.maximum(al, 1e-4)
    # Matte black has to stay visible on dark slots.
    lum = (c @ (0.2126, 0.7152, 0.0722))[..., None]
    c = c * (np.maximum(lum, 1e-5) ** lift / np.maximum(lum, 1e-5))
    p = c * al
    halo = (np.clip(blur(al[..., 0], 2.2) * 1.5, 0, 1) * glow)[..., None]
    p = p + (1 - al) * halo * np.array([0.60, 0.80, 1.0])
    al = al + (1 - al) * halo
    c = np.clip(p / np.maximum(al, 1e-4), 0, 1)
    c = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    write_png(out, np.round(np.concatenate([c, al], 2) * 255).astype(np.uint8))


def icons(out, names, samples=96, side=256, over=3):
    """One transparent picture per ItemKind, lit by the same studio, which is fixed to the camera."""
    cam = setup("CYCLES", side * over, side * over, samples)
    s = bpy.context.scene
    s.render.film_transparent = True
    s.view_settings.view_transform, s.view_settings.look = "Khronos PBR Neutral", "None"
    s.view_settings.exposure = 0.15
    s.render.image_settings.color_mode, s.render.image_settings.color_depth = "RGBA", "16"
    world(0.55, (0.80, 0.88, 1.0), (0.16, 0.17, 0.20))
    for name in names:
        d, fov, turn = ICONS[name]
        obj, _, _ = load(name, 0, ao=0.35)
        pts = points(obj)
        aim(cam, pts, d, fov, 1.10, **turn)
        bpy.context.view_layer.update()
        M = cam.matrix_world
        c = Vector((pts.min(0) + pts.max(0)) / 2)
        R = float(np.linalg.norm(pts - np.array(c), axis=1).max())
        # x right, y up, z towards the camera, in multiples of the item's radius
        at = lambda x, y, z: c + M.to_3x3() @ Vector((x, y, z)) * R
        k = R * R
        lights = [
            area(at(-2.4, 2.6, 3.0), c, R * 2.4, 330 * k, (1.0, 0.97, 0.93)),                 # key
            area(at(3.6, 0.2, 2.6), c, R * 2.6, 95 * k, (0.80, 0.88, 1.0)),                    # fill
            area(at(3.0, 1.6, -2.4), c, R * 1.4, 420 * k, (0.78, 0.90, 1.0), R * 3.0),         # rim on the right
            area(at(-3.0, 0.8, -2.6), c, R * 1.4, 330 * k, (0.84, 0.93, 1.0), R * 3.0),        # rim on the left
            area(at(0.2, 3.8, -0.8), c, R * 3.0, 260 * k),                                     # top
        ]
        tmp = os.path.join(tempfile.gettempdir(), f"hf_icon_{os.getpid()}.png")
        shoot(tmp)
        lift = LIFT.get(name, 0.86)
        finish(tmp, os.path.join(out, name + ".png"), side, lift, 0.42 if lift > 0.7 else 0.80)
        os.remove(tmp)
        bpy.data.objects.remove(obj)
        for l in lights:
            bpy.data.objects.remove(l)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    mode, TEX, out = argv[0], os.path.abspath(argv[1]), os.path.abspath(argv[2])
    rest = argv[3:]
    opt = {}
    for k in ("--size", "--views", "--lods", "--engine", "--samples", "--missing"):
        if k in rest:
            i = rest.index(k)
            opt[k] = rest[i + 1]
            del rest[i:i + 2]
    os.makedirs(out, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if mode == "sheet":
        size = tuple(int(v) for v in opt.get("--size", "560x400").split("x"))
        lods = [int(v) for v in opt.get("--lods", "1,2").split(",") if v]
        sheet(out, rest, size, opt.get("--views", "right,fr,rr").split(","), lods, opt.get("--engine", "BLENDER_EEVEE"), int(opt.get("--samples", 24)))
    elif mode == "backfaces":
        backfaces(out, rest, tuple(int(v) for v in opt.get("--size", "320x260").split("x")), [int(v) for v in opt.get("--lods", "0,1,2").split(",")])
    elif mode == "icons":
        rest = rest or list(ICONS)
        if "--missing" in opt:
            rest = [n for n in rest if not os.path.exists(os.path.join(out, n + ".png"))]
        icons(out, rest, int(opt.get("--samples", 96)))
