"""Renders campus chunks with flat material colours, to judge shapes and proportions without the game.

    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python Tools/campus/preview_blender.py -- \
        --out /tmp/a.png --view quad [--view x,y,z,yaw,pitch,fov ...] [--only ell_hall,isec] [--lod auto|0|1|2|3] [--size 1280x720]
        [--world Assets/world] [--samples 24] [--no-interior] [--ground] [--sun azimuth,elevation] [--clay]

With several views the names are appended to the output name. yaw and pitch are in degrees, yaw 0 looks north, clockwise.
"""
import argparse
import glob
import json
import math
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import hfa  # noqa: E402
import styles  # noqa: E402

ROOT = styles.ROOT
VIEWS = {
    "quad": (16.0, 1.7, -152.0, 158, 9, 70), "ell": (24.0, 1.7, -128.0, 170, 14, 60), "centennial": (-165.0, 1.7, 205.0, 40, 6, 70), "snell": (40.0, 1.7, -2.0, 200, 10, 70),
    "isec_bridge": (60.0, 8.0, 118.0, 105, 6, 65), "huntington": (-60.0, 1.7, -132.0, 95, 7, 70), "aerial_n": (-150.0, 120.0, -330.0, 155, -25, 55),
    "aerial_s": (150.0, 150.0, 460.0, -25, -28, 55), "aerial_w": (-520.0, 140.0, 260.0, 75, -20, 55), "exp": (125.0, 3.0, 262.0, -55, 14, 70), "wv": (-250.0, 1.7, 120.0, 290, 12, 80),
}
GUESS = {
    "brick_red": "#8E4A3A", "brick_tan": "#B08A63", "brick_dark": "#5A3A32", "brick_grey_glazed": "#B9BBB6", "brick_buff": "#C6A878", "concrete_smooth": "#B2AEA6", "concrete_board": "#A5A198",
    "concrete_panel": "#C2BFB8", "limestone": "#CFC8B8", "granite_grey": "#9A9894", "granite_dark": "#4A4A4C", "terracotta_panel": "#8E4F38", "metal_panel_silver": "#B9BDC0",
    "metal_panel_bronze": "#6B5642", "metal_panel_dark": "#33363A", "metal_fin_bronze": "#8A7358", "stucco_cream": "#DCD3BD", "roof_membrane": "#C9CACA", "roof_gravel": "#8E8A82",
    "roof_shingle": "#4A4745", "roof_slate": "#4C5058", "roof_copper": "#6FA08C", "window_frame_dark": "#2B2C2E", "window_frame_white": "#E6E5E0", "window_frame_bronze": "#54463A",
    "asphalt": "#3A3B3D", "concrete_sidewalk": "#A8A59E", "brick_paver_red": "#8C4B3E", "grass_lawn": "#5C7038", "metal_black": "#1C1C1E", "metal_galvanized": "#A9AFB3", "metal_grey": "#8A8E92",
    "metal_white": "#E4E4E2", "chrome": "#C8CACC", "light_panel": "#FFF6E0", "light_warm": "#FFD9A0", "cmu_painted": "#D9D6CC", "drywall_white": "#E6E3DC", "glass_opaque": "#2A3438",
}


def lin(h):
    return [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))]


def defs():
    out = {}
    for p in glob.glob(os.path.join(ROOT, "Assets/**/materials*.json"), recursive=True):
        try:
            out.update(json.load(open(p)))
        except ValueError:
            pass
    out.update(styles.MATERIALS)
    return out


DEFS = defs()
CACHE = {}


def material(name):
    if name in CACHE:
        return CACHE[name]
    m = bpy.data.materials.new(name)
    m.use_backface_culling = True
    m.use_nodes = True
    n = m.node_tree.nodes
    b = n.get("Principled BSDF")
    d = DEFS.get(name, {})
    c = d.get("averageAlbedo") or (d.get("baseColor") or lin(GUESS.get(name, "#9A9A9A")))[:3]
    if ARGS.clay:
        c = [0.55, 0.55, 0.55]
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = d.get("roughness", 0.7) or 0.7
    b.inputs["Metallic"].default_value = 0.0 if "orm" in d else d.get("metallic", 0.0)
    e = d.get("emissive")
    if e:
        b.inputs["Emission Color"].default_value = (*e, 1)
        b.inputs["Emission Strength"].default_value = 0.35
    if name in ("glass_clear", "glass_tinted", "glass_frosted"):
        links = m.node_tree.links
        t, g, mix = n.new("ShaderNodeBsdfTransparent"), n.new("ShaderNodeBsdfGlossy"), n.new("ShaderNodeMixShader")
        t.inputs[0].default_value = (0.80, 0.88, 0.87, 1) if name == "glass_clear" else (0.42, 0.55, 0.56, 1)
        g.inputs["Roughness"].default_value = 0.02
        f = n.new("ShaderNodeFresnel")
        f.inputs[0].default_value = 1.6
        links.new(f.outputs[0], mix.inputs[0])
        links.new(t.outputs[0], mix.inputs[1])
        links.new(g.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], n["Material Output"].inputs[0])
    if name == "glass_opaque" or name.startswith("bld_glass"):
        b.inputs["Roughness"].default_value = 0.05
    # one-sided like in the game: back faces are invisible to the camera
    links = m.node_tree.links
    geo, tr, mx, lp, mul = n.new("ShaderNodeNewGeometry"), n.new("ShaderNodeBsdfTransparent"), n.new("ShaderNodeMixShader"), n.new("ShaderNodeLightPath"), n.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    out = n["Material Output"]
    src = out.inputs[0].links[0].from_socket
    links.new(geo.outputs["Backfacing"], mul.inputs[0])
    links.new(lp.outputs["Is Camera Ray"], mul.inputs[1])
    links.new(mul.outputs[0], mx.inputs[0])
    links.new(src, mx.inputs[1])
    links.new(tr.outputs[0], mx.inputs[2])
    links.new(mx.outputs[0], out.inputs[0])
    CACHE[name] = m
    return m


PROPS = {}


def prop(name):
    """Mesh data of a prop's first LOD, or None."""
    if name not in PROPS:
        p = os.path.join(ROOT, "Assets/props", name + ".hfa")
        PROPS[name] = None
        if os.path.exists(p):
            _, meta, a = hfa.read(p)
            PROPS[name] = build(name, a, meta["lods"][0]["submeshes"])
    return PROPS[name]


def build(name, a, subs):
    subs = [s for s in subs if s["indexCount"]]
    if not subs:
        return None
    idx = np.concatenate([a["index"].reshape(-1)[s["indexOffset"]:s["indexOffset"] + s["indexCount"]] for s in subs]).astype(np.int64)
    used, inv = np.unique(idx, return_inverse=True)
    p = a["position"][used]
    v = np.column_stack([p[:, 0], -p[:, 2], p[:, 1]]).astype(np.float32)
    me = bpy.data.meshes.new(name)
    t = len(idx) // 3
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.reshape(-1))
    me.loops.add(len(idx))
    me.loops.foreach_set("vertex_index", inv.astype(np.int32))
    me.polygons.add(t)
    me.polygons.foreach_set("loop_start", np.arange(t, dtype=np.int32) * 3)
    mi = np.concatenate([np.full(s["indexCount"] // 3, k, np.int32) for k, s in enumerate(subs)])
    for s in subs:
        me.materials.append(material(s["material"]))
    me.polygons.foreach_set("material_index", mi)
    me.polygons.foreach_set("use_smooth", np.ones(t, bool))
    me.update(calc_edges=True)
    n = a["normal"][used]
    nv = np.column_stack([n[:, 0], -n[:, 2], n[:, 1]]).astype(np.float32)
    me.normals_split_custom_set_from_vertices(nv)
    return me


def distance(b, cam):
    lo, hi = np.array(b["min"]), np.array(b["max"])
    return float(np.linalg.norm(np.maximum(np.maximum(lo - cam, cam - hi), 0)))


def load(path, cam):
    _, meta, a = hfa.read(path)
    out = []
    for k, s in enumerate(meta["sections"]):
        d = distance(s["bounds"], cam)
        if s["role"] == "interior" and (ARGS.no_interior or (ARGS.lod == "auto" and d > s.get("drawDistance", 60))):
            continue
        if len(a.get("inst_section", [])):
            import mathutils
            for j in np.flatnonzero(a["inst_section"] == k):
                pm = prop(meta["prefabs"][a["inst_prefab"][j]])
                if pm is None:
                    continue
                m = a["inst_transform"][j].reshape(3, 4)
                g = mathutils.Matrix([list(m[0]), list(m[1]), list(m[2]), [0, 0, 0, 1]])
                c = mathutils.Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))       # game to Blender
                o = bpy.data.objects.new("inst", pm)
                o.matrix_world = c @ g @ c.inverted()
                out.append(o)
        if not s["lods"]:
            continue
        if ARGS.lod == "auto":
            l = next((q for q in s["lods"] if d < q["maxDistance"]), None)
            if l is None:
                continue
        else:
            l = s["lods"][min(int(ARGS.lod), len(s["lods"]) - 1)]
        me = build(meta["id"] + "/" + s["name"], a, l["submeshes"])
        if me:
            out.append(bpy.data.objects.new(me.name, me))
    # doors, closed
    if not ARGS.no_doors:
        for d in meta.get("doors") or []:
            if np.linalg.norm(np.array(d["position"]) - cam) > 120:
                continue
            leaves = 2 if d["kind"] == "double" else 1
            w = d["width"] / leaves
            for j in range(leaves):
                me = bpy.data.meshes.new("door")
                x0 = -d["width"] / 2 + j * w
                r = [(x0 + 0.02, 0.02), (x0 + w - 0.02, 0.02), (x0 + w - 0.02, d["height"] - 0.02), (x0 + 0.02, d["height"] - 0.02)]
                i = [(x0 + 0.12, 0.28), (x0 + w - 0.12, 0.28), (x0 + w - 0.12, d["height"] - 0.12), (x0 + 0.12, d["height"] - 0.12)]
                me.from_pydata([(x, y, z) for y in (0.0,) for x, z in r + i], [], [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)])
                me.materials.append(DOOR(d["prefab"]))
                me.materials.append(DOOR("glass" if "glass" in d["prefab"] else d["prefab"]))
                me.polygons[4].material_index = 1
                o = bpy.data.objects.new("door", me)
                x, y, z = d["position"]
                o.location = (x, -z, y)
                o.rotation_euler = (0, 0, -d["yaw"])
                out.append(o)
    return out


def DOOR(name):
    k = "door " + name
    if k not in CACHE:
        m = bpy.data.materials.new(k)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.02, 0.025, 0.03, 1) if name == "glass" else (0.05, 0.045, 0.04, 1) if "glass" in name else (0.25, 0.26, 0.27, 1)
        b.inputs["Roughness"].default_value = 0.05 if name == "glass" else 0.4
        CACHE[k] = m
    return CACHE[k]


def scene():
    s = bpy.context.scene
    for o in list(s.collection.objects):
        bpy.data.objects.remove(o)
    s.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "METAL"
    c = s.cycles
    c.device = "GPU"
    c.samples = ARGS.samples
    c.use_denoising = True
    c.max_bounces = 5
    c.transparent_max_bounces = 24
    s.render.resolution_x, s.render.resolution_y = (int(v) for v in ARGS.size.split("x"))
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.view_settings.exposure = ARGS.exposure
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    nt = w.node_tree
    az, el = (float(v) for v in ARGS.sun.split(","))
    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "NISHITA"
    except TypeError:
        pass
    sky.sun_elevation, sky.sun_rotation = math.radians(el), math.radians(az)
    sky.sun_disc = False
    nt.links.new(sky.outputs[0], nt.nodes["Background"].inputs[0])
    nt.nodes["Background"].inputs[1].default_value = 0.10
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle, sun.data.color = 3.2, 0.01, (1.0, 0.93, 0.84)
    sun.rotation_euler = (math.radians(90 - el), 0, math.radians(180 - az))
    s.collection.objects.link(sun)
    return s


def main():
    s = scene()
    files = sorted(glob.glob(os.path.join(ARGS.world, "chunks", "*.hfa")))
    if ARGS.only:
        keep = set(ARGS.only.split(","))
        files = [f for f in files if os.path.basename(f)[:-4] in keep]
    if ARGS.ground:
        me = bpy.data.meshes.new("ground")
        me.from_pydata([(-900, -900, -0.01), (900, -900, -0.01), (900, 900, -0.01), (-900, 900, -0.01)], [], [(0, 1, 2, 3)])
        me.materials.append(material("concrete_sidewalk"))
        s.collection.objects.link(bpy.data.objects.new("ground", me))
    loaded, last = [], None
    for v in ARGS.view or ["quad"]:
        q = VIEWS.get(v) or tuple(float(x) for x in v.split(","))
        x, y, z, yaw, pitch, fov = (*q, 65)[:6]
        cam = np.array([x, y, z])
        if last is None or ARGS.lod == "auto":
            for o in loaded:
                bpy.data.objects.remove(o)
            loaded = [o for f in files for o in load(f, cam)]
            for o in loaded:
                s.collection.objects.link(o)
            last = v
        c = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        c.data.sensor_fit, c.data.angle, c.data.clip_end = "VERTICAL", math.radians(fov), 5000
        c.location = (x, -z, y)
        c.rotation_euler = (math.radians(90 + pitch), 0, -math.radians(yaw))
        s.collection.objects.link(c)
        s.camera = c
        stem, ext = os.path.splitext(ARGS.out)
        s.render.filepath = ARGS.out if len(ARGS.view or []) < 2 else f"{stem}_{v if v in VIEWS else len(glob.glob(stem + '_*'))}{ext}"
        bpy.ops.render.render(write_still=True)
        print("rendered", s.render.filepath, "triangles", sum(len(o.data.polygons) for o in loaded if o.type == "MESH"), flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--view", action="append")
ap.add_argument("--only", default="")
ap.add_argument("--lod", default="auto")
ap.add_argument("--size", default="1280x720")
ap.add_argument("--world", default=os.path.join(ROOT, "Assets/world"))
ap.add_argument("--samples", type=int, default=24)
ap.add_argument("--exposure", type=float, default=0.0)
ap.add_argument("--sun", default="215,24")
ap.add_argument("--no-interior", action="store_true")
ap.add_argument("--no-doors", action="store_true")
ap.add_argument("--ground", action="store_true")
ap.add_argument("--clay", action="store_true")
ARGS = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
main()
