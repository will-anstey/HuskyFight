"""Contact sheets of finished prop files, read back from the .hfa so that they show what the game loads.

Blender --background --factory-startup --python Tools/blender/props_preview.py -- out.png [options] names...

Each row: the prop beside a 1.8 m figure at true scale, three close views, then every lower LOD.
  --dir DIR      where the meshes are (default Assets/props)
  --cell W,H     cell size in pixels (default 300,300)
  --yaws a,b,c   view angles (default 35,215,90)
  --pitch P      camera pitch in degrees (default 16)
  --foliage F    0..1, share of leaf cards to keep (default 1)
  --tex DIR      PNG files named after materials, used instead of flat colours
  --ao           show baked occlusion only
  --wrap N       start a new row after N cells, for long vehicles
  --boxes        draw the collision boxes over the first close view
  --wire         draw triangle edges
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

import props_lib as L  # noqa: E402
import props_materials as PM  # noqa: E402
from props_lib import hfa  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]


def opt(name, default):
    if name in argv:
        i = argv.index(name)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


DIR = opt("--dir", os.path.join(L.ROOT, "Assets/props"))
CW, CH = (int(x) for x in opt("--cell", "300,300").split(","))
YAWS = [float(x) for x in opt("--yaws", "35,215,90").split(",")]
PITCH = math.radians(float(opt("--pitch", "16")))
WRAP = int(opt("--wrap", "99"))
FOLIAGE = float(opt("--foliage", "1"))
TEX = opt("--tex", os.path.join(os.environ.get("CLAUDE_JOB_DIR", "/tmp"), "tmp/props/tex"))
AO, BOXES, WIRE = ("--ao" in argv), ("--boxes" in argv), ("--wire" in argv)
argv = [a for a in argv if not a.startswith("--")]
OUT, NAMES = argv[0], argv[1:]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
_mats = {}


def material(name):
    if name in _mats:
        return _mats[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    if name in PM.PREVIEW:
        h, rough, metal, emit = PM.PREVIEW[name]
        col = PM._srgb(h)
    elif name in PM.MATERIALS:
        d = PM.MATERIALS[name]
        col, rough, metal, emit = d["baseColor"][:3], d["roughness"], d["metallic"], max(d.get("emissive", [0])) / 2
    else:
        print("PREVIEW missing colour for", name)
        col, rough, metal, emit = (1, 0, 1), 0.5, 0, 0
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "Col"
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(at.outputs["Color"], sep.inputs["Color"])
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "SCALE"
    img = os.path.join(TEX, name + ".png")
    if AO:
        mul.inputs[0].default_value = (0.8, 0.8, 0.8)
    elif os.path.exists(img):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(img, check_existing=True)
        nt.links.new(t.outputs["Color"], mul.inputs[0])
        if t.image.depth == 32:
            r = nt.nodes.new("ShaderNodeMath")
            r.operation, r.inputs[1].default_value = "GREATER_THAN", 0.5
            nt.links.new(t.outputs["Alpha"], r.inputs[0])
            nt.links.new(r.outputs[0], b.inputs["Alpha"])
    else:
        mul.inputs[0].default_value = col
    nt.links.new(sep.outputs["Red"], mul.inputs["Scale"])
    nt.links.new(mul.outputs[0], b.inputs["Base Color"])
    if emit and not AO:
        b.inputs["Emission Color"].default_value = (*col, 1)
        b.inputs["Emission Strength"].default_value = emit
    m.use_backface_culling = not name.startswith(("leaves", "needles", "ivy")) and "twoSided" not in PM.MATERIALS.get(name, {}).get("flags", [])
    _mats[name] = m
    return m


def to_blender(p):
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)


def mesh_of(name, meta, a, lod):
    me = bpy.data.meshes.new(f"{name}_{lod}")
    tris, mats, slots = [], [], []
    for s in meta["lods"][lod]["submeshes"]:
        t = a["index"][s["indexOffset"]:s["indexOffset"] + s["indexCount"]].reshape(-1, 3).astype(int)
        if FOLIAGE < 1 and s["material"].startswith("leaves"):
            t = t[a["color"][t[:, 0], 3] < FOLIAGE * 255]
        tris.append(t)
        slots += [len(mats)] * len(t)
        mats.append(s["material"])
    tris = np.concatenate(tris)
    used, inv = np.unique(tris.reshape(-1), return_inverse=True)
    if not len(used):
        return me, 0
    tris = inv.reshape(-1, 3)
    me.from_pydata(to_blender(a["position"][used]).tolist(), [], tris.tolist())
    for m in mats:
        me.materials.append(material(m))
    me.polygons.foreach_set("material_index", slots)
    me.polygons.foreach_set("use_smooth", [True] * len(tris))
    uv = me.uv_layers.new(name="UVMap")
    loop_v = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loop_v)
    q = a["uv"][used][loop_v].astype(np.float32).copy()
    q[:, 1] = 1 - q[:, 1]
    uv.data.foreach_set("uv", q.reshape(-1))
    c = me.attributes.new("Col", "FLOAT_COLOR", "POINT")
    c.data.foreach_set("color", (a["color"][used].astype(np.float32) / 255).reshape(-1))
    me.normals_split_custom_set_from_vertices(to_blender(a["normal"][used]).tolist())
    return me, len(tris)


def figure():
    p = L.Prop("figure")
    p.material = "drywall_white"
    p.sphere((0, 1.67, 0), 0.115, 12, 8, squash=(0.85, 1.12, 1))
    p.rbox((0, 1.24, 0), (0.42, 0.56, 0.22), 0.08)
    p.rbox((0, 0.93, 0), (0.34, 0.2, 0.21), 0.07)
    for s in (-1, 1):
        p.tube([(s * 0.095, 0.9, 0), (s * 0.1, 0.48, -0.01), (s * 0.1, 0.05, 0.02)], 0.065, 8)
        p.box((s * 0.1, 0.035, -0.05), (0.09, 0.07, 0.26), 0.015)
        p.tube([(s * 0.235, 1.44, 0), (s * 0.27, 1.13, 0.01), (s * 0.27, 0.86, -0.04)], 0.042, 8)
    d = L.compile_lod(p, dict(ao=0.3, ground=False, wall=None, ceiling=None, rays=8, ao_power=1, ao_min=0.5, dirt=0))
    t = d["subs"]["drywall_white"]
    return dict(lods=[dict(submeshes=[dict(material="drywall_white", indexOffset=0, indexCount=len(t) * 3)])]), dict(
        position=d["position"], normal=d["normal"], uv=d["uv"], color=d["color"], index=t.reshape(-1))


# Camera frame: orthographic, looking along +Y and down. Cells sit in its image plane, each at its own depth
# so that no cell can shade another.
R_cam = Matrix.Rotation(-PITCH, 3, "X")
cam_right, cam_fwd, cam_up = R_cam @ Vector((1, 0, 0)), R_cam @ Vector((0, 1, 0)), R_cam @ Vector((0, 0, 1))
PPU = 100.0                      # pixels per scene unit


class Depths(dict):
    def __missing__(self, k):
        self[k] = 60.0 * (len(self) + 1)
        return self[k]


DEPTH = Depths()


def spot(col, row, dx, base):
    x, y = (col + 0.5) * CW / PPU + dx, -(row + 1) * CH / PPU + base
    return cam_right * x + cam_up * y + cam_fwd * DEPTH[(col, row)]


def place(me, col, row, scale, yaw, base, dx=0.0, off=(0, 0, 0)):
    """base: height of the pivot above the cell's bottom, in scene units."""
    ob = bpy.data.objects.new(me.name, me)
    ob.matrix_world = (Matrix.Translation(spot(col, row, dx, base)) @ Matrix.Rotation(math.pi - math.radians(yaw), 4, "Z")
                       @ Matrix.Scale(scale, 4) @ Matrix.Translation(Vector((-off[0], off[2], -off[1]))))
    scene.collection.objects.link(ob)
    if WIRE:
        w = ob.modifiers.new("w", "WIREFRAME")
        w.thickness, w.use_replace = 0.010 / scale, False
        w.use_even_offset = False
        w.material_offset = len(me.materials)
        if "wire" not in _mats:
            _mats["wire"] = flat_material("wire", (0.02, 0.02, 0.02))
        me.materials.append(_mats["wire"])
        w.material_offset = len(me.materials) - 1
    return ob


def flat_material(name, color, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = 0.95
    if emit:
        b.inputs["Base Color"].default_value = (0, 0, 0, 1)
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    return m


GROUND, LABEL = flat_material("ground", (0.36, 0.37, 0.39)), flat_material("label", (1, 0.92, 0.35), 1.0)


def ground(col, row, base):
    me = bpy.data.meshes.new("ground")
    # Fills the cell from its bottom edge to three quarters of its height.
    w, f, b = CW / PPU / 2, base / math.sin(PITCH), (0.75 * CH / PPU - base) / math.sin(PITCH)
    me.from_pydata([(-w, -f, 0), (w, -f, 0), (w, b, 0), (-w, b, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(GROUND)
    ob = bpy.data.objects.new("ground", me)
    ob.location = spot(col, row, 0, base) - Vector((0, 0, 0.004))
    scene.collection.objects.link(ob)


def label(text, col, row, size=0.13):
    cu = bpy.data.curves.new("t", "FONT")
    cu.body, cu.size = text, size
    cu.materials.append(LABEL)
    ob = bpy.data.objects.new("t", cu)
    p = cam_right * (col * CW / PPU + 0.06) + cam_up * (-row * CH / PPU - 0.17) - cam_fwd * 20
    ob.matrix_world = Matrix.Translation(p) @ (R_cam.to_4x4() @ Matrix.Rotation(math.pi / 2, 4, "X"))
    scene.collection.objects.link(ob)


def outline(b, col, row, scale, yaw, base, off):
    c, q = b["center"], b["half"]
    bm = bpy.data.meshes.new("b")
    v = [(sx * q[0], sy * q[2], sz * q[1]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    ry = Matrix.Rotation(-b["yaw"], 3, "Z")
    v = [tuple(ry @ Vector(k) + Vector((c[0], -c[2], c[1]))) for k in v]
    bm.from_pydata(v, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    bm.materials.append(LABEL)
    ob = bpy.data.objects.new("b", bm)
    ob.matrix_world = (Matrix.Translation(spot(col, row, 0, base)) @ Matrix.Rotation(math.pi - math.radians(yaw), 4, "Z")
                       @ Matrix.Scale(scale, 4) @ Matrix.Translation(Vector((-off[0], off[2], -off[1]))))
    m = ob.modifiers.new("w", "WIREFRAME")
    m.thickness = 0.02 / scale
    scene.collection.objects.link(ob)


fig_meta, fig_arr = figure()
fig_mesh, _ = mesh_of("figure", fig_meta, fig_arr, 0)
ncols, nrows = 1, 0
cp, sp, pad = math.cos(PITCH), math.sin(PITCH), 0.90
uw, uh = CW / PPU, CH / PPU - 0.26
for name in NAMES:
    row = nrows
    kind, meta, a = hfa.read(os.path.join(DIR, name + ".hfa"))
    lo, hi = np.array(meta["bounds"]["min"]), np.array(meta["bounds"]["max"])
    w, h, d = hi - lo
    mid = (lo + hi) / 2
    shots = [(y, 0) for y in YAWS] + [(YAWS[0], i) for i in range(1, len(meta["lods"]))]
    # True scale beside the figure. Hanging props are shown below a 2.8 m ceiling.
    lift = 2.8 if hi[1] <= 0.05 else 0.0
    span = math.hypot(w, d) if max(w, d) <= 4 * h else max(w, d)
    tall = max(1.85, hi[1] + lift)
    s = min(pad * uw / (span + 0.85), pad * uh / (tall * cp + max(d, 0.4) * sp + 0.05))
    base = 0.08 + s * (max(d, 0.4) / 2 * sp + max(0, -lo[1] - lift) * cp)
    me0, _ = mesh_of(name, meta, a, 0)
    ground(0, row, base)
    left = -pad * uw / 2
    place(fig_mesh, 0, row, s, 20, base, dx=left + 0.32 * s)
    place(me0, 0, row, s, YAWS[0], base + lift * s * cp, dx=left + (0.75 + span / 2) * s, off=(mid[0], 0, mid[2]))
    # Close views, fitted to the cell for each angle.
    for i, (yaw, lod) in enumerate(shots):
        cx, cy = (i + 1) % WRAP, row + (i + 1) // WRAP
        me, n = mesh_of(name, meta, a, lod)
        ry = math.radians(yaw)
        aw, ad = abs(w * math.cos(ry)) + abs(d * math.sin(ry)), abs(w * math.sin(ry)) + abs(d * math.cos(ry))
        s2 = min(pad * uw / aw, pad * uh / (h * cp + ad * sp))
        b2 = 0.06 + s2 * (ad / 2 * sp - lo[1] * cp)
        off = (mid[0], 0, mid[2])
        place(me, cx, cy, s2, yaw, b2, off=off)
        if BOXES and i == 0:
            for b in meta.get("collision") or []:
                outline(b, cx, cy, s2, yaw, b2, off)
        if lo[1] < 0.3 and hi[1] > 0.05:
            ground(cx, cy, b2)
        label(f"LOD{lod} {n} tris" if (lod or i == 0) else f"yaw {yaw:.0f}", cx, cy)
    label(f"{name}  {w:.2f} x {h:.2f} x {d:.2f}", 0, row, 0.12)
    ncols = max(ncols, min(WRAP, len(shots) + 1))
    nrows += len(shots) // WRAP + 1

W, H = ncols * CW, nrows * CH
cam = bpy.data.cameras.new("c")
cam.type = "ORTHO"
cam.ortho_scale = max(W, H) / PPU
cam.clip_start, cam.clip_end = 0.1, 60.0 * (len(DEPTH) + 4) + 200
co = bpy.data.objects.new("c", cam)
co.matrix_world = (Matrix.Translation(cam_right * (W / PPU / 2) - cam_up * (H / PPU / 2) - cam_fwd * 60)
                   @ (R_cam.to_4x4() @ Matrix.Rotation(math.pi / 2, 4, "X")))
scene.collection.objects.link(co)
scene.camera = co


def sun(rx, rz, power, color, shadow=True, angle=0.03):
    l = bpy.data.lights.new("s", "SUN")
    l.energy, l.color, l.use_shadow, l.angle = power, color, shadow, angle
    o = bpy.data.objects.new("s", l)
    o.rotation_euler = (math.radians(rx), 0, math.radians(rz))
    scene.collection.objects.link(o)


wd = bpy.data.worlds.new("w")
wd.use_nodes = True
nt = wd.node_tree
bg = nt.nodes["Background"]
if AO:
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
else:
    sun(48, -38, 3.2, (1, 0.96, 0.9))
    sun(60, 130, 0.7, (0.75, 0.85, 1), shadow=False)
    geo, sep = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp, mr = nt.nodes.new("ShaderNodeValToRGB"), nt.nodes.new("ShaderNodeMapRange")
    nt.links.new(geo.outputs["Generated"], sep.inputs[0])
    mr.inputs[1].default_value, mr.inputs[2].default_value = -1, 1
    nt.links.new(sep.outputs["Z"], mr.inputs[0])
    nt.links.new(mr.outputs[0], ramp.inputs[0])
    ramp.color_ramp.elements[0].color = (0.10, 0.10, 0.11, 1)
    ramp.color_ramp.elements[1].color = (0.75, 0.85, 1.0, 1)
    for at, c in ((0.5, (0.42, 0.45, 0.50, 1)), (0.56, (0.85, 0.90, 0.98, 1))):
        ramp.color_ramp.elements.new(at).color = c
    nt.links.new(ramp.outputs[0], bg.inputs["Color"])
bg.inputs["Strength"].default_value = 1.0 if AO else 0.75
scene.world = wd

scene.render.engine = "BLENDER_EEVEE"
scene.eevee.taa_render_samples = 24
scene.view_settings.view_transform = "Standard" if AO else "Khronos PBR Neutral"
scene.render.resolution_x, scene.render.resolution_y = W, H
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = os.path.abspath(OUT)
bpy.ops.render.render(write_still=True)
print("SHEET", OUT, W, H)
