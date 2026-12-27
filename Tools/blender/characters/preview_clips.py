"""Contact sheets of clips: 8 frames from the side and from the front three-quarter view.

Blender --background --factory-startup --python Tools/blender/characters/preview_clips.py -- [--skin name] [--views side,front] clip ...
Clips are read from Assets/characters/anims.hfa, or from cache/clips.npz when --cache is given.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np

import paths
import preview
import rig

sys.path.insert(0, os.path.join(paths.HERE, "anim"))


def dummy():
    """The reference body, tinted by side."""
    import author
    r = author.ref()
    b = r.body
    w = b.joint_weights()
    ji = np.argsort(-w, 1)[:, :4]
    jw = np.take_along_axis(w, ji, 1)
    jw /= jw.sum(1, keepdims=True)
    left = np.array([n.endswith("_l") for n in rig.JOINTS]) @ w.T
    right = np.array([n.endswith("_r") for n in rig.JOINTS]) @ w.T
    c = np.array([0.50, 0.42, 0.37]) + left[:, None] * np.array([-0.38, -0.16, 0.24]) + right[:, None] * np.array([0.22, -0.18, -0.26])
    m = preview.vertex_color_material()
    v = rig.to_game(b.verts)
    return lambda q, h, tag: preview.mesh(tag, rig.to_blender(rig.skin(r.bind, q, h, v, ji, jw)), b.quads, m, colors=c)


def tail_marks(q, h, off, mat):
    """Small boxes along tail, ears and the held item so that joints without geometry can be judged."""
    import author
    wr, wp = rig.fk(q, author.ref().t, h)
    objs = []
    for a, b in (("tail1", "tail2"), ("tail2", "tail3"), ("tail3", "tail4")):
        objs.append(stick(wp[rig.J[a]], wp[rig.J[b]], 0.028, mat, off))
    e = wp[rig.J["tail4"]] + rig.q_rot(wr[rig.J["tail4"]], [0, -0.13, 0])
    objs.append(stick(wp[rig.J["tail4"]], e, 0.024, mat, off))
    for s, sg in (("ear_l", -1), ("ear_r", 1)):
        a = wp[rig.J["head"]] + rig.q_rot(wr[rig.J["head"]], [sg * 0.05, 0.15, 0.0])
        objs.append(stick(a, a + rig.q_rot(wr[rig.J[s]], [0, 0.11, 0]), 0.018, mat, off))
    return objs


def stick(a, b, r, mat, off):
    a, b = rig.to_blender(a), rig.to_blender(b)
    d = b - a
    n = d / max(np.linalg.norm(d), 1e-6)
    u = np.cross(n, [0, 0, 1] if abs(n[2]) < 0.9 else [1, 0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    v = [p + (x * u + y * w) * r for p in (a, b) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    return preview.mesh("stick", np.array(v) + off, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (3, 2, 1, 0), (4, 5, 6, 7)], mat)


PROXY = {   # boxes in item axes: centre, half size
    "rifle": [((0, 0.055, -0.02), (0.022, 0.035, 0.20)), ((0, 0.065, -0.42), (0.013, 0.013, 0.22)), ((0, 0.03, 0.26), (0.018, 0.045, 0.09)), ((0, -0.03, 0.0), (0.014, 0.055, 0.018)), ((0, -0.05, -0.12), (0.013, 0.07, 0.022))],
    "pistol": [((0, 0.05, -0.08), (0.014, 0.022, 0.12)), ((0, -0.02, 0.0), (0.013, 0.05, 0.018))],
    "launcher": [((0, 0.11, -0.05), (0.055, 0.055, 0.42)), ((0, -0.02, 0.0), (0.014, 0.05, 0.018)), ((0, 0.03, -0.25), (0.014, 0.04, 0.02))],
    "stick": [((0, 0, -0.45), (0.012, 0.016, 0.72)), ((0.0, 0.035, -1.17), (0.010, 0.14, 0.035))],
    "cup": [((0, 0.02, 0.0), (0.035, 0.07, 0.035))], "slice": [((0, 0.0, -0.05), (0.07, 0.012, 0.09))], "ball": [((0, 0.0, -0.01), (0.04, 0.04, 0.04))],
}
CLIP_ITEM = {"idle_armed": "rifle", "aim_rifle": "rifle", "aim_pistol": "pistol", "aim_launcher": "launcher", "aim_melee": "stick", "reload_rifle": "rifle", "reload_pistol": "pistol",
             "reload_shell": "launcher", "throw": "ball", "melee": "stick", "drink": "cup", "eat": "slice"}


def proxy(name, q, h, off, mat):
    import author
    wr, wp = rig.fk(q, author.ref().t, h)
    r, p = wr[rig.J["weapon_r"]], wp[rig.J["weapon_r"]]
    out = []
    for c, half in PROXY[name]:
        v = [np.array(c) + np.array(half) * [x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        v = rig.to_blender(p + rig.q_rot(r, np.array(v)))
        out.append(preview.mesh("item", v + off, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], mat, smooth=False))
    return out


def main():
    a = paths.args()
    opt = {}
    names = []
    i = 0
    while i < len(a):
        if a[i] == "--cache":
            opt["cache"] = True
        elif a[i].startswith("--"):
            opt[a[i][2:]] = a[i + 1]
            i += 1
        else:
            names.append(a[i])
        i += 1
    if opt.get("cache"):
        z = np.load(os.path.join(paths.CACHE, "clips.npz"))
        clips = {k: z[k] for k in z.files}
    else:
        import hfa
        _, meta, clips = hfa.read(os.path.join(paths.ASSETS, "anims.hfa"))
    names = names or list(clips)
    views = opt.get("views", "side,front").split(",")
    count = int(opt.get("frames", 8))
    preview.studio(samples=12, res=(1840, 460))
    make = dummy()
    mark = preview.flat("mark", (0.75, 0.72, 0.15), 0.6)
    steel = preview.flat("steel", (0.10, 0.11, 0.13), 0.35)
    import author
    angles = {"side": 90, "front": 28, "back": 205, "left": -90, "top": 0}
    for n in names:
        q, h = author.unpack(np.asarray(clips[n]))
        idx = np.linspace(0, len(q) - (0 if False else 1), count).round().astype(int) if opt.get("ends") else (np.arange(count) * len(q) / count).astype(int)
        shots = []
        for v in views:
            ang = math.radians(angles[v])
            right = np.array([-math.cos(ang), math.sin(ang), 0])
            step = 1.42 if v in ("side", "left") else 1.12
            objs = []
            for k, f in enumerate(idx):
                off = right * ((k - (count - 1) / 2) * step)
                o = make(q[f], h[f], "body")
                o.location = off
                objs += [o] + tail_marks(q[f], h[f], off, mark)
                if n in CLIP_ITEM:
                    objs += proxy(CLIP_ITEM[n], q[f], h[f], off, steel)
            w = step * count
            high = 1.0
            eye = (math.sin(ang) * 14, math.cos(ang) * 14, high + 1.6)
            p = os.path.join(paths.PREVIEW, f"_{n}_{v}.png")
            px = int(min(1840, w * float(opt.get('scale', 330))))
            shots.append(preview.shot(p, eye, (0, 0, high), res=(px, int(px * 2.25 / w)), ortho=max(w, 2.25)))
            for o in objs:
                bpy.data.objects.remove(o)
        hs = [bpy.data.images.load(s).size[1] for s in shots]
        ims = []
        for s in shots:
            im = bpy.data.images.load(s, check_existing=False)
            px = np.empty(im.size[0] * im.size[1] * 4, np.float32)
            im.pixels.foreach_get(px)
            ims.append(px.reshape(im.size[1], im.size[0], 4))
            os.remove(s)
        if len({i.shape[1] for i in ims}) == 1:
            full = np.concatenate(ims[::-1], 0)
        else:                                      # different widths: side by side
            full = np.concatenate([i[:min(x.shape[0] for x in ims)] for i in ims], 1)
        out = bpy.data.images.new("o", full.shape[1], full.shape[0])
        out.pixels.foreach_set(full.ravel())
        out.filepath_raw, out.file_format = os.path.join(paths.PREVIEW, f"clip_{n}.png"), "PNG"
        out.save()
        print("sheet", out.filepath_raw)


if __name__ == "__main__":
    main()
