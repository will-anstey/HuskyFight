"""Turns the letters of an open font into small triangle meshes for raised signs. Run once, in Blender:

    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python Tools/campus/make_glyphs.py

Writes Tools/campus/glyphs.json: {char: {"w": advance, "v": [[x, y]...], "t": [[a, b, c]...], "o": [[outline]...]}} with a
capital height of 1. The font is Inter (SIL Open Font License 1.1), which ships with Blender.
"""
import json
import os

import bpy

FONT = os.path.join(bpy.utils.resource_path("LOCAL"), "datafiles/fonts/Inter.woff2")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "glyphs.json")
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789&.,'-/"

font = bpy.data.fonts.load(FONT)


def mesh_of(s):
    c = bpy.data.curves.new("t", "FONT")
    c.body, c.font, c.resolution_u, c.size = s, font, 3, 1.0
    o = bpy.data.objects.new("t", c)
    bpy.context.scene.collection.objects.link(o)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    me.calc_loop_triangles()
    v = [(p.co.x, p.co.y) for p in me.vertices]
    t = [tuple(q.vertices) for q in me.loop_triangles]
    bpy.data.objects.remove(o)
    return v, t


def weld(v, t):
    key, out, idx = {}, [], []
    for p in v:
        k = (round(p[0], 4), round(p[1], 4))
        if k not in key:
            key[k] = len(out)
            out.append(k)
        idx.append(key[k])
    tris = []
    for a, b, c in t:
        a, b, c = idx[a], idx[b], idx[c]
        if len({a, b, c}) < 3:
            continue
        ar = (out[b][0] - out[a][0]) * (out[c][1] - out[a][1]) - (out[b][1] - out[a][1]) * (out[c][0] - out[a][0])
        if abs(ar) < 1e-8:
            continue
        tris.append((a, b, c) if ar > 0 else (a, c, b))
    return out, tris


def outline(tris):
    """Directed boundary edges, solid on the left."""
    e = set()
    for a, b, c in tris:
        for p in ((a, b), (b, c), (c, a)):
            if (p[1], p[0]) in e:
                e.discard((p[1], p[0]))
            else:
                e.add(p)
    return sorted(e)


v, _ = weld(*mesh_of("H"))
cap = max(p[1] for p in v)
gap = {}
out = {}
ref, _ = weld(*mesh_of("HH"))
wide = max(p[0] for p in ref) - max(p[0] for p in v)            # advance of H
side = wide - (max(p[0] for p in v) - min(p[0] for p in v))     # both side bearings
for ch in CHARS:
    v, t = weld(*mesh_of(ch))
    two, _ = weld(*mesh_of(ch + "H"))
    x0 = min(p[0] for p in v)
    hx = max(p[0] for p in two) - (max(p[0] for p in weld(*mesh_of("H"))[0]))
    out[ch] = dict(w=round(hx / cap, 4), v=[[round(p[0] / cap, 4), round(p[1] / cap, 4)] for p in v], t=t, o=outline(t))
out[" "] = dict(w=0.36, v=[], t=[], o=[])
json.dump(out, open(OUT, "w"), separators=(",", ":"))
print("glyphs", len(out), "triangles", sum(len(g["t"]) for g in out.values()))
