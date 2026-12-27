"""Builds finished skins: models them, packs the texture atlas, reduces the levels of detail, then bakes and writes everything.

Blender --background --factory-startup --python-exit-code 1 --python Tools/blender/characters/make.py -- hockey [more skins]
Only the painting again: python3 Tools/blender/characters/kit/bake.py hockey
"""
import importlib
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np

import paths
import roster
from kit import export, ops, part, props
from kit.geo import Geo, join
from kit.human import Human
from kit.part import Part

SHEET = (0.16, 0.06)            # metres covered by the tufts of a strand texture
PYTHON = os.environ.get("HF_PYTHON") or ("/usr/local/bin/python3" if os.path.exists("/usr/local/bin/python3") else "python3")


def pack(parts, margin=0.0035):
    """Places the charts of all parts in one square. Keeps the metric coordinates as "uvm"."""
    gs, sheet = [], [p for p in parts if p.strands]
    for p in parts:
        g = p.low
        if p.strands:
            continue
        if g.uv is None:
            ops.unwrap(g)
        g.fa["uvm"] = g.uv.copy()
        gs.append(Geo(g.v, g.f, g.uv * p.density))
    if sheet:                    # one rectangle, 4:1.5 columns of tufts, shared by all of them
        w, h = SHEET[0] * sheet[0].density, SHEET[1] * sheet[0].density
        gs.append(Geo([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], [[0, 1, 2, 3]], [[[0, 0], [w, 0], [w, h], [0, h]]]))
    g = join(gs)
    o = ops.to_object(g, "pack", check=False)
    ops.activate(o)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, rotate_method="CARDINAL", scale=True, margin_method="FRACTION", margin=margin, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    uv = ops.read_mesh(o.data).uv
    ops.drop(o)
    share = np.abs(ops.uv_area(uv, g.f)).sum()
    scale = np.sqrt(share / np.abs(ops.uv_area(g.uv, g.f)).sum())
    i = 0
    for p in parts:
        if p.strands:
            a, b, _, c = uv[-1]
            p.low.fa["uvm"] = p.low.uv.copy()
            p.low.uv = a + p.low.uv[..., :1] * (b - a) + p.low.uv[..., 1:] * (c - a)
            p.opts["_px"] = float(scale * p.density)
            continue
        n = len(p.low.f)
        p.low.uv, p.opts["_px"] = uv[i:i + n], float(scale * p.density)
        i += n
    print(f"  atlas {share:.0%} used, {scale * 2048:.0f} texels per metre at 2K", flush=True)


def make(name, targets=(5000, 1500)):
    t = time.time()
    mod = importlib.import_module("skins." + name)
    s = roster.SKINS[name]
    H = Human(**s["body"], look=s["look"])
    parts, extra = mod.build(H)
    if not any(p.name.startswith("prop_") for p in parts):
        parts = parts + props.parts(H, name)
    if name in props.FROM_BACK:
        extra = {**extra, "anim": {**extra.get("anim", {}), "menu": "back"}}
    ops.iron(parts)
    for p in parts:
        p.low = p.low.clean()
        if p.low.uv is not None and not p.strands:
            ops.unfold(p.low, p.name)
    pack(parts)
    for p in parts:
        print(f"  {p.name:12s} {p.low.tris * (2 if p.mirror else 1):6d} triangles, detail {0 if p.high is None else p.high.tris}")
    lods = [export.assembled(parts)]
    for k, n in enumerate(targets):
        g = export.assembled(parts, k + 1, False)
        keep = np.zeros(len(g.v))
        for c in range(4):
            keep[np.maximum(g.f[:, c], 0)] = np.array([p.keep * 0.45 for p in parts])[g.fa["part"]]
        cards = [export.assembled(parts, k + 1, True)] if any(p.strands and p.drop > k + 1 for p in parts) else []
        g = ops.decimate(g, n - sum(c.tris for c in cards), keep, factor=0.6)
        for q in [g] + cards:
            q.at = {n_: a for n_, a in q.at.items() if n_ in ("W", "ao", "nrm")}
            q.fa = {n_: a for n_, a in q.fa.items() if n_ in ("part", "mir", "group")}
        g.at.pop("nrm", None)
        lods.append(join([g] + cards) if cards else g)
    face = {}
    import face as F
    for n in F.MID:
        face[n] = H.p(n)
    for n in F.SIDE:
        face[n] = H.p(n + "_r")
    bind = H.body.bind(**extra.pop("bind", {}))
    info = dict(j=H.j, marks={k: v for k, v in H.marks.items()}, face=face, scale=H.scale, meta=extra, arrays={"bind_p": bind.pos, "bind_r": bind.rot})
    part.save(os.path.join(paths.CACHE, f"skin_{name}.npz"), parts + [Part(f"lod{i}", g, None, group="hard") for i, g in enumerate(lods)], info)
    print(f"{name}: modelled in {time.time() - t:.0f} s", flush=True)
    subprocess.run([PYTHON, os.path.join(paths.HERE, "kit", "bake.py"), name], check=True)


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for k in paths.args():
        make(k)
