"""Stand-in outfits: every skin in plain clothes with flat colours. Used until the finished version of a skin exists.

Blender --background --factory-startup --python Tools/blender/characters/plain.py -- [skin ...]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np

import body as B
import paths
import roster
from kit import export, ops
from kit.geo import Geo, join
from kit.human import Human
from kit.part import Part
from rig import J


def offset(H, mask, ease, rounds, tris, color, panel=None, name="cloth", rough=0.85, group="cloth"):
    g = H.cage.take(mask)
    edge = np.zeros(len(g.v))
    for l in g.loops():
        edge[l] = 1
    soft = 1 - edge
    g.smooth(rounds, 0.5, mask=soft)
    e = ease(g) if callable(ease) else np.full(len(g.v), ease)
    g.v = g.v + g.normals() * e[:, None]
    g.smooth(3, 0.5, mask=soft)
    # Hems turn inwards so that the cloth has an edge.
    lips, n = [g], g.normals()
    for l in g.loops():
        c = g.v[l].mean(0)
        a = g.v[l]
        b = a + (c - a) * 0.10 - n[l] * 0.004
        k = len(l)
        i = np.arange(k)
        s = Geo(np.concatenate([a, b]), np.stack([(i + 1) % k, i, i + k, (i + 1) % k + k], 1))
        s.at["W"] = np.concatenate([g.at["W"][l]] * 2)
        lips.append(s)
    for x in lips:
        x.at = {"W": x.at["W"]}
        x.uv = np.zeros((len(x.f), 4, 2))
        x.fa = {"panel": np.zeros(len(x.f), int)}
    g = join(lips).weld(1e-6)
    low = ops.decimate(g, tris)
    return Part(name, low, None, group=group, paint="plain", color=color, rough=rough)


def build(key):
    s = roster.SKINS[key]
    H = Human(**s["body"], look=s["look"])
    c = H.cage.centers()
    P = lambda *n: B.part_faces(*n)
    j = H.j
    arms = P("upperarm_l", "upperarm_r", "forearm_l", "forearm_r")
    body = ~(P("head", "mouth_in", "eye_l", "eye_r", "ear_l", "ear_r", "hands_l", "hands_r", "foot_l", "foot_r"))
    t = np.where(c[:, 0] > 0, H.arm(c, "r"), H.arm(c, "l"))
    hem = j["hips"][2] - 0.03
    top = body & (c[:, 2] > hem) & (~arms | (t < 1.90))
    ankle = j["foot_r"][2] + 0.035
    legs = body & ~arms & (c[:, 2] < j["spine1"][2] + 0.02) & (c[:, 2] > ankle) & (np.abs(c[:, 0]) < 0.35)
    legs &= ~((t > 1.0) & (np.abs(c[:, 0]) > abs(j["thigh_r"][0]) + 0.16))
    feet = P("foot_l", "foot_r") | (body & (c[:, 2] <= ankle + 0.03))
    parts = [H.head(2300), H.eyes(), H.lashes(), H.teeth(), H.hand(520)]
    for p in parts:
        p.color = s["skin"] if p.group == "skin" else {"eyes": "#E8E6E2", "lashes": "#15100D", "teeth": "#D9D2C4"}[p.name]
    look = [(p, p.color, 0.5 if p.group == "skin" else 0.3) for p in parts]
    look += [(offset(H, top, 0.016, 5, 2300, s["top"]), s["top"], 0.85), (offset(H, legs, 0.012, 4, 1700, s["bottom"]), s["bottom"], 0.85),
             (offset(H, feet, 0.013, 14, 1000, s["shoes"], group="hard"), s["shoes"], 0.5)]
    if key != "aoun":
        d = B.data()["male_scan"]
        q = H.body.quads
        sc = d[np.where(q < 0, q[:, [2]], q)].mean(1)
        hairline = 1.625 - 0.075 * np.clip((0.09 - sc[:, 1]) / 0.13, 0, 1)
        cap = P("head") & (sc[:, 2] > hairline)
        look.append((offset(H, cap, 0.010, 1, 420, s["hair"], group="hair"), s["hair"], 0.6))
    # A dark iris in front of the eye keeps the placeholder from looking blind.
    r, e = H.marks["eye_radius"], (H.marks["eye_r"] + H.marks["eye_l"] * [-1, 1, 1]) / 2
    a = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    for rad, col, lift in ((0.44, s["eyes"], 1.046), (0.20, "#050505", 1.052)):
        ring = e + np.stack([np.cos(a) * r * rad, np.full(14, r * np.sqrt(1 - (rad * 0.93) ** 2) * lift), np.sin(a) * r * rad], 1)
        v = np.concatenate([ring, [e + [0, r * lift, 0]]])
        g = Geo(v, np.stack([np.full(14, 14), np.arange(14), (np.arange(14) + 1) % 14], 1)).flipped()
        n, _ = g.face_normals()
        g = g.flipped() if n[:, 1].sum() < 0 else g
        g.uv = np.zeros((14, 4, 2))
        g.fa["panel"] = np.zeros(14, int)
        g.at["W"] = np.zeros((15, 44))
        g.at["W"][:, J["head"]] = 1
        look.append((Part("iris", g, None, group="hard", paint="plain", mirror=True), col, 0.15))
    parts = [p for p, _, _ in look]
    g = export.assembled(parts)
    group = g.fa["part"]
    colors = sorted({(c, r, p.group) for p, c, r in look})
    ids = np.array([colors.index((c, r, p.group)) for p, c, r in look])
    g.fa["group"] = ids[group]
    names = [f"char_{key}_{i}" for i in range(len(colors))]
    flags = {"skin": ["skin", "noSnow"], "cloth": ["cloth", "noSnow"], "hard": ["noSnow"], "hair": ["noSnow"]}
    mats = {n: {"baseColor": [round(float(x), 4) for x in export.linear(c)] + [1.0], "roughness": r, "metallic": 0.0, "averageAlbedo": [round(float(x), 4) for x in export.linear(c)], "flags": flags[gr]}
            for n, (c, r, gr) in zip(names, colors)}
    lod1, lod2 = ops.decimate(g, 4000), ops.decimate(g, 1200)
    path, tris = export.write_skin(key, [g, lod1, lod2], H.body.bind(), names)
    os.makedirs(paths.ASSETS, exist_ok=True)
    export.merge_json(os.path.join(paths.ASSETS, "materials.json"), mats, [f"char_{key}"])
    print("wrote", key, tris, f"{os.path.getsize(path) / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for k in paths.args() or roster.ORDER:
        build(k)
    print(len(roster.write()), "skins in the roster")
