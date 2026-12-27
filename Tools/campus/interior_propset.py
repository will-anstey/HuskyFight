"""Small furniture that only the interiors need: kitchen lines, pantries, prep tables, a TV console, low tables, rugs, curtains, a floor lamp.

    Tools/.venv/bin/python Tools/campus/interior_propset.py      writes Assets/props/<name>.hfa

Built from boxes and tubes with the mesh class of the interiors, as props so that a thousand flats share one mesh. Front at -Z, pivot on
the floor in the middle; everything that stands at a wall has its back at the largest z.
"""
import math
import os
import sys

import numpy as np

from interior_geom import TAG, Frame, Mesh

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STEEL, BLACK = "metal_brushed", "plastic_black"
KITCHENS = dict(a=("plastic_white", "int_wood_birch", "tile_subway"), b=("wood_panel_walnut", "marble_light", "int_tile_cream"), c=("int_wall_petrol", "int_granite_black", "tile_subway"))


def save(name, lods, boxes):
    """lods: (largest distance, Mesh) from near to far. boxes: (cx, cy, cz, hx, hy, hz, tag)."""
    sys.path.insert(0, os.path.join(ROOT, "Tools"))
    import hfa
    P, N, U, I, out, nv, ni = [], [], [], [], [], 0, 0
    for far, m in lods:
        subs = []
        for mat, d in m.world(Frame(0, 0, 0)).items():
            P.append(d["position"]), N.append(d["normal"]), U.append(d["uv"])
            I.append(d["index"].astype(np.uint32).reshape(-1) + nv)
            subs.append(dict(material=mat, indexOffset=ni, indexCount=int(d["index"].size)))
            nv += len(d["position"])
            ni += int(d["index"].size)
        out.append(dict(maxDistance=float(far), submeshes=subs))
    p = np.concatenate(P).astype(np.float32)
    c = np.zeros((len(p), 4), np.uint8)
    h = p[:, 1]
    c[:, 0] = np.clip(150 + 90 * np.minimum(h / 0.5, 1), 0, 255)                       # darker towards the floor
    if name.startswith(("kitchen", "pantry")):
        c[(h > 0.9) & (h < 1.45) & (p[:, 2] > 0.1), 0] = 165                          # and under the wall cabinets
    c[:, 1], c[:, 3] = 60, 128
    meta = dict(name=name, bounds=dict(min=[round(float(v), 4) for v in p.min(0)], max=[round(float(v), 4) for v in p.max(0)]), lods=out,
                collision=[dict(center=[float(v) for v in b[:3]], half=[float(v) for v in b[3:6]], yaw=0.0, surface=TAG[b[6]]) for b in boxes])
    hfa.write(os.path.join(ROOT, f"Assets/props/{name}.hfa"), "mesh", meta,
              dict(position=p, normal=np.concatenate(N).astype(np.float32), uv=np.concatenate(U).astype(np.float32), color=c, index=np.concatenate(I).astype(np.uint32)))
    return name, [sum(s["indexCount"] for s in l["submeshes"]) // 3 for l in out]


def quad(m, mat, P, n, uv):
    """Rectangle that faces n, whichever way its corners run."""
    P, N = np.array(P, float), np.tile(np.asarray(n, float), (4, 1))
    m.tris(mat, P, N, uv, m._wind(P, N, np.array([(0, 1, 2), (0, 2, 3)])))


def pot(m, mat, x, z, y, r, h, lid=None, n=12):
    m.cylinder(mat, x, z, y, y + h, r, n)
    m.disc(lid or mat, x, y + h, z, r, n, True)


def kitchen(segs, front, top, tile, seed=0):
    """Base cabinets, worktop, splashback, wall cabinets. segs: 0.6 m each, cab | drawers | stove | sink | coffee."""
    W = 0.6 * len(segs)
    m, f = Mesh(), Mesh()
    zw = 0.31                                                       # the wall
    for i, k in enumerate(segs):
        x = -W / 2 + 0.3 + 0.6 * i
        m.box(BLACK, x, 0.05, 0.0, 0.1, 0.6, 0.5, 0, "tbk")
        if k == "stove":
            m.box(STEEL, x, 0.03, 0.1, 0.915, 0.594, 0.56, 0, "bk")
            m.box(BLACK, x, -0.262, 0.2, 0.68, 0.575, 0.024, 0, "k")
            m.box(STEEL, x, -0.262, 0.74, 0.905, 0.594, 0.024, 0, "k")
            m.tube("chrome", (x - 0.24, 0.705, -0.3), (x + 0.24, 0.705, -0.3), 0.01, 6)
            for s in (-0.24, 0.24):
                m.tube("chrome", (x + s, 0.705, -0.3), (x + s, 0.705, -0.27), 0.008, 5)
            for j in range(5):
                m.tube(BLACK, (x - 0.2 + 0.1 * j, 0.825, -0.274), (x - 0.2 + 0.1 * j, 0.825, -0.298), 0.017, 8, True)
            m.box(BLACK, x, 0.0, 0.915, 0.927, 0.55, 0.5, 0, "b")
            for sx, sz, r in ((-0.14, -0.11, 0.095), (0.14, -0.11, 0.075), (-0.14, 0.12, 0.075), (0.14, 0.12, 0.095)):
                m.disc("metal_grey", x + sx, 0.933, sz, r, 14, True, r - 0.022)
                m.disc("metal_grey", x + sx, 0.933, sz, 0.03, 10, True)
        else:
            m.box(front, x, 0.03, 0.1, 0.88, 0.6, 0.56, 0, "tbk")
            rows = ((0.11, 0.355), (0.363, 0.608), (0.616, 0.87)) if k == "drawers" else ((0.11, 0.87),)
            for a, b in rows:
                m.box(front, x, -0.262, a, b, 0.592, 0.022, 0, "k")
                m.box(STEEL, x, -0.281, b - 0.05, b - 0.036, 0.2, 0.014, 0, "k")
            if k == "sink":
                for a, b, c, d in ((-0.3, 0.3, -0.32, -0.19), (-0.3, 0.3, 0.17, zw), (-0.3, -0.23, -0.19, 0.17), (0.23, 0.3, -0.19, 0.17)):
                    m.box(top, x + (a + b) / 2, (c + d) / 2, 0.88, 0.92, b - a, d - c, 0, "")
                for p, q in (((-0.23, -0.19), (0.23, -0.19)), ((0.23, -0.19), (0.23, 0.17)), ((0.23, 0.17), (-0.23, 0.17)), ((-0.23, 0.17), (-0.23, -0.19))):
                    m.vrect(STEEL, (x + q[0], q[1]), (x + p[0], p[1]), 0.74, 0.9)          # basin, seen from inside
                    m.vrect(STEEL, (x + p[0], p[1]), (x + q[0], q[1]), 0.74, 0.9)
                m.box(STEEL, x, -0.01, 0.735, 0.745, 0.46, 0.36, 0, "b")
                P = [(x, 0.92, 0.235), (x, 1.17, 0.235), (x, 1.22, 0.2), (x, 1.22, 0.06), (x, 1.17, 0.03)]
                for a, b in zip(P, P[1:]):
                    m.tube("chrome", a, b, 0.012, 7, True)
                m.tube("chrome", (x + 0.05, 0.95, 0.235), (x + 0.12, 0.97, 0.22), 0.008, 5, True)
            else:
                m.box(top, x, -0.005, 0.88, 0.92, 0.6, 0.63, 0, "")
        # above
        if k == "stove":                                               # microwave with a fan, a short cabinet over it
            m.box(STEEL, x, 0.11, 1.42, 1.82, 0.592, 0.4, 0, "k")
            m.box(BLACK, x - 0.07, -0.097, 1.47, 1.79, 0.4, 0.014, 0, "k")
            m.box(BLACK, x + 0.225, -0.097, 1.47, 1.79, 0.11, 0.014, 0, "k")
            m.box("int_glow_green", x + 0.225, -0.106, 1.735, 1.76, 0.07, 0.004, 0, "k")
            a = 1.83
        else:
            a = 1.42
        m.box(front, x, 0.155, a, 2.12, 0.6, 0.31, 0, "k")
        m.box(front, x, -0.011, a + 0.006, 2.114, 0.592, 0.02, 0, "k")
        m.box(STEEL, x + (0.22 if i % 2 else -0.22), -0.028, a + 0.03, a + 0.18, 0.014, 0.014, 0, "k")
        f.box(front, x, 0.02, 0.1, 0.88, 0.6, 0.6, 0, "tbklr") if k != "stove" else f.box(BLACK, x, 0.02, 0.1, 0.92, 0.6, 0.6, 0, "bklr")
        f.box(front if k != "stove" else STEEL, x, 0.14, a if k != "stove" else 1.42, 2.12, 0.6, 0.34, 0, "klr")
    m.vrect(tile, (W / 2, zw - 0.006), (-W / 2, zw - 0.006), 0.92, 1.42)
    f.vrect(tile, (W / 2, zw - 0.006), (-W / 2, zw - 0.006), 0.92, 1.42)
    f.box(top, 0, -0.005, 0.88, 0.922, W, 0.63, 0, "bk")
    f.box(front, 0, 0.02, 0.1, 0.88, W, 0.6, 0, "tbkf")
    f.box(front, 0, 0.14, 1.42, 2.12, W, 0.34, 0, "tbkf")
    for i, k in enumerate(segs):                                       # light strips under the wall cabinets
        if k != "stove":
            m.box("light_warm", -W / 2 + 0.3 + 0.6 * i, 0.1, 1.408, 1.418, 0.5, 0.03, 0, "t")
    # things on the worktop
    rnd = np.random.default_rng(seed)
    for i, k in enumerate(segs):
        x = -W / 2 + 0.3 + 0.6 * i
        if k == "stove":
            pot(m, STEEL, x + 0.14, 0.12, 0.934, 0.1, 0.12, "metal_grey", 14)
            m.tube(BLACK, (x + 0.14, 1.054, 0.12), (x + 0.14, 1.08, 0.12), 0.016, 7, True)
            m.tube(BLACK, (x + 0.05, 1.02, 0.07), (x - 0.06, 1.03, 0.0), 0.01, 5, True)
        elif k == "sink":
            pot(m, "int_wall_green", x + 0.255, 0.25, 0.92, 0.03, 0.17, None, 8)
        elif k == "coffee":
            m.box(BLACK, x - 0.1, 0.13, 0.92, 1.26, 0.2, 0.26, 0, "b")
            m.box(BLACK, x - 0.1, -0.03, 0.92, 0.95, 0.2, 0.1, 0, "b")
            pot(m, "metal_grey", x - 0.1, -0.03, 0.95, 0.06, 0.13, BLACK, 10)
            for j in range(3):
                pot(m, ("drywall_red", "plastic_white", "int_wall_teal")[j], x + 0.1 + 0.09 * (j % 2), 0.05 + 0.1 * (j // 2) + 0.03 * j, 0.92, 0.04, 0.095, BLACK, 9)
        elif k == "drawers":
            m.box("int_wood_amber", x + 0.05, 0.02, 0.92, 0.938, 0.32, 0.22, 0.12, "b")
            m.box("paper_white", x + 0.02, 0.02, 0.938, 0.99, 0.1, 0.09, 0.3, "b")
            pot(m, "plastic_white", x - 0.2, 0.2, 0.92, 0.055, 0.24, None, 12)
        else:
            m.box(STEEL, x, 0.14, 0.92, 1.1, 0.27, 0.17, 0, "b")                               # toaster
            m.box(BLACK, x, 0.14, 1.1, 1.104, 0.2, 0.03, 0, "b")
            for j in range(2):
                pot(m, ("int_wall_mustard", "drywall_red")[(j + seed) % 2], x - 0.22 + 0.42 * j, 0.05 + float(rnd.uniform(-0.05, 0.1)), 0.92, 0.04, 0.095, BLACK, 9)
    return m, f, [(0, 0.46, 0.0, W / 2, 0.46, 0.305, "wood"), (0, 1.77, 0.14, W / 2, 0.35, 0.17, "wood")]


def console(wood):
    """Low cabinet with a television, a game console and two books."""
    m, f = Mesh(), Mesh()
    for s in (-0.7, 0.7):
        for z in (-0.15, 0.15):
            m.box("metal_black", s, z, 0.0, 0.14, 0.035, 0.035, 0, "tb")
    m.box(wood, 0, 0.0, 0.14, 0.5, 1.6, 0.4, 0, "")
    for x in (-0.53, 0.0, 0.53):
        m.box("plastic_white", x, -0.206, 0.16, 0.48, 0.515, 0.014, 0, "k")
        m.box("metal_black", x, -0.216, 0.44, 0.45, 0.1, 0.008, 0, "k")
    m.box(BLACK, 0, 0.02, 0.5, 0.512, 0.5, 0.2, 0, "b")
    m.box(BLACK, 0, 0.05, 0.512, 0.6, 0.08, 0.03, 0, "tb")
    m.box("metal_black", 0, 0.045, 0.58, 1.3, 1.24, 0.045, 0, "")
    m.vrect(BLACK, (0.6, 0.02), (-0.6, 0.02), 0.6, 1.28)
    m.box("plastic_white", 0.58, 0.02, 0.5, 0.56, 0.3, 0.26, 0, "b")
    m.box(BLACK, -0.55, -0.02, 0.5, 0.535, 0.16, 0.1, 0.4, "b")
    m.box("int_wall_coral", -0.62, 0.08, 0.5, 0.53, 0.22, 0.16, 0.1, "b")
    m.box("int_wall_navy", -0.61, 0.08, 0.53, 0.555, 0.2, 0.14, -0.1, "b")
    f.box(wood, 0, 0.0, 0.14, 0.5, 1.6, 0.4, 0, "bk")
    f.vrect("plastic_white", (0.79, -0.213), (-0.79, -0.213), 0.16, 0.48)
    f.box("metal_black", 0, 0.045, 0.58, 1.3, 1.24, 0.045, 0, "b")
    return m, f, [(0, 0.25, 0, 0.8, 0.25, 0.2, "wood"), (0, 0.92, 0.045, 0.62, 0.38, 0.03, "plastic")]


def rug(border, field, stripe):
    """Woven rug, 2.3 x 1.6 m, 11 mm thick, with a border and stripes that lie side by side."""
    m, h = Mesh(), 0.011
    W, D, b = 1.15, 0.8, 0.09
    R = lambda mat, x0, z0, x1, z1: quad(m, mat, ((x0, h, z0), (x1, h, z0), (x1, h, z1), (x0, h, z1)), (0, 1, 0), ((x0, z0), (x1, z0), (x1, z1), (x0, z1)))
    R(border, -W, -D, W, -D + b), R(border, -W, D - b, W, D), R(border, -W, -D + b, -W + b, D - b), R(border, W - b, -D + b, W, D - b)
    x, i = -W + b, 0
    cuts = [0.14, 0.05, 0.05, 0.05, 0.72, 0.05, 0.05, 0.05, 0.9]
    while x < W - b - 1e-6:
        e = min(x + cuts[i % len(cuts)], W - b)
        R(stripe if i % 2 else field, x, -D + b, e, D - b)
        x, i = e, i + 1
    for p, q in (((-W, -D), (W, -D)), ((W, -D), (W, D)), ((W, D), (-W, D)), ((-W, D), (-W, -D))):
        m.vrect(border, q, p, 0, h)
    return m, m, []


def curtains(mat):
    """Two panels in folds on a black rod, 1.0 m wide and 2.0 m high in all. Stretch it with sx, sy to fit a window."""
    m, f = Mesh(), Mesh()
    for M, n in ((m, 24), (f, 4)):
        for side in (-1, 1):
            x = side * np.linspace(0.29, 0.5, n + 1)
            z = 0.034 * np.sin(np.arange(n + 1) * math.pi / 2) if n == 24 else 0.024 * (np.arange(n + 1) % 2)
            for a in range(n):
                p, q = (x[a], z[a]), (x[a + 1], z[a + 1])
                t = np.array([q[1] - p[1], 0.0, -(q[0] - p[0])])
                t *= -math.copysign(1.0, t[2]) / np.linalg.norm(t)                    # towards the room (-z)
                P, u = [(p[0], 0.0, p[1]), (q[0], 0.0, q[1]), (q[0], 1.985, q[1]), (p[0], 1.985, p[1])], a * 0.03
                for sg in (1, -1):                                                    # both sides in one place: with cloth of any thickness the narrow folds gape
                    quad(M, mat, P, t * sg, ((u, 0), (u + 0.03, 0), (u + 0.03, -2), (u, -2)))
    m.tube("metal_black", (-0.52, 2.0, 0), (0.52, 2.0, 0), 0.012, 7, True)
    return m, f, []


def low_table(top, leg):
    """Sofa table with a shelf, magazines, a mug and a remote control."""
    m, f = Mesh(), Mesh()
    for M in (m, f):
        M.box(top, 0, 0, 0.385, 0.42, 1.1, 0.56, 0, "")
        for x in (-0.5, 0.5):
            for z in (-0.23, 0.23):
                M.box(leg, x, z, 0, 0.385, 0.04, 0.04, 0, "tb")
    m.box(top, 0, 0, 0.13, 0.15, 0.98, 0.44, 0, "")
    m.box("paper_white", 0.2, 0.02, 0.42, 0.432, 0.21, 0.28, 0.2, "b")
    m.box("int_wall_coral", 0.21, 0.03, 0.432, 0.442, 0.2, 0.27, 0.05, "b")
    m.box(BLACK, -0.12, 0.08, 0.42, 0.438, 0.05, 0.17, 0.7, "b")
    m.box("int_wall_navy", -0.2, 0, 0.15, 0.2, 0.3, 0.22, 0.1, "b")
    pot(m, "int_wall_teal", -0.34, -0.1, 0.42, 0.04, 0.095, BLACK, 10)
    return m, f, [(0, 0.21, 0, 0.55, 0.21, 0.28, "wood")]


def floor_lamp():
    m, f = Mesh(), Mesh()
    m.cylinder("metal_black", 0, 0, 0, 0.025, 0.14, 16)
    m.disc("metal_black", 0, 0.025, 0, 0.14, 16, True)
    m.tube("metal_black", (0, 0.02, 0), (0, 1.42, 0), 0.012, 7)
    for M, n in ((m, 18), (f, 8)):
        M.cylinder("light_warm", 0, 0, 1.36, 1.62, 0.19, n)
        M.disc("light_warm", 0, 1.362, 0, 0.187, n, False)
        M.disc("plastic_white", 0, 1.618, 0, 0.187, n, True)
    f.tube("metal_black", (0, 0.0, 0), (0, 1.36, 0), 0.014, 4)
    return m, f, [(0, 0.8, 0, 0.1, 0.8, 0.1, "metal")]


def tall_planter(mat, seed):
    """Square planter with upright leaves: 0.36 m wide, for the gaps between furniture and wall."""
    m, f, rnd = Mesh(), Mesh(), np.random.default_rng(seed)
    a = 0.18
    for M in (m, f):
        M.box(mat, 0, 0, 0, 0.62, 2 * a, 2 * a, 0, "tb")
    for x, z, w, d in ((0, a - 0.012, 2 * a, 0.024), (0, 0.012 - a, 2 * a, 0.024), (a - 0.012, 0, 0.024, 2 * a - 0.048), (0.012 - a, 0, 0.024, 2 * a - 0.048)):
        m.box(mat, x, z, 0.57, 0.62, w, d, 0, "")                                       # rim
    m.box("prop_soil", 0, 0, 0.5, 0.575, 2 * a - 0.03, 2 * a - 0.03, 0, "blrfk")
    f.box("prop_soil", 0, 0, 0.5, 0.61, 2 * a - 0.03, 2 * a - 0.03, 0, "blrfk")
    for i in range(15):
        t = i * 2.4 + rnd.uniform(-0.3, 0.3)
        r = 0.115 * math.sqrt((i + 0.5) / 15)
        h, w, lean = rnd.uniform(0.38, 0.72) * (1.1 - 2.2 * r), rnd.uniform(0.022, 0.032), rnd.uniform(0.02, 0.09)
        c, o = np.array([math.cos(t) * r, 0.57, math.sin(t) * r]), np.array([math.cos(t), 0, math.sin(t)])
        q = t + rnd.uniform(0.6, 2.4)
        s = np.array([math.cos(q), 0, math.sin(q)])
        n = np.array([-s[2], 0.0, s[0]])
        P = [(c - s * w * 0.7, c + s * w * 0.7)]                                       # a blade: wide in the middle, a point at the end
        for k, b in ((0.5, 1.0), (0.85, 0.72), (1.0, 0.06)):
            e = c + o * lean * k * k + np.array([0, h * k, 0])
            P.append((e - s * w * b, e + s * w * b))
        for M, st in ((m, 1), (f, 3)):
            if M is f and i % 2:
                continue
            for j in range(0, 3, st):
                p0, p1 = P[j], P[j + st]
                for g in (1, -1):
                    quad(M, "prop_leaf_dark" if i % 3 else "prop_leaf_indoor", (p0[0], p0[1], p1[1], p1[0]), n * g, ((0.1, 0.9), (0.3, 0.9), (0.3, 0.5), (0.1, 0.5)))
    return m, f, [(0, 0.31, 0, a, 0.31, a, "plastic"), (0, 0.85, 0, 0.08, 0.25, 0.08, "wood")]


def carton_stack(seed):
    """Three moving boxes on top of each other."""
    m, f, rnd = Mesh(), Mesh(), np.random.default_rng(seed)
    y, out = 0.0, []
    for w, d, h in ((0.42, 0.38, 0.36), (0.38, 0.34, 0.3), (0.3, 0.27, 0.23)):
        a = rnd.uniform(-0.16, 0.16)
        x, z = (rnd.uniform(-0.015, 0.015), rnd.uniform(-0.015, 0.015)) if y else (0.0, 0.0)
        for M in (m, f):
            M.box("cardboard", x, z, y, y + h, w, d, a, "" if y and M is m else "b")
        r, b = np.array([math.cos(a), math.sin(a)]), np.array([math.sin(a), -math.cos(a)])
        m.box("int_carpet_sand", x, z, y + h, y + h + 0.002, w * 0.998, 0.05, a, "blr")               # tape along the lid and down the ends
        for sg in (1, -1):
            c = np.array([x, z]) + r * sg * (w / 2 + 0.001)
            m.box("int_carpet_sand", c[0], c[1], y + h - 0.07, y + h, 0.002, 0.05, a, "tb")
        c = np.array([x, z]) + b * (d / 2 + 0.001) + r * w * rnd.uniform(-0.2, 0.2)
        m.box("paper_white", c[0], c[1], y + h * 0.45, y + h * 0.45 + 0.08, 0.12, 0.002, a, "tb")      # address label
        out.append((x, y + h / 2, z, w / 2, h / 2, d / 2, "wood"))
        y += h
    return m, f, out


def lathe(m, mat, x, z, y, P, n=14):
    """Turned shape from (radius, height) points. They run up the outside and down the inside."""
    t = np.linspace(0, 2 * math.pi, n + 1)
    c, s, i = np.cos(t), np.sin(t), np.arange(n)
    low, high = np.stack([i, i + 1, i + n + 2], 1), np.stack([i, i + n + 2, i + n + 1], 1)
    for (r0, h0), (r1, h1) in zip(P, P[1:]):
        d = math.hypot(r1 - r0, h1 - h0)
        idx = high if r0 < 1e-6 else low if r1 < 1e-6 else np.concatenate([low, high])           # at the axis one of the two has no area
        nr, nh = (h1 - h0) / d, (r0 - r1) / d
        pos = np.concatenate([np.stack([x + r * c, np.full(n + 1, y + h), z + r * s], 1) for r, h in ((r0, h0), (r1, h1))])
        nrm = np.tile(np.stack([nr * c, np.full(n + 1, nh), nr * s], 1), (2, 1))
        uv = np.concatenate([np.stack([t * 0.1, np.full(n + 1, h)], 1) for h in (h0, h0 + d)])
        m.tris(mat, pos, nrm, uv, m._wind(pos, nrm, idx))


BOWL = ((0, 0), (0.06, 0), (0.125, 0.055), (0.16, 0.12), (0.155, 0.12), (0.12, 0.06), (0.055, 0.006), (0, 0.006))
BALL = ((0, 0), (0.6, 0.12), (0.95, 0.6), (0.98, 1.0), (0.75, 1.55), (0.3, 1.8), (0, 1.78))
LOAF = ((0, 0), (1, 0), (1.05, 0.3), (0.85, 0.62), (0.45, 0.8), (0, 0.84))


def tray(m, x, z, y, w, d, h, fill=None, level=0.75):
    """Steel pan with a rim, and what is in it."""
    m.box(STEEL, x, z, y, y + h, w, d, 0, "tb")
    m.box(fill or "metal_grey", x, z, y, y + (h * level if fill else 0.004), w - 0.008, d - 0.008, 0, "bklrf")
    for cx, cz, bw, bd in ((x, z - d / 2, w + 0.03, 0.02), (x, z + d / 2, w + 0.03, 0.02), (x - w / 2, z, 0.02, d - 0.02), (x + w / 2, z, 0.02, d - 0.02)):
        m.box(STEEL, cx, cz, y + h - 0.003, y + h + 0.003, bw, bd, 0, "")
    if not fill:
        for q, r in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))):                   # the walls from inside
            m.vrect(STEEL, (x + r[0] * (w / 2 - 0.003), z + r[1] * (d / 2 - 0.003)), (x + q[0] * (w / 2 - 0.003), z + q[1] * (d / 2 - 0.003)), y, y + h)
            m.vrect(STEEL, (x + q[0] * (w / 2 - 0.003), z + q[1] * (d / 2 - 0.003)), (x + r[0] * (w / 2 - 0.003), z + r[1] * (d / 2 - 0.003)), y, y + h)


def scaled(P, r, h):
    return [(a * r, b * h) for a, b in P]


def prep_table(kind):
    """Steel table of a restaurant kitchen: a fridge under one half, pots under the other. As large as the workbench."""
    m, f = Mesh(), Mesh()
    for M in (m, f):
        M.box(STEEL, 0, 0.0, 0.84, 0.9, 1.8, 0.74, 0, "")
        M.box(STEEL, 0.45, 0, 0.1, 0.84, 0.62, 0.6, 0, "tb")
        M.box(BLACK, 0.45, 0.02, 0, 0.1, 0.58, 0.5, 0, "tb")
        M.box(STEEL, -0.8, 0, 0.0, 0.84, 0.05, 0.64, 0, "tb")
        M.box(STEEL, -0.42, 0, 0.1, 0.13, 0.71, 0.58, 0, "lr")
    for x in (0.3, 0.6):                                                                     # doors with handles
        m.box("metal_grey", x, -0.306, 0.13, 0.81, 0.29, 0.014, 0, "k")
        m.tube("chrome", (x + 0.11 * (1 if x < 0.45 else -1), 0.45, -0.332), (x + 0.11 * (1 if x < 0.45 else -1), 0.72, -0.332), 0.008, 6, True)
        for y in (0.47, 0.7):
            m.tube("chrome", (x + 0.11 * (1 if x < 0.45 else -1), y, -0.332), (x + 0.11 * (1 if x < 0.45 else -1), y, -0.312), 0.006, 5)
    m.tube("chrome", (-0.78, 0.8, -0.43), (-0.1, 0.8, -0.43), 0.015, 8, True)                 # rail with a towel
    for x in (-0.76, -0.12):
        m.tube("chrome", (x, 0.8, -0.43), (x, 0.845, -0.36), 0.008, 5)
    m.box("int_fabric_white", -0.5, -0.43, 0.42, 0.817, 0.3, 0.034, 0, "b")
    m.box("prop_paint_blue", -0.5, -0.43, 0.46, 0.48, 0.301, 0.036, 0, "tb")
    for x, r, h in ((-0.62, 0.15, 0.27), (-0.27, 0.13, 0.2)):                                 # pots
        pot(m, STEEL, x, 0.02, 0.13, r, h, "metal_grey", 16)
        m.box(BLACK, x, 0.02, 0.13 + h, 0.155 + h, 0.09, 0.022, 0.5, "b")
        for sg in (-1, 1):
            m.box("metal_grey", x + sg * (r + 0.014), 0.02, 0.1 + h * 0.75, 0.115 + h * 0.75, 0.03, 0.09, 0, "")
        f.cylinder(STEEL, x, 0.02, 0.13, 0.13 + h, r, 6)
        f.disc("metal_grey", x, 0.13 + h, 0.02, r, 6, True)
    y = 0.9
    if kind == "a":                                                                         # vegetables
        m.box("int_wood_amber", -0.46, -0.06, y, y + 0.025, 0.5, 0.34, 0.06, "b")
        m.box("chrome", -0.43, -0.15, y + 0.025, y + 0.029, 0.2, 0.034, 0.12, "b")
        m.box(BLACK, -0.28, -0.169, y + 0.025, y + 0.043, 0.12, 0.024, 0.12, "b")
        for i in range(9):
            a = i * 2.4
            m.cylinder("prop_food_carrot", -0.55 + 0.012 * i ** 0.5 * 3 * math.cos(a), -0.02 + 0.012 * i ** 0.5 * 3 * math.sin(a), y + 0.025, y + 0.034, 0.017, 8)
            m.disc("prop_food_carrot", -0.55 + 0.036 * i ** 0.5 * math.cos(a), y + 0.034, -0.02 + 0.036 * i ** 0.5 * math.sin(a), 0.017, 8, True)
        for x, z in ((-0.34, 0.03), (-0.27, 0.0), (-0.3, 0.09)):
            lathe(m, "drywall_red", x, z, y + 0.025 if x > -0.4 and z < 0.05 else y, scaled(BALL, 0.036, 0.034), 10)
        lathe(m, STEEL, -0.02, 0.12, y, BOWL, 18)
        lathe(m, "prop_food_green", -0.02, 0.12, y + 0.05, scaled(LOAF, 0.125, 0.07), 9)
        for i, c in enumerate(("prop_food_green", "prop_food_carrot", "prop_food_rice")):
            tray(m, 0.29 + 0.21 * i, 0.12, y, 0.17, 0.3, 0.1, c)
        for i in range(2):
            pot(m, ("plastic_white", "prop_paint_yellow")[i], 0.3 + 0.1 * i, -0.2, y, 0.035, 0.17, "drywall_red", 10)
        m.box("plastic_white", 0.62, -0.2, y, y + 0.012, 0.34, 0.24, -0.08, "b")
        f.box("int_wood_amber", -0.46, -0.06, y, y + 0.025, 0.5, 0.34, 0.06, "b")
        f.box("prop_food_green", 0.29, 0.12, y, y + 0.09, 0.17, 0.3, 0, "b")
        f.box("prop_food_carrot", 0.5, 0.12, y, y + 0.09, 0.17, 0.3, 0, "b")
        f.box("prop_food_rice", 0.71, 0.12, y, y + 0.09, 0.17, 0.3, 0, "b")
        f.cylinder(STEEL, -0.02, 0.12, y, y + 0.12, 0.13, 6)
        f.disc("prop_food_green", -0.02, y + 0.12, 0.12, 0.13, 6, True)
    else:                                                                                   # bread
        m.disc("paper_white", -0.5, y + 0.002, -0.05, 0.24, 14, True)
        lathe(m, "prop_food_rice", -0.52, -0.02, y, scaled(LOAF, 0.12, 0.085), 14)
        lathe(m, "prop_food_rice", -0.3, 0.13, y, scaled(LOAF, 0.07, 0.07), 12)
        m.tube("int_wood_amber", (-0.62, y + 0.027, -0.24), (-0.36, y + 0.027, -0.2), 0.026, 10, True)
        for p, q in (((-0.7, -0.252), (-0.62, -0.24)), ((-0.36, -0.2), (-0.28, -0.188))):
            m.tube("int_wood_amber", (p[0], y + 0.027, p[1]), (q[0], y + 0.027, q[1]), 0.011, 7, True)
        tray(m, 0.3, 0.02, y, 0.6, 0.42, 0.022)
        for i in range(6):
            lathe(m, ("prop_food_bread", "prop_food_brown")[i % 3 == 1], 0.12 + 0.18 * (i % 3), -0.08 + 0.2 * (i // 3), y + 0.004, scaled(LOAF, 0.07, 0.075), 12)
        pot(m, "plastic_white", 0.75, 0.2, y, 0.085, 0.17, "plastic_blue", 14)
        pot(m, "plastic_white", 0.75, -0.02, y, 0.07, 0.12, "drywall_red", 12)
        f.box(STEEL, 0.3, 0.02, y, y + 0.022, 0.6, 0.42, 0, "b")
        f.box("prop_food_bread", 0.3, 0.02, y + 0.022, y + 0.055, 0.5, 0.32, 0, "b")
        f.cylinder("prop_food_rice", -0.5, -0.03, y, y + 0.06, 0.12, 6)
        f.disc("prop_food_rice", -0.5, y + 0.06, -0.03, 0.12, 6, True)
        f.box("plastic_white", 0.75, 0.2, y, y + 0.17, 0.15, 0.15, 0, "b")
    # The same boxes as the workbench has: top, cabinet, shelf, side.
    return m, f, [(0, 0.87, 0, 0.885, 0.03, 0.36, "metal"), (0.45, 0.5, 0, 0.31, 0.38, 0.305, "metal"), (-0.45, 0.16, 0, 0.4, 0.06, 0.295, "metal"), (-0.8, 0.42, 0, 0.03, 0.41, 0.325, "metal")]


def pan_rack():
    """Wire shelves with pots, pans, plates and tins. As large as the lab shelf."""
    m, f = Mesh(), Mesh()
    X, Z = 0.485, 0.21
    for x in (-X, X):
        for z in (-Z, Z):
            m.tube("chrome", (x, 0.0, z), (x, 1.9, z), 0.0125, 7, True)
            f.box("chrome", x, z, 0, 1.9, 0.022, 0.022, 0, "b")
    Y = (0.16, 0.6, 1.0, 1.36, 1.68)
    for y in Y:
        for p, q in (((-X, -Z), (X, -Z)), ((-X, Z), (X, Z)), ((-X, -Z), (-X, Z)), ((X, -Z), (X, Z))):
            m.beam("chrome", (p[0], y - 0.012, p[1]), (q[0], y - 0.012, q[1]), 0.01, 0.024, "e")
        for i in range(9):
            m.beam("chrome", (-X, y - 0.003, -Z + 2 * Z * (i + 1) / 10), (X, y - 0.003, -Z + 2 * Z * (i + 1) / 10), 0.005, 0.005, "eb")
        f.box("metal_grey", 0, 0, y - 0.02, y, 2 * X, 2 * Z, 0, "")
    for x, r, h in ((-0.26, 0.165, 0.3), (0.2, 0.175, 0.23)):                                # stock pots
        pot(m, STEEL, x, 0.0, Y[0], r, h, "metal_grey", 16)
        m.box(BLACK, x, 0, Y[0] + h, Y[0] + h + 0.025, 0.1, 0.022, 0.3, "b")
        for sg in (-1, 1):
            m.box("metal_grey", x, sg * (r + 0.012), Y[0] + h * 0.72, Y[0] + h * 0.72 + 0.014, 0.1, 0.026, 0, "")
        f.box(STEEL, x, 0, Y[0], Y[0] + h, 1.7 * r, 1.7 * r, 0, "b")
    for i in range(4):                                                                       # pans inside each other
        tray(m, -0.25, 0.0, Y[1] + 0.03 * i, 0.34, 0.3, 0.09, None if i == 3 else "metal_grey", 0.3)
    f.box(STEEL, -0.25, 0, Y[1], Y[1] + 0.18, 0.34, 0.3, 0, "b")
    for i in range(9):                                                                       # tins
        x, z, up = 0.1 + 0.125 * (i % 3), -0.12 + 0.13 * ((i // 3) % 2), 0.128 * (i // 6)
        if i >= 6:
            x += 0.05
        m.cylinder(("drywall_red", "prop_paint_yellow", "prop_paint_green")[(i // 3 + i) % 3], x, z, Y[1] + up + 0.008, Y[1] + up + 0.117, 0.052, 12)
        for a, b in ((0, 0.008), (0.117, 0.125)):
            m.cylinder("metal_brushed", x, z, Y[1] + up + a, Y[1] + up + b, 0.054, 12)
        m.disc("metal_brushed", x, Y[1] + up + 0.124, z, 0.053, 12, True)
    f.box("drywall_red", 0.225, -0.06, Y[1], Y[1] + 0.2, 0.36, 0.24, 0, "b")
    for x, r, k in ((-0.32, 0.13, 11), (-0.02, 0.13, 7), (0.29, 0.1, 9)):                     # plates and bowls
        lathe(m, "plastic_white", x, 0.0, Y[2], [(0, 0)] + [(r * (0.62 if j % 2 == 0 else 1.0), 0.0085 * (j // 2 * 2 + j % 2)) for j in range(2 * k)] + [(r * 0.9, 0.017 * k), (r * 0.55, 0.017 * k - 0.006), (0, 0.017 * k - 0.006)], 16)
        f.box("plastic_white", x, 0, Y[2], Y[2] + 0.017 * k, 1.7 * r, 1.7 * r, 0, "b")
    for i, (x, w) in enumerate(((-0.33, 0.24), (-0.05, 0.26), (0.27, 0.28))):                  # boxes with lids
        m.box("plastic_white", x, 0.0, Y[3], Y[3] + 0.15, w, 0.3, 0, "tb")
        m.box(("plastic_blue", "drywall_red", "plastic_blue")[i], x, 0.0, Y[3] + 0.15, Y[3] + 0.168, w + 0.02, 0.32, 0, "")
        m.box("paper_white", x, -0.151, Y[3] + 0.05, Y[3] + 0.1, 0.09, 0.002, 0, "k")
        f.box("plastic_white", x, 0, Y[3], Y[3] + 0.168, w, 0.3, 0, "b")
    m.box("cardboard", -0.25, 0.0, Y[4], Y[4] + 0.2, 0.36, 0.3, 0.05, "b")
    m.box("int_carpet_sand", -0.25, 0.0, Y[4] + 0.2, Y[4] + 0.202, 0.359, 0.05, 0.05, "b")
    f.box("cardboard", -0.25, 0, Y[4], Y[4] + 0.2, 0.36, 0.3, 0.05, "b")
    for i in range(3):                                                                       # paper towels
        m.cylinder("paper_white", 0.08 + 0.14 * i, 0.02 * (-1) ** i, Y[4], Y[4] + 0.2, 0.062, 12)
        m.disc("paper_white", 0.08 + 0.14 * i, Y[4] + 0.2, 0.02 * (-1) ** i, 0.062, 12, True, 0.02)
    f.box("paper_white", 0.22, 0, Y[4], Y[4] + 0.2, 0.38, 0.12, 0, "b")
    return m, f, [(0, 0.95, 0, 0.485, 0.95, 0.205, "metal")]


def main():
    out = []
    for k in "ab":
        m, f, b = prep_table(k)
        out.append(save(f"workbench_prep_{k}", [(12, m), (50, f)], b))
    m, f, b = pan_rack()
    out.append(save("shelf_lab_pans", [(12, m), (50, f)], b))
    for i, k in enumerate(("plastic_white", "metal_black")):
        m, f, b = tall_planter(k, 5 + i)
        out.append(save(f"planter_tall_{'ab'[i]}", [(12, m), (55, f)], b))
    for i in range(2):
        m, f, b = carton_stack(3 + i)
        out.append(save(f"carton_stack_{'ab'[i]}", [(12, m), (50, f)], b))
    for i, (k, (front, top, tile)) in enumerate(KITCHENS.items()):
        for n, segs in (("kitchen_small", ("drawers", "stove", "sink")), ("kitchen_line", ("cab", "stove", "drawers", "sink")), ("pantry", ("coffee", "sink", "cab"))):
            m, f, b = kitchen(segs, front, top, tile, i)
            out.append(save(f"{n}_{k}", [(10, m), (55, f)], b))
    for k, w in (("a", "int_wood_birch"), ("b", "wood_panel_walnut")):
        m, f, b = console(w)
        out.append(save(f"console_tv_{k}", [(12, m), (50, f)], b))
    for k, c in (("a", ("int_carpet_navy", "int_carpet_sand", "int_carpet_sky")), ("b", ("int_carpet_burgundy", "int_carpet_mustard", "int_carpet_sand")), ("c", ("int_carpet_charcoal", "int_carpet_teal", "int_carpet_sand"))):
        m, f, b = rug(*c)
        out.append(save(f"rug_{k}", [(40, m)], b))
    for k, c in (("a", "int_fabric_white"), ("b", "int_fabric_mustard"), ("c", "int_fabric_teal"), ("d", "fabric_grey")):
        m, f, b = curtains(c)
        out.append(save(f"curtains_{k}", [(14, m), (70, f)], b))
    for k, c in (("a", ("int_wood_birch", "metal_black")), ("b", ("wood_panel_walnut", "wood_panel_walnut"))):
        m, f, b = low_table(*c)
        out.append(save(f"table_low_{k}", [(10, m), (45, f)], b))
    m, f, b = floor_lamp()
    out.append(save("lamp_floor", [(12, m), (55, f)], b))
    for o in out:
        print(*o)


if __name__ == "__main__":
    main()
