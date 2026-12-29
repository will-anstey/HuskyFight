"""Small furniture that only the interiors need: kitchen lines, pantries, prep tables, a TV console, low tables, rugs, curtains, a floor lamp,
and the loft beds, closets, bathrooms and kitchen machines of the residence hall West Village F.

    Tools/.venv/bin/python Tools/campus/interior_propset.py               writes Assets/props/<name>.hfa for all of them
    Tools/.venv/bin/python Tools/campus/interior_propset.py hall          only those of the residence hall
    Tools/.venv/bin/python Tools/campus/interior_propset.py bed_loft tub  only those of the residence hall with such names

Later steps (prop_panes.py, backs.py) add panes and second faces to finished files. Files written again have lost them until those steps ran again.

Built from boxes and tubes with the mesh class of the interiors, as props so that a thousand flats share one mesh. Front at -Z, pivot on
the floor in the middle; everything that stands at a wall has its back at the largest z.
"""
import math
import os
import sys

import numpy as np
from shapely.geometry import Polygon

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


def cloth_sheet(m, mat, rows, h=0.0015):
    """Cloth that hangs in folds: rows of points from below upwards, or from above downwards. Its two sides lie 2 h apart and the open edges are closed. With both
    sides in one place the far one, in quite another light, shows through along every fold as a broken line."""
    R = np.asarray(rows, float)
    t = np.gradient(R, axis=1)
    n = np.cross(np.broadcast_to((0.0, 1.0, 0.0), R.shape), t)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    up = 1 if R[-1, 0, 1] > R[0, 0, 1] else -1
    A, B = R + n * h, R - n * h                                                      # with rows that go up, loft() shows the side of n
    loft(m, mat, A[::up], False, 80)
    loft(m, mat, B[::-up], False, 80)
    for k in (0, -1):
        E = np.stack([A[:, k], B[:, k]], 1)[::up]
        out = np.cross(E[-1, 0] - E[0, 0], E[0, 1] - E[0, 0]) @ t[0, k] * (1 if k else -1)
        loft(m, mat, E if out > 0 else E[:, ::-1], False)


def drape(cloth):
    """One curtain, 0.4 m wide and 2.0 m high, that hangs by its eyelets: the rod goes through the folds 4 cm below the upper edge. The rod itself
    belongs to the wall. Plain cloth: a weave shimmers in narrow folds."""
    m, f, W, H, n = Mesh(), Mesh(), 0.4, 2.0, 5
    for M, k in ((m, 8), (f, 2)):
        t = np.linspace(0, 1, n * k + 1)
        wave = np.sin(t * n * 2 * math.pi) if M is m else np.sin((np.arange(len(t)) + 0.5) * math.pi)
        wave[[0, -1]] = 0
        R = [np.stack([(t - 0.5) * W * wide + 0.012 * lean * np.sin(t * 9 + 5 * y), np.full(len(t), y), wave * deep * (1 + 0.2 * np.sin(t * 7 + 2 * y))], 1)
             for y, wide, deep, lean in ((0.0, 1.0, 0.019, 1.0), (0.75, 0.985, 0.017, 0.6), (H, 0.96, 0.0155, 0.0))]          # no deeper: seen aslant the hollows become dark slits
        cloth_sheet(M, cloth, R)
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


# ---------------------------------------------------------------- shapes with soft edges, for the residence hall below

FACE = dict(l=(0, -1), r=(0, 1), b=(1, -1), t=(1, 1), f=(2, -1), k=(2, 1))         # letters of Mesh.box: axis and side


def weld(m, mat, P, N, U, I):
    """Adds triangles. Corners that are alike in every respect become one, and triangles without area go."""
    P, N, U, I = np.asarray(P, float), np.asarray(N, float), np.asarray(U, float), np.asarray(I).reshape(-1, 3)
    _, first, back = np.unique(np.round(np.concatenate([P, N, U], 1), 5) + 0.0, axis=0, return_index=True, return_inverse=True)
    I, P, N, U = back.reshape(-1)[I], P[first], N[first], U[first]
    I = I[np.linalg.norm(np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]), axis=1) > 1e-8]
    m.tris(mat, P, N, U, m._wind(P, N, I))


def bevel(m, mat, cx, cz, y0, y1, w, d, b=0.004, skip="", grain="y", yaw=0.0):
    """Mesh.box with its edges cut off by b, and light that runs round them. Edges of faces left out stay sharp. Wood runs along the axis `grain`."""
    half, mid, g = np.array([w, y1 - y0, d]) / 2, np.array([cx, (y0 + y1) / 2, cz]), "xyz".index(grain)
    b = min(b, 0.9 * half.min())
    gone, shift, P, N, U, I = {FACE[k] for k in skip}, float(mid @ (0.37, 0.73, 0.51)), [], [], [], []

    def corner(s, a, by):                                                            # corner s of the face across axis a, textured like the one across `by`
        q = np.array([s[k] * (half[k] - (b if k != a and (k, s[k]) not in gone else 0)) for k in range(3)])
        v = g if g != by else 2 if by == 1 else 1
        P.append(q), N.append(np.eye(3)[a] * s[a]), U.append(((q + mid)[3 - by - v] + shift, (q + mid)[v] + shift))

    def put(corners, by=None):
        n = len(P)
        for s, a in corners:
            corner(s, a, a if by is None else by)
        I.extend((n, n + i, n + i + 1) for i in range(1, len(corners) - 1))
    at = lambda **k: [k[c] for c in "xyz"]
    for a in range(3):
        o, p = [i for i in range(3) if i != a]
        S = lambda sa, so, sp: at(**{"xyz"[a]: sa, "xyz"[o]: so, "xyz"[p]: sp})
        for sg in (-1, 1):
            if (a, sg) not in gone:
                put([(S(sg, i, j), a) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            for j in (-1, 1):                                                        # the edges that run along axis a
                if (o, sg) not in gone and (p, j) not in gone:
                    put([(S(-1, sg, j), o), (S(1, sg, j), o), (S(1, sg, j), p), (S(-1, sg, j), p)], o)
    for s in np.ndindex(2, 2, 2):
        s = [2 * i - 1 for i in s]
        if not any((k, s[k]) in gone for k in range(3)):
            put([(s, 0), (s, 1), (s, 2)], 0)
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])                                 # rows of vectors times T: a yaw as in Mesh.box
    weld(m, mat, np.array(P) @ T + mid, np.array(N) @ T, U, I)


def skin(m, mat, V, F, U, angle=50.0):
    """Faces F over the points V, four corners each (two may be the same), with a texture place for each corner. Where faces meet at less than `angle` degrees, light runs on."""
    P, U = np.asarray(V, float)[np.asarray(F)], np.asarray(U, float)
    n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    size = np.linalg.norm(n, axis=1)
    keep = size > 1e-8
    P, U, n, e = P[keep], U[keep], n[keep], n[keep] / size[keep, None]
    _, at = np.unique(np.round(P.reshape(-1, 3), 5) + 0.0, axis=0, return_inverse=True)
    at, near, N, c = at.reshape(-1, 4), {}, np.zeros_like(P), math.cos(math.radians(angle))
    for i, row in enumerate(at):
        for v in set(row.tolist()):
            near.setdefault(v, []).append(i)
    for i, row in enumerate(at):
        for k, v in enumerate(row.tolist()):
            g = near[v]
            N[i, k] = n[g][e[g] @ e[i] > c].sum(0)
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    q = np.arange(len(P))[:, None] * 4
    weld(m, mat, P.reshape(-1, 3), N.reshape(-1, 3), U.reshape(-1, 2), np.concatenate([q + (0, 1, 2), q + (0, 2, 3)]))


def loft(m, mat, R, closed=True, angle=50.0, ends="", side=0):
    """Skin over a row of rings with the same number of points. ends: "a" and "b" close the first and the last one.

    Rings that go round from x to z show their outside when the row goes up, as in lathe(). An open strip whose points run along x and whose rows
    run along z shows its upper side. side=1 turns everything away from the middle, side=-1 towards it."""
    R = np.asarray(R, float)
    if closed:
        R = np.concatenate([R, R[:, :1]], 1)
    u, v = np.linalg.norm(np.diff(R, axis=1), axis=2), np.linalg.norm(np.diff(R, axis=0), axis=2).mean(1)
    u, v = np.r_[0, np.cumsum(u[u.sum(1).argmax()])], np.r_[0, np.cumsum(v)]
    k, n = R.shape[:2]
    i, j = (a.reshape(-1) for a in np.meshgrid(np.arange(k - 1), np.arange(n - 1), indexing="ij"))
    C = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
    F, U = [np.stack([a * n + b for a, b in C], 1)], [np.stack([np.stack([u[b], v[a]], 1) for a, b in C], 1)]
    for e, r in (("a", 0), ("b", k - 1)):
        if e in ends:                                                                # a fan over the ring
            q = np.arange(1, n - 1 - closed)
            t = np.stack([0 * q, q, q + 1, q + 1] if r == 0 else [0 * q, q + 1, q, q], 1) + r * n
            flat = np.argsort(np.ptp(R[r], axis=0))[1:]
            F.append(t), U.append(R.reshape(-1, 3)[t][:, :, flat])
    F, U, V = np.concatenate(F), np.concatenate(U), R.reshape(-1, 3)
    if side:
        P = V[F]
        if side * (np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) * (P.mean(1) - V.mean(0))).sum() < 0:
            F, U = F[:, ::-1], U[:, ::-1]
    skin(m, mat, V, F, U, angle)


def sheet(m, mat, p, q, y0, y1):
    """Upright plane that shows on both sides: from afar a thin bar is no more than that."""
    m.vrect(mat, p, q, y0, y1)
    m.vrect(mat, q, p, y0, y1)


def rrect(w, d, r, k=3, cx=0.0, cz=0.0):
    """Outline of a rectangle in x and z with round corners of k pieces."""
    t = np.concatenate([np.linspace(q, q + 1, k + 1) for q in range(4)]) * math.pi / 2
    x, z = np.repeat([1, -1, -1, 1], k + 1), np.repeat([1, 1, -1, -1], k + 1)
    return np.round(np.stack([cx + x * (w / 2 - r) + r * np.cos(t), cz + z * (d / 2 - r) + r * np.sin(t)], 1), 4)


def level(ring, y):
    """An outline in x and z at the height y."""
    return np.insert(np.asarray(ring, float), 1, y, 1)


def hollow(m, mat, w, d, r, steps, k=3, cx=0.0, cz=0.0, dx=0.0):
    """Basin seen from above. steps: (height, how far its wall has come in). dx: so much more on the side of +x (or -x) for each metre that it has come in."""
    R = []
    for y, i in steps:
        q = rrect(w - 2 * i, d - 2 * i, max(r - i * 0.5, 0.02), k, cx, cz)
        q[:, 0] -= abs(dx) * i * np.clip((q[:, 0] - cx) * math.copysign(1, dx) / (w / 2), 0, 1) * math.copysign(1, dx)
        R.append(level(q, y))
    loft(m, mat, R, ends="b", side=-1)


def pipe(m, mat, P, r, n=8, bend=0.0, k=2, ends=""):
    """Round bar along the points P, whose corners turn with the radius `bend` in k pieces. r: one radius, or one for each point."""
    P = [np.asarray(p, float) for p in P]
    if bend:
        Q = [P[0]]
        for a, p, b in zip(P, P[1:], P[2:]):
            u, v = (a - p) / np.linalg.norm(a - p), (b - p) / np.linalg.norm(b - p)
            half = math.acos(float(np.clip(u @ v, -1, 1))) / 2
            t = min(bend / math.tan(half), 0.49 * np.linalg.norm(a - p), 0.49 * np.linalg.norm(b - p))
            c = p + (u + v) / np.linalg.norm(u + v) * t / math.cos(half)
            s, e, w = p + u * t - c, p + v * t - c, math.pi - 2 * half
            Q += [c + (s * math.sin((1 - i / k) * w) + e * math.sin(i / k * w)) / math.sin(w) for i in range(k + 1)]
        P = Q + [P[-1]]
    P = np.array(P)
    d = np.diff(P, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    T = np.concatenate([d[:1], d[1:] + d[:-1], d[-1:]])
    T /= np.linalg.norm(T, axis=1)[:, None]
    s, a, R = np.cross(T[0], (0, 1, 0) if abs(T[0][1]) < 0.9 else (1, 0, 0)), np.arange(n) * 2 * math.pi / n, []
    for p, t, q in zip(P, T, np.broadcast_to(r, len(P))):
        s = s - t * (s @ t)
        s /= np.linalg.norm(s)
        R.append(p + q * (np.cos(a)[:, None] * s + np.sin(a)[:, None] * np.cross(s, t)))
    loft(m, mat, R, ends=ends, angle=65)


def turn(m, mat, at, axis, P, n=12, angle=40.0):
    """lathe() round any axis: (radius, distance from `at`) up the outside and down the inside."""
    t = np.asarray(axis, float) / np.linalg.norm(axis)
    s = np.cross(t, (0, 1, 0) if abs(t[1]) < 0.9 else (1, 0, 0))
    s /= np.linalg.norm(s)
    a = np.arange(n) * 2 * math.pi / n
    loft(m, mat, [np.asarray(at) + t * h + r * (np.cos(a)[:, None] * s + np.sin(a)[:, None] * np.cross(s, t)) for r, h in P], angle=angle)


def pillow(m, mat, cx, cz, y, w, d, h, nx=6, nz=5):
    """Pillow that lies on something level. Its corners stick out a little."""
    u, v = np.sin(np.linspace(-1, 1, nx + 1) * math.pi / 2), np.sin(np.linspace(-1, 1, nz + 1) * math.pi / 2)[:, None]
    H = h * np.sqrt(np.clip((1 - np.abs(u) ** 2.6) * (1 - np.abs(v) ** 2.6), 0, 1))
    loft(m, mat, np.stack([cx + u * w / 2 * (1 - 0.07 * (1 - v ** 2)), y + H, cz + v * d / 2 * (1 - 0.09 * (1 - u ** 2))], -1), False, 80)


def books(m, x0, x1, y, z, depth, height, rnd):
    """Books side by side, their backs at z towards the room."""
    x = x0
    while x < x1 - 0.03:
        w, h, back = min(rnd.uniform(0.07, 0.2), x1 - x), height * rnd.uniform(0.76, 1.0), z + rnd.uniform(0, 0.02)
        w = x1 - x if x1 - x - w < 0.05 else w
        u, v = rnd.random(), rnd.integers(4) / 4
        quad(m, "book_spines", ((x, y, back), (x + w, y, back), (x + w, y + h, back), (x, y + h, back)), (0, 0, -1), ((u + w, v + 0.25), (u, v + 0.25), (u, v), (u + w, v)))
        m.box("paper_white", x + w / 2, (back + z + depth) / 2, y, y + h, w, z + depth - back, 0, "bfklr")
        m.box("cardboard", x + w / 2, (back + z + depth) / 2, y, y + h, w, z + depth - back, 0, "bfkt")
        x += w + (0.0 if rnd.random() < 0.6 else 0.006)


def mug(m, mat, x, z, y, yaw=0.5, r=0.04, h=0.09):
    lathe(m, mat, x, z, y, [(r * 0.92, 0), (r, h), (r * 0.88, h), (r * 0.86, h - 0.02)], 10)
    m.disc(BLACK, x, y + h - 0.02, z, r * 0.87, 10, True)
    a, p = np.array([math.cos(yaw), 0, math.sin(yaw)]), np.array([x, y, z])
    pipe(m, mat, [p + a * (r + i) + (0, h * k, 0) for i, k in ((-0.003, 0.82), (0.021, 0.76), (0.021, 0.34), (-0.004, 0.22))], 0.0055, 4)



# ---------------------------------------------------------------- the residence hall: West Village F

OAK, GLASS, WHITE = "wood_oak", "prop_glass_dark", "prop_porcelain"


def bedding(m, f, cloth, rail):
    """Slats, mattress, blanket, sheet and pillow between side boards 14 cm high whose lower edge is at the height `rail`. Head at +z. The mattress lies a little way
    over the boards: their upper edge would be a thin bright line."""
    y0 = rail - 1.42
    m.box("wood_ply", 0, 0, y0 + 1.468, y0 + 1.48, 0.874, 2.013, 0, "tlrfk")          # slats and a board, seen from below
    for i in range(5):
        m.box(OAK, 0, -0.8 + 0.4 * i, y0 + 1.435, y0 + 1.469, 0.874, 0.07, 0, "tlr")
    f.box(OAK, 0, 0, y0 + 1.42, y0 + 1.56, 0.93, 2.045, 0, "t")
    bevel(m, "prop_mattress", 0, 0, y0 + 1.49, y0 + 1.655, 0.896, 1.97, 0.02, "b")
    x = 1.055 * np.array([-0.430, -0.431, -0.415, -0.29, -0.10, 0.10, 0.29, 0.415, 0.431, 0.430])        # blanket, tucked in at the sides
    y = y0 + np.array([1.555, 1.655, 1.684, 1.696, 1.702, 1.702, 1.696, 1.684, 1.655, 1.555])
    rnd, R = np.random.default_rng(3), []
    for i, z in enumerate((-0.988, -0.990, -0.965, -0.80, -0.62, -0.44, -0.24, -0.04, 0.16, 0.40)):
        soft = np.where(y > y0 + 1.68, 0.006 * np.sin(9 * x + 11 * z + 1.3) + rnd.uniform(-0.005, 0.005, 10), 0)
        R.append(np.stack([x, np.full(10, y0 + 1.555) if i == 0 else np.minimum(y, y0 + 1.65) if i == 1 else y + soft, np.full(10, z)], 1))
    loft(m, cloth, R, False, 60)
    soft = 0.012 * np.sin(7 * x + 0.6) + 0.006 * np.sin(17 * x)                                 # the sheet, turned back over the blanket: thin, its edge not quite straight
    fold = ((0.345, 0.001, 1.0, 1), (0.352, 0.009, 1.002, 1), (0.375, 0.0105, 1.002, 0.8), (0.45, 0.008, 1.002, 0.3), (0.545, 0.006, 1.002, 0), (0.552, -0.05, 1, 0))
    loft(m, "drywall_white", [np.stack([x * k, np.maximum(y + dy + 0.3 * soft * w, y0 + 1.57), z + soft * w], 1) for z, dy, k, w in fold], False, 70)
    pillow(m, "drywall_white", 0.0, 0.765, y0 + 1.65, 0.64, 0.4, 0.125, 7, 6)
    f.box(cloth, 0, -0.31, y0 + 1.555, y0 + 1.702, 0.908, 1.36, 0, "kb")
    f.box("paper_white", 0, 0.68, y0 + 1.555, y0 + 1.702, 0.908, 0.62, 0, "fb")


def bed_loft(cloth):
    """Loft bed for one: ladders at both ends, guard rails, nothing below. Head at +z, the way up at the foot of the left side."""
    m, f = Mesh(), Mesh()
    X, Z, p, H = 0.446, 1.0225, 0.055, 1.95                                          # middle of the posts, their width and height
    L, w = 2 * Z - p, 2 * X - p                                                      # between the posts
    for x in (-X, X):
        for z in (-Z, Z):
            bevel(m, OAK, x, z, 0, H, p, p, 0.006, "b")
            f.box(OAK, x, z, 0, H, p, p, 0, "tb")
            s = math.copysign(1, x)
            for y in (1.455, 1.525):
                turn(m, "metal_black", (x + s * p / 2, y, z), (s, 0, 0), [(0.01, 0), (0.008, 0.0015), (0, 0.0015)], 5)
    for z in (-Z, Z):
        for y0, y1, t in ((1.42, 1.56, 0.032), (1.735, 1.775, 0.026), (1.89, 1.94, 0.032)):
            bevel(m, OAK, 0, z, y0, y1, w, t, 0.005, "lr", "x")
        f.box(OAK, 0, z, 1.89, 1.94, w, 0.032, 0, "lrb")
        for y in (0.28, 0.56, 0.84, 1.12):
            bevel(m, OAK, 0, z, y - 0.024, y + 0.024, w, 0.03, 0.007, "lr", "x")
            sheet(f, OAK, (-w / 2, z), (w / 2, z), y - 0.024, y + 0.024)
    for s in (-1, 1):                                                                # sides: bed rail, guard rails with uprights
        bevel(m, OAK, s * (X + 0.005), 0, 1.42, 1.56, 0.028, L, 0.005, "fk", "z")
        a, b = (-L / 2 if s > 0 else -0.47), L / 2
        for y0, y1 in ((1.735, 1.775), (1.89, 1.94)):
            bevel(m, OAK, s * 0.447, (a + b) / 2, y0, y1, 0.02, b - a, 0.005, "fk" if s > 0 else "k", "z")
            sheet(f, OAK, (s * 0.447, a), (s * 0.447, b), y0, y1)
        bevel(m, OAK, s * 0.4515, 0.0 if s > 0 else 0.28, 1.555, 1.93, 0.018, 0.045, 0.0015)
        if s < 0:
            bevel(m, OAK, s * 0.456, a - 0.012, 1.55, H, 0.029, 0.05, 0.005, "b")
    bedding(m, f, cloth, 1.42)
    posts = [(x, H / 2, z, p / 2, H / 2, p / 2, "wood") for x in (-X, X) for z in (-Z, Z)]
    return m, f, posts + [(0, 1.685, 0, 0.474, 0.265, 1.05, "fabric")]


def bed_low(cloth):
    """Bed for one that stands on the floor, of the same family as bed_loft(). Head at +z."""
    m, f = Mesh(), Mesh()
    X, Z, p, rail = 0.446, 1.0225, 0.055, 0.30
    L, w = 2 * Z - p, 2 * X - p
    for z, H, bars in ((-Z, 0.62, ((0.55, 0.60, 0.032),)), (Z, 0.92, ((0.60, 0.64, 0.026), (0.715, 0.755, 0.026), (0.85, 0.90, 0.032)))):
        for x in (-X, X):
            bevel(m, OAK, x, z, 0, H, p, p, 0.006, "b")
            f.box(OAK, x, z, 0, H, p, p, 0, "tb")
        for y0, y1, t in ((rail, rail + 0.14, 0.032), *bars):
            bevel(m, OAK, 0, z, y0, y1, w, t, 0.005, "lr", "x")
            f.box(OAK, 0, z, y0, y1, w, t, 0, "lrb")
    for s in (-1, 1):
        bevel(m, OAK, s * (X + 0.005), 0, rail, rail + 0.14, 0.028, L, 0.005, "fk", "z")
        for z in (-Z, Z):
            for y in (rail + 0.035, rail + 0.105):
                turn(m, "metal_black", (s * (X + p / 2), y, z), (s, 0, 0), [(0.01, 0), (0.008, 0.0015), (0, 0.0015)], 5)
    bedding(m, f, cloth, rail)
    return m, f, [(0, 0.29, 0, 0.474, 0.29, 1.05, "fabric"), (0, 0.46, Z, 0.474, 0.46, p / 2, "wood")]


def handle(m, mat, x, y, z, w):
    """Bar on two feet in front of z, w long."""
    m.tube(mat, (x - w / 2, y, z - 0.022), (x + w / 2, y, z - 0.022), 0.006, 6, True)
    for s in (-0.4, 0.4):
        m.tube(mat, (x + s * w, y, z - 0.022), (x + s * w, y, z), 0.0048, 5)


def dresser():
    """Three drawers in the oak of the desk and the wardrobe."""
    W, D, H = 0.762, 0.508, 0.76
    m, f, z = Mesh(), Mesh(), -D / 2 + 0.03                                          # z: face of the drawers
    for M in (m, f):
        M.box(BLACK, 0, 0.012, 0, 0.06, W - 0.05, D - 0.09, 0, "tbk")
    m.vrect(BLACK, (W / 2 - 0.006, z + 0.0185), (0.006 - W / 2, z + 0.0185), 0.055, H - 0.026)            # dark, behind the gaps
    m.box(OAK, 0, (z + 0.018 + D / 2) / 2, 0.055, H - 0.026, W - 0.012, D / 2 - z - 0.018, 0, "tfk")
    gap = 0.009
    h = (H - 0.026 - 0.062 - 2 * gap - 0.004) / 3
    for i in range(3):
        y = 0.062 + i * (h + gap)
        bevel(m, OAK, 0, z + 0.009, y, y + h, W - 0.013, 0.018, 0.002, "k", "x")
        handle(m, "metal_black", 0, y + h * 0.62, z, 0.18)
        f.box("metal_black", 0, z - 0.012, y + h * 0.62 - 0.007, y + h * 0.62 + 0.007, 0.18, 0.024, 0, "bkl")
    bevel(m, OAK, 0, 0, H - 0.026, H, W, D, 0.004, "", "x")
    f.box(OAK, 0, 0.015, 0.06, H - 0.026, W - 0.012, D - 0.03, 0, "tbk")
    f.box(OAK, 0, 0, H - 0.026, H, W, D, 0, "bk")
    return m, f, [(0, H / 2, 0.005, W / 2, H / 2, D / 2 - 0.01, "wood")]


# Clothes from the neck down: (how far below it, half the width, half the thickness), then how long the sleeves are and half how wide.
CUT = dict(
    tee=(((0, 0.052, 0.014), (0.038, 0.145, 0.02), (0.16, 0.158, 0.027), (0.66, 0.162, 0.017)), 0.215, 0.036),
    shirt=(((0, 0.05, 0.015), (0.038, 0.143, 0.02), (0.17, 0.156, 0.027), (0.75, 0.16, 0.016)), 0.57, 0.027),
    hoodie=(((0, 0.06, 0.028), (0.04, 0.15, 0.03), (0.18, 0.162, 0.036), (0.56, 0.158, 0.034), (0.63, 0.137, 0.027)), 0.58, 0.036),
    coat=(((0, 0.06, 0.026), (0.038, 0.15, 0.03), (0.18, 0.162, 0.036), (0.56, 0.151, 0.031), (1.02, 0.168, 0.028)), 0.61, 0.035),
    dress=(((0, 0.075, 0.012), (0.03, 0.112, 0.018), (0.17, 0.135, 0.029), (0.36, 0.102, 0.022), (1.0, 0.172, 0.035)), 0, 0))


def garment(m, cut, mat, x, a, rod, rnd, collar=None, last=False):
    """Clothes on a hanger, at x on a rod at the height `rod`, turned by a towards the front. last: nothing hangs in front of them."""
    e, n = np.array([math.sin(a), 0, math.cos(a)]), np.array([math.cos(a), 0, -math.sin(a)])
    c, tilt = np.array([x, rod - 0.07 + rnd.uniform(-0.007, 0.007), 0.0]), rnd.uniform(-0.07, 0.07)
    at = lambda s, y, t: c + e * s + n * t - (0, y + tilt * s * min(y * 3, 1), 0)
    ring = lambda y, w, d: [at(s * w, y, t * d) for s, t in ((-1, 0), (-0.6, 1), (0.6, 1), (1, 0), (0.6, -1), (-0.6, -1))]
    pipe(m, "chrome", [at(0, 0.02, 0), at(0, -0.088, 0)], 0.003, 3)
    if cut == "jeans":                                                               # folded over the bar of the hanger
        for s in (-1, 1):
            pipe(m, "int_wood_amber", [at(0, 0, 0), at(s * 0.17, 0.075, 0)], 0.007, 4, ends="b")
        loft(m, mat, [ring(y, w, d) for y, w, d in ((0.078, 0.112, 0.008), (0.105, 0.12, 0.021), (0.62, 0.125, 0.015))], side=1, ends="ab")
        return
    rows, length, r = CUT[cut]
    loft(m, mat, [ring(*q) for q in rows], side=1, ends="b" if collar else "ab", angle=70)
    if collar:
        loft(m, collar, [ring(0.012, rows[0][1] + 0.01, rows[0][2] + 0.007), ring(-0.016, rows[0][1] - 0.004, rows[0][2] + 0.003)], side=1, ends="b")
    for s in (-1, 1) if last else (-1,):
        if length:
            q = np.array([(-0.9, 0.7), (0.35, 0.8), (1, 0), (0.35, -0.8), (-0.9, -0.7)])
            loft(m, mat, [[at(s * (u + p * k), y, t * k * 0.85) for p, t in q] for u, y, k in ((0.132, 0.036, r * 0.8), (0.15, 0.06 + 0.3 * length, r), (0.155, length, r * 0.78))], False, 80, "b", 1)
    if cut == "hoodie":                                                              # the hood lies on the back
        loft(m, mat, [[at(s * 0.09 * k, y, -0.012 - t * 0.034) for s, t in ((-1, 0), (-0.5, 1), (0.5, 1), (1, 0))] for k, y in ((0.7, -0.02), (1, 0.03), (0.6, 0.13))], False, 80, side=1)
    if last:                                                                         # its front is seen: buttons and pockets, or a belt
        d = lambda y: float(np.interp(y, [q[0] for q in rows], [q[2] for q in rows]))
        patch = lambda mat, s0, s1, y0, y1, o: quad(m, mat, [at(s, y, d(y) + o) for s, y in ((s0, y0), (s1, y0), (s1, y1), (s0, y1))], n, ((s0, y0), (s1, y0), (s1, y1), (s0, y1)))
        if cut == "shirt":
            for y0, y1 in ((0.038, 0.17), (0.17, 0.75)):
                patch(collar, -0.014, 0.014, y0, y1, 0.002)
            for s in (-1, 1):
                patch(mat, s * 0.075 - 0.028, s * 0.075 + 0.028, 0.19, 0.27, 0.004)
            for i in range(6):
                patch(BLACK, -0.004, 0.004, 0.1 + 0.1 * i, 0.108 + 0.1 * i, 0.0045)
        elif cut == "hoodie":
            patch("metal_grey", -0.004, 0.004, 0.04, 0.18, 0.003), patch("metal_grey", -0.004, 0.004, 0.18, 0.56, 0.003)
            for s in (-1, 1):
                patch(mat, *sorted((s * 0.02, s * 0.09)), 0.36, 0.52, 0.005)
                patch("int_fabric_white", s * 0.03 - 0.003, s * 0.03 + 0.003, 0.05, 0.17, 0.004)
        else:
            loft(m, collar, [ring(y, 0.105, 0.026) for y in (0.345, 0.375)], side=1)


CLOSETS = dict(                                                                      # cut, cloth, collar or belt, from -x to +x. Nothing hangs in front of the last one
    a=("coat fabric_navy fabric_navy", "coat int_fabric_charcoal int_fabric_charcoal", "hoodie fabric_red fabric_red",
       "shirt int_fabric_white int_fabric_white", "shirt int_fabric_blue int_fabric_blue", "jeans fabric_navy",
       "tee int_fabric_mustard", "hoodie fabric_grey fabric_grey", "jeans int_fabric_charcoal", "tee int_fabric_white",
       "shirt int_fabric_green int_fabric_white", "shirt fabric_red int_fabric_white"),
    b=("dress int_fabric_plum", "dress int_fabric_teal", "coat fabric_tan fabric_tan", "shirt int_fabric_white int_fabric_white",
       "tee int_fabric_pink", "jeans fabric_navy", "shirt int_fabric_lilac int_fabric_lilac",
       "hoodie int_fabric_burgundy int_fabric_burgundy", "tee int_fabric_white", "jeans int_fabric_charcoal", "dress int_fabric_pink",
       "dress int_fabric_burgundy int_fabric_charcoal"),
    c=("coat prop_nylon_black prop_nylon_black", "coat prop_nylon_red prop_nylon_black", "hoodie int_fabric_charcoal int_fabric_charcoal",
       "tee int_fabric_orange", "tee int_fabric_white", "shirt int_fabric_blue int_fabric_blue", "jeans fabric_navy",
       "tee int_fabric_teal", "shirt fabric_grey fabric_grey", "jeans fabric_tan", "hoodie int_fabric_orange int_fabric_orange"))


def shoe(m, mat, x, z, yaw=0.0):
    """Trainer, 0.28 m long, that points to -z."""
    c, s = math.cos(yaw), math.sin(yaw)
    put = lambda p: [(x + a * c - b * s, y, z + a * s + b * c) for a, y, b in p]
    sole = [(-0.03, 0.138), (-0.036, -0.03), (-0.041, -0.09), (-0.02, -0.14), (0.026, -0.14), (0.044, -0.09), (0.033, -0.03), (0.03, 0.138)]
    loft(m, "plastic_white", [put([(a, y, b) for a, b in sole]) for y in (0.001, 0.027)], side=1)
    size = ((-0.137, 0.022, 0.034), (-0.09, 0.041, 0.058), (0.02, 0.034, 0.1), (0.136, 0.029, 0.11))
    R = [[(-w, 0.024, b), (-w * 0.8, h * 0.7, b), (0, h, b), (w * 0.8, h * 0.7, b), (w, 0.024, b)] for b, w, h in size]
    loft(m, mat, [put(r) for r in R], False, 70, "b", 1)
    m.box(BLACK, x - 0.095 * s, z + 0.095 * c, 0.1, 0.112, 0.034, 0.068, yaw, "blrfk")


def closet(kind):
    """Open closet with a full rod, a shelf above it and shoes below."""
    W, D, H, rod, g = 0.914, 0.362, 2.05, 1.665, 0.018
    m, f, rnd = Mesh(), Mesh(), np.random.default_rng(21)
    for M in (m, f):
        for s in (-1, 1):
            M.box(OAK, s * (W - g) / 2, 0, 0, H, g, D, 0, "bk" if M is m else "tbk")
        M.vrect(OAK, (W / 2 - g, D / 2 - 0.02), (g - W / 2, D / 2 - 0.02), 0, H)      # so far in front that neither a wall aslant behind it nor its skirting comes through
        M.box(OAK, 0, 0, 1.74, 1.762, W - 2 * g, D - 0.012, 0, "klr" if M is m else "klrt")
    m.tube("chrome", (g - W / 2, rod, 0), (W / 2 - g, rod, 0), 0.0125, 6)
    row = [r.split() for r in CLOSETS[kind]]
    x, a = np.linspace(-0.345, 0.255, len(row)), np.radians(np.linspace(26, 50, len(row)))
    for i, (cut, mat, *collar) in enumerate(row):
        last = i == len(row) - 1
        garment(m, cut, mat, x[i], a[i], rod, rnd, *collar or (None,), last)
        low, top = (0.69, 0.15) if cut == "jeans" else (0.07 + CUT[cut][0][-1][0], 0.085)
        if i not in (3, 8):                                                          # from afar ten pieces do for twelve
            f.vrect(mat, (x[i] + (0.1 if last else 0.0195 if i in (2, 7) else -0.035), -0.09), (x[i] - 0.09, -0.09), rod - low, rod - top)
    folded = dict(a=("fabric_grey", "int_fabric_white", "fabric_navy"), b=("int_fabric_lilac", "int_fabric_white", "int_fabric_teal"), c=("int_fabric_orange", "fabric_grey", "int_fabric_teal"))[kind]
    y = 1.762
    for i, c in enumerate(folded):                                                   # folded jumpers: the fold is round and looks to the front
        h, k = 0.055 - 0.006 * i, 0.15 - 0.006 * i
        q = [(-0.12, 0.0), (-0.135, 0.3), (-0.135, 0.7), (-0.12, 1.0), (0.11, 0.94)]
        loft(m, c, [[(-0.255 + s * k, y + h * v, z + 0.004 * i) for z, v in q] for s in (1, -1)], False, 60, side=1)
        P = [(-0.255 + k, y + h * v, z + 0.004 * i) for z, v in q + [(0.11, 0)]]
        weld(m, c, P, [(1, 0, 0)] * 6, [(p[2], p[1]) for p in P], [(0, j, j + 1) for j in range(1, 5)])
        y += h + 0.001
    f.box(folded[0], -0.255, 0, 1.762, y, 0.3, 0.25, 0, "bkl")
    if kind == "a":
        bevel(m, "cardboard", 0.2, 0.0, 1.762, 1.97, 0.34, 0.27, 0.003, "bk", "x", 0.05)
        m.box("paper_white", 0.2, -0.1364, 1.83, 1.89, 0.12, 0.003, 0.05, "tbklr")
        f.box("cardboard", 0.2, 0, 1.762, 1.97, 0.34, 0.27, 0, "bkr")
    elif kind == "b":                                                                # hat box
        lathe(m, "int_wall_lilac", 0.2, 0, 1.762, [(0.135, 0), (0.135, 0.11)], 14)
        lathe(m, "paper_white", 0.2, 0, 1.87, [(0.141, 0), (0.141, 0.033), (0, 0.033)], 14)
        f.box("int_wall_lilac", 0.2, 0, 1.762, 1.9, 0.26, 0.26, 0, "bkr")
    else:                                                                            # sports bag
        turn(m, "int_fabric_blue", (0.0, 1.875, -0.01), (1, 0, 0), [(0, 0), (0.098, 0.007), (0.112, 0.035), (0.112, 0.347), (0.098, 0.375), (0, 0.382)], 9)
        for q in (0.1, 0.26):
            turn(m, BLACK, (q, 1.875, -0.01), (1, 0, 0), [(0.1145, 0), (0.1145, 0.025)], 9)
        f.box("int_fabric_blue", 0.19, 0, 1.762, 1.98, 0.37, 0.22, 0, "bkr")
    c = dict(a="fabric_red", b="int_fabric_white", c="int_fabric_teal")[kind]
    for i, s in enumerate((-1, 1)):
        shoe(m, c, -0.34 + 0.11 * i, -0.02 - 0.012 * i, 0.06 * s)
    f.box(c, -0.285, -0.02, 0.0, 0.08, 0.17, 0.27, 0, "bklr")
    if kind == "b":                                                                  # a small suitcase, or a basket with laundry
        bevel(m, "int_wall_teal", 0.17, 0.02, 0.03, 0.44, 0.36, 0.22, 0.02)
        for q in (-0.1, 0.0, 0.1):
            m.box("int_wall_teal", 0.17 + q, -0.092, 0.07, 0.40, 0.03, 0.012, 0, "k")
        pipe(m, BLACK, [(0.09, 0.43, 0.02), (0.1, 0.47, 0.02), (0.24, 0.47, 0.02), (0.25, 0.43, 0.02)], 0.009, 6)
        for s in (-1, 1):
            m.box(BLACK, 0.17 + s * 0.14, 0.02, 0.0, 0.032, 0.03, 0.18, 0, "tb")
        f.box("int_wall_teal", 0.17, 0.02, 0.0, 0.44, 0.36, 0.22, 0, "bkr")
    else:
        c = "int_wall_slate" if kind == "a" else "plastic_white"
        R = (0, 0.34, 0.24, 0.035), (0.35, 0.4, 0.29, 0.04), (0.395, 0.42, 0.31, 0.05), (0.395, 0.385, 0.275, 0.035), (0.3, 0.38, 0.27, 0.035)
        loft(m, c, [level(rrect(w, d, r, 1, 0.17, 0), y) for y, w, d, r in R], angle=30)
        R = (0.31, 0.381, 0.271, 0.035, 0.17), (0.4, 0.2, 0.15, 0.05, 0.14)
        loft(m, "int_fabric_white", [level(rrect(w, d, r, 1, x, 0), y) for y, w, d, r, x in R], ends="b", angle=80)
        pillow(m, folded[2], 0.24, -0.02, 0.335, 0.21, 0.2, 0.1, 3, 2)
        f.box(c, 0.17, 0, 0, 0.41, 0.4, 0.3, 0, "bkr")
    return m, f, [(0, H / 2, 0, W / 2, H / 2, D / 2, "wood")]


def mixer(m, x, y, z, h=0.15, reach=0.115, r=0.011):
    """Basin tap with a lever; the spout looks to -z."""
    turn(m, "chrome", (x, y, z), (0, 1, 0), [(0.026, 0), (0.017, 0.01), (0.015, 0.055)], 8)
    pipe(m, "chrome", [(x, y + 0.05, z), (x, y + h, z), (x, y + h, z - reach), (x, y + h - 0.035, z - reach)], r, 6, 0.032, 1, "b")
    pipe(m, "chrome", [(x + 0.008, y + 0.04, z), (x + 0.04, y + 0.047, z), (x + 0.065, y + 0.075, z)], (0.009, 0.007, 0.005), 4, ends="b")


def plate(m, mat, cx, cz, y0, y1, w, d, holes=(), b=0.003):
    """Table top with soft edges and holes in it (outlines in x and z)."""
    r = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)]) / 2.0
    R = [level(r * (w - 2 * i, d - 2 * i) + (cx, cz), y) for y, i in ((y0, 0), (y1 - b, 0), (y1, b))]
    loft(m, mat, R, angle=50)
    m.flat(mat, Polygon(R[-1][:, [0, 2]], [np.asarray(h) for h in holes]), y1)


def vanity(n):
    """Cabinet with n basins in a stone top, mirror and lamp above."""
    W, D, H = 1.665 if n == 2 else 0.8, 0.555, 0.86
    m, f, wood, stone = Mesh(), Mesh(), "int_wood_birch", "marble_light"
    zf, zb, e = -D / 2 + 0.028, D / 2, W / 2 - 0.003                                 # face of the doors, the wall, half the width of the row of doors
    for M in (m, f):
        M.box(BLACK, 0, 0.04, 0, 0.09, W - 0.02, D - 0.13, 0, "tbk")
    m.box(wood, 0, (zf + 0.018 + zb) / 2, 0.09, H - 0.04, W - 0.004, zb - zf - 0.018, 0, "tfk")
    m.vrect(BLACK, (W / 2 - 0.002, zf + 0.0185), (0.002 - W / 2, zf + 0.0185), 0.09, H - 0.04)             # dark, behind the gaps
    f.box(wood, 0, (zf + zb) / 2, 0.09, H - 0.04, W - 0.004, zb - zf, 0, "tbk")
    doors = [(-e, -0.4785, 1), (-0.4725, -0.138, -1), (0.138, 0.4725, 1), (0.4785, e, -1)] if n == 2 else [(-e, -0.003, 1), (0.003, e, -1)]
    for a, b, s in doors:                                                            # s: the side of the handle
        bevel(m, wood, (a + b) / 2, zf + 0.009, 0.095, H - 0.046, b - a, 0.018, 0.004, "kb")
        m.box("metal_black", b - 0.03 if s > 0 else a + 0.03, zf - 0.011, H - 0.23, H - 0.09, 0.012, 0.022, 0, "k")
        f.box("metal_black", b - 0.03 if s > 0 else a + 0.03, zf - 0.011, H - 0.23, H - 0.09, 0.016, 0.022, 0, "tbklr")
    for i in range(3 if n == 2 else 0):
        h = (H - 0.046 - 0.095 - 0.012) / 3
        y = 0.095 + i * (h + 0.006)
        bevel(m, wood, 0, zf + 0.009, y, y + h, 0.264, 0.018, 0.004, "k" if i else "kb", "x")
        for M in (m, f):
            M.box("metal_black", 0, zf - 0.011, y + h * 0.72, y + h * 0.72 + 0.012, 0.14, 0.022, 0, "k" if M is m else "tbklr")
    X = (-0.44, 0.44) if n == 2 else (0.0,)
    rings = [rrect(0.46, 0.33, 0.09, 3, x, -0.03) for x in X]
    plate(m, stone, 0, 0, H - 0.04, H, W, D, [r[::-1] for r in rings])
    m.box(stone, 0, -D / 2 + 0.0235, H - 0.04, H, W, 0.047, 0, "tfklr")
    f.box(stone, 0, 0, H - 0.04, H, W, D, 0, "bk")
    for x, r in zip(X, rings):
        loft(m, stone, [level(r, y) for y in (H, H - 0.018)], side=-1)
        hollow(m, WHITE, 0.46, 0.33, 0.09, ((H - 0.018, 0), (H - 0.095, 0.017), (H - 0.133, 0.05), (H - 0.145, 0.105)), 3, x, -0.03)
        m.disc("chrome", x, H - 0.1425, -0.03, 0.022, 8, True)
        mixer(m, x, H, 0.185)
        f.box(WHITE, x, -0.03, H, H + 0.003, 0.44, 0.31, 0, "bklrf")
        f.box("chrome", x, 0.13, H, H + 0.15, 0.03, 0.12, 0, "bk")
    for M in (m, f):
        M.box(stone, 0, zb - 0.009, H, H + 0.1, W, 0.018, 0, "bk")
    # mirror and lamp
    w, y0, y1 = W - 0.14, 1.05, 1.95
    m.box("metal_grey", 0, zb - 0.004, y0, y1, w, 0.008, 0, "k")
    for M in (m, f):
        M.vrect("mirror", (w / 2 - 0.004, zb - 0.012), (0.004 - w / 2, zb - 0.012), y0 + 0.004, y1 - 0.004)
    for y in (y0, y1):
        m.box("metal_black", 0, zb - 0.011, y - 0.006, y + 0.006, w + 0.012, 0.022, 0, "k")
    for s in (-1, 1):
        m.box("metal_black", s * w / 2, zb - 0.011, y0 + 0.006, y1 - 0.006, 0.012, 0.022, 0, "tbk")
    l, a, b = 0.62 * w, (2.026, zb - 0.066), (1.988, zb - 0.026)
    for M in (m, f):                                                                 # one slanted face: the renderer makes one lamp of it, which shines down and into the room
        quad(M, "light_warm", [(s * l / 2, *q) for s, q in ((-1, a), (1, a), (1, b), (-1, b))], (0, -0.725, -0.689), ((0, 0), (l, 0), (l, 0.055), (0, 0.055)))
        for s in (-1, 1):
            weld(M, "light_warm", [(s * l / 2, *q) for q in (a, b, (a[0], b[1]))], [(s, 0, 0)] * 3, ((0, 0), (0.04, 0.038), (0.04, 0)), (0, 1, 2))
    m.box("metal_black", 0, zb - 0.034, 2.026, 2.036, l + 0.012, 0.068, 0, "k")
    m.box("metal_black", 0, zb - 0.0125, 1.985, 2.026, 0.12, 0.025, 0, "tk")
    f.box("metal_black", 0, zb - 0.034, 2.026, 2.036, l + 0.012, 0.068, 0, "klr")
    # soap, a cup with toothbrushes, a cream, a folded towel
    x = 0.13 if n == 2 else 0.31
    turn(m, "int_wall_mint", (x, H, 0.16), (0, 1, 0), [(0.03, 0), (0.031, 0.1), (0.01, 0.12), (0, 0.121)], 8)
    pipe(m, BLACK, [(x, H + 0.118, 0.16), (x, H + 0.16, 0.16), (x, H + 0.155, 0.118)], 0.006, 4, ends="b")
    x = 0.74 if n == 2 else -0.32
    lathe(m, "int_wall_sky", x, 0.18, H, [(0.03, 0), (0.035, 0.095), (0.0305, 0.095), (0.03, 0.07)], 8)
    m.disc(BLACK, x, H + 0.072, 0.18, 0.0305, 8, True)
    for j, c in ((-1, "prop_paint_sky"), (1, "plastic_red")):
        p = np.array([x + 0.012 * j, H + 0.075, 0.18])
        pipe(m, c, [p, p + (0.022 * j, 0.1, 0.006 * j)], 0.0042, 4)
        m.box("plastic_white", x + 0.0345 * j, 0.18 + 0.006 * j, H + 0.165, H + 0.192, 0.011, 0.012, 0)
    if n == 2:
        lathe(m, "int_wall_coral", -0.74, 0.18, H, [(0.034, 0), (0.036, 0.05), (0.034, 0.055)], 12)      # tin with a lid
        lathe(m, "metal_white", -0.74, 0.18, H + 0.054, [(0.037, 0), (0.037, 0.014), (0.03, 0.018), (0, 0.018)], 12)
    x, z = (-0.055, 0.0) if n == 2 else (-0.31, 0.0)                                  # towel in three folds
    for i in range(3):
        bevel(m, "int_wall_teal", x + 0.002 * i, z - 0.002 * i, H + 0.0005 + 0.017 * i, H + 0.0165 + 0.017 * i, 0.15 - 0.004 * i, 0.22 - 0.006 * i, 0.007, "b", "x", 0.06)
    return m, f, [(0, 0.45, 0, W / 2, 0.45, D / 2 - 0.01, "wood")]


SINK = 0.012                                                                        # what is fixed to a wall begins so far inside it: not every wall runs quite along a tub


def shower_curtain(m, f, mats, x0, x1, xm, y0, y1, z, folds=9, deep=0.02, lean=0.0, rim=None):
    """Rail from wall to wall, x0 to x1, and a curtain that hangs in folds from x1 to xm: gathered at x1, wider towards xm. mats: cloth and its
    lower band, both plain, see drape(). lean: its lower edge hangs so much farther back than the rail, inside a tub. rim: (x, y), from there on
    outwards it lies on the rim of the tub, whose hollow has round corners."""
    s, rail = math.copysign(1, x1 - x0), "metal_white"
    pipe(m, rail, [(x0 - s * SINK, y1 + 0.03, z), (x1 + s * SINK, y1 + 0.03, z)], 0.0125, 8)
    for x, k in ((x0, s), (x1, -s)):
        turn(m, rail, (x - k * SINK, y1 + 0.03, z), (k, 0, 0), [(0.031, 0), (0.031, SINK + 0.005), (0.0125, SINK + 0.016)], 12)
    f.box(rail, (x0 + x1) / 2, z, y1 + 0.018, y1 + 0.042, abs(x1 - x0), 0.024, 0, "klr")
    for M, n in ((m, 8 * folds), (f, 4)):
        t = np.linspace(0, 1, n + 1)
        x = x1 + (xm - x1) * t ** 1.2
        d = deep * np.sin(t * folds * 2 * math.pi) * np.minimum(0.3 + 1.2 * t, 0.9 - 0.2 * t) if M is m else 0.5 * deep * (-1.0) ** np.arange(n + 1)      # flat where they are narrow
        row = lambda h, k: np.stack([x + 0.008 * (1 - h) * np.sin(t * 11), np.full(n + 1, y0 + (y1 - y0) * h), z + lean * (1 - h) + k * d], 1)
        top, band, low = row(1.0, 0.7), row(0.16, 0.95), row(0.0, 1.0)
        if rim:
            low[:, 1] = np.where(np.abs(low[:, 0]) > rim[0], rim[1], y0)
        for mat, rows in ((mats[0], (top, row(0.6, 0.8), band)), (mats[1], (band, low))):
            cloth_sheet(M, mat, rows)
    for i in range(folds):                                                           # rings
        t = (i + 0.25) / folds
        m.box(rail, x1 + (xm - x1) * t ** 1.2, z, y1 - 0.012, y1 + 0.046, 0.005, 0.034, 0, "tblr")


def valve(m, at, out, r):
    """Round plate on the wall with the body of a tap on it."""
    turn(m, "chrome", np.asarray(at) - SINK * np.asarray(out), out, [(r, 0), (r, SINK + 0.003), (r * 0.95, SINK + 0.007), (r * 0.44, SINK + 0.012), (r * 0.4, SINK + 0.045), (0, SINK + 0.048)], 14)


def bathtub(s, cloth, band):
    """Tub with a front panel, shower and curtain, for a niche between two walls. s: the side of the taps, -1 or 1. Taps and rail sit on the walls at its ends."""
    W, D, H = 1.528, 0.817, 0.50
    m, f, chrome = Mesh(), Mesh(), "chrome"
    # shell: front and ends, rim, hollow. The end across from the taps is the one to lean on.
    c, hw, hd = -s * 0.015, W - 0.17, D - 0.115
    edge = rrect(hw, hd, 0.15, 4, c, -0.0045)
    plate(m, WHITE, 0, 0, 0, H, W, D, [edge[::-1]], 0.012)
    hollow(m, WHITE, hw, hd, 0.15, ((H, 0), (H - 0.02, 0.01), (0.2, 0.05), (0.13, 0.08), (0.105, 0.13)), 4, c, -0.0045, -s * 1.6)
    O, I = (np.array([(-u, a), (u, a), (u, b), (-u, b)]) for u, a, b in ((W / 2 - 0.075, 0.065, H - 0.07), (W / 2 - 0.135, 0.125, H - 0.13)))
    P = np.concatenate([np.insert(O, 2, -D / 2 - 0.0003, 1), np.insert(I, 2, -D / 2 - 0.006, 1)])          # a raised field with sides so flat that no edge shines
    F = np.array([(0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0), (4, 7, 6, 5)])
    skin(m, WHITE, P, F, P[F][:, :, :2])
    turn(m, chrome, (s * (W / 2 - 0.121), 0.4, 0), (-s, 0.12, 0), [(0.032, 0), (0.03, 0.007), (0, 0.009)], 10)                # overflow and drain
    turn(m, chrome, (s * 0.42, 0.105, 0), (0, 1, 0), [(0.03, 0), (0.028, 0.004), (0, 0.004)], 10)
    f.box(WHITE, 0, 0, 0, H, W, D, 0, "tbk")
    q = [np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)]) / 2.0 * k + (o, 0) for k, o in (((W, D), 0), ((hw, hd), c), ((hw - 0.2, hd - 0.12), c))]
    loft(f, WHITE, [level(q[0], H), level(q[1], H), level(q[2], 0.12)], ends="b", angle=20)
    # taps on the end wall
    at = lambda u, y, z=0.0: (s * (W / 2 - u), y, z)
    valve(m, at(0, 0.86), (-s, 0, 0), 0.075)
    pipe(m, chrome, [at(0.035, 0.86), at(0.045, 0.80), at(0.065, 0.75)], (0.011, 0.009, 0.007), 6, ends="b")
    pipe(m, chrome, [at(-SINK, 0.655), at(0.13, 0.65), at(0.142, 0.612)], (0.026, 0.022, 0.018), 8, ends="b")
    pipe(m, chrome, [at(0.03, 0.89), at(0.03, 2.05), at(0.18, 2.035), at(0.215, 1.99)], 0.0105, 6, 0.05, 2)
    turn(m, chrome, at(0.212, 1.994), (-s * 0.5, -0.86, 0), [(0.014, 0), (0.018, 0.02), (0.056, 0.045), (0.055, 0.055), (0, 0.053)], 12)
    turn(m, chrome, at(-SINK, 1.97), (-s, 0, 0), [(0.022, 0), (0.022, SINK), (0.008, SINK + 0.01), (0.008, SINK + 0.024)], 10)
    f.box(chrome, at(0.03, 0)[0], 0, 0.85, 2.05, 0.03, 0.03, 0, "tbk")
    f.box(chrome, at(0.07, 0)[0], 0, 0.62, 0.67, 0.14, 0.05, 0, "tk")
    x = at(0.088, 0)[0]                                                              # basket with bottles that hangs on the shower pipe
    m.box("metal_white", x, 0, 1.215, 1.221, 0.10, 0.27, 0)
    for y in (1.248, 1.275):
        for z in (-0.133, 0.133):
            m.box("metal_white", x, z, y, y + 0.006, 0.10, 0.005, 0)
        for u in (0.040, 0.136):
            m.box("metal_white", at(u, 0)[0], 0, y, y + 0.006, 0.005, 0.27, 0)
    for z in (-0.133, 0.133):
        for u in (0.040, 0.136):
            m.box("metal_white", at(u, 0)[0], z, 1.215, 1.281, 0.006, 0.006, 0, "b")
    for z in (-0.02, 0.02):
        m.box("metal_white", at(0.043, 0)[0], z, 1.275, 1.45, 0.005, 0.005, 0, "b")
    m.box("metal_white", at(0.038, 0)[0], 0, 1.445, 1.452, 0.026, 0.045, 0)
    for z, k, h, r in ((-0.085, "plastic_white", 0.2, 0.03), (0.0, "int_wall_mustard", 0.16, 0.034), (0.082, "prop_paint_sky", 0.13, 0.028)):
        turn(m, k, (x, 1.221, z), (0, 1, 0), [(r, 0), (r, h * 0.75), (r * 0.45, h * 0.86), (r * 0.45, h), (0, h)], 9)
    f.box("metal_white", x, 0, 1.215, 1.38, 0.1, 0.27, 0, "bk")
    shower_curtain(m, f, (cloth, band), s * W / 2, -s * W / 2, -s * 0.02, 0.40, 1.97, -0.30, lean=0.012, rim=(0.655, H + 0.003))
    return m, f, [(0, H / 2, 0, W / 2, H / 2, D / 2, "tile")]


def rollin_shower(cloth, band):
    """Shower without a step: floor in line with the room, grab bar and hand shower in the middle of the back, folding seat at the end +x."""
    W, D = 1.525, 0.814
    m, f = Mesh(), Mesh()
    zb, xe = D / 2, W / 2
    for M in (m, f):
        M.box("int_tile_slate", 0, 0.004, 0, 0.01, 2 * xe, D - 0.01, 0, "bfklr")
        M.box("metal_brushed", 0, -D / 2 + 0.007, 0, 0.0125, 2 * xe - 0.002, 0.012, 0, "bklr")
    m.box("metal_brushed", 0, 0.29, 0.01, 0.013, 0.7, 0.07, 0, "b")                  # drain
    for i in range(9):
        m.box(BLACK, -0.28 + 0.07 * i, 0.29, 0.013, 0.0155, 0.045, 0.012, 0, "bfklr")
    # grab bar, tap, hand shower on a rail
    pipe(m, "chrome", [(-0.45, 0.86, zb + SINK), (-0.45, 0.86, zb - 0.055), (0.45, 0.86, zb - 0.055), (0.45, 0.86, zb + SINK)], 0.016, 8, 0.028, 1)
    for s in (-1, 1):
        turn(m, "chrome", (s * 0.45, 0.86, zb + SINK), (0, 0, -1), [(0.04, 0), (0.04, SINK + 0.003), (0.037, SINK + 0.007), (0.016, SINK + 0.009)], 12)
    valve(m, (0, 1.06, zb), (0, 0, -1), 0.07)
    pipe(m, "chrome", [(0, 1.06, zb - 0.04), (0.05, 1.05, zb - 0.048), (0.09, 1.035, zb - 0.062)], (0.011, 0.009, 0.007), 6, ends="b")
    pipe(m, "chrome", [(0.16, 1.05, zb + SINK), (0.16, 1.05, zb - 0.045), (0.16, 1.92, zb - 0.045), (0.16, 1.92, zb + SINK)], 0.0105, 6, 0.02, 1)
    pipe(m, "chrome", [(0.16, 1.60, zb - 0.07), (0.16, 1.76, zb - 0.085), (0.16, 1.80, zb - 0.12)], (0.012, 0.014, 0.02), 6, ends="a")
    turn(m, "chrome", (0.16, 1.795, zb - 0.105), (0, -0.5, -0.85), [(0.02, 0), (0.055, 0.02), (0.054, 0.032), (0, 0.03)], 11)
    m.box("chrome", 0.16, zb - 0.052, 1.69, 1.73, 0.04, 0.05, 0, "k")
    pipe(m, "metal_brushed", [(0.0, 1.0, zb - 0.02), (0.02, 0.72, zb - 0.06), (0.10, 0.62, zb - 0.075), (0.19, 0.80, zb - 0.075), (0.17, 1.30, zb - 0.07), (0.16, 1.60, zb - 0.07)], 0.007, 5, 0.12, 1)
    f.box("chrome", 0, zb - 0.055, 0.845, 0.875, 0.93, 0.03, 0, "klr")
    f.box("chrome", 0.16, zb - 0.045, 1.05, 1.92, 0.03, 0.03, 0, "tbk")
    # seat with slats
    x0 = xe - 0.42
    for i in range(4):
        bevel(m, "plastic_white", (x0 + xe) / 2 - 0.01, 0.06 + 0.098 * (i - 1.5), 0.45, 0.472, 0.38, 0.086, 0.006)
    for z in (-0.09, 0.21):
        m.box("metal_brushed", (x0 + xe) / 2, z, 0.428, 0.449, 0.41, 0.022, 0, "tr")
        pipe(m, "metal_brushed", [(x0 + 0.1, 0.43, z), (xe - 0.006, 0.16, z)], 0.009, 6)
    m.box("metal_brushed", xe - 0.004, 0.06, 0.13, 0.5, 0.008, 0.36, 0, "r")
    f.box("plastic_white", (x0 + xe) / 2, 0.06, 0.43, 0.472, xe - x0, 0.38, 0, "kr")
    shower_curtain(m, f, (cloth, band), xe, -xe, -0.42, 0.03, 1.97, -0.345, 6, 0.024)
    return m, f, [((x0 + xe) / 2, 0.45, 0.06, 0.21, 0.025, 0.19, "plastic")]


def knobs(m, xs, y, z, r=0.021, mat=BLACK):
    for x in xs:
        turn(m, mat, (x, y, z), (0, 0, -1), [(r, 0), (r * 0.9, 0.022), (0, 0.024)], 9)
        m.box("paper_white", x, z - 0.0262, y + r * 0.15, y + r * 0.7, 0.003, 0.002, 0, "tbklr")


def oven_front(m, f, x, z, w, y0, y1):
    """Oven door: steel frame, dark window, bar."""
    bevel(m, STEEL, x, z + 0.0125, y0, y1, w, 0.025, 0.005, "k", "x")
    a, b = y0 + 0.2 * (y1 - y0), y1 - 0.24 * (y1 - y0)
    m.box(GLASS, x, z - 0.0005, a, b, w * 0.76, 0.007, 0, "k")
    f.box(GLASS, x, z - 0.001, a, b, w * 0.76, 0.006, 0, "tbklr")
    y, g = y1 - 0.055, w * 0.43
    pipe(m, "chrome", [(x - g, y, z), (x - g, y, z - 0.034), (x + g, y, z - 0.034), (x + g, y, z)], 0.0095, 7, 0.018, 2)
    f.box("chrome", x, z - 0.034, y - 0.009, y + 0.009, 2 * g, 0.018, 0, "bklr")


def rings(m, y, spots):
    """Marks on black glass: a double circle for every hot plate."""
    for x, z, r in spots:
        m.disc("metal_grey", x, y, z, r, 18, True, r - 0.005)
        m.disc("metal_grey", x, y, z, r * 0.6, 12, True, r * 0.6 - 0.004)


def stove_range():
    """Free-standing cooker with an oven and a glass top."""
    W, D, H = 0.77, 0.73, 0.92
    m, f, zf = Mesh(), Mesh(), -D / 2 + 0.047
    for M in (m, f):
        M.box(BLACK, 0, 0.03, 0, 0.08, W - 0.05, D - 0.12, 0, "tbk")
    m.box(STEEL, 0, (zf + 0.025 + D / 2) / 2, 0.08, H - 0.03, W, D / 2 - zf - 0.025, 0, "fk")
    m.vrect(BLACK, (W / 2, zf + 0.0255), (-W / 2, zf + 0.0255), 0.08, H - 0.03)             # dark, behind the gaps
    bevel(m, STEEL, 0, zf + 0.0125, 0.085, 0.235, W - 0.003, 0.025, 0.005, "kb", "x")
    m.box(BLACK, 0, zf - 0.001, 0.205, 0.215, W - 0.2, 0.004, 0, "k")
    oven_front(m, f, 0, zf, W - 0.003, 0.243, 0.735)
    bevel(m, STEEL, 0, zf + 0.0125, 0.743, H - 0.036, W - 0.003, 0.025, 0.005, "k", "x")
    knobs(m, (-0.31, -0.2, 0.2, 0.31), 0.815, zf)
    m.box("prop_piano_black", 0, zf - 0.001, 0.782, 0.848, 0.22, 0.004, 0, "k")
    m.box("int_glow_green", 0, zf - 0.004, 0.805, 0.827, 0.075, 0.003, 0, "tbklr")
    bevel(m, "prop_piano_black", 0, 0.0125, H - 0.03, H - 0.0025, W, D - 0.025, 0.005, "k")
    rings(m, H, ((-0.19, -0.15, 0.105), (0.19, -0.15, 0.08), (-0.19, 0.16, 0.08), (0.19, 0.16, 0.105)))
    f.box(STEEL, 0, (zf + D / 2) / 2, 0.08, H - 0.03, W, D / 2 - zf, 0, "tbk")
    f.box("prop_piano_black", 0, 0.0125, H - 0.03, H - 0.0025, W, D - 0.025, 0, "bk")
    f.box(BLACK, 0, zf - 0.012, 0.795, 0.835, 0.66, 0.024, 0, "bklr")
    return m, f, [(0, H / 2, 0.015, W / 2, H / 2, D / 2 - 0.015, "metal")]


def hood_microwave():
    """Microwave with an extractor below the wall cabinets. It hangs from 1.42 to 1.84 m."""
    W, D, y0, y1 = 0.76, 0.40, 1.42, 1.84
    m, f, zf = Mesh(), Mesh(), -D / 2 + 0.036
    m.box(STEEL, 0, (zf + 0.018 + D / 2) / 2, y0 + 0.004, y1, W, D / 2 - zf - 0.018, 0, "fk")
    m.vrect(BLACK, (W / 2, zf + 0.0185), (-W / 2, zf + 0.0185), y0 + 0.004, y1)
    bevel(m, STEEL, 0.095, zf + 0.009, y0 + 0.03, y1 - 0.045, 0.568, 0.018, 0.004, "k", "x")                                    # door on the left as one looks at it
    m.box(GLASS, 0.115, zf - 0.0005, y0 + 0.075, y1 - 0.085, 0.43, 0.007, 0, "k")
    pipe(m, "chrome", [(-0.158, y0 + 0.07, zf), (-0.158, y0 + 0.07, zf - 0.027), (-0.158, y1 - 0.085, zf - 0.027), (-0.158, y1 - 0.085, zf)], 0.0085, 7, 0.016, 2)
    bevel(m, "prop_piano_black", -0.285, zf + 0.009, y0 + 0.03, y1 - 0.045, 0.186, 0.018, 0.004, "k")
    m.box("int_glow_green", -0.285, zf - 0.001, y1 - 0.105, y1 - 0.075, 0.11, 0.003, 0, "tbklr")
    for i in range(12):
        m.box("metal_grey", -0.285 + 0.045 * (i % 3 - 1), zf - 0.001, y0 + 0.055 + 0.042 * (i // 3), y0 + 0.081 + 0.042 * (i // 3), 0.034, 0.003, 0, "bktlr")
    for i in range(3):                                                               # grille over the whole width
        m.box(STEEL, 0, zf + 0.012, y1 - 0.036 + 0.011 * i, y1 - 0.0305 + 0.011 * i, W - 0.004, 0.012, 0, "k")
    m.box("metal_grey", 0, 0.03, y0 + 0.001, y0 + 0.004, 0.6, 0.24, 0, "t")
    m.box("light_warm", 0, -0.12, y0, y0 + 0.004, 0.22, 0.05, 0, "t")
    f.box(STEEL, 0, (zf + D / 2) / 2, y0 + 0.004, y1, W, D / 2 - zf, 0, "k")
    f.box(GLASS, 0.115, zf - 0.004, y0 + 0.06, y1 - 0.07, 0.45, 0.008, 0, "tbklr")
    f.box("prop_piano_black", -0.285, zf - 0.004, y0 + 0.035, y1 - 0.05, 0.18, 0.008, 0, "tbklr")
    return m, f, [(0, (y0 + y1) / 2, 0.015, W / 2, (y1 - y0) / 2, D / 2 - 0.015, "metal")]


def cooktop():
    """Glass plate with five rings. It lies on a worktop."""
    W, D = 0.906, 0.533
    m, f = Mesh(), Mesh()
    bevel(m, STEEL, 0, 0, 0, 0.007, W, D, 0.002, "b", "x")
    bevel(m, "prop_piano_black", 0, 0, 0.005, 0.0135, W - 0.012, D - 0.012, 0.004, "b")
    rings(m, 0.016, ((-0.3, -0.105, 0.085), (0.3, -0.105, 0.085), (-0.3, 0.14, 0.095), (0.3, 0.14, 0.07), (0.0, 0.055, 0.13)))
    for i in range(5):
        turn(m, STEEL, (-0.13 + 0.065 * i, 0.0135, -0.205), (0, 1, 0), [(0.021, 0), (0.021, 0.003), (0.018, 0.0165), (0, 0.0175)], 9)
        m.box(BLACK, -0.13 + 0.065 * i, -0.213, 0.0305, 0.0325, 0.003, 0.015, 0, "bklrf")
    f.box("prop_piano_black", 0, 0, 0, 0.0135, W, D, 0, "b")
    f.box(STEEL, 0, -0.205, 0.0135, 0.03, 0.3, 0.035, 0, "b")
    return m, f, []


def oven_tower(front):
    """Tall cabinet with an oven at the height of the eyes and a microwave over it."""
    W, D, H = 0.61, 0.685, 2.12
    m, f, zf = Mesh(), Mesh(), -D / 2 + 0.046
    for M in (m, f):
        M.box(BLACK, 0, 0.04, 0, 0.1, W - 0.004, D - 0.14, 0, "tbk")
    m.box(front, 0, (zf + 0.018 + D / 2) / 2, 0.1, H, W, D / 2 - zf - 0.018, 0, "fk")
    m.vrect(BLACK, (W / 2, zf + 0.0185), (-W / 2, zf + 0.0185), 0.1, H)            # dark, behind the gaps
    for a, b in ((0.105, 0.375), (0.381, 0.651), (1.748, H - 0.002)):
        bevel(m, front, 0, zf + 0.009, a, b, W - 0.003, 0.018, 0.004, "k")
        y = b - 0.05 if b < 1 else a + 0.036
        for M in (m, f):
            M.box(STEEL, 0, zf - 0.011, y, y + 0.014, 0.2, 0.022, 0, "k" if M is m else "tbklr")
    oven_front(m, f, 0, zf - 0.004, W - 0.008, 0.66, 1.15)
    bevel(m, STEEL, 0, zf + 0.0085, 1.156, 1.27, W - 0.008, 0.025, 0.004, "k", "x")
    knobs(m, (-0.22, 0.22), 1.213, zf - 0.004)
    m.box("prop_piano_black", 0, zf - 0.005, 1.185, 1.241, 0.2, 0.004, 0, "k")
    m.box("int_glow_green", 0, zf - 0.008, 1.203, 1.223, 0.07, 0.003, 0, "tbklr")
    bevel(m, STEEL, 0, zf + 0.0085, 1.292, 1.738, W - 0.008, 0.025, 0.004, "k", "x")                                           # microwave in its frame
    m.box("prop_piano_black", 0.06, zf - 0.0065, 1.345, 1.685, 0.41, 0.009, 0, "k")
    m.box(GLASS, 0.075, zf - 0.0125, 1.385, 1.645, 0.30, 0.005, 0, "k")
    m.box("prop_piano_black", -0.21, zf - 0.0065, 1.345, 1.685, 0.115, 0.009, 0, "k")
    m.box("int_glow_green", -0.21, zf - 0.012, 1.64, 1.66, 0.07, 0.003, 0, "tbklr")
    for i in range(8):
        m.box("metal_grey", -0.21 + 0.036 * (i % 2 - 0.5), zf - 0.012, 1.42 + 0.045 * (i // 2), 1.448 + 0.045 * (i // 2), 0.027, 0.003, 0, "tbklr")
    f.box(front, 0, (zf + D / 2) / 2, 0.1, H, W, D / 2 - zf, 0, "bk")
    f.box(STEEL, 0, zf - 0.002, 0.66, 1.27, W - 0.012, 0.004, 0, "tbklr")
    f.box(STEEL, 0, zf - 0.002, 1.292, 1.738, W - 0.012, 0.004, 0, "tbklr")
    f.box("prop_piano_black", 0, zf - 0.009, 1.345, 1.685, 0.53, 0.004, 0, "tbklr")
    return m, f, [(0, H / 2, 0.02, W / 2, H / 2, D / 2 - 0.02, "wood")]


def dryer_big():
    """Dryer of a laundry room with a round door of 0.8 m."""
    W, D, H = 1.06, 1.14, 1.62
    m, f, zf, y = Mesh(), Mesh(), -D / 2 + 0.075, 0.80
    for M in (m, f):
        M.box(BLACK, 0, 0.03, 0, 0.06, W - 0.06, D - 0.14, 0, "tbk")
    bevel(m, "metal_white", 0, (zf + D / 2) / 2, 0.06, H, W, D / 2 - zf, 0.014, "kb")
    f.box("metal_white", 0, (zf + D / 2) / 2, 0.06, H, W, D / 2 - zf, 0, "kb")
    turn(m, "chrome", (0, y, zf), (0, 0, -1), [(0.41, 0), (0.402, 0.025), (0.375, 0.043), (0.325, 0.045), (0.296, 0.012)], 26)
    turn(m, GLASS, (0, y, zf), (0, 0, -1), [(0.299, 0.014), (0.2, 0.038), (0, 0.054)], 22)
    turn(f, "chrome", (0, y, zf), (0, 0, -1), [(0.41, 0), (0.34, 0.045)], 10)
    turn(f, GLASS, (0, y, zf), (0, 0, -1), [(0.34, 0.043), (0, 0.05)], 10)
    for q in (-0.13, 0.13):                                                          # hinges and a grip
        bevel(m, STEEL, 0.415, zf - 0.018, y + q - 0.045, y + q + 0.045, 0.06, 0.036, 0.006, "k")
    bevel(m, BLACK, -0.375, zf - 0.052, y - 0.1, y + 0.1, 0.032, 0.036, 0.011, "k")
    bevel(m, "plastic_grey", 0, zf - 0.009, 1.29, H - 0.02, W - 0.04, 0.022, 0.006, "k")                                        # panel
    m.box("prop_piano_black", 0.16, zf - 0.022, 1.36, 1.53, 0.42, 0.008, 0, "k")
    m.box("prop_led_amber", 0.24, zf - 0.0275, 1.43, 1.49, 0.16, 0.003, 0, "tbklr")
    for i in range(3):
        turn(m, ("prop_paint_green", "prop_paint_yellow", "plastic_red")[i], (0.11 - 0.054 * i, 1.46, zf - 0.026), (0, 0, -1), [(0.018, 0), (0.017, 0.006), (0, 0.008)], 9)
    turn(m, "plastic_white", (-0.16, 1.445, zf - 0.02), (0, 0, -1), [(0.055, 0), (0.052, 0.008), (0.035, 0.012), (0.031, 0.034), (0, 0.036)], 13)
    m.box(BLACK, -0.16, zf - 0.0565, 1.45, 1.475, 0.005, 0.003, 0, "tbklr")
    bevel(m, STEEL, -0.37, zf - 0.035, 1.335, 1.555, 0.17, 0.03, 0.006, "k", "x")                                               # box for the card
    m.box(BLACK, -0.37, zf - 0.052, 1.44, 1.452, 0.09, 0.004, 0, "tbklr")
    m.box("prop_led_green", -0.32, zf - 0.052, 1.50, 1.512, 0.012, 0.004, 0, "tbklr")
    bevel(m, "metal_white", 0, zf - 0.007, 0.1, 0.33, W - 0.16, 0.018, 0.005, "k")                                              # flap of the filter
    for i in range(3):
        m.box(BLACK, 0, zf - 0.018, 0.142 + 0.055 * i, 0.172 + 0.055 * i, 0.56, 0.006, 0, "tbklr")
    f.box("plastic_grey", 0, zf - 0.01, 1.29, H - 0.02, W - 0.04, 0.02, 0, "kblr")
    f.box("prop_piano_black", 0.16, zf - 0.024, 1.36, 1.53, 0.42, 0.008, 0, "tbklr")
    f.box("prop_led_amber", 0.24, zf - 0.03, 1.43, 1.49, 0.16, 0.004, 0, "tbklr")
    f.box(STEEL, -0.37, zf - 0.03, 1.335, 1.555, 0.17, 0.04, 0, "tbklr")
    return m, f, [(0, H / 2, 0.025, W / 2, H / 2, D / 2 - 0.03, "metal")]


def sink_laundry():
    """Deep sink on four legs."""
    W, D, H, y = 0.70, 0.70, 0.92, 0.85
    m, f, tub, c = Mesh(), Mesh(), "plastic_white", -0.05
    plate(m, tub, 0, 0, y - 0.05, y, W, D, [rrect(0.58, 0.46, 0.07, 3, 0, c)[::-1]], 0.012)
    hollow(m, tub, 0.58, 0.46, 0.07, ((y, 0), (y - 0.014, 0.007), (y - 0.3, 0.028), (y - 0.334, 0.055), (y - 0.342, 0.12)), 3, 0, c)
    m.disc("chrome", 0, y - 0.3385, c, 0.034, 9, True)
    body = [level(rrect(w, d, 0.07, 2, 0, c + o), q) for w, d, q, o in ((0.5, 0.38, y - 0.37, 0), (0.58, 0.47, y - 0.34, 0), (0.64, 0.56, y - 0.05, 0.02))]
    loft(m, tub, body, ends="a")
    m.flat(tub, Polygon([(W / 2, D / 2), (-W / 2, D / 2), (-W / 2, -D / 2), (W / 2, -D / 2)], [body[2][:, [0, 2]]]), y - 0.05, False)      # the rim from below
    bevel(m, tub, 0, D / 2 - 0.045, y - 0.002, H, W, 0.09, 0.012, "bk")
    for s in (-1, 1):
        for z in (-0.27, 0.27):
            pipe(m, "metal_grey", [(s * 0.30, y - 0.05, z), (s * 0.318, 0.02, z * 1.06)], 0.017, 7)
            lathe(m, BLACK, s * 0.318, z * 1.06, 0, [(0.022, 0), (0.021, 0.024), (0, 0.024)], 6)
            e = np.array([s, -math.copysign(1, z)]) * 0.014
            sheet(f, "metal_grey", np.array([s * 0.31, z * 1.03]) - e, np.array([s * 0.31, z * 1.03]) + e, 0, y - 0.05)
        turn(m, "chrome", (s * 0.10, H, 0.305), (0, 1, 0), [(0.02, 0), (0.017, 0.03), (0.026, 0.035), (0.023, 0.052), (0, 0.055)], 7)
        m.box(("prop_paint_blue", "plastic_red")[(s + 1) // 2], s * 0.10, 0.305, H + 0.054, H + 0.0575, 0.013, 0.013, 0.8, "b")
    bevel(m, "chrome", 0, 0.305, H + 0.005, H + 0.032, 0.24, 0.035, 0.006, "b")
    pipe(m, "chrome", [(0, H + 0.02, 0.305), (0, H + 0.2, 0.305), (0, H + 0.2, 0.09), (0, H + 0.13, 0.085)], 0.0115, 7, 0.07, 2, "b")
    pipe(m, "plastic_white", [(0, y - 0.36, c), (0, 0.33, c), (0, 0.33, 0.34)], 0.022, 7, 0.05, 1)
    f.box(tub, 0, 0, y - 0.05, y, W, D, 0, "tb")
    a, b = (np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)]) / 2.0 * k for k in ((W, D), (0.58, 0.46)))
    loft(f, tub, [level(a, y), level(b + (0, c), y), level(b * 0.9 + (0, c), y - 0.33)], ends="b", angle=20)
    f.box(tub, 0, -0.04, y - 0.37, y - 0.05, 0.6, 0.5, 0, "tbk")
    f.box(tub, 0, D / 2 - 0.045, y, H, W, 0.09, 0, "bk")
    sheet(f, "chrome", (-0.012, 0.293), (0.012, 0.317), H, H + 0.2)
    return m, f, [(0, 0.67, 0, W / 2, 0.25, D / 2, "plastic"), (0, 0.21, 0, W / 2 - 0.02, 0.21, D / 2 - 0.03, "metal")]


def grab_bar():
    """Steel bar on the wall, 0.86 m above the floor."""
    m, f, z, y = Mesh(), Mesh(), 0.025, 0.86
    pipe(m, STEEL, [(-0.44, y, z), (-0.44, y, -0.009), (0.44, y, -0.009), (0.44, y, z)], 0.016, 10, 0.024, 3)
    for s in (-1, 1):
        turn(m, STEEL, (s * 0.44, y, z), (0, 0, -1), [(0.04, 0), (0.038, 0.006), (0.0165, 0.008)], 14)
    f.box(STEEL, 0, -0.005, y - 0.014, y + 0.014, 0.91, 0.03, 0, "k")
    return m, f, []


def dining_table(top, leg, kind):
    """Table for six with a few things on it. It stands on two columns: between legs at the corners six chairs would not go."""
    W, D, H, a = 1.224, 0.914, 0.74, 0.28
    m, f = Mesh(), Mesh()
    bevel(m, top, 0, 0, H - 0.03, H, W, D, 0.005, "", "x")
    f.box(top, 0, 0, H - 0.03, H, W, D, 0, "b")
    m.box(leg, 0, 0, H - 0.075, H - 0.03, W - 0.3, 0.06, 0, "t")                       # rails under the top
    for x in (-a, a):
        m.box(leg, x, 0, H - 0.06, H - 0.03, 0.06, D - 0.22, 0, "t")
        if kind == "a":
            turn(m, leg, (x, 0, 0), (0, 1, 0), [(0.2, 0), (0.2, 0.008), (0.185, 0.014), (0.05, 0.024), (0.034, 0.05), (0.034, H - 0.06)], 20)
        else:
            bevel(m, leg, x, 0, 0.05, H - 0.06, 0.075, 0.075, 0.006, "tb")
            bevel(m, leg, x, 0, 0, 0.055, 0.07, 0.4, 0.006, "b", "z")
        f.box(leg, x, 0, 0.03, H - 0.03, 0.068, 0.068, 0, "tb")
        f.box(leg, x, 0, 0, 0.03, *((0.34, 0.34) if kind == "a" else (0.07, 0.4)), 0, "b")
    if kind == "b":
        bevel(m, leg, 0, 0, 0.012, 0.047, 2 * a - 0.07, 0.05, 0.005, "lr", "x")
    if kind == "a":
        turn(m, WHITE, (0.08, H, 0.03), (0, 1, 0), [(0.055, 0), (0.06, 0.008), (0.118, 0.045), (0.155, 0.1), (0.15, 0.102), (0.112, 0.05), (0, 0.016)], 16, 60)
        for c, x, y, z, r in (("plastic_red", 0.025, 0.032, 0.0, 0.037), ("prop_paint_lime", 0.118, 0.032, -0.012, 0.036),
                              ("prop_food_carrot", 0.09, 0.032, 0.085, 0.038), ("plastic_red", 0.078, 0.082, 0.025, 0.036)):
            turn(m, c, (x, H + y, z), (0, 1, 0), [(0, 0), (r * 0.8, r * 0.25), (r, r * 0.9), (r * 0.7, r * 1.6), (0, r * 1.72)], 8, 80)
        m.box("paper_white", -0.33, -0.1, H, H + 0.012, 0.21, 0.29, 0.3, "b")
        m.box("int_wall_navy", -0.32, -0.09, H + 0.012, H + 0.03, 0.17, 0.24, 0.12, "b")
        mug(m, "int_wall_coral", -0.3, 0.2, H)
        turn(f, WHITE, (0.08, H, 0.03), (0, 1, 0), [(0.07, 0), (0.15, 0.1)], 6)
        f.disc("plastic_red", 0.08, H + 0.1, 0.03, 0.15, 6, True)
    else:
        vase(m, WHITE, 0.0, 0.02, H)
        m.box("int_wall_mustard", 0.36, -0.12, H, H + 0.026, 0.17, 0.24, -0.25, "b")
        m.box("paper_white", -0.34, -0.06, H, H + 0.006, 0.21, 0.29, 0.1, "b")
        mug(m, "int_wall_teal", -0.2, -0.22, H)
        f.box(WHITE, 0, 0.02, H, H + 0.16, 0.08, 0.08, 0, "tb")
        sheet(f, "prop_leaf_indoor", (-0.09, 0.02), (0.09, 0.02), H + 0.16, H + 0.3)
        sheet(f, "prop_leaf_indoor", (0, -0.07), (0, 0.11), H + 0.16, H + 0.3)
    return m, f, [(0, H - 0.025, 0, W / 2, 0.025, D / 2, "wood")] + [(x, (H - 0.05) / 2, 0, 0.037, (H - 0.05) / 2, 0.037, "wood") for x in (-a, a)]


def leaves(m, x, y, z, n, long, wide, rnd, lean=0.6):
    """Bunch of pointed leaves that grow from one spot."""
    for i in range(n):
        t, h = i * 2.4 + rnd.uniform(-0.3, 0.3), long * rnd.uniform(0.75, 1.1)
        o, s = np.array([math.cos(t), 0, math.sin(t)]), np.array([-math.sin(t), 0, math.cos(t)])
        c, q = np.array([x, y, z]), lean * rnd.uniform(0.5, 1.2)
        P = [c + o * h * q * k ** 1.5 + (0, h * (k - 0.35 * q * k * k), 0) for k in (0, 0.55, 1)]
        w = (0.25 * wide, wide, 0.004)
        for g in (1, -1):
            loft(m, ("prop_leaf_indoor", "prop_leaf_dark")[i % 2], [[p - s * r / 2 * g, p + s * r / 2 * g] for p, r in zip(P, w)], False, 80)


def vase(m, mat, x, z, y):
    turn(m, mat, (x, y, z), (0, 1, 0), [(0.03, 0), (0.048, 0.03), (0.05, 0.065), (0.03, 0.125), (0.024, 0.15), (0.029, 0.165), (0.022, 0.165), (0.018, 0.14)], 13, 60)
    m.disc("prop_soil", x, y + 0.145, z, 0.0215, 8, True)
    leaves(m, x, y + 0.14, z, 11, 0.21, 0.034, np.random.default_rng(4), 0.75)


def book(m, mat, x, z, y0, y1, w, d, yaw):
    """Book that lies flat, with its cover a little larger than the pages."""
    c, s = math.cos(yaw), math.sin(yaw)
    m.box("paper_white", x + 0.002 * c, z + 0.002 * s, y0 + 0.003, y1 - 0.003, w - 0.008, d - 0.01, yaw, "tbl")
    for a, b in ((y0, y0 + 0.003), (y1 - 0.003, y1)):
        m.box(mat, x, z, a, b, w, d, yaw, "b" if a == y0 else "")
    m.box(mat, x - (w / 2 - 0.002) * c, z - (w / 2 - 0.002) * s, y0 + 0.003, y1 - 0.003, 0.004, d, yaw, "tb")


def side_table(top, leg, kind):
    """Small table beside a sofa or a bed, of the family of the low tables."""
    W, H = 0.508, 0.52
    m, f, a = Mesh(), Mesh(), 0.508 / 2 - 0.035
    bevel(m, top, 0, 0, H - 0.032, H, W, W, 0.004, "", "x")
    f.box(top, 0, 0, H - 0.032, H, W, W, 0, "b")
    for x in (-a, a):
        for z in (-a, a):
            bevel(m, leg, x, z, 0, H - 0.032, 0.036, 0.036, 0.004, "tb")
            f.tube(leg, (x, 0, z), (x, H - 0.032, z), 0.021, 3)
    bevel(m, top, 0, 0, 0.14, 0.158, W - 0.075, W - 0.075, 0.003, "", "x")
    f.box(top, 0, 0, 0.14, 0.158, W - 0.075, W - 0.075, 0, "bfklr")
    if kind == "a":
        for y0, y1, w, d, r, c in ((H, H + 0.028, 0.17, 0.24, 0.25, "int_wall_coral"), (H + 0.028, H + 0.05, 0.15, 0.21, -0.1, "int_wall_navy")):
            book(m, c, 0.08, -0.03, y0, y1, w, d, r)
        mug(m, "int_wall_teal", -0.12, 0.05, H)
        book(m, "int_wall_mustard", 0.02, 0.0, 0.158, 0.19, 0.2, 0.27, 0.1)
        f.box("int_wall_navy", 0.08, -0.03, H, H + 0.05, 0.16, 0.22, 0.1, "b")
    else:
        turn(m, WHITE, (0.03, H, 0.03), (0, 1, 0), [(0.05, 0), (0.075, 0.03), (0.078, 0.06), (0.05, 0.12), (0.018, 0.145), (0.012, 0.15), (0.012, 0.2)], 14, 60)
        for M, n in ((m, 18), (f, 6)):                                               # only light_warm becomes a lamp: one is enough, and it shines on the table
            turn(M, "int_glow_white", (0.03, H, 0.03), (0, 1, 0), [(0.13, 0.19), (0.095, 0.36), (0, 0.36)], n)
        turn(m, "light_warm", (0.03, H, 0.03), (0, 1, 0), [(0, 0.19), (0.13, 0.19)], 18)
        sheet(f, WHITE, (-0.01, -0.01), (0.07, 0.07), H, H + 0.19)
        book(m, "int_wall_teal", -0.13, -0.12, H, H + 0.022, 0.13, 0.19, 0.35)
        book(m, "int_wall_slate", 0.0, 0.0, 0.158, 0.186, 0.2, 0.27, -0.08)
    return m, f, [(0, H / 2, 0, W / 2, H / 2, W / 2, "wood")]


def shelf_wall_books():
    """Board on the wall with books and a plant, 1.55 m above the floor."""
    W, D, y = 0.9, 0.25, 1.55
    m, f, rnd = Mesh(), Mesh(), np.random.default_rng(11)
    bevel(m, OAK, 0, 0, y, y + 0.025, W, D, 0.004, "k", "x")
    f.box(OAK, 0, 0, y, y + 0.025, W, D, 0, "k")
    for x in (-0.32, 0.32):                                                          # brackets
        m.box("metal_black", x, D / 2 - 0.004, y - 0.13, y, 0.03, 0.008, 0, "k")
        m.beam("metal_black", (x, y - 0.12, D / 2 - 0.008), (x, y - 0.004, -D / 2 + 0.05), 0.012, 0.012)
    y += 0.025
    books(m, -0.43, 0.12, y, -0.085, 0.19, 0.26, rnd)
    book(m, "int_wall_coral", 0.23, 0.01, y, y + 0.03, 0.2, 0.17, 0.06)
    book(m, "int_wall_slate", 0.225, 0.01, y + 0.03, y + 0.054, 0.18, 0.16, -0.05)
    turn(m, "plastic_white", (0.375, y, 0.0), (0, 1, 0), [(0.034, 0), (0.047, 0.08), (0.043, 0.08), (0.04, 0.066)], 12)
    m.disc("prop_soil", 0.375, y + 0.068, 0.0, 0.0415, 12, True)
    leaves(m, 0.375, y + 0.066, 0.0, 12, 0.14, 0.026, rnd, 0.5)
    quad(f, "book_spines", ((-0.43, y, -0.08), (0.12, y, -0.08), (0.12, y + 0.23, -0.08), (-0.43, y + 0.23, -0.08)), (0, 0, -1), ((0.55, 0.25), (0, 0.25), (0, 0), (0.55, 0)))
    f.box("cardboard", -0.155, 0.02, y, y + 0.23, 0.55, 0.2, 0, "bfk")
    f.box("int_wall_coral", 0.23, 0.01, y, y + 0.054, 0.19, 0.165, 0, "bk")
    f.box("plastic_white", 0.375, 0, y, y + 0.08, 0.085, 0.085, 0, "tbk")
    f.box("prop_leaf_indoor", 0.375, 0, y + 0.08, y + 0.19, 0.11, 0.11, 0, "bk")
    return m, f, []


def hall():
    """The props of West Village F: name, (largest distance, mesh) from near to far, collision."""
    for k, c in (("", "fabric_red"), ("_navy", "fabric_navy"), ("_grey", "fabric_grey")):
        yield "bed_loft" + k, (11, 55), bed_loft(c)
        yield "bed_low" + k, (11, 55), bed_low(c)
    yield "dresser_dorm", (10, 50), dresser()
    for k in "abc":
        yield "closet_rod_" + k, (11, 50), closet(k)
    yield "vanity_double", (10, 50), vanity(2)
    yield "vanity_single", (10, 50), vanity(1)
    yield "bathtub_l", (11, 50), bathtub(-1, "int_wall_teal", "drywall_white")
    yield "bathtub_r", (11, 50), bathtub(1, "int_wall_mustard", "drywall_white")
    yield "shower_rollin", (11, 50), rollin_shower("drywall_white", "int_wall_blue")
    for k, c in (("a", "drywall_white"), ("b", "int_wall_mustard"), ("c", "int_wall_teal"), ("d", "int_wall_slate")):
        yield "drape_" + k, (13, 70), drape(c)
    yield "stove_range", (10, 55), stove_range()
    yield "hood_microwave", (10, 55), hood_microwave()
    yield "cooktop", (10, 40), cooktop()
    for k, (front, _, _) in KITCHENS.items():
        yield "oven_tower_" + k, (10, 55), oven_tower(front)
    yield "dryer_big", (12, 60), dryer_big()
    yield "sink_laundry", (10, 50), sink_laundry()
    yield "grab_bar", (10, 40), grab_bar()
    for k, c in (("a", ("int_wood_birch", "metal_black", "a")), ("b", ("wood_panel_walnut", "wood_panel_walnut", "b"))):
        yield "table_dining_" + k, (11, 55), dining_table(*c)
        yield "table_side_" + k, (10, 45), side_table(*c)
    yield "shelf_wall_books", (10, 50), shelf_wall_books()


def common():
    """The props that stand in many buildings."""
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
    return out


def main(names):
    out = [] if names else common()
    for n, far, (m, f, b) in hall():
        if not names or "hall" in names or any(k in n for k in names):
            out.append(save(n, list(zip(far, (m, f))), b))
    for o in out:
        print(*o)


if __name__ == "__main__":
    main(sys.argv[1:])
