"""Snell Library: aggregate concrete with smooth bands, an open portico towards the quad, an arcade of tall piers towards
Snell Engineering, and the closed stair tower with its slot of glass. Storey outlines and axes are in campus_table (SNELL)."""
import numpy as np
import shapely

import campus_table
import pitched
import plan as P
from meshkit import FRONT

SM, AG = "concrete_smooth", "concrete_aggregate"
F1, F2, F3 = 1.5, 5.69, 9.875                       # platform, floor 2, floor 3


def build(b):
    p, L = b.p, campus_table.SNELL
    b.facades()
    b.bands()
    b.roofs()
    b.overhangs()
    b.doors()
    b.names()
    for n, e in enumerate(p.entrances):
        if n == 1:
            b.stoop(e)
        b.porch(e)
    ground = p.bands[0].polygon
    platform(b, L, ground)
    piers(b, L)
    tower(b, L)
    roof(b, L)


def platform(b, L, ground):
    """Raised floor of the portico and the arcade with its steps, one storey level with the entrances."""
    g = shapely.union_all([L.rect(-0.5, 0.0, 32.7, 9.0), L.rect(32.7, -0.3, 48.5, 9.0), L.rect(43.0, 0.0, 58.6, 23.8), L.rect(53.4, -6.0, 58.6, 0.0), L.rect(52.0, 23.7, 63.2, 46.5), L.rect(52.0, 46.4, 63.5, 53.9)])
    g = g.buffer(0.02, join_style="mitre").buffer(-0.02, join_style="mitre")              # the parts touch: one platform
    solid = shapely.union_all([ground, campus_table.SNELL_TOWER])
    top = P.largest(g.difference(solid.buffer(-0.02, join_style="mitre")))
    b.slab(top, -0.5, F1, AG, "concrete_sidewalk", against=solid)
    b.flight(L(33.1, -0.3), L(48.1, -0.3), F1, 9, "bld_granite_pink", rails=(3.6, 7.5, 11.4), cheeks=(True, False))
    b.flight(L(58.6, -5.6), L(58.6, 11.6), F1, 9, "bld_granite_pink", rails=(0.15, 5.7, 11.4, 17.05))
    b.flight(L(63.2, 31.2), L(63.2, 39.2), F1, 9, "bld_granite_pink", rails=(0.15, 4.0, 7.85))
    for q0, q1 in (((-0.3, 0.1), (32.4, 0.1)), ((53.6, -5.85), (58.2, -5.85)), ((58.45, 12.2), (58.45, 23.75)), ((58.45, 23.95), (63.05, 23.95)), ((63.05, 23.95), (63.05, 30.7)), ((63.05, 39.7), (63.05, 46.4)), ((63.35, 46.6), (63.35, 53.7)), ((-0.35, 0.15), (-0.35, 1.45))):
        b.guard(L(*q0), L(*q1), F1)


def pier(b, L, s, t, w, d, y0, y1, flare=0.0):
    """Square pier with chamfered corners; the front leans out a little towards the top on the tall ones."""
    c = 0.09
    key = b.cell_of(*L(s, t))
    ring = [(-w / 2 + c, -d / 2), (w / 2 - c, -d / 2), (w / 2, -d / 2 + c), (w / 2, d / 2 - c), (w / 2 - c, d / 2), (-w / 2 + c, d / 2), (-w / 2, d / 2 - c), (-w / 2, -d / 2 + c)]
    lo = [L(s + x, t + z) for x, z in ring]
    m = b.mesh(key)
    n = len(ring)
    q = []
    for i in range(n):
        a, e = lo[i], lo[(i + 1) % n]
        q.append([(a[0], y0, a[1]), (e[0], y0, e[1]), (e[0], y1, e[1]), (a[0], y1, a[1])])
    mid = L(s, t)
    for r in q:
        o = np.array([(r[0][0] + r[1][0]) / 2 - mid[0], 0, (r[0][2] + r[1][2]) / 2 - mid[1]])
        r = np.array(r)
        m.tris(SM, np.array([r[[0, 1, 2]], r[[0, 2, 3]]]), up=o)
    yaw = np.arctan2(L.s[1], L.s[0])
    b.mesh(key, "mid").box(SM, (mid[0], (y0 + y1) / 2, mid[1]), (w / 2, (y1 - y0) / 2, d / 2), yaw, "nsew")
    b.mesh(key).box(SM, (mid[0], y0 + 0.06, mid[1]), (w / 2 + 0.05, 0.06, d / 2 + 0.05), yaw, "tnsew")
    b.col.box((mid[0], (y0 + y1) / 2, mid[1]), (w / 2, (y1 - y0) / 2, d / 2), yaw, "concrete")


def piers(b, L):
    for s in (0.05, 8.2, 16.35, 24.5):                              # wing: one storey high
        pier(b, L, s, 0.52, 0.85, 0.85, F1, F2 - 0.02)
    for s in (33.2, 48.0):                                          # portico: two storeys
        pier(b, L, s, 0.30, 0.95, 1.1, F1, F3 - 0.02)
    for t in (9.0, 16.2, 23.2):                                     # arcade towards Snell Engineering
        pier(b, L, 55.15, t, 1.2, 0.95, F1, F3 - 0.02)
    pier(b, L, 54.5, 0.55, 0.9, 0.9, F1, F2 - 0.02)
    for t in (24.35, 31.5, 38.8, 45.95):
        pier(b, L, 59.35, t, 1.25, 0.95, F1, F3 - 0.02)
    for t in (50.2, 53.4):
        pier(b, L, 63.0, t, 0.9, 0.9, F1, F2 - 0.02)
    # The round column in the middle of the portico carries stripes of our own in the colours of the murals.
    x, z = L(40.6, 0.55)
    key = b.cell_of(x, z)
    cs, y, n = ("5fad56", "f2c14e", "2b4570", "f78154", "efe6d5", "b4436c", "4d9078"), F1, 0
    hs = (1.5, 0.35, 1.1, 0.35, 0.8, 0.35, 1.3, 0.35, 0.9, 0.35, 1.0)
    for h in hs:
        h = min(h, F3 - 0.02 - y)
        if h > 0.05:
            b.mesh(key).cylinder("bld_mural_" + cs[n % 7], (x, z), 0.52, y, y + h, 20, top=False)
            y, n = y + h, n + 1
    b.mesh(key).cylinder(SM, (x, z), 0.60, F1 - 0.01, F1 + 0.12, 20)
    if y < F3 - 0.03:
        b.mesh(key).cylinder(SM, (x, z), 0.52, y, F3 - 0.02, 20, top=False)
    b.mesh(key, "mid").cylinder("bld_mural_5fad56", (x, z), 0.52, F1, F3 - 0.02, 8, top=False)
    b.col.box((x, (F1 + F3) / 2, z), (0.45, (F3 - F1) / 2, 0.45), 0.0, "concrete")
    for s, t in ((36.0, 4.2), (45.2, 4.2), (12.3, 0.9), (20.4, 0.9), (56.5, 14.0), (56.5, 29.0), (56.5, 41.5)):         # lamps under the ceiling
        q = L(s, t)
        y = (F3 if s > 32 else F2) - 0.04
        if s > 32 or t > 0:
            b.mesh(b.cell_of(*q)).box("light_warm", (q[0], y - 0.02, q[1]), (0.24, 0.02, 0.24), 0.0, "nsewb")
            b.light(1, (q[0], y - 0.1, q[1]), 14.0, (1.0, 0.86, 0.68), 9.0, b.cell_of(*q), size=(1.1, 0.6))


def tower(b, L, top=27.0):
    """Stair tower with chamfered corners, a slot of glass over its full height and glass round its foot."""
    t = P.orient(campus_table.SNELL_TOWER, -1.0)
    c = list(t.exterior.coords)[:-1]
    key = b.cell_of(t.centroid.x, t.centroid.y)
    K = lambda g: (key, g)
    back = L(51, 4)
    for a, e in zip(c, c[1:] + c[:1]):
        f = b.fr.add(a, e)
        ln = b.fr.len[f]
        s0 = L.inv(*a)
        front = s0[0] < 49 and L.inv(*e)[1] < -9                    # the chamfer that looks to the quad
        inner = abs(s0[1]) < 0.1 and abs(L.inv(*e)[1]) < 0.1
        for g in ("full", "mid"):
            if front:                                               # the slot
                w = 0.30
                for x0, x1 in ((0, ln / 2 - w), (ln / 2 + w, ln)):
                    b.faces.add(K(g), AG, f, FRONT, x0, x1, -0.6, top, 0.0)
                b.faces.add(K(g), AG, f, FRONT, ln / 2 - w, ln / 2 + w, -0.6, F1 + 0.25, 0.0)
                b.faces.add(K(g), AG, f, FRONT, ln / 2 - w, ln / 2 + w, top - 1.4, top, 0.0)
                b.faces.add(K(g), "bld_glass_blue", f, FRONT, ln / 2 - w, ln / 2 + w, F1 + 0.25, top - 1.4, 0.10)
            else:
                b.faces.add(K(g), AG, f, FRONT, 0, ln, -0.6, top, 0.0)
        if front:
            y = np.arange(F1 + 0.25, top - 1.4, 1.35)
            b.faces.box(K("full"), "window_frame_dark", f, ln / 2 - 0.30, ln / 2 + 0.30, y, y + 0.06, 0.04, 0.10, sides="fud")
            for x in (ln / 2 - 0.30, ln / 2 + 0.24):
                b.faces.box(K("full"), "window_frame_dark", f, x, x + 0.06, F1 + 0.25, top - 1.4, 0.0, 0.10, sides="flr")
        for y in (F2 - 0.35, F3 - 0.35, 13.71, 17.9, 22.1):         # smooth bands
            for g in ("full", "mid"):
                for x0, x1 in (((0, ln / 2 - 0.30), (ln / 2 + 0.30, ln)) if front else ((0, ln),)):
                    b.faces.box(K(g), SM, f, x0, x1, y, y + 0.42, -0.025, 0.0, sides="fud")
        b.faces.course(K("full"), SM, f, -0.05, ln + 0.05, 0.3, ln - 0.3, top, top + 0.18, -0.05, 0.3, "fub")
        b.faces.course(K("mid"), SM, f, 0, ln, 0.3, ln - 0.3, top, top + 0.18, 0.0, 0.3, "fu")
        if not front and not inner and ln > 1.5:                    # glazed foot
            for g in ("full", "mid"):
                b.faces.add(K(g), "bld_glass_teal", f, FRONT, 0.18, ln - 0.18, F1 + 0.35, F2 - 0.55, -0.01)
            n = max(2, round((ln - 0.36) / 1.3))
            x = 0.18 + np.arange(n + 1) * (ln - 0.36) / n
            b.faces.box(K("full"), "window_frame_dark", f, x - 0.03, x + 0.03, F1 + 0.35, F2 - 0.55, -0.07, -0.01, sides="flr")
            for y in (F1 + 0.35, F1 + 1.75, F2 - 0.61):
                b.faces.box(K("full"), "window_frame_dark", f, 0.15, ln - 0.15, y, y + 0.06, -0.07, -0.01, sides="fud")
        b.col.frame_box(b.fr, f, 0, ln, -0.6, top + 0.15, 0, 0.3, "concrete")
    for g in ("full", "mid"):
        b.mesh(key, g).flat("roof_membrane", t, top)
    b.col.flat(t, top)


def roof(b, L):
    """Long glazed skylight, louvred plant rooms and rows of solar modules, as on the aerial photographs."""
    d = max(b.p.decks, key=lambda k: k.y)
    y = d.y
    pitched.gable(b, L, (31.4, 34.6), (16.0, 47.0), y + 0.45, y + 1.7, mat="bld_front_teal", wall="bld_front_teal", over=0.0, trim="bld_frame_silver")
    b.volume(L.rect(31.3, 15.9, 34.7, 47.1), y - 0.05, y + 0.46, SM, coping=SM)
    m = b.mesh(("roof",))
    for k in range(20):
        a, e = L(31.4, 16 + k * 31 / 19), L(33.0, 16 + k * 31 / 19)
        g = L(34.6, 16 + k * 31 / 19)
        m.beam("bld_frame_silver", (a[0], y + 0.64, a[1]), (e[0], y + 1.89, e[1]), 0.06)
        m.beam("bld_frame_silver", (g[0], y + 0.64, g[1]), (e[0], y + 1.89, e[1]), 0.06)
    b.penthouse((4.4, "bld_louver", 0.3), d, L.rect(10.5, 36.5, 24.0, 47.0))
    b.penthouse((3.6, "bld_louver", 0.3), d, L.rect(40.5, 47.5, 52.0, 58.0))
    free = d.polygon.buffer(-1.8, join_style="mitre")
    for c in b.p.cores:
        if c.roof:
            free = free.difference(c.polygon(1.5)).difference(c.front(3.0, 0.8))
    for q in (L.rect(29.5, 14, 36.5, 49), L.rect(9.5, 35.5, 25, 48), L.rect(39.5, 46.5, 53, 59)):
        free = free.difference(q)
    for t in (10.4, 14.0, 17.6, 21.2, 24.8, 28.4):
        for s in (2.0, 10.8, 19.6, 37.8, 46.6):
            r = L.rect(s, t, s + 8.0, t + 1.9)
            if free.contains(r):
                array(b, L, s, t, 8.0, 1.9, y)
    for t in (52.6, 56.2, 60.8, 64.4):
        for s in (18.0, 27.0, 53.5):
            if free.contains(L.rect(s, t, s + 8.0, t + 1.9)):
                array(b, L, s, t, 8.0, 1.9, y)


def array(b, L, s, t, w, d, y, tilt=0.42):
    m = b.mesh(("roof",))
    a, c, e, g = L(s, t), L(s + w, t), L(s + w, t + d), L(s, t + d)
    q = np.array([(a[0], y + 0.22 + tilt, a[1]), (c[0], y + 0.22 + tilt, c[1]), (e[0], y + 0.22, e[1]), (g[0], y + 0.22, g[1])])
    m.tris("bld_front_teal", np.array([q[[0, 1, 2]], q[[0, 2, 3]]]), up=np.array([0.0, 1.0, 0.0]))
    b.mesh(("roof",), "far").tris("bld_front_teal", np.array([q[[0, 1, 2]], q[[0, 2, 3]]]), up=np.array([0.0, 1.0, 0.0]))
    r = q.copy()
    r[2:, 1] -= 0.2
    r[:2, 1] -= 0.2 + tilt
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
        o = (q[i] + q[j]) / 2 - q.mean(0)
        m.tris("metal_grey", np.array([[q[i], q[j], r[j]], [q[i], r[j], r[i]]]), up=np.array([o[0], 0.0, o[2]]))
    for k in range(1, 8):
        u = k / 8
        p0, p1 = q[0] * (1 - u) + q[1] * u, q[3] * (1 - u) + q[2] * u
        m.beam("bld_frame_silver", tuple(p0 + (0, 0.012, 0)), tuple(p1 + (0, 0.012, 0)), 0.03, 0.012, caps=False)
    c2 = q.mean(0)
    b.col.box((c2[0], y + 0.22, c2[2]), (w / 2, 0.22, d / 2), float(np.arctan2(L.s[1], L.s[0])), "metal")
