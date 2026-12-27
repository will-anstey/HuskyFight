"""Food courts and dining halls: serving counters, food under glass, ovens, hoods, menu boards. Names, menus and signs are our own.

Lines run so that a guest sees the start on the left and the end on the right.
"""
import math

import numpy as np
from shapely.geometry import LineString

import interior_kit as K
import interior_props as props
import interior_text as text
from interior_geom import TAG, fwd, right, yaw_of
from interior_sets import have

FOOD = dict(
    salad=("int_wall_green", "drywall_red", "int_wall_cream", "int_wall_lime", "int_wall_mustard", "int_wall_purple", "int_wall_orange"),
    hot=("int_wall_mustard", "int_wall_cream", "int_wood_cherry", "int_wall_green", "int_wall_orange", "bark_brown"),
    bread=("int_wall_mustard", "int_wall_cream", "int_wood_cherry", "int_carpet_sand"),
    pizza=("drywall_red", "int_wall_mustard", "int_wall_orange", "drywall_red"),
    fruit=("drywall_red", "int_wall_orange", "drywall_yellow", "int_wall_green", "int_wall_purple"))


def _segs(line):
    P = [np.asarray(p, float) for p in line]
    for a, b in zip(P, P[1:]):
        L = float(np.hypot(*(b - a)))
        if L > 0.05:
            r = (b - a) / L
            yield a, b, L, r, np.array([-r[1], r[0]])


PANS = dict(salad="abcdefg", hot="abcdef", bread="abcd", pizza="abc", fruit="abcde")
PAN_SIZE = dict(pizza=(0.56, 0.56), fruit=(0.30, 0.30))             # along the counter, across; the others 0.36 x 0.50


def pans(R, line, y, kinds="salad", depth=0.5, w=0.36):
    """Steel trays with food, let into a counter top at height y above the floor. From afar only a flat coloured plate is left of them."""
    m, F = R.mesh, FOOD[kinds]
    w0, d0 = PAN_SIZE.get(kinds, (0.36, 0.50))
    real, last = [n for n in (f"pan_{kinds}_{c}" for c in PANS[kinds]) if have(n)], None
    for a, b, L, r, n in _segs(line):
        k = max(1, int(L / w))
        th = math.atan2(r[1], r[0])
        for i in range(k):
            c = a + r * L * (i + 0.5) / k
            h = 0.003 if real else 0.012
            m.box("metal_brushed", c[0], c[1], R.y + y, R.y + y + h, L / k - 0.015, depth, th, "b")
            m.box(F[R.rnd.randrange(len(F))], c[0], c[1], R.y + y + h, R.y + y + (0.006 if real else 0.026 + 0.03 * R.rnd.random()), L / k - 0.07, depth - 0.09, th, "b")
            if real:
                last = R.rnd.choice([x for x in real if x != last] or real)
                R.B.prop(last, c[0], c[1], yaw_of(n), R.y + y, R.key, sx=(L / k - 0.015) / w0, sz=depth / d0)


def plates(R, p, y, k=1, mat="plastic_white"):
    """Stack of plates on a counter."""
    if have("plate_stack"):
        return R.B.prop("plate_stack", p[0], p[1], R.rnd.uniform(0, 6), R.y + y, R.key, sy=0.7 + 0.15 * (k % 3))
    K.prism(R.B, R.key, K.disc(p[0], p[1], 0.13, 12), R.y + y, R.y + y + 0.08 + 0.05 * (k % 3), mat, collide=False)


def guard(R, line, y, h=0.42, lean=0.2, depth=0.34, collide=True):
    """Slanted food guard: glass leaning towards the guests, a glass shelf on top, thin steel posts. y = counter top above the floor."""
    m, C, y = R.mesh, R.B.col, R.y + y
    for a, b, L, r, n in _segs(line):
        P = lambda s, o, yy: (a[0] + r[0] * s + n[0] * o, yy, a[1] + r[1] * s + n[1] * o)
        lo, hi, t = y + 0.14, y + h, 0.004
        f = np.cross((r[0], 0, r[1]), (-n[0] * lean, hi - lo, -n[1] * lean))
        f = f / np.linalg.norm(f)
        f = f if f @ np.array([n[0], 0, n[1]]) > 0 else -f
        uv = ((0, h), (L, h), (L, 0), (0, 0))
        for s in (1, -1):
            o = f * t * s
            q = [np.array(P(0.03, lean, lo)) + o, np.array(P(L - 0.03, lean, lo)) + o, np.array(P(L - 0.03, 0, hi)) + o, np.array(P(0.03, 0, hi)) + o]
            m.quad("glass_clear", *(q if s > 0 else (q[1], q[0], q[3], q[2])), tuple(f * s), uv)
        q = [P(0.03, 0.02, hi), P(L - 0.03, 0.02, hi), P(L - 0.03, -depth, hi), P(0.03, -depth, hi)]
        m.quad("glass_clear", *[(v[0], v[1] + t, v[2]) for v in q], (0, 1, 0), uv)
        m.quad("glass_clear", *[(v[0], v[1] - t, v[2]) for v in q[::-1]], (0, -1, 0), uv)
        k = max(1, round(L / 1.3))
        for i in range(k + 1):
            s = 0.03 + (L - 0.06) * i / k
            m.tube("metal_brushed", P(s, 0, y), P(s, 0, hi), 0.011, 5)
            m.tube("metal_brushed", P(s, 0, hi), P(s, lean, lo), 0.007, 4)
        m.beam("metal_brushed", P(0, 0, hi), P(L, 0, hi), 0.018, 0.018)
        if collide:
            C.quad(P(0, lean, y), P(L, lean, y), P(L, 0, hi), P(0, 0, hi), TAG["glass"])


def tray_rail(R, line, y=0.86, off=0.0, n_=3):
    """Three steel tubes in front of a counter to slide trays along."""
    m = R.mesh
    for a, b, L, r, n in _segs(line):
        for i in range(n_):
            o = n * (off + 0.07 + 0.1 * i)
            m.tube("metal_brushed", (a[0] + o[0], R.y + y, a[1] + o[1]), (b[0] + o[0], R.y + y, b[1] + o[1]), 0.012, 5)
        k = max(1, round(L / 1.4))
        for i in range(k + 1):
            c = a + r * (0.1 + (L - 0.2) * i / k)
            u, v = c + n * off, c + n * (off + 0.3)
            m.beam("metal_brushed", (u[0], R.y + y - 0.03, u[1]), (v[0], R.y + y - 0.03, v[1]), 0.03, 0.025)


def board(R, c, r, y, w, h, title, lines=(), mat="int_wall_charcoal", ink="int_text_white", accent="int_text_white", k=1.0):
    """Menu board: title and lines of text on a dark panel, seen from the side n of the line. y = lower edge above the floor."""
    c, r = np.asarray(c, float), np.asarray(r, float)
    n, th = np.array([-r[1], r[0]]), math.atan2(r[1], r[0])
    m, y = R.mesh, R.y + y
    m.box(mat, c[0], c[1], y, y + h, w, 0.045, th)
    f = c + n * 0.0245
    ht = min(0.13 * k, h * 0.24)
    if title:
        ht = min(ht, ht * (w - 0.12) / max(text.width(title, ht), 1e-3))
        R.B.sign(m, title, f, r, y + h - 0.06 - ht / 2, ht, accent)
    s = min(0.052 * k, (h - ht - 0.16) / max(len(lines), 1) / 1.7)
    for i, t in enumerate(lines):
        hh = min(s, s * (w - 0.14) / max(text.width(t, s), 1e-3))
        R.B.sign(m, t, f, r, y + h - 0.14 - ht - s * 1.7 * (i + 0.5), hh, ink)


def fascia(R, p, q, y, h, title, mat, ink="int_text_white", t=0.14, size=None, lamps=True, drop=None):
    """Coloured beam with the name of a counter, hung from the ceiling or on brackets."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    r = (q - p) / L
    n, th, c = np.array([-r[1], r[0]]), math.atan2(r[1], r[0]), (p + q) / 2
    m = R.mesh
    m.box(mat, c[0], c[1], R.y + y, R.y + y + h, L, t, th)
    s = size or h * 0.52
    s = min(s, s * (L - 0.3) / max(text.width(title, s), 1e-3))
    f = c + n * (t / 2 + 0.003)
    R.B.sign(m, title, f, r, R.y + y + h / 2, s, ink)
    if lamps:
        g = c + n * 0.0
        m.box("int_glow_white", g[0], g[1], R.y + y - 0.012, R.y + y, L - 0.1, 0.05, th, "t")
        R.B.light(c[0], R.y + y - 0.05, c[1], R.key, 3.4, 5.0, (1.0, 0.86, 0.68), (min(L * 0.6, 2.4), 0.08), yaw=th)
    top = R.s.top
    if drop is not False and R.y + y + h < top - 0.02:
        for e in (-0.42, 0.42):
            a = c + r * L * e
            m.tube("metal_black", (a[0], R.y + y + h, a[1]), (a[0], top, a[1]), 0.012, 5)


def hood(R, c, w, d, yaw, y=2.05, h=0.5):
    """Steel exhaust hood with a duct up to the ceiling."""
    m = R.mesh
    m.box("metal_brushed", c[0], c[1], R.y + y, R.y + y + h, w, d, yaw, "")
    m.box("metal_black", c[0], c[1], R.y + y - 0.004, R.y + y, w - 0.12, d - 0.12, yaw, "t")
    if R.y + y + h < R.s.top - 0.05:
        m.box("metal_brushed", c[0], c[1], R.y + y + h, R.s.top, 0.5, 0.42, yaw, "tb")
    R.B.light(c[0], R.y + y - 0.05, c[1], R.key, 1.8, 3.6, (1.0, 0.85, 0.66), (w * 0.6, 0.1), yaw=yaw)


def oven(R, p, yaw, mat="int_tile_red"):
    """Round stone oven for pizza with a fire behind the mouth."""
    k = have("oven_pizza")
    if k:
        q = np.asarray(p, float) + fwd(yaw) * 1.17
        R.B.light(q[0], R.y + 1.25, q[1], R.key, 1.8, 3.2, (1.0, 0.55, 0.22), (0.4, 0.3), kind=0)
        return R.put(k, p, yaw, check=False)
    p = np.asarray(p, float)
    f, r = fwd(yaw), right(yaw)
    m, y = R.mesh, R.y
    K.prism(R.B, R.key, K.disc(p[0], p[1], 0.85, 20), y, y + 1.05, mat, "marble_light")
    K.prism(R.B, R.key, K.disc(p[0], p[1], 0.82, 20), y + 1.05, y + 1.5, mat, "")
    n = 20
    A = [2 * math.pi * i / n for i in range(n + 1)]
    for a, b in zip(A, A[1:]):                                       # dome
        for t, u in ((0, 0.6), (0.6, 1.2), (1.2, 1.5708)):
            P = lambda q, s: (p[0] + 0.82 * math.cos(q) * math.cos(s), y + 1.5 + 0.42 * math.sin(s), p[1] + 0.82 * math.sin(q) * math.cos(s))
            c = [P(a, t), P(b, t), P(b, u), P(a, u)]
            nr = np.array([(math.cos(q) * math.cos(s), math.sin(s) * 1.6, math.sin(q) * math.cos(s)) for q, s in ((a, t), (b, t), (b, u), (a, u))])
            nr = nr / np.linalg.norm(nr, axis=1)[:, None]
            m.tris(mat, c, nr, [(a, t), (b, t), (b, u), (a, u)], m._wind(c, nr, np.array([(0, 1, 2), (0, 2, 3)])))
    q = p + f * 0.8
    m.box("metal_black", q[0], q[1], y + 1.05, y + 1.5, 0.78, 0.2, yaw)
    q = p + f * 0.905
    m.vrect("int_glow_amber", q + r * 0.27, q - r * 0.27, y + 1.1, y + 1.4)
    R.B.light(q[0] + f[0] * 0.3, y + 1.25, q[1] + f[1] * 0.3, R.key, 1.4, 3.0, (1.0, 0.55, 0.22), (0.4, 0.3), kind=0)
    R.reserve(p, 1.75, 1.75, yaw, 2.0)


def machine(R, p, yaw, kind="drink"):
    """Machine on a back counter, a prop when there is one."""
    k = have({"drink": "machine_drink", "coffee": "coffee_machine_big", "register": "register_top", "soup": "soup_wells", "cereal": "cereal_dispenser"}[kind])
    y = R.y + 0.92
    p = np.asarray(p, float)
    if k and kind != "drink":
        return R.B.prop(k, p[0], p[1], yaw, y, R.key)
    m, f, r = R.mesh, fwd(yaw), right(yaw)
    m.box("metal_brushed", p[0], p[1], y, y + 0.55, 0.62, 0.46, yaw, "b")
    q = p + f * 0.236
    m.vrect("plastic_black", q + r * 0.27, q - r * 0.27, y + 0.08, y + 0.36)
    m.vrect("screen_on", q + r * 0.2 + f * 0.002, q - r * 0.2 + f * 0.002, y + 0.4, y + 0.5)


def station(R, p, q, name, front="int_wall_charcoal", sign="drywall_red", top="metal_brushed", kind="hot", ink="int_text_white", depth=0.82, back=2.0, menu=(), titles=("MENU",),
            wall="tile_subway", heat=False, till=True, rail=True, fascia_y=2.42, hoods=1, oven_=False, backbar=True, share=0.66, gear=("drink", "coffee", "drink"), along=0.0):
    """Counter with everything around it. p-q: middle line of the counter; the guests stand on its left hand side in plan (n), the cooks behind it;
    `back` = distance to the wall behind, on which the menu boards hang, `along` = how much further along that wall its things are than the counter."""
    B, m, y = R.B, R.mesh, R.y
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    r = (q - p) / L
    n, th = np.array([-r[1], r[0]]), math.atan2(r[1], r[0])
    P = lambda s, o: p + r * s + n * o
    look = yaw_of(n)                                                 # the way the cooks look
    K.counter(B, R.key, [p, q], y, depth, 0.92, front, top)
    R.take_poly(K.path([p, q], depth), 0.95)
    cut = L * (share if till else 1.0) - 0.1
    pans(R, [P(0.12, -0.04), P(cut, -0.04)], 0.92, kind)
    guard(R, [P(0.08, 0.12), P(cut + 0.04, 0.12)], 0.92)
    if rail:
        tray_rail(R, [P(0.05, depth / 2), P(L - 0.05, depth / 2)])
        R.reserve(P(L / 2, depth / 2 + 0.18), L, 0.34, th, 0.9)
    if till:
        c = P(L - 0.62, 0.0)
        B.prop("register_top", c[0], c[1], yaw_of(-n) + math.pi, y + 0.92, R.key)
        for i in range(2):
            o = cut + 0.28 + i * 0.22
            if o > L - 1.0:                                          # a short counter: the till stands here already
                break
            c = P(o, 0.12)
            m.box(("drywall_red", "int_wall_mustard")[i], c[0], c[1], y + 0.92, y + 1.08, 0.07, 0.07, th, "b")
    fascia(R, P(0.1, 0.1), P(L - 0.1, 0.1), fascia_y, 0.42, name, sign, ink)
    if back:
        # work top along the wall behind, boards above it
        if backbar:
            a, b = P(0.25 + along, -back + 0.32), P(L - 0.25 + along, -back + 0.32)
            K.counter(B, R.key, [a, b], y, 0.6, 0.92, "metal_brushed", "metal_brushed", 0.0)
            R.take_poly(K.path([a, b], 0.6), 0.95)
            for i, k in enumerate(gear[: max(1, int(L / 1.7))]):
                c = P(L * (0.18 + 0.32 * i) + along, -back + 0.32)
                if not (oven_ and i == 1):
                    machine(R, c, look, k)
        for i in range(hoods):
            c = P(L * (i + 0.5) / hoods + along, -back + 0.5)
            if fascia_y > 2.1:
                hood(R, c, min(1.7, L / hoods - 0.3), 0.75, th, 1.98, 0.22)
        k = max(1, int((L - 0.3) / 1.35))
        for i in range(k):
            t = titles[i % len(titles)]
            rows = menu[i::k] if menu else ()
            board(R, P(L * (i + 0.5) / k + along, -back + 0.03), r, 2.22, min(1.25, (L - 0.3) / k - 0.08), 0.46, t, rows)
    return P, r, n
