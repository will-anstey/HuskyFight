"""Known rooms of the teaching, health, arts, engineering and office buildings in the west, east and south of the campus.

Most buildings keep the common layout and get their known rooms put into it (`KNOWN` at the end). Ryder and Behrakis have atriums over several storeys and are
laid out here (`ryder`, `behrakis`). What is documented and what is ours stands in docs/research/interiors.md. Names of counters, pictures and lettering are our own.
"""
import math
import random

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import interior_food as E
import interior_furnish as F
import interior_kit as K
import interior_programs as pr
import interior_sets as T
from interior_geom import TAG, fwd, multi, orect, polygons, rect, right, tag_of, yaw_of
from interior_hero import Draw
from interior_layout import Spec as S
from interior_room import obb

WHITE = "drywall_white"
WARM, SOFT, DAY = (1.0, 0.82, 0.6), (1.0, 0.92, 0.8), (0.93, 0.96, 1.0)


# ================================================================ small helpers

def at(p, yaw, a, b):
    """Point a metres to the right and b metres ahead of p."""
    return np.asarray(p, float) + right(yaw) * a + fwd(yaw) * b


def part(R, mat, p, y0, y1, w, d, yaw=0.0, skip="b", hit=False):
    """Box, heights above the floor."""
    R.mesh.box(mat, p[0], p[1], R.y + y0, R.y + y1, w, d, yaw, skip)
    if hit:
        R.B.col.box(p[0], p[1], R.y + y0, R.y + y1, w, d, yaw, tag_of(mat))


def rod(R, mat, p, y0, q, y1, r=0.014, n=5):
    R.mesh.tube(mat, (p[0], R.y + y0, p[1]), (q[0], R.y + y1, q[1]), r, n)


def lamp(R, p, y, k=4.0, rng=9.0, color=None, size=(0.6, 0.6)):
    R.B.light(p[0], R.y + y, p[1], R.key, k, rng, color, size)


def side(R, d, minL=1.0):
    """Longest wall on the side n, s, w or e of the room."""
    v = np.array(dict(n=(0, 1), s=(0, -1), w=(1, 0), e=(-1, 0))[d], float)
    return max((e for e in R.walls(minL) if e.n @ v > 0.8), key=lambda e: e.L, default=None)


def write(R, e, s, text, y, h, mat="int_text_dark", off=0.012):
    """Lettering on the wall e, its middle at s."""
    if e is not None:
        R.B.sign(R.mesh, text, e.at(s, off), (e.n[1], -e.n[0]), R.y + y, h, mat)


def panel(R, e, a, b, y0, y1, mat, t=0.03, off=0.0):
    c = e.at((a + b) / 2, off + t / 2)
    R.mesh.box(mat, c[0], c[1], R.y + y0, R.y + y1, b - a, t, e.yaw, "")


def clad(R, e, mat, y0=0.0, y1=2.4, pitch=1.2, t=0.03, margin=0.05, fold=0.0, joint=0.012, only=None):
    """Panels with open joints on all free stretches of a wall; fold: every other one stands further out."""
    if e is None:
        return
    for a, b in e.free(y0, y1, margin):
        if only:
            a, b = max(a, only[0]), min(b, only[1])
        if b - a < 0.3:
            continue
        n = max(1, round((b - a) / pitch))
        for i in range(n):
            panel(R, e, a + (b - a) * i / n + joint / 2, a + (b - a) * (i + 1) / n - joint / 2, y0, y1, mat, t + (fold if i % 2 else 0.0))


def picture(R, e, s, y, w, h, seed=1, mats=("int_wall_navy", "int_wall_coral", "int_wall_mustard", "int_wall_teal", "int_wall_cream"), back="int_wall_cream", bars=9):
    """Large picture of our own on a wall: overlapping bands and discs on a pale ground."""
    rnd = random.Random(seed)
    panel(R, e, s - w / 2, s + w / 2, y, y + h, back, 0.02)
    m, n = R.mesh, (e.n[0], 0.0, e.n[1])
    P = lambda a, b, o: (*(e.at(s + a, o))[:1], R.y + y + b, *(e.at(s + a, o))[1:])
    for i in range(bars):
        o, mat = 0.022 + 0.0016 * i, mats[i % len(mats)]
        if i % 3 == 2:
            r = rnd.uniform(0.12, 0.3) * h
            ca, cb = rnd.uniform(-w / 2 + r, w / 2 - r), rnd.uniform(r, h - r)
            t = np.linspace(0, 2 * math.pi, 21)[:-1]
            pos = [P(ca, cb, o)] + [P(ca + r * math.cos(k), cb + r * math.sin(k), o) for k in t]
            nr = np.tile(n, (21, 1))
            m.tris(mat, pos, nr, [(0, 0)] * 21, m._wind(pos, nr, np.array([(0, j + 1, (j + 1) % 20 + 1) for j in range(20)])))
        else:
            a0, a1 = sorted((rnd.uniform(-w / 2 + 0.02, w / 2 - 0.02), rnd.uniform(-w / 2 + 0.02, w / 2 - 0.02)))
            b0 = rnd.uniform(0.02, h * 0.8)
            b1, k = min(b0 + rnd.uniform(0.08, 0.26) * h, h - 0.02), rnd.uniform(-0.25, 0.25) * h
            f = lambda b: min(max(b, 0.02), h - 0.02)
            pos = [P(a0, b0, o), P(max(a1, a0 + 0.3) if a0 + 0.3 < w / 2 else w / 2 - 0.02, f(b0 + k), o), P(max(a1, a0 + 0.3) if a0 + 0.3 < w / 2 else w / 2 - 0.02, f(b1 + k), o), P(a0, b1, o)]
            nr = np.tile(n, (4, 1))
            m.tris(mat, pos, nr, [(0, 0), (1, 0), (1, 1), (0, 1)], m._wind(pos, nr, np.array([(0, 1, 2), (0, 2, 3)])))


def ring_lamp(R, c, r, y, mat="metal_white", k=3.0, w=0.16, h=0.16, color=None):
    """Ring of light with a housing in any colour, on three wires."""
    K.prism(R.B, R.key, K.ring(c[0], c[1], r - w / 2, r + w / 2, n=28), R.y + y, R.y + y + h, mat, mat, "light_panel", collide=False)
    for a in (0.4, 2.5, 4.6):
        q = (c[0] + math.cos(a) * r, c[1] + math.sin(a) * r)
        R.mesh.tube("metal_grey", (q[0], R.y + y + h, q[1]), (q[0], R.s.top, q[1]), 0.005, 3)
    n = max(1, round(r / 0.8))
    for i in range(n):
        a = 2 * math.pi * i / n + 0.3
        q = (c[0] + math.cos(a) * r * (0.6 if n > 1 else 0), c[1] + math.sin(a) * r * (0.6 if n > 1 else 0))
        lamp(R, q, y - 0.05, k / n * 1.5, 9.0, color, (r, r))


def drops(R, g, n, y0, y1, k=2.4, seed=4):
    """Cloud of small glass drops on thin cords, no two at the same height."""
    rnd = random.Random(seed)
    x0, z0, x1, z1 = g.bounds
    got = []
    for _ in range(n * 30):
        p = (rnd.uniform(x0, x1), rnd.uniform(z0, z1))
        if len(got) < n and g.contains(Point(p)) and all(math.dist(p, q) > 0.42 for q in got):
            got.append(p)
            y = R.y + rnd.uniform(y0, y1)
            K.turned(R.B, R.key, p, y, [(0.0, 0.0), (0.05, 0.02), (0.075, 0.08), (0.05, 0.16), (0.015, 0.25)], "int_glow_white", 8)
            R.mesh.tube("metal_grey", (p[0], y + 0.25, p[1]), (p[0], R.s.top, p[1]), 0.003, 3)
            if len(got) % 6 == 3:
                R.B.light(p[0], y - 0.05, p[1], R.key, k, 7.5, SOFT, (0.5, 0.5))


def table_with(R, name, p, yaw, chair, sides="fb", per=2, jitter=0.1):
    """Prop table with chairs. The table claims a little less than its size, so that a chair that stands slightly askew still finds its place."""
    if not R.free(R.box(name, p, yaw, 0.0, 0.02)):
        return False
    R.put(name, p, yaw, pad=-0.07, check=False)
    F.chairs_at(R, chair, np.asarray(p, float), yaw, *T.props.size(name)[:2], sides, per, jitter=jitter)
    return True


def rows(R, chair="chair_tablet_red"):
    """Class room with seats in rows, for the rooms whose number is known."""
    w = F.board_wall(R)
    if w is None:
        return F.seminar(R)
    e, a, b, depth = w
    F.seats(R, e, F.front(R, e, a, b), 2.75, "seat", chair, 1.0, 0.76)
    o = [x for x in R.walls(2) if x is not e]
    hang(R, "whiteboard_wall", o)
    F.posters(R, 1, o)
    R.on_wall("trash_bin", near=R.door_point())


def hang(R, name, walls=None):
    """One prop that hangs on a wall (screen, board), clear of windows and doors. `Room.on_wall` measures such props from the floor and hangs them in front of the glass."""
    name = T.props.pick(name)
    m, w = T.props.meta(name), T.props.size(name)[0]
    y0, y1 = (m["bounds"]["min"][1], m["bounds"]["max"][1]) if m else (0.9, 2.1)
    c = [(e, s) for e in (R.walls(0.8) if walls is None else walls) for a, b in e.free(y0 - 0.04, y1 + 0.04, 0.06) for s in np.arange(a + w / 2, b - w / 2 + 1e-6, 0.3)]
    R.rnd.shuffle(c)
    return any(R.put(name, e.at(s, 0.004), e.yaw) for e, s in c[:30])


def things(R, *names, n=1, **kw):
    """Single props along the walls, on the floor or hanging."""
    for k in names:
        m = T.props.meta(T.props.pick(k))
        for _ in range(n):
            hang(R, k) if m and m["bounds"]["min"][1] > 0.5 else R.on_wall(k, n=1, **kw)


def hall_doors(fl, num, p, n, depth=2.9):
    """The doors of a hall with rising rows lie on the level strip in front of the first row; a door further back would keep the whole floor level.
    p: a point on the wall with the screen, n: from there into the hall."""
    s = next((s for s in fl.spaces if s.num == num), None)
    if s is not None:
        p, n = np.asarray(p, float), np.asarray(n, float) / np.hypot(*n)
        d = np.array([-n[1], n[0]]) * 30
        s.opts["door_zone"] = Polygon([p - d - n * 0.4, p + d - n * 0.4, p + d + n * depth, p - d + n * depth])


def high_bar(R, line, stool="stool_bar", top="wood_oak", depth=0.46, step=0.72, side=1):
    """The shared high counter, but its stools stand straight and a little further out: turned at random most of them do not fit. side 0 = both."""
    k = len(R.occ)
    T.bar(R, line, stool, top, depth=depth, step=999.0)
    if len(R.occ) == k:
        return
    p, q = (np.asarray(v, float) for v in line)
    L = float(np.hypot(*(q - p)))
    d = (q - p) / L
    n = np.array([-d[1], d[0]])
    for i in range(int(L / step)):
        for sg in ((1,) if side > 0 else (-1,) if side < 0 else (1, -1)):
            if R.rnd.random() < 0.9:
                R.put(stool, p + d * (L / 2 + (i - (int(L / step) - 1) / 2) * step) + n * sg * (depth / 2 + 0.25), yaw_of(-n * sg) + R.rnd.uniform(-0.12, 0.12), pad=-0.03)


def window_bar(R, min_len=2.5, off=0.27, **kw):
    """High counter with stools along every facade stretch of the area."""
    for e in R.E:
        if e.kind == "outer" and e.L > min_len:
            for a, b in e.free(0, 1.06, 0.25, low=True):
                if b - a > 1.6:
                    high_bar(R, (e.at(b, off), e.at(a, off)), side=-1, **kw)


def cafe(R, x0, z0, x1, z1, table="table_round", chair=("chair_cafe_wood",), n=4, pitch=2.3):
    """Tables with chairs in straight rows in a part of the room; only the walls and what stands there already limit them."""
    nx, nz = max(1, int((x1 - x0) / pitch)), max(1, int((z1 - z0) / pitch))
    return sum(bool(F.round_table(R, np.array((x0 + (x1 - x0) * (i + 0.5) / nx, z0 + (z1 - z0) * (j + 0.5) / nz)), table, chair[(i + 2 * j) % len(chair)], n)) for j in range(nz) for i in range(nx))


# ================================================================ furniture that is no prop

def long_table(R, p, yaw, L, w=1.35, top="wood_panel_walnut", chair="chair_task", step=0.78, ends=True, foot="metal_black"):
    """Table for many people with chairs all round; its long side runs along right(yaw)."""
    p = np.asarray(p, float)
    if not R.put_box(p, L, w, yaw, 0.76):
        return False
    g = orect(p[0], p[1], L, w, yaw).buffer(-0.12).buffer(0.12)
    K.prism(R.B, R.key, g, R.y + 0.7, R.y + 0.75, top, top, "plastic_black", collide=False)
    n = max(2, round(L / 1.9))
    for i in range(n):
        part(R, foot, at(p, yaw, (i - (n - 1) / 2) * L / n, 0), 0, 0.7, 0.12, w * 0.55, yaw, "tb")
    R.B.col.box(p[0], p[1], R.y, R.y + 0.75, L, w, yaw, TAG["wood"])
    k = int((L - 0.2) / step)
    for i in range(k):
        for sg in (-1, 1):
            R.put(chair, at(p, yaw, (i - (k - 1) / 2) * step, sg * (w / 2 + 0.3)), yaw + (math.pi if sg > 0 else 0) + R.rnd.uniform(-0.15, 0.15), pad=-0.04)
    if ends:
        for sg in (-1, 1):
            R.put(chair, at(p, yaw, sg * (L / 2 + 0.32), 0), yaw + (-math.pi / 2 if sg > 0 else math.pi / 2), pad=-0.04)
    return True


def dinner_table(R, p, chair="chair_cafe_white", n=8, d=1.5, cloth="int_fabric_white"):
    """Round table under a cloth."""
    if not R.free(obb(p[0], p[1], d / 2 + 0.35, d / 2 + 0.35, 0, 0, 0.8)):
        return False
    R.take(obb(p[0], p[1], d * 0.36, d * 0.36, 0.4, 0, 0.75))
    K.prism(R.B, R.key, K.disc(p[0], p[1], d / 2, 20), R.y + 0.24, R.y + 0.745, cloth, cloth, cloth, collide=False)
    part(R, "metal_black", p, 0, 0.24, 0.5, 0.5, 0.4)
    R.B.col.box(p[0], p[1], R.y, R.y + 0.745, d * 0.86, d * 0.86, 0.4, TAG["fabric"])
    a0 = R.rnd.uniform(0, 1)
    for i in range(n):
        a = a0 + 2 * math.pi * i / n
        q = np.asarray(p) + np.array([math.cos(a), math.sin(a)]) * (d / 2 + 0.24)
        R.put(chair, q, yaw_of(np.asarray(p) - q) + R.rnd.uniform(-0.12, 0.12), pad=-0.05)
    return True


def grand(R, p, yaw):
    """Grand piano with its bench; yaw = the way the player looks, p = middle of the keys."""
    if not R.put_box(at(p, yaw, 0, 0.7), 1.5, 1.95, yaw, 1.0):
        return False
    m = "prop_piano_black"
    g = Polygon([at(p, yaw, a, b) for a, b in ((-0.74, 0), (0.74, 0), (0.74, 0.5), (0.62, 0.9), (0.3, 1.15), (0.08, 1.5), (-0.25, 1.68), (-0.6, 1.6), (-0.74, 1.3))])
    K.prism(R.B, R.key, g, R.y + 0.66, R.y + 0.98, m, m, m, collide=False)
    K.prism_col(R.B, g, R.y, R.y + 0.98, TAG["wood"])
    for a, b in ((-0.62, 0.15), (0.62, 0.15), (-0.4, 1.4)):
        part(R, m, at(p, yaw, a, b), 0, 0.66, 0.09, 0.09, yaw, "tb")
    part(R, m, at(p, yaw, 0, -0.14), 0.62, 0.72, 1.48, 0.27, yaw, "")
    part(R, "plastic_white", at(p, yaw, 0, -0.15), 0.72, 0.732, 1.3, 0.15, yaw)
    for i in range(36):
        if i % 7 not in (2, 6):
            part(R, "plastic_black", at(p, yaw, -0.63 + i * 0.036, -0.12), 0.732, 0.742, 0.014, 0.09, yaw)
    R.put("piano_bench", at(p, yaw, 0, -0.62), yaw)
    return True


def drum_kit(R, p, yaw):
    p = np.asarray(p, float)
    if not R.put_box(p, 1.9, 1.5, yaw, 1.2):
        return False
    m, y = R.mesh, R.y
    F.rug(R, p, yaw, "a", 0.9, 1.1)
    c = at(p, yaw, 0, 0.3)                                            # bass drum, lying
    f = fwd(yaw)
    t = np.linspace(0, 2 * math.pi, 19)
    for o0, o1, mat in ((-0.2, 0.2, "int_metal_teal"),):
        for u, v in zip(t, t[1:]):
            q = lambda a, o: (c[0] + right(yaw)[0] * math.cos(a) * 0.28 + f[0] * o, y + 0.3 + math.sin(a) * 0.28, c[1] + right(yaw)[1] * math.cos(a) * 0.28 + f[1] * o)
            nn = np.array([right(yaw)[0] * math.cos((u + v) / 2), math.sin((u + v) / 2), right(yaw)[1] * math.cos((u + v) / 2)])
            m.facing(mat, q(u, o0), q(v, o0), q(v, o1), q(u, o1), tuple(nn), ((0, 0), (0.1, 0), (0.1, 0.4), (0, 0.4)))
        for o, s in ((o0, -1), (o1, 1)):
            pos = [q(0, o)] + [(c[0] + right(yaw)[0] * math.cos(a) * 0.28 + f[0] * o, y + 0.3 + math.sin(a) * 0.28, c[1] + right(yaw)[1] * math.cos(a) * 0.28 + f[1] * o) for a in t[1:-1]]
            nr = np.tile((f[0] * s, 0, f[1] * s), (len(pos), 1))
            m.tris("plastic_white", pos, nr, [(0, 0)] * len(pos), m._wind(pos, nr, np.array([(0, i, i + 1) for i in range(1, len(pos) - 1)])))
    for a, b, h, r, d in ((-0.5, -0.05, 0.66, 0.17, 0.14), (0.52, -0.1, 0.62, 0.2, 0.36), (-0.2, 0.36, 0.86, 0.14, 0.2), (0.2, 0.36, 0.86, 0.15, 0.22)):
        k = at(p, yaw, a, b)
        m.cylinder("int_metal_teal", k[0], k[1], y + h - d, y + h, r, 14)
        m.disc("plastic_white", k[0], y + h, k[1], r, 14, True)
        m.disc("plastic_black", k[0], y + h - d, k[1], r, 14, False)
        if h < 0.8:
            rod(R, "chrome", k, 0, k, h - d, 0.015)
    for a, b, h, r in ((-0.78, 0.25, 0.92, 0.18), (0.72, 0.42, 1.12, 0.24), (-0.55, 0.62, 1.15, 0.22)):
        k = at(p, yaw, a, b)
        rod(R, "chrome", k, 0, k, h, 0.012)
        K.turned(R.B, R.key, k, y + h, [(0.0, 0.0), (r, 0.0), (0.03, 0.03), (0.0, 0.035)], "brass", 14)
    R.B.col.box(p[0], p[1], y, y + 0.86, 1.4, 1.0, yaw, TAG["wood"])
    R.put("stool_lab", at(p, yaw, 0, -0.52), 0, check=False)
    return True


def amp(R, p, yaw, w=0.62, h=0.6):
    if R.put_box(p, w, 0.32, yaw, h):
        part(R, "plastic_black", p, 0, h, w, 0.3, yaw, hit=True)
        k = at(p, yaw, 0, 0.153)
        r = right(yaw)
        R.mesh.vrect("fabric_grey", k + r * (w / 2 - 0.04), k - r * (w / 2 - 0.04), R.y + 0.05, R.y + h - 0.14)
        R.mesh.vrect("metal_brushed", k + r * (w / 2 - 0.04), k - r * (w / 2 - 0.04), R.y + h - 0.11, R.y + h - 0.03)


def easel(R, p, yaw, mat="int_wall_sky"):
    """Easel with a canvas; yaw = the way the picture looks."""
    if not R.put_box(p, 0.8, 0.75, yaw, 1.7):
        return False
    w = "int_wood_birch"
    for a in (-0.3, 0.3):
        rod(R, w, at(p, yaw, a, 0.22), 0, at(p, yaw, a * 0.25, -0.06), 1.75, 0.017, 4)
    rod(R, w, at(p, yaw, 0, -0.34), 0, at(p, yaw, 0, -0.07), 1.7, 0.017, 4)
    c = at(p, yaw, 0, 0.09)
    part(R, w, c, 0.78, 0.82, 0.72, 0.07, yaw, "")
    part(R, "paper_white", at(p, yaw, 0, 0.1), 0.82, 1.5, 0.62, 0.025, yaw, "")
    k, r = at(p, yaw, 0, 0.1145), right(yaw)
    for i, m in enumerate((mat, "int_wall_mustard", "int_wall_coral", "int_wall_petrol")):
        u, v = R.rnd.uniform(-0.26, 0.05), R.rnd.uniform(0.86, 1.25)
        q = k + fwd(yaw) * 0.0012 * i
        R.mesh.vrect(m, q + r * (u + 0.22), q + r * u, R.y + v, R.y + v + R.rnd.uniform(0.08, 0.22))
    R.B.col.box(p[0], p[1], R.y, R.y + 1.5, 0.6, 0.3, yaw, TAG["wood"])
    return True


def loom(R, p, yaw):
    """Floor loom: timber frame, warp and a stripe of finished cloth."""
    if not R.put_box(p, 1.35, 1.3, yaw, 1.35):
        return False
    w = "int_wood_birch"
    for a in (-0.6, 0.6):
        for b, h in ((-0.55, 1.3), (0.55, 0.85), (0.0, 1.3)):
            part(R, w, at(p, yaw, a, b), 0, h, 0.07, 0.07, yaw)
        part(R, w, at(p, yaw, a, 0), 0.3, 0.38, 0.06, 1.1, yaw, "")
    for b, h in ((-0.55, 0.85), (0.55, 0.8), (0.0, 1.24), (0.0, 0.62)):
        part(R, w, at(p, yaw, 0, b), h, h + 0.06, 1.2, 0.07, yaw, "")
    for i in range(22):
        a = -0.5 + i / 21
        rod(R, ("int_wall_cream", "int_wall_coral", "int_wall_teal")[i % 3], at(p, yaw, a, -0.55), 0.91, at(p, yaw, a, 0.55), 0.86, 0.004, 3)
    part(R, "int_fabric_mustard", at(p, yaw, 0, 0.4), 0.872, 0.878, 1.0, 0.28, yaw)
    R.B.col.box(p[0], p[1], R.y, R.y + 0.95, 1.3, 1.2, yaw, TAG["wood"])
    R.put("piano_bench", at(p, yaw, 0, 0.95), yaw)
    return True


def hospital_bed(R, e, s, cover="int_fabric_teal", unit=True):
    """Bed with its head at the wall, the panel with outlets and the monitor above it, a drip stand beside it."""
    yaw, p = e.yaw, e.at(s, 1.2)
    if not R.put_box(p, 1.02, 2.12, yaw, 1.0, 0.03):
        return False
    q = lambda a, b: at(p, yaw, a, b)
    part(R, "metal_white", p, 0.3, 0.42, 0.88, 1.96, yaw, "")
    for a in (-0.36, 0.36):
        for b in (-0.8, 0.8):
            part(R, "plastic_black", q(a, b), 0, 0.3, 0.06, 0.12, yaw, "tb")
    part(R, "int_fabric_white", p, 0.42, 0.58, 0.86, 1.9, yaw, "b")
    part(R, "int_fabric_white", q(0, -0.7), 0.58, 0.69, 0.58, 0.36, yaw)
    part(R, cover, q(0, 0.3), 0.58, 0.605, 0.885, 1.2, yaw)
    for b, h in ((-1.0, 1.0), (1.0, 0.84)):
        part(R, "int_wood_birch", q(0, b), 0.3, h, 0.9, 0.045, yaw, "")
    for a in (-0.46, 0.46):
        for h in (0.72, 0.84):
            rod(R, "metal_brushed", q(a, -0.6), h, q(a, 0.15), h, 0.013)
        for b in (-0.6, 0.15):
            rod(R, "metal_brushed", q(a, b), 0.4, q(a, b), 0.84, 0.013)
    R.B.col.box(p[0], p[1], R.y, R.y + 0.62, 0.92, 2.04, yaw, TAG["fabric"])
    if unit and any(a <= s - 0.85 and b >= s + 0.85 for a, b in e.free(0.9, 2.1)):
        panel(R, e, s - 0.85, s + 0.85, 1.12, 1.42, "int_wood_birch", 0.045)
        for i, m in enumerate(("plastic_white", "int_metal_yellow", "int_wall_green", "plastic_red", "plastic_white")):
            panel(R, e, s - 0.6 + i * 0.28, s - 0.5 + i * 0.28, 1.22, 1.32, m, 0.02, 0.045)
        panel(R, e, s + 0.28, s + 0.72, 1.58, 1.9, "plastic_black", 0.06, 0.06)
        k, r = e.at(s + 0.5, 0.1215), right(yaw)
        R.mesh.vrect("screen_on", k + r * 0.19, k - r * 0.19, R.y + 1.61, R.y + 1.87)
        R.take(obb(*e.at(s, 0.1), 0.86, 0.1, yaw, 1.1, 1.95))
    k = q(-0.66 if R.net.contains(Point(q(-0.66, -0.6))) else 0.66, -0.6)
    rod(R, "chrome", k, 0.04, k, 1.85, 0.012)
    part(R, "plastic_black", k, 0, 0.05, 0.4, 0.4, yaw + 0.4)
    rod(R, "chrome", k - right(yaw) * 0.12, 1.83, k + right(yaw) * 0.12, 1.83, 0.008)
    part(R, "int_wall_ice", k + right(yaw) * 0.1, 1.52, 1.8, 0.12, 0.04, yaw, "")
    return True


def couch(R, p, yaw, mat="int_fabric_white", paper=True):
    """Treatment table."""
    if not R.put_box(p, 0.75, 1.95, yaw, 0.8):
        return False
    part(R, mat, p, 0.66, 0.76, 0.7, 1.9, yaw, "")
    part(R, mat, at(p, yaw, 0, -0.74), 0.76, 0.82, 0.5, 0.32, yaw)
    if paper:
        part(R, "paper_white", at(p, yaw, 0, 0.12), 0.76, 0.764, 0.5, 1.4, yaw)
    for a in (-0.27, 0.27):
        for b in (-0.75, 0.75):
            part(R, "metal_white", at(p, yaw, a, b), 0, 0.66, 0.06, 0.06, yaw, "tb")
    part(R, "metal_white", p, 0.2, 0.24, 0.5, 1.44, yaw, "")
    R.B.col.box(p[0], p[1], R.y, R.y + 0.76, 0.72, 1.92, yaw, TAG["fabric"])
    return True


def curtain_track(R, p, q, mat="int_fabric_teal", y0=0.35, y1=2.15, open_=0.45):
    """Half open curtain on a rail from p to q."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = float(np.hypot(*d))
    d, n = d / L, np.array([-d[1], d[0]]) / L
    rod(R, "metal_brushed", p, y1 + 0.03, q, y1 + 0.03, 0.012)
    for e in (p + d * 0.05, q - d * 0.05):
        R.mesh.tube("metal_brushed", (e[0], R.y + y1 + 0.03, e[1]), (e[0], R.s.top, e[1]), 0.008, 4)
    k = max(3, int(L * (1 - open_) / 0.14))
    pts = [p + d * (L * (1 - open_) * i / k) + n * (0.045 if i % 2 else -0.045) for i in range(k + 1)]
    for a, b in zip(pts, pts[1:]):
        R.mesh.vrect(mat, a, b, R.y + y0, R.y + y1)
        R.mesh.vrect(mat, b, a, R.y + y0, R.y + y1)


def horseshoe(R, rows=2, top="int_wood_birch", chair="chair_task", front="int_wall_charcoal"):
    """Case room: curved rows of desks round an open floor in front of the screens."""
    w = F.board_wall(R)
    if w is None:
        return F.seminar(R)
    e, a, b, depth = w
    m = (a + b) / 2
    U = [float((c - e.p) @ e.d) for c in shapely.get_coordinates(R.net)]
    lo, hi = max(min(U), m - 6.5), min(max(U), m + 6.5)
    m = (lo + hi) / 2
    if (hi - lo) / 2 < 2.75 or depth < 4.75:                 # too shallow for curved rows
        return rows(R, "chair_tablet_grey")
    R.stand(e, "screen_projector_on", float(np.clip(m + 1.4, a + 1.2, b - 1.2)))
    R.stand(e, "whiteboard_wall", float(np.clip(m - 1.4, a + 1.2, b - 1.2)))
    R.put("podium", e.at(m + (hi - lo) * 0.3, 1.1), e.yaw)
    for i in range(rows):
        hw, back = (hi - lo) / 2 - (1.7 if rows == 1 else 1.25) - i * 1.45, depth - 1.7 - i * 1.45
        if hw < 1.2 or back < 3.4:
            break
        r = min(hw, back - 2.6) * 0.8
        line = [e.at(m - hw, 2.5)] + [e.at(m - hw + r - r * math.cos(t), back - r + r * math.sin(t)) for t in np.linspace(0, math.pi / 2, 7)] \
            + [e.at(m + hw - r + r * math.sin(t), back - r + r * math.cos(t)) for t in np.linspace(0, math.pi / 2, 7)] + [e.at(m + hw, 2.5)]
        g = K.path(line, 0.5)
        if not R.net.contains(g):
            g = shapely.intersection(g, R.net)
        K.prism(R.B, R.key, g, R.y + 0.7, R.y + 0.745, top, top, "plastic_black", collide=False)
        inner = LineString(line).buffer(0.2, cap_style="flat", join_style="mitre", single_sided=True).difference(LineString(line).buffer(0.17, cap_style="flat", join_style="mitre", single_sided=True))
        K.prism(R.B, R.key, inner, R.y + 0.06, R.y + 0.7, front, "", collide=False)
        K.prism_col(R.B, g, R.y, R.y + 0.745, TAG["wood"])
        R.take_poly(g, 0.75, 0.4)
        ln = LineString(line)
        k = int(ln.length / 0.72)
        for j in range(k):
            s = ln.length * (j + 0.5) / k
            p, q = np.array(ln.interpolate(s - 0.05).coords[0]), np.array(ln.interpolate(s + 0.05).coords[0])
            d = (q - p) / np.hypot(*(q - p))
            c = (p + q) / 2
            n = np.array([-d[1], d[0]])
            n = n if (n @ (c - e.at(m, 2.5))) > 0 else -n
            R.put(chair, c + n * 0.56, yaw_of(-n) + R.rnd.uniform(-0.25, 0.25), pad=-0.05)
    F.posters(R, 1)
    R.on_wall("trash_bin", near=R.door_point())


def screens(R, e, a, b, rows=2, y=1.05, w=1.32, h=0.76):
    """Wall of monitors."""
    n = int((b - a) / (w + 0.04))
    o = (a + b) / 2 - n * (w + 0.04) / 2
    if n > 0:
        R.take(obb(*e.at((a + b) / 2, 0.1), n * (w + 0.04) / 2, 0.1, e.yaw, y, y + rows * (h + 0.04)))
    for i in range(n):
        for j in range(rows):
            u, v = o + i * (w + 0.04) + 0.02, y + j * (h + 0.04)
            panel(R, e, u, u + w, v, v + h, "plastic_black", 0.05)
            k, r = e.at(u + w / 2, 0.0515), right(e.yaw)
            R.mesh.vrect("screen_on" if (i * 2 + j) % 5 else "screen_off", k + r * (w / 2 - 0.02), k - r * (w / 2 - 0.02), R.y + v + 0.02, R.y + v + h - 0.02)


def counter_wall(R, e, a, b, front="int_wood_birch", top="marble_light", d=0.6, h=0.92, upper=True, sink=True):
    """Low cupboards along a wall with a work top, wall cupboards above."""
    if b - a < 1.0:
        return False
    c, L = e.at((a + b) / 2, d / 2 + 0.01), b - a
    if not R.put_box(c, L, d, e.yaw, h):
        return False
    part(R, "plastic_black", at(c, e.yaw, 0, -0.03), 0, 0.1, L - 0.02, d - 0.08, e.yaw, "tb")
    n = max(1, round(L / 0.62))
    for i in range(n):
        q = at(c, e.yaw, (i - (n - 1) / 2) * L / n, 0)
        part(R, front, q, 0.1, h - 0.04, L / n - 0.008, d, e.yaw, "t")
        part(R, "metal_brushed", at(q, e.yaw, 0, d / 2 + 0.012), h - 0.13, h - 0.11, 0.16, 0.02, e.yaw, "")
    part(R, top, at(c, e.yaw, 0, 0.012), h - 0.04, h, L, d + 0.03, e.yaw, "")
    R.B.col.box(c[0], c[1], R.y, R.y + h, L, d, e.yaw, TAG["wood"])
    if sink and L > 1.6:
        q = at(c, e.yaw, L * 0.22, 0)
        part(R, "metal_brushed", q, h, h + 0.006, 0.6, 0.42, e.yaw)
        part(R, "plastic_black", q, h + 0.006, h + 0.009, 0.5, 0.34, e.yaw)
        rod(R, "chrome", at(q, e.yaw, 0, -0.24), h, at(q, e.yaw, 0, -0.24), h + 0.28, 0.012)
        rod(R, "chrome", at(q, e.yaw, 0, -0.24), h + 0.28, at(q, e.yaw, 0, -0.06), h + 0.26, 0.012)
    if upper and any(x <= a + 0.02 and y >= b - 0.02 for x, y in e.free(1.4, 2.15)):
        for i in range(n):
            q = e.at((a + b) / 2 + (i - (n - 1) / 2) * L / n, 0.175)
            part(R, front, q, 1.45, 2.12, L / n - 0.008, 0.34, e.yaw, "")
    return True


def bench_seat(R, e, a, b, base="int_wood_birch", seat="int_fabric_white", back=None):
    """Built-in bench along a wall."""
    c, L = e.at((a + b) / 2, 0.26), b - a
    if L < 0.8 or not R.put_box(c, L, 0.5, e.yaw, 0.46):
        return False
    part(R, base, c, 0, 0.36, L, 0.5, e.yaw, "bk")
    n = max(1, round(L / 1.1))
    for i in range(n):
        part(R, seat, at(c, e.yaw, (i - (n - 1) / 2) * L / n, 0), 0.36, 0.46, L / n - 0.012, 0.49, e.yaw)
        if back:
            part(R, back, e.at((a + b) / 2 + (i - (n - 1) / 2) * L / n, 0.05), 0.46, 0.95, L / n - 0.012, 0.1, e.yaw)
    R.B.col.box(c[0], c[1], R.y, R.y + 0.46, L, 0.5, e.yaw, TAG["fabric"])
    return True


def high_booth(R, p, yaw, mat="int_felt_white", seat="fabric_grey", top="int_wood_white", w=1.5):
    """Pair of benches with high upholstered backs and a table between them; the opening looks along yaw."""
    p = np.asarray(p, float)
    if not R.put_box(p, 2.0, w, yaw, 1.35):
        return False
    for sg in (-1, 1):
        q = at(p, yaw, sg * 0.93, 0)
        part(R, mat, q, 0.04, 1.35, 0.13, w, yaw, "")
        part(R, seat, at(p, yaw, sg * 0.63, 0), 0.1, 0.44, 0.46, w - 0.04, yaw, "")
        R.B.col.box(q[0], q[1], R.y, R.y + 1.35, 0.13, w, yaw, TAG["fabric"])
        c = at(p, yaw, sg * 0.63, 0)
        R.B.col.box(c[0], c[1], R.y, R.y + 0.44, 0.46, w, yaw, TAG["fabric"])
    part(R, mat, at(p, yaw, 0, -w / 2 - 0.05), 0.04, 1.35, 1.99, 0.1, yaw, "", hit=True)
    part(R, top, at(p, yaw, 0, 0.0), 0.7, 0.74, 0.62, w - 0.2, yaw, "", hit=True)
    part(R, "metal_black", at(p, yaw, 0, 0.0), 0, 0.7, 0.08, 0.5, yaw, "tb")
    return True


# ================================================================ rooms that several buildings share

def command(R):
    """Watch room: wall of monitors, two rows of desks that look at it."""
    w = [e for e in R.walls(3.0) if not e.door] or R.walls(3.0)
    e = max(w, key=lambda e: max((b - a for a, b in e.free(0.9, 2.7)), default=0) - 3 * (e.windows > 0.2 * e.L))
    fr = e.free(0.9, 2.7, 0.15)
    if not fr:
        return F.openoffice(R)
    a, b = max(fr, key=lambda t: t[1] - t[0])
    if b - a > 8.2:
        a, b = (a + b) / 2 - 4.1, (a + b) / 2 + 4.1
    screens(R, e, a, b, 2)
    depth = F.sight(R, e.at((a + b) / 2, 0.05), e.n)
    for j in range(max(1, int((depth - 2.0) / 2.0))):
        n = int((b - a) / 1.5)
        for i in range(n):
            q = e.at((a + b) / 2 + (i - (n - 1) / 2) * 1.5, 2.3 + 2.0 * j)
            if R.put("desk_computer", q, e.yaw):
                R.put("chair_task", q + e.n * 0.72, e.yaw + math.pi + R.rnd.uniform(-0.3, 0.3), pad=-0.04)
    things(R, "cabinet_file", "printer", "whiteboard_wall_notes", "trash_bin", n=1)


def boardroom(R):
    """One table for twenty, screen at the end, credenza."""
    a = math.atan2(R.d[1], R.d[0])
    L, W = (R.W, R.D) if R.W > R.D else (R.D, R.W)
    yaw = a if R.W > R.D else a + math.pi / 2
    c = R.uv((R.u0 + R.u1) / 2, (R.v0 + R.v1) / 2)
    long_table(R, c, yaw, min(L - 3.2, 7.4), 1.5, "wood_panel_walnut", "chair_task", 0.74)
    ends = [e for e in R.walls(2.7) if abs(float(e.n @ right(yaw))) > 0.8 and e.free(0.85, 2.1, 0.15)]
    if ends:
        e = max(ends, key=lambda e: -10 * (e.windows > 0.2 * e.L) - 2 * e.door)
        x, y = max(e.free(0.85, 2.1, 0.15), key=lambda t: t[1] - t[0])
        R.stand(e, "screen_projector_on", (x + y) / 2)
    things(R, "shelf_low", "plant_pot", "screen_tv", "whiteboard_wall", n=1)
    for i in (-1, 0, 1):
        q = at(c, yaw, i * 2.0, 0)
        R.fixture(q, "panel", yaw + math.pi / 2, 4.2)


def conference_big(R):
    """Meeting room that can be joined with its neighbour: one long light table, chairs all round, screen and lectern."""
    u, v, L = (R.d, R.n, R.W) if R.W >= R.D else (R.n, R.d, R.D)
    c = R.uv((R.u0 + R.u1) / 2, (R.v0 + R.v1) / 2)
    for o in (0.0, 0.5, -0.5, 1.0, -1.0):
        if long_table(R, c + v * o, math.atan2(u[1], u[0]), min(L - 3.0, 6.4), 1.5, "int_wood_birch", "chair_cafe_amber", 0.76):
            break
    things(R, "screen_projector_on", "podium", "whiteboard_wall", "plant_pot", "trash_bin", n=1)


def quiet_room(R):
    """Room to lie down or pray in: couch, rug, dim lamp."""
    e = max((e for e in R.walls(1.6)), key=lambda e: e.L - 3 * e.door, default=None)
    if e is not None:
        R.on_wall("sofa_teal", low=True, far=R.door_point())
    F.rug(R, np.array(R.net.centroid.coords[0]), yaw_of(R.n), "b", 0.8, 0.9)
    R.on_wall("armchair_grey", low=True)
    things(R, "lamp_floor", "plant_pot", "sink_counter", "locker_closed", n=1)
    F.posters(R, 1)


def staff_kitchen(R):
    F.kitchenette(R)
    cafe(R, *R.net.bounds, chair=("chair_cafe_black", "chair_cafe"))
    things(R, "vending", "notice_board", "trash_bin", "recycling_bin", n=1)


def pod(R):
    """Study room for four: table away from the door, screen, white board."""
    c = np.array(R.net.centroid.coords[0])
    u, L = (R.d, R.W) if R.W >= R.D else (R.n, R.D)
    a, w = math.atan2(u[1], u[0]), T.props.size("table_study")[0]
    far = 1.0 if (c - R.door_point()) @ u > 0 else -1.0
    most = max(0.0, (L - w) / 2 - 0.05)
    for o in (min(most, 0.9), most, most * 0.6, 0.0, -most * 0.5):
        q = c + u * far * o
        if table_with(R, "table_study", q, a, R.rnd.choice(("chair_task", "chair_task_red"))):
            break
    e = max((e for e in R.walls(1.5) if e.kind == "wall" and not e.door), key=lambda e: e.L, default=None)
    if e is not None:
        R.stand(e, "screen_tv", e.L / 2)
    R.on_wall("whiteboard_wall_notes", [x for x in R.walls(1.4) if x is not e])


def open_study(R):
    """Long tables for four in two rows, one group of soft seats, round tables at the far end: a good thirty seats."""
    x0, z0, x1, z1 = R.net.bounds
    xm, L = (x0 + x1) / 2, z1 - z0
    for j in range(3):
        for sg in (-1, 1):
            table_with(R, "table_study", (xm + sg * 1.6, z0 + 1.7 + j * 2.75), math.pi / 2, ("chair_shell_white", "chair_task_red")[(j + (sg > 0)) % 2])
    q = R.sub(rect(xm - 2.3, z0 + L * 0.42, xm + 2.3, z0 + L * 0.68))
    if q is not None:
        T.soft(q, colors=("navy", "grey", "orange"), pu=4.4, pv=3.1)
    cafe(R, x0 + 1.5, z0 + L * 0.7, x1 - 1.5, z1 - 1.2, chair=("chair_shell_white", "chair_shell_orange"), pitch=2.5)
    things(R, "plant_pot", "plant_pot", "printer", "trash_bin", "recycling_bin", n=1)


# ================================================================ Columbus Place

BIRCH = "int_wood_birch"


def cp_lobby(R):
    """Folded birch walls with red recesses, glass drops, a bench round a planter, the desk opposite the doors."""
    B, m, y = R.B, R.mesh, R.y
    R.clear((21.8, 8.6), 16.4, 1.9)
    R.clear((19.7, 3.4), 2.6, 4.4)
    for d in "we":
        e = side(R, d)
        if e is None:
            continue
        fr = [f for f in e.free(0, 3.2, 0.05) if f[1] - f[0] > 1.0]
        for a, b in fr:
            if b - a > 3.4:                                         # red recess with metal letters in the middle
                c, w = (a + b) / 2, 1.5
                clad(R, e, BIRCH, 0, 3.24, 0.85, 0.05, fold=0.09, only=(a, c - w))
                clad(R, e, BIRCH, 0, 3.24, 0.85, 0.05, fold=0.09, only=(c + w, b))
                panel(R, e, c - w, c + w, 0, 3.24, "int_wall_red", 0.02)
                write(R, e, c, "COLUMBUS PLACE" if d == "w" else "WELCOME", 2.05, 0.2 if d == "w" else 0.26, "int_text_white", 0.03)
                write(R, e, c, "716 COLUMBUS AVENUE" if d == "w" else "PLEASE SIGN IN", 1.7, 0.1, "int_text_white", 0.03)
            else:
                clad(R, e, BIRCH, 0, 3.24, 0.85, 0.05, fold=0.09, only=(a, b))
    e = side(R, "s")
    if e is not None:
        for a, b in e.free(0, 3.0, 0.12):
            if b - a > 2.6:
                clad(R, e, BIRCH, 0, 2.86, 0.85, 0.05, fold=0.09, only=(a + 0.1, b - 0.1))
    # planter with a bench round it
    c = np.array((16.4, 4.3))
    if R.put_box(c, 2.4, 3.6, 0, 0.9):
        for g, y0, y1, mat, top in ((K.path([(c[0], c[1] - 1.35), (c[0], c[1] + 1.35)], 2.0, True).intersection(orect(*c, 2.2, 3.6)), 0.0, 0.34, BIRCH, BIRCH),):
            K.prism(B, R.key, g, y + y0, y + y1, mat, top, collide=False)
            K.prism_col(B, g, y, y + 0.42, TAG["wood"])
            K.prism(B, R.key, g.buffer(-0.06), y + 0.34, y + 0.42, "int_felt_white", "int_felt_white", collide=False)
        k = orect(*c, 0.75, 2.1).buffer(0.1)
        K.prism(B, R.key, k, y + 0.42, y + 0.86, BIRCH, "", collide=False)
        m.flat("prop_soil", k, y + 0.82, True)
        K.prism_col(B, k, y, y + 0.86, TAG["wood"])
        for z in (-0.75, 0.0, 0.75):
            B.prop("plant_pot", c[0], c[1] + z, z * 3, y + 0.42, R.key)
    drops(R, Point(c).buffer(2.0), 26, 1.95, 3.0)
    # desk
    d = np.array((26.2, 3.9))
    line = K.arc(d[0] + 1.6, d[1], 2.5, 125, 235, 10)
    g = K.counter(B, R.key, line, y, 0.7, 1.06, BIRCH, "plastic_white")
    R.take_poly(g, 1.1)
    R.put("chair_task", (d[0] + 0.45, d[1]), math.radians(-90), check=False)
    R.put("chair_task", (d[0] + 0.7, d[1] + 1.3), math.radians(-60), check=False)
    B.prop("register_top", d[0] - 0.75, d[1] - 0.9, math.radians(-60), y + 1.06, R.key)
    drops(R, orect(d[0] - 0.3, d[1], 1.6, 3.4), 12, 2.1, 3.0, seed=9)
    R.put("totem_screen", (22.4, 6.5), math.pi)
    R.put("kiosk_info", (17.6, 1.5), math.pi)
    for q in ((14.6, 7.0), (28.9, 7.0), (23.0, 1.0)):
        R.put("planter_tall_a", q, 0.3)
    # folded plaster star in the ceiling
    t = R.s.top
    for i in range(7):
        a0, a1 = 2 * math.pi * i / 7, 2 * math.pi * (i + 1) / 7
        r0, r1 = 2.2 + 0.7 * (i % 2), 2.2 + 0.7 * ((i + 1) % 2)
        o = np.array((21.6, 4.4))
        tri = [(o[0], t - 0.42, o[1]), (o[0] + r0 * math.cos(a0), t - 0.012, o[1] + r0 * math.sin(a0)), (o[0] + r1 * math.cos(a1), t - 0.012, o[1] + r1 * math.sin(a1))]
        n = np.cross(np.subtract(tri[1], tri[0]), np.subtract(tri[2], tri[0]))
        n = n / np.linalg.norm(n) * (-1 if n[1] > 0 else 1)
        m.tris(WHITE, tri, np.tile(n, (3, 1)), [(0, 0), (1, 0), (1, 1)], m._wind(tri, np.tile(n, (3, 1)), np.array([(0, 1, 2)])))
    for x in np.arange(15.0, 29.6, 2.4):
        for z in (1.9, 4.6, 7.2, 8.9):
            if math.dist((x, z), (21.6, 4.4)) > 2.7:
                R.fixture((x, z), "panel", 0.0, 3.6) if z > 8 else K.hang(B, R.key, x, z, t, y + 3.1, 0.07, 0.1, 3.2, 8.0, "metal_white", SOFT, 10)


def police_desk(R):
    """Public counter behind glass, waiting chairs, navy wall with the name."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    x = x0 + (x1 - x0) * 0.46
    a, b = (x, z0 + 0.02), (x, z1 - 1.45)
    g = K.counter(B, R.key, [a, b], y, 0.86, 1.06, "int_wall_navy", "granite_dark")
    R.take_poly(g, 1.1)
    L = b[1] - a[1]
    n = max(1, round(L / 1.4))
    for i in range(n + 1):
        part(R, "metal_black", (x, a[1] + 0.03 + (L - 0.06) * i / n), 1.06, 2.15, 0.05, 0.05)
    part(R, "metal_black", (x, (a[1] + b[1]) / 2), 2.15, 2.2, 0.06, L, 0, "")
    for i in range(n):
        c = (x, a[1] + L * (i + 0.5) / n)
        m.box("glass_clear", c[0], c[1], y + 1.24, y + 2.13, 0.012, L / n - 0.1, 0)
    B.col.box(x, (a[1] + b[1]) / 2, y + 1.24, y + 2.15, 0.05, L, 0, TAG["glass"])
    part(R, "int_wall_navy", (x, (a[1] + b[1]) / 2), 2.2, 2.64, 0.08, L, 0, "")
    B.sign(m, "UNIVERSITY POLICE", (x + 0.045, (a[1] + b[1]) / 2), (0, -1), y + 2.42, 0.19, "int_text_white")
    e = side(R, "w")
    if e is not None:
        clad(R, e, "int_wall_navy", 0.0, 2.6, 1.6, 0.02)
        write(R, e, e.L / 2, "PUBLIC SAFETY", 2.05, 0.22, "int_text_white", 0.03)
    for i in range(2):
        q = (x - 0.95, a[1] + L * (0.3 + 0.42 * i))
        R.put("chair_task", q, math.radians(90), check=False)
        B.prop("register_top", x - 0.215, q[1], math.radians(90), y + 1.06, R.key)
    T.line_up(R, "chair_cafe_black", (x1 - 0.42, z0 + 0.8), (x1 - 0.42, z1 - 2.6), 5, -90)
    things(R, "notice_board", "notice_board", "cabinet_file", "plant_pot", "trash_bin", n=1)


def bars_(R, p, q, h=2.55):
    """Steel bars from p to q."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    if L < 0.2:
        return
    d = (q - p) / L
    n = max(1, round(L / 0.13))
    for i in range(n + 1):
        rod(R, "metal_grey", p + d * L * i / n, 0, p + d * L * i / n, h, 0.011, 5)
    for y in (0.08, 1.15, h):
        rod(R, "metal_grey", p, y, q, y, 0.02, 6)
    R.B.col.wall(p, q, R.y, R.y + h, 0.05, TAG["metal"])
    c = (p + q) / 2
    R.take(obb(c[0], c[1], L / 2, 0.04, math.atan2(d[1], d[0]), 0, h))


def holding(R):
    """Two cells with open doors, steel benches, a desk in front."""
    x0, z0, x1, z1 = R.net.bounds
    zf, xm = z1 - 2.7, (x0 + x1) / 2
    bars_(R, (xm, zf), (xm, z1))
    for a, b, h in ((x0, xm, 1), (xm, x1, -1)):
        g0 = (a + b) / 2 - 0.6
        bars_(R, (a, zf), (g0, zf))
        bars_(R, (g0 + 1.2, zf), (b, zf))
        bars_(R, (g0, zf), (g0 - 0.25, zf - 1.1))                      # the door, open
        R.clear((g0 + 0.6, zf), 1.0, 1.8)
        R.solid_box("metal_brushed", ((a + b) / 2, z1 - 0.26), 0.38, 0.44, b - a - 0.4, 0.45)
        R.B.col.box((a + b) / 2, z1 - 0.26, R.y, R.y + 0.44, b - a - 0.4, 0.45, 0, TAG["metal"])
        for s in (-0.8, 0.8):
            part(R, "metal_brushed", ((a + b) / 2 + s, z1 - 0.26), 0, 0.38, 0.06, 0.38, 0, "tb")
    things(R, "desk_computer", "cabinet_file", "trash_bin", n=1)


def cp_cafe(R):
    """Counter with a dark tiled front along the west wall, a booth under a white dome, white tables at the windows to the court."""
    x0, z0, x1, z1 = R.net.bounds
    E.station(R, (x0 + 2.3, z1 - 1.5), (x0 + 2.3, z1 - 7.1), "RED LINE ROAST", "int_tile_slate", "int_wall_red", BIRCH, "bread", back=2.2, titles=("COFFEE", "LUNCH"),
              menu=("DRIP", "FLAT WHITE", "TEA", "MELTS", "SOUP", "GREENS"), rail=False, hoods=0, gear=("coffee", "drink"), wall=WHITE)
    b = np.array((x1 - 1.45, z0 + 3.6))
    high_booth(R, b, math.radians(-90), "int_felt_white", "fabric_tan", "int_wood_white", 1.7)
    T.rounds(R.sub(rect(x0 + 4.6, z0 + 0.7, x1 - 2.6, z1 - 0.6)), table="table_round", chair="chair_shell_white", n=4, pitch=2.5)
    T.rounds(R.sub(rect(x1 - 2.6, z0 + 5.2, x1 - 0.1, z1 - 0.6)), table="table_round", chair="chair_shell_white", n=4, pitch=2.5)
    K.turned(R.B, R.key, b, R.y + 1.75, [(0.55, 0.0), (0.5, 0.16), (0.36, 0.3), (0.15, 0.38), (0.03, 0.4)], "metal_white", 20)
    R.mesh.disc("light_warm", b[0], R.y + 1.78, b[1], 0.5, 20, False)
    rod(R, "metal_grey", b, 2.15, b, R.h, 0.008)
    lamp(R, b, 1.72, 4.0, 5.0, WARM)
    things(R, "plant_pot", "trash_bin", "recycling_bin", n=1)


def advancement(R):
    """Reception of University Advancement: marble desk before an oak wall, high oak tables on a dark carpet, coffee cupboards."""
    B, y = R.B, R.y
    x0, z0, x1, z1 = R.net.bounds
    e = side(R, "s")
    clad(R, e, "wood_panel_oak", 0.0, 2.7, 0.75, 0.03)
    if e is not None:
        write(R, e, e.L / 2, "UNIVERSITY ADVANCEMENT", 2.2, 0.17, "int_text_dark", 0.036)
    c = ((x0 + x1) / 2, z1 - 1.9)
    g = K.counter(B, R.key, [(c[0] - 1.6, c[1]), (c[0] + 1.6, c[1])], y, 0.75, 1.06, "marble_light", "marble_light", 0.0)
    R.take_poly(g, 1.1)
    for s in (-0.7, 0.7):
        R.put("chair_task", (c[0] + s, c[1] + 0.8), 0.0, check=False)
    w = side(R, "w")
    if w is not None:
        for a, b in sorted(w.free(0, 2.2, 0.1), key=lambda t: t[0] - t[1])[:1]:
            counter_wall(R, w, a, min(b, a + 3.4), "plastic_white", "marble_light")
            q = w.at(a + 1.0, 0.3)
            B.prop("coffee_machine_big", q[0], q[1], w.yaw, y + 0.92, R.key)
    for x in (x0 + 2.6, x1 - 1.6):
        high_bar(R, ((x, z0 + 0.7), (x, z0 + 3.1)), "stool_bar", "wood_oak", depth=0.75, side=0)
    for q in ((x1 - 0.6, z1 - 0.7), (x0 + 0.6, z1 - 0.7)):
        R.put("planter_tall_b", q, 0.4)
    things(R, "sofa_grey", "screen_tv", n=1, low=True)


def pavilion(R):
    """Event hall for 250: round tables in white, two screens, lectern, grand piano; windows on two sides."""
    e = side(R, "e")
    for w in (side(R, "n"), side(R, "w")):
        if w is not None:
            for a, b in w.free(0, 0.8, 0.02, low=True):
                n = max(1, round((b - a) / 1.3))
                for i in range(n):
                    panel(R, w, a + (b - a) * i / n + 0.01, a + (b - a) * (i + 1) / n - 0.01, 0.1, 0.78, "wood_panel_walnut" if i % 2 else "fabric_grey", 0.022)
    if e is not None:
        clad(R, e, "wood_panel_walnut", 0.1, 3.0, 1.2, 0.025)
        fr = max(e.free(0.9, 2.7, 0.2), key=lambda t: t[1] - t[0])
        m = (fr[0] + fr[1]) / 2
        for s in (m - 1.65, m + 1.65):
            R.stand(e, "screen_projector_on", s, check=False)
        R.put("podium", e.at(m, 1.3), e.yaw)
        grand(R, (R.net.bounds[0] + 1.7, R.net.bounds[3] - 1.9), math.radians(150))
    F.curtains(R, "a")
    x0, z0, x1, z1 = R.net.bounds
    for j, z in enumerate(np.arange(z0 + 1.9, z1 - 1.3, 3.3)):
        for i, x in enumerate(np.arange(x0 + 1.9, x1 - 2.9, 3.3)):
            dinner_table(R, (x, z), "chair_cafe_white" if (i + j) % 3 else "chair_cafe_amber", 8)
    for i in range(4):
        q = (x1 - 1.0, z1 - 6.4 + i * 0.95)
        R.put("table_high", q, 0) if R.net.contains(Point(q).buffer(0.6)) else None
    things(R, "plant_pot", "trash_bin", n=1)


def alumni_lounge(R):
    """Bar in a curve, amber drum lamps, black armchairs."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    cz = (z0 + z1) / 2
    line = K.arc(x1 + 1.5, cz, 4.4, 217, 143, 14)
    g = K.counter(B, R.key, line, y, 0.62, 1.08, "wood_panel_walnut", "wood_panel_walnut", 0.08)
    R.take_poly(g, 1.1, 0.4)
    for a in range(148, 214, 10):
        q = K.arc(x1 + 1.5, cz, 5.1, a, a, 1)[0]
        R.put("stool_bar_red", q, 0.0)
        if a % 20 == 8:
            K.hang(B, R.key, *K.arc(x1 + 1.5, cz, 4.4, a, a, 1)[0], R.s.top, y + 2.0, 0.2, 0.3, 4.5, 6.0, "int_wood_amber", WARM)
    e = side(R, "e")
    if e is not None:
        s = float((np.array((x1, cz)) - e.p) @ e.d)
        for a, b in e.free(0, 2.4, 0.05):
            a, b = max(a, s - 2.6), min(b, s + 2.6)
            if b - a > 1.2:
                panel(R, e, a, b, 0.0, 2.55, "wood_panel_walnut", 0.05)
                counter_wall(R, e, a, b, "wood_panel_walnut", "granite_dark", 0.5, 0.95, False)
                for h in (1.25, 1.6, 1.95):
                    panel(R, e, a + 0.1, b - 0.1, h, h + 0.02, "glass_frosted", 0.24, 0.05)
                    panel(R, e, a + 0.1, b - 0.1, h - 0.02, h, "int_glow_amber", 0.03, 0.05)
                    k = a + 0.5
                    while k < b - 0.44:
                        q = e.at(k, 0.17)
                        B.prop(R.rnd.choice(("bottles_bar_a", "bottles_bar_b")), q[0], q[1], e.yaw, y + h + 0.02, R.key)
                        k += R.rnd.choice((0.69, 0.69, 0.95))
    q = R.sub(rect(x0 + 0.4, z0 + 0.5, x1 - 4.2, z1 - 0.4))
    if q is not None:
        T.armchairs(q, ("black", "grey"), 2.7)
    things(R, "screen_tv", "plant_pot", "sofa_black", n=1, low=True)


# ================================================================ Renaissance Park

STONE = "sandstone_buff"


def rp_lobby(R):
    """Stone tiles, wood panels, security desk opposite the doors, benches for fifteen."""
    B, y = R.B, R.y
    x0, z0, x1, z1 = R.net.bounds
    for e in R.walls(0.7):
        if e.n[0] < 0.8 and e.kind == "wall":                              # everywhere but on the side of the street
            clad(R, e, "wood_panel_walnut", 0.0, 2.6, 1.0, 0.03)
    c = np.array(R.net.representative_point().coords[0])
    e = side(R, "n")
    zc = z0 + 2.6
    g = K.counter(B, R.key, [(x0 + 1.7, zc), (x1 - 1.6, zc)], y, 0.75, 1.08, "wood_panel_walnut", "granite_dark")
    R.take_poly(g, 1.1)
    k = (x0 + x1) / 2
    B.sign(R.mesh, "SECURITY", (k, zc + 0.39), (1, 0), y + 0.66, 0.2, "int_text_white")
    for s in (-0.8, 0.8):
        R.put("chair_task", (k + s, zc - 0.85), math.pi, check=False)
        B.prop("register_top", k + s, zc, math.pi, y + 1.08, R.key)
    fr = max(e.free(0, 2.6, 0.1), key=lambda t: t[1] - t[0], default=None) if e is not None else None
    if fr:
        s, w = sum(fr) / 2, fr[1] - fr[0]
        write(R, e, s, "RENAISSANCE PARK", 2.15, min(0.24, w * 0.082), "int_text_white", 0.036)
        screens(R, e, s - min(1.5, w / 2 - 0.1), s + min(1.5, w / 2 - 0.1), 1, 0.95)
    q = R.sub(rect(x0, zc + 3.0, x1, z1))
    if q is not None:
        for w in q.walls(2.0):
            for a, b in w.free(0, 0.9, 0.3, low=True)[:1]:
                bench_seat(R, w, a, min(b, a + 4.0), "wood_panel_walnut", "int_fabric_burgundy")
        things(q, "plant_pot", "plant_pot", "kiosk_info", "trash_bin", n=1)


def hockey(R):
    """Training floor of the hockey teams: racks and platforms, a strip of turf, bikes, a shooting corner."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    for e in R.walls(2.0):
        for a, b in e.free(0, 2.5, 0.0):
            if b - a > 0.6:
                panel(R, e, a, b, 0.1, 1.15, "drywall_red", 0.018)
                panel(R, e, a, b, 1.15, 1.21, "plastic_black", 0.022)
    # turf along the west side (its colour lies in the floor), sleds and boxes on it
    xt = x0 + 1.75
    for i, z in enumerate(np.arange(z0 + 2.0, z1 - 1.5, 4.6)):
        R.put(("plyo_box", "stability_ball", "plyo_box", "medicine_ball_rack")[i % 4], (xt + (0.55 if i % 2 else -0.5), z), i * 0.5)
    # racks along the east side
    e = side(R, "e")
    n = max(2, int((z1 - z0 - 7.5) / 2.55))
    for i in range(n):
        z = z0 + 1.6 + i * 2.55
        R.put("rack_squat", (x1 - 1.35, z), math.radians(-90))
        R.put("bench_weights", (x1 - 3.4, z), math.radians(-90))
    w = side(R, "n")
    if w is not None:
        for nm in ("rack_weights", "rack_kettlebell", "rack_weights", "rack_plates"):
            R.on_wall(nm, [w])
        s = [f for f in w.free(1.3, 2.6, 0.2) if f[1] - f[0] > 3.4]
        if s:
            write(R, w, sum(s[0]) / 2, "SKATE HARD. SHOOT FIRST.", 2.3, 0.4, "int_text_dark", 0.02)
    T.line_up(R, "bike_spin", (x0 + 4.7, z0 + 6.2), (x0 + 4.7, z1 - 7.5), int((z1 - z0 - 13.7) / 1.05), 90)
    T.line_up(R, "rower", (x0 + 7.4, z0 + 6.6), (x0 + 7.4, z1 - 7.5), int((z1 - z0 - 14) / 1.5), 90)
    # shooting corner on white boards
    gz = z1 - 3.0
    R.put("goal_hockey", (x1 - 1.6, gz), math.radians(-90))
    for q in ((x1 - 8.0, gz - 1.1), (x1 - 8.2, gz + 1.0)):
        R.put("bucket_pucks", q, 0)
    R.on_wall("rack_sticks", n=2, near=np.array((x1 - 7.0, z1)))
    things(R, "bench_players", "mats_rolled", "water_fountain", "screen_tv", "mirror_wall", "mirror_wall", "trash_bin", n=1)


def team_room(R):
    """Lockers in red and black, benches in the middle, a board with tactics."""
    T.lockers(R, 3, 14)
    c = np.array(R.net.centroid.coords[0])
    a = math.atan2(R.d[1], R.d[0]) + (math.pi / 2 if R.D > R.W else 0)
    for s in (-1.1, 1.1):
        R.put("bench_players", c + right(a) * s * 1.3, a)
    for e in R.walls(2.0):
        for u, v in e.free(1.95, 2.35, 0.0):
            panel(R, e, u, v, 2.02, 2.3, "drywall_red", 0.015)
    things(R, "whiteboard_wall_notes", "rack_sticks", "screen_tv", "trash_bin", n=1)


# ================================================================ Egan, Cullinane, Snell Engineering

def egan_440(R):
    """Event room: round brown tables, orange and white bentwood chairs, oak lectern, large screen."""
    w = F.board_wall(R, avoid_door=False)
    if w:
        e, a, b, _ = w
        R.stand(e, "screen_projector_on", (a + b) / 2)
        any(R.put("podium", e.at((a + b) / 2 + o, 1.1), e.yaw) for o in (2.2, -2.2, 1.7, -1.7))
    for p, i, j in T.cells(R, 2.75, 2.65, 0.35, False):
        if (w and (p - e.p) @ e.n < 2.3) or not R.free(obb(p[0], p[1], 1.12, 1.12, 0.0, 0.0, 0.7)):
            continue
        if K.table(R, p, 0.0, 1.35, 1.35, 0.74, "wood_panel_walnut", "metal_black", None, True):
            for k in range(6):
                t = 2 * math.pi * k / 6 + 0.2
                q = p + np.array([math.cos(t), math.sin(t)]) * 0.93
                R.put("chair_shell_orange" if (i + j) % 2 else "chair_shell_white", q, yaw_of(p - q) + R.rnd.uniform(-0.15, 0.15), pad=-0.05)
    things(R, "shelf_low", "plant_pot", "trash_bin", n=1)


def upper_lobby(R):
    """Seats before the doors of the amphitheater, a table for name badges."""
    T.soft(R, ("navy", "grey"), 4.4, 3.9)
    T.rounds(R, table="table_high", chair="stool_bar", n=3, pitch=3.0)
    things(R, "kiosk_info", "table_study", "plant_pot", "screen_tv", "trophy_case", "trash_bin", n=1)


def front_desk(R, text="CULLINANE HALL", front="int_wall_navy", at_=None, turn=None):
    """Lobby with a staffed desk near the way in."""
    B, y = R.B, R.y
    door = next((d for d in R.doors if d[3].kind == "outer"), None)
    p = np.asarray(at_ if at_ is not None else R.net.centroid.coords[0], float)
    look = turn if turn is not None else yaw_of((door[0] if door else R.door_point()) - p)
    r = right(look)
    line = [p - r * 1.5, p + r * 1.5]
    g = K.counter(B, R.key, line, y, 0.72, 1.06, front, "int_wood_white")
    R.take_poly(g, 1.1)
    f = fwd(look)
    B.sign(R.mesh, text, p + f * 0.372, -r, y + 0.64, 0.15, "int_text_white")
    for s in (-0.6, 0.65):
        R.put("chair_task", p + r * s - f * 0.8, look, check=False)
    B.prop("register_top", *(p + r * 0.6), look, y + 1.06, R.key)
    things(R, "kiosk_info", "notice_board", "screen_tv", "plant_pot", "plant_pot", "trash_bin", "recycling_bin", n=1)
    F.posters(R, 2)


def cul_desk(R):
    front_desk(R, "CULLINANE HALL", at_=(19.2, 5.4), turn=0.0)
    things(R, "sofa_navy", "armchair_orange", "armchair_orange", n=1, low=True)
    T.lockers(R, 1, 9)


def cul_kitchen(R):
    """Kitchenette, food lockers, vending machines, high tables."""
    F.kitchenette(R)
    T.lockers(R, 1, 8)
    things(R, "vending", "vending", n=1)
    cafe(R, *R.net.bounds, table="table_high", chair=("stool_bar_red",), n=3, pitch=2.1)
    things(R, "trash_bin", "recycling_bin", n=1)


def study_lounge(colors, pitch=2.4):
    """Lounge for learning: one group of soft seats in the corner away from the door, tables for four in the rest."""
    def f(R):
        x0, z0, x1, z1 = R.net.bounds
        w, d = min(4.0, (x1 - x0) * 0.6), min(3.6, (z1 - z0) * 0.55)
        door = R.door_point()
        c = max(((x, z) for x in (x0 + w / 2, x1 - w / 2) for z in (z0 + d / 2, z1 - d / 2)), key=lambda p: np.hypot(p[0] - door[0], p[1] - door[1]))
        q = R.sub(rect(c[0] - w / 2, c[1] - d / 2, c[0] + w / 2, c[1] + d / 2))
        if q is not None:
            T.soft(q, colors, 3.4, 3.1)
        cafe(R, x0 + 0.1, z0 + 0.1, x1 - 0.1, z1 - 0.1, chair=("chair_shell_white", "chair_shell_orange"), pitch=pitch)
        things(R, "whiteboard_wall_notes", "vending", "plant_pot", "screen_tv", "trash_bin", "recycling_bin", n=1)
    return f


# ================================================================ Forsyth

def waiting(R):
    """Clinic: reception behind glass, rows of chairs, plants, leaflets."""
    B, y, m = R.B, R.y, R.mesh
    x0, z0, x1, z1 = R.net.bounds
    zc = z1 - 2.2
    for a, b in ((x0 + 0.05, x0 + 6.4),):
        g = K.counter(B, R.key, [(b, zc), (a, zc)], y, 0.86, 1.06, "int_wood_birch", "plastic_white")
        R.take_poly(g, 1.1)
        part(R, "metal_white", ((a + b) / 2, zc), 2.1, 2.5, b - a, 0.16, 0, "")
        B.sign(m, "CHECK IN", ((a + b) / 2 - 1.5, zc - 0.082), (-1, 0), y + 2.3, 0.18, "int_text_dark")
        for i in range(5):
            part(R, "metal_white", (a + 0.03 + (b - a - 0.06) * i / 4, zc), 1.06, 2.1, 0.05, 0.05)
        for i in range(4):
            c = a + (b - a) * (i + 0.5) / 4
            m.box("glass_clear", c, zc, y + 1.3, y + 2.08, (b - a) / 4 - 0.1, 0.012, 0)
            if i % 2:
                R.put("chair_task", (c, zc + 0.85), 0.0, check=False)
                B.prop("register_top", c, zc + 0.215, 0.0, y + 1.06, R.key)
        B.col.box((a + b) / 2, zc, y + 1.3, y + 2.5, b - a, 0.05, 0, TAG["glass"])
    for z in (z0 + 1.6, z0 + 2.4):
        T.line_up(R, ("chair_cafe", "chair_cafe_wood"), (x0 + 1.4, z), (x0 + 7.4, z), 9, 0 if z > z0 + 2 else 180)
    T.armchairs(R.sub(rect(x0 + 8.6, z0 + 0.8, x1 - 0.4, z1 - 0.6)), ("teal", "grey"), 2.5)
    things(R, "plant_pot", "plant_pot", "notice_board", "shelf_low", "water_fountain", "screen_tv", "trash_bin", n=1)


def exam(R):
    """Examination room: treatment table, stool, cupboard with basin, scales, desk."""
    e = max((e for e in R.walls(2.2) if not e.door), key=lambda e: e.L, default=None)
    c = np.array(R.net.centroid.coords[0])
    if e is None:
        return F.office(R)
    far = R.far_corner()
    couch(R, e.at(float(np.clip((far - e.p) @ e.d, 1.15, e.L - 1.15)), 0.55), yaw_of(e.d))
    o = [x for x in R.walls(1.5) if x is not e and not x.door]
    for x in sorted(o, key=lambda x: -x.L)[:1]:
        a, b = max(x.free(0, 0.95, 0.1, low=True) or [(0, 0)], key=lambda t: t[1] - t[0])
        counter_wall(R, x, a, min(b, a + 1.9), "int_wood_birch", "plastic_white")
    R.on_wall("desk_computer", low=True, near=R.door_point())
    R.put("stool_lab", c, 0.0)
    things(R, "chair_cafe", "trash_bin", n=1, low=True)
    F.posters(R, 1)


def capstone(R):
    """Workshop of the graduating engineers: work benches under white trusses, machines at the wall, projects half done."""
    F.makerspace(R)
    B, m = R.B, R.mesh
    for p, i, j in T.cells(R, 5.2, 4.6, 2.2):
        if R.put_box(p, 1.1, 0.8, 0.3 * i, 0.9):                       # a project on a trolley
            part(R, "metal_grey", p, 0.4, 0.46, 1.0, 0.7, 0.3 * i, "")
            part(R, "metal_grey", p, 0.8, 0.86, 1.0, 0.7, 0.3 * i, "")
            for a in (-0.44, 0.44):
                for b in (-0.3, 0.3):
                    q = at(p, 0.3 * i, a, b)
                    part(R, "metal_grey", q, 0.0, 0.8, 0.05, 0.05, 0.3 * i, "tb")
            part(R, ("int_metal_orange", "int_metal_teal", "int_metal_yellow")[(i + j) % 3], at(p, 0.3 * i, 0.1, 0), 0.86, 1.1, 0.5, 0.35, 0.3 * i)
            k = at(p, 0.3 * i, -0.25, 0)
            m.cylinder("metal_brushed", k[0], k[1], R.y + 0.86, R.y + 1.2, 0.09, 10)
            m.disc("metal_brushed", k[0], R.y + 1.2, k[1], 0.09, 10, True)
            B.col.box(p[0], p[1], R.y, R.y + 1.05, 1.0, 0.7, 0.3 * i, TAG["metal"])


# ================================================================ Stearns, Latinx Center

def stearns_lounge(R):
    """Kitchen along the wall, long oak tables for six, soft seats, a high bar at the windows: close to fifty seats."""
    F.kitchenette(R)
    x0, z0, x1, z1 = R.net.bounds
    window_bar(R, top="wood_oak")
    for j in range(3):
        for i in range(2):
            table_with(R, "table_study", (x0 + 2.35 + i * 2.75, z0 + 1.35 + j * 2.5), math.pi / 2, ("chair_cafe_wood", "chair_shell_white")[(i + j) % 2], per=3, jitter=0.05)
    F.sofa_group(R, ((x0 + x1) / 2 + 0.3, z1 - 0.6), 0.0, "navy")
    things(R, "vending", "screen_tv", "plant_pot", "trash_bin", "recycling_bin", n=1)


def career_desk(R):
    front_desk(R, "CAREER DESIGN", "wood_panel_oak")
    things(R, "sofa_navy", "armchair_grey", "armchair_grey", "table_cafe_wood", n=1, low=True)


FLAGS = [("int_metal_yellow", "drywall_blue", "drywall_red"), ("int_wall_green", "paper_white", "drywall_red"), ("drywall_blue", "paper_white", "drywall_blue"),
         ("drywall_red", "int_metal_yellow", "int_wall_green"), ("int_wall_sky", "paper_white", "int_wall_sky"), ("int_wall_navy", "paper_white", "drywall_red"), ("drywall_red", "paper_white", "drywall_red")]


def bunting(R, e, y, w=0.62, h=0.4, gap=0.18, k=0):
    """Row of three-striped flags of our own along a wall, beginning with number k. Returns the number of the next one."""
    for a, b in e.free(y - h - 0.05, y + 0.05, 0.15):
        n = int((b - a) / (w + gap))
        for i in range(n):
            s = (a + b) / 2 + (i - (n - 1) / 2) * (w + gap)
            for j, m in enumerate(FLAGS[k % len(FLAGS)]):
                panel(R, e, s - w / 2, s + w / 2, y - h * (j + 1) / 3, y - h * j / 3, m, 0.012)
            k += 1
    return k


def casa(R):
    """Living room: sofas round a rug, television, warm walls with flags, books, plants."""
    k = 0
    for e in sorted(R.walls(2.2), key=lambda e: -e.L)[:4]:
        k = bunting(R, e, 2.5, 0.52, 0.34, 0.12, k)
    F.tv_corner(R)
    for e in sorted(R.walls(2.2), key=lambda e: -e.L):
        for a, b in e.free(0, 0.85, 0.25, low=True):
            if b - a > 2.2:
                F.sofa_group(R, e.at((a + b) / 2, 0.47), e.yaw, "orange")
                break
    T.rounds(R, table="table_cafe_wood", chair=("chair_cafe_wood", "chair_shell_orange", "chair_shell_yellow"), n=4, pitch=2.5)
    R.on_wall("shelf_books", n=2)
    F.curtains(R, "b")
    things(R, "plant_pot", "plant_pot", "lamp_floor", "notice_board", "trash_bin", n=1)


def cocina(R):
    F.kitchenette(R)
    T.rounds(R, table="table_cafe_wood", chair=("chair_shell_orange", "chair_cafe_wood"), n=4, pitch=2.2)
    for e in sorted(R.walls(1.8), key=lambda e: -e.L)[:1]:
        bunting(R, e, 2.45, 0.5, 0.33)
    things(R, "plant_pot", "trash_bin", n=1)


# ================================================================ Shillman

SH_RINGS = (((23.4, 38.7), 1.5, "int_metal_orange", 2.75), ((26.4, 38.4), 1.0, "plastic_blue", 2.9), ((29.8, 36.5), 1.1, "int_metal_yellow", 2.7), ((19.9, 41.0), 1.1, "int_metal_yellow", 2.9),
            ((20.6, 38.0), 0.75, "plastic_blue", 2.65), ((33.5, 34.0), 0.95, "int_metal_orange", 2.85))


def shillman_lobby(R):
    """Coffee and donuts in a teal niche, rings of light with coloured housings, pebble seats, green booths, amber chairs, a yellow gate."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    for q, r, mat, h in SH_RINGS:
        ring_lamp(R, q, r, h, mat, 5.0)
    # niche with the counter
    w = side(R, "w")
    if w is not None:
        clad(R, w, "int_wall_teal", 0.0, 3.2, 1.5, 0.02)
    E.station(R, (17.0, z1 - 1.0), (17.0, z1 - 6.6), "FIRST BELL COFFEE", "int_wall_teal", "int_wall_mustard", "int_wood_white", "bread", back=2.3, titles=("COFFEE", "DONUTS"),
              menu=("DRIP", "GLAZED", "ESPRESSO", "BOSTON CREAM", "TEA", "CIDER"), rail=False, hoods=0, gear=("coffee", "drink", "coffee"), wall="int_wall_teal", ink="int_text_dark")
    # yellow gate where the hall meets the corridor
    K.portal(B, R.key, (21.4, 36.35), (26.4, 36.35), y, y + 2.95, 0.55, 0.35, "int_wall_mustard")
    for s in (21.575, 26.225):
        R.reserve((s, 36.35), 0.4, 0.6, 0)
    R.clear((23.9, 36.4), 4.2, 1.3)
    # seats
    high_booth(R, (19.9, 43.75), 0.0, "int_fabric_green", "int_fabric_charcoal")
    high_booth(R, (22.75, 41.2), math.radians(-11.3), "int_fabric_green", "int_fabric_charcoal")
    for i, q in enumerate(((20.3, 38.2), (22.7, 38.2), (25.1, 38.3), (20.0, 40.8), (25.4, 40.3), (28.0, 37.5), (35.4, 32.6))):
        F.round_table(R, np.array(q), "table_round", "chair_cafe_amber", 4)
    for q in ((35.7, 33.2), (37.0, 31.9), (34.6, 31.0), (31.0, 34.6)):
        F.round_table(R, np.array(q), "table_cafe", "chair_cafe_amber", 2)
    window_bar(R, top="int_wood_white", min_len=3.4)
    for i, (x, z) in enumerate(((27.6, 38.7), (28.6, 38.1), (28.3, 39.0), (33.9, 32.2), (34.8, 32.7), (34.4, 33.5), (24.6, 40.9), (25.5, 41.1))):   # pebbles
        if R.put_box((x, z), 0.8, 0.7, i, 0.44):
            g = shapely.affinity.rotate(shapely.affinity.scale(K.disc(x, z, 0.4, 16), 1.12, 0.85), i * 40)
            mat = ("fabric_grey", "int_fabric_orange", "int_fabric_charcoal")[i % 3]
            K.prism(B, R.key, g, y + 0.02, y + 0.36, mat, "", collide=False)
            K.prism(B, R.key, g.buffer(-0.04), y + 0.36, y + 0.43, mat, mat, collide=False)
            B.col.box(x, z, y, y + 0.43, 0.7, 0.62, i, TAG["fabric"])
    things(R, "kiosk_info", "notice_board", "plant_pot", "plant_pot", "trash_bin", "recycling_bin", "screen_tv", n=1)


# ================================================================ layout with a hand in it

def lay(B, spec):
    """The common layout (interior_generic.draw) for a building that is drawn here. Shafts that stand outside the outline of a storey are left out."""
    import interior_generic as G
    import interior_known as known
    from interior_layout import Layout
    for lv, fl in sorted(B.floors.items()):
        L = Layout(B, fl, G._pick(spec.get("depth", 17.0), lv))
        L.shafts = [s for s in L.shafts if fl.outline.distance(Point(s.c)) < 0.5]
        L.core_poly = shapely.union_all([s.gross() for s in L.shafts])
        for ln in G._pick(spec["lines"], lv) or []:
            pts, opt = [p for p in ln if isinstance(p, tuple)], [p for p in ln if not isinstance(p, tuple)]
            kw = next((dict(o) for o in opt if isinstance(o, dict)), {})
            L.corridor(*pts, w=next((o for o in opt if isinstance(o, (int, float))), 2.2), **kw)
        for z in G._pick(spec.get("zones"), lv) or []:
            L.zone(*z[:3], **(dict(z[3]) if len(z) > 3 else {}))
        L.connect_all(lobby=spec.get("lobby", 3.0), lobby_name=spec.get("lobby_name"))
        L.paint()
        L.rooms(G._pick(spec["fill"], lv)(lv), known.wanted(G._pick(spec["must"], lv)))
        L.number(None)
        fl.layout = L
        if spec.get("after"):
            spec["after"](B, fl, L)


def hand(B, fl):
    """For stamping rooms on a storey that is laid out already; the automatic corrections of narrow places stay on."""
    D = Draw(B, fl.level)
    fl.drawn = False
    return D


def put_room(D, shape, type, name, num="", door=None, **kw):
    kw["opts"] = dict(kw.get("opts") or {}, known=True)
    return D.room(shape, type, name, num, door=door, **kw)


class WellStair:
    """Stair round an open square well: three flights and two landings from storey to storey, the gallery at z1 is the fourth side.
    Goes up along the west side, across the north side and comes back along the east side."""

    def __init__(self, B, x0, z1, w, run, levels, **mat):
        self.B, self.x0, self.z1, self.w, self.run, self.levels, self.mat = B, x0, z1, w, run, list(levels), mat
        self.x1, self.z0 = x0 + 2 * w + run, z1 - run - w
        B.later.append(self.build)

    def gates(self, lv):
        """Where the railing of the gallery stays open."""
        x0, x1, z, w = self.x0, self.x1, self.z1, self.w
        up, down = LineString([(x0, z), (x0 + w, z)]), LineString([(x1 - w, z), (x1, z)])
        return ([up] if lv < self.levels[-1] else []) + ([down] if lv > self.levels[0] else [])

    def build(self):
        B, x0, x1, z0, z1, w, run = self.B, self.x0, self.x1, self.z0, self.z1, self.w, self.run
        tread, side_, style = self.mat.get("tread", "int_floor_blue"), self.mat.get("side", "metal_white"), self.mat.get("style", "bars")
        kw = dict(tread=tread, side=side_, under=side_, style=style, edge="rubber_black", nose=0.03, lip=0.04)
        for a, b in zip(self.levels, self.levels[1:]):
            y0, y1 = B.floors[a].y, B.floors[b].y
            h, zn = (y1 - y0) / 3, z0 + w / 2
            K.flight(B, a, (x0 + w / 2, z1), (x0 + w / 2, z0 + w), w, y0, y0 + h, **kw)
            K.slab(B, a, rect(x0, z0, x0 + w, z0 + w), y0 + h, 0.2, tread, side_, side_, [((x0, z0 + w), (x0, z0)), ((x0, z0), (x0 + w, z0))], style)
            K.flight(B, a, (x0 + w, zn), (x1 - w, zn), w, y0 + h, y0 + 2 * h, **kw)
            K.slab(B, a, rect(x1 - w, z0, x1, z0 + w), y0 + 2 * h, 0.2, tread, side_, side_, [((x1 - w, z0), (x1, z0)), ((x1, z0), (x1, z0 + w))], style)
            K.flight(B, a, (x1 - w / 2, z0 + w), (x1 - w / 2, z1), w, y0 + 2 * h, y1, **kw)
            for p in ((x0 + w / 2, zn), (x1 - w / 2, zn)):
                y = y0 + h * (1 if p[0] < (x0 + x1) / 2 else 2) - 0.2
                B.prop("light_strip", p[0], p[1], 0, y, a)
                B.light(p[0], y - 0.08, p[1], a, 2.6, 8.0, size=(1.4, 0.12))


# ================================================================ Ryder Hall

BRICK = "brick_red"
RY = dict(floor_hall="concrete_polished", floor_lobby="concrete_polished", floor_class="vct_grey", floor_studio="concrete_polished", carpet="carpet_grey", wall_accent="drywall_white",
          accent="int_wall_orange", rail="bars", rail_metal="metal_white", frame="metal_black", door="door_wood", hall_seat="chair_lecture_grey")
RY_A = (43.05, 19.5, 53.6, 28.9)                             # atrium; the old brick wall lies along its north side
RY_ST = (44.3, 28.9, 1.4, 2.4)                               # stair: west edge, gallery edge, width, length of a flight
RY_WAYS = ((44.5, 46.9), (47.6, 50.0), (50.7, 53.1))         # openings in the brick wall on the ground floor


def ryder(plan):
    from interior_builder import Builder
    B = Builder(plan, RY)
    for lv in (1, 2, 3, 4):
        B.section(lv, draw=80.0)
    stair = WellStair(B, *RY_ST, [1, 2, 3, 4])
    x0, z0, x1, z1 = RY_A
    ring_ = lambda *o: [(9.5, 10.5), (66, 10.5), (66, 30), (9.5, 30), (9.5, 10.5), *o]
    cross = [[(33.8, 10.5), (33.8, 30)], [(54.7, 10.5), (54.7, 30)]]
    void = lambda lv: (rect(x0, z0 if lv < 4 else 18.0, x1, z1), "void", "", dict(void=True, shaft=lv < 4, wall=WHITE, accent=(BRICK, 0.0), opts=dict(gates=stair.gates(lv)), **({} if lv < 4 else dict(ceil=WHITE, ceil_h=0))))
    wall = lambda a, b: (rect(a, z0 - 1.0, b, z0), "solid", "Old Wall", dict(solid=True, group=None, wall_t=0.02))
    piers = [x0] + [v for w in RY_WAYS for v in w] + [x1]
    lobby = dict(floor="concrete_polished", ceil="ceiling_exposed", ceil_h=0, wall=WHITE, furnish=ryder_lobby, light=ryder_lobby_lamps, opts=dict(entry=True, no_ducts=True))
    zones = {
        1: [(rect(27.0, -1, 46.6, 9.4), "lobby", "Ryder North Lobby", lobby),
            (rect(34.9, 11.6, x1, z0 - 1.0), "gallery", "Ryder Gallery", dict(floor="concrete_polished", ceil=WHITE, ceil_h=3.1, accent=(BRICK, math.pi), furnish=ryder_gallery, light=dict(step=3.2, k=5.0))),
            (rect(*RY_A), "atrium", "Ryder Atrium", dict(shaft=True, light=False, floor="int_concrete_white", wall=WHITE, accent=(BRICK, 0.0), furnish=ryder_atrium))]
           + [(rect(a, z0 - 1.0, b, z0), "corridor", "Ryder Gallery", dict(floor="concrete_polished", wall=BRICK, ceil=BRICK, ceil_h=2.8, light=False, furnish=False, opts=dict(quiet=True))) for a, b in RY_WAYS]
           + [wall(a, b) for a, b in zip(piers[::2], piers[1::2])],
        2: [void(2), wall(x0, x1)], 3: [void(3), wall(x0, x1)], 4: [void(4)]}
    wc = lambda at_: S("restrooms", 44, 6.0, 7.2, at=at_)
    must = {
        1: [S("studio", w=20.5, name="Center for Design", num="180", at=(63, 4), furnish=design_center, floor="int_floor_green", wall="int_wall_cream", accent=("int_wall_mint", "outer"), ceil="ceiling_exposed", ceil_h=0,
              light=dict(kind="strip", step=2.7, k=5.2)),
            S("music", w=3.4, name="Practice Room", num="121", at=(12.5, 14), furnish=practice, wall="fabric_tan", floor="int_carpet_sand", ceil_h=2.6),
            S("music", w=6.0, name="Band Room", num="123", at=(17, 14), furnish=band, wall="fabric_grey", floor="int_carpet_charcoal", ceil_h=2.8), wc((29, 14)),
            S("makerspace", w=22.0, name="CAMD Makerspace", num="131", at=(21, 25), style="glass", furnish=camd_makerspace, wall=WHITE, accent=("int_wall_orange", "long")),
            S("studio", w=12.5, name="Painting Studio", num="150", at=(14, 36), furnish=art_studio, floor="concrete_polished", ceil="ceiling_exposed", ceil_h=0, light=dict(kind="strip", step=3.0, k=5.0)),
            S("studio", w=12.5, name="Drawing Studio", num="160", at=(48, 36), furnish=art_studio, floor="wood_dark", ceil="ceiling_exposed", ceil_h=0, light=dict(kind="strip", step=3.0, k=5.0))],
        2: [S("reception", w=9.0, name="Media Services", num="209", at=(48, 15), furnish=media_desk, style="glass", accent=("int_wall_orange", "long")),
            S("classroom", 84, 9, 11, num="216", at=(20, 5)), S("classroom", 84, 9, 11, num="296", at=(20, 36)), wc((29, 14)),
            S("studio", 110, 11, 13, name="Design Studio", num="240", at=(60, 36), furnish=crit_studio), S("studio", 110, 11, 13, name="Design Studio", num="242", at=(47, 36), furnish=crit_studio),
            S("lounge", w=6.5, name="Lounge", at=(41, 5), open=True, furnish=study_lounge(("orange", "grey")))],
        3: [S("studio", w=15.0, name="Theatre Lab", num="352", at=(18, 20), furnish=black_box, wall="plastic_black", floor="wood_dark", ceil="plastic_black", ceil_h=0, base="", light=False),
            S("complab", w=11.5, name="Creative Tech Lab", num="309", at=(47, 15), furnish=creative_lab, style="glass", floor="int_carpet_charcoal", accent=("int_wall_petrol", "long")), wc((29, 20)),
            S("restroom", w=3.2, name="All-Gender Restroom", num="342", at=(5, 26.2)), S("studio", 100, 10, 12, name="Animation Studio", num="330", at=(50, 36), furnish=crit_studio)],
        4: [S("suite", w=15.0, name="Art + Design Office", num="448", at=(20, 36)), S("seminar", 50, 6, 8, num="410", at=(47, 36)), wc((29, 24)),
            S("studio", 90, 9, 12, name="Graduate Studio", num="430", at=(60, 24), furnish=crit_studio)]}
    lay(B, dict(lines={(1, 2): [ring_(dict(depth=(8.65, 17)))] + cross, 3: [ring_(dict(depth=(17, 17)))] + cross,
                       None: [[(9.5, 19.0), (9.5, 30), (66, 30), (66, 19.0)], [(33.8, 19.0), (33.8, 30)], [(54.7, 19.0), (54.7, 30)]]},
                zones=zones, must=must, fill=pr.teaching, after=ryder_after))
    B.later.append(lambda: ryder_parts(B, stair))
    return B


def renumber(fl, name, num):
    """Number of a suite; its offices follow with letters."""
    for s in [s for s in fl.spaces if s.name == name]:
        for o in fl.spaces:
            if o.opts.get("of") is s and o.num:
                o.num = num + o.num[-1]
        s.num = num


def own_door(fl, p, near):
    """The room at p gets its one door at `near`, none into the hall beside it."""
    s = fl.at(*p)
    if s is not None:
        fl.door(s, None, near)
        s.opts["one_door"] = True


def ryder_after(B, fl, L):
    if fl.level == 4:
        renumber(fl, "Art + Design Office", "448")
    if fl.level == 1:
        own_door(fl, (50.0, 5.0), (51.4, 9.4))
        x0, z0, x1, z1 = RY_A
        D = z1 - z0                                           # light tiles with dark joints, laid diagonally
        L_ = [LineString([(x, z0 if k > 0 else z1), (x + D, z1 if k > 0 else z0)]).buffer(0.011, cap_style="flat") for x in np.arange(x0 - D, x1, 0.92) for k in (1, -1)]
        fl.inlays.append((shapely.union_all(L_, grid_size=1e-3).intersection(rect(x0 + 0.02, z0 + 0.02, x1, z1)), "int_tile_slate"))
        fl.inlays.append((rect(33.6, 0.5, 41.0, 2.2), "rubber_black"))


def ryder_atrium(R):
    """Floor of the atrium: seats along the brick, plants."""
    x0, z0, x1, z1 = RY_A
    R.clear((x0 + 2.2, z1 - 0.8), 3.4, 1.8)
    T.armchairs(R.sub(rect(x0 + 0.4, z0 + 1.6, x1 - 0.5, z0 + 5.2)), ("orange", "grey", "teal"), 3.1)
    for q in ((x0 + 0.6, z0 + 0.7), (x1 - 0.7, z0 + 0.7), (x1 - 0.7, z1 - 0.8)):
        R.put("planter_tall_a", q, 0.0)
    things(R, "bench_campus_wood", n=1, low=True)


def ryder_gallery(R):
    """Work of the students between lobby and atrium: pictures, plinths, benches."""
    for i, e in enumerate([side(R, "w"), side(R, "s")]):
        if e is None:
            continue
        for a, b in e.free(0, 2.5, 0.3):
            n = max(1, int((b - a) / 2.6))
            for k in range(n):
                picture(R, e, a + (b - a) * (k + 0.5) / n, 1.05, 1.7, 1.15, 31 + i * 7 + k)
    x0, z0, x1, z1 = R.net.bounds
    for i, x in enumerate(np.arange(x0 + 3.0, x1 - 1.0, 4.4)):
        R.put("sculpture_plinth", (x, z0 + 2.4 + 1.6 * (i % 2)), 0.4 * i)
        R.put("bench_campus_wood", (x + 2.1, (z0 + z1) / 2 + 0.3), 0.0)
    things(R, "trash_bin", n=1)


def one_line(R, e, a, b, y0, y1, seed=5, mat="plastic_black", r=0.017):
    """Mural of our own: a drawing in one endless line that wanders over the wall and closes into heads, hands and instruments of nobody in particular."""
    rnd = random.Random(seed)
    m, W, H = R.mesh, b - a, y1 - y0
    pts, x = [], 0.0
    n = max(3, round(W / 1.5))
    for i in range(n):
        cx, cy = W * (i + 0.5) / n, H * (0.5 + rnd.uniform(-0.12, 0.12))
        rx, ry, k, ph = W / n * rnd.uniform(0.42, 0.6), H * rnd.uniform(0.25, 0.4), rnd.choice((2, 3, 3, 4)), rnd.uniform(0, 6)
        for t in np.linspace(0, 2 * math.pi, 34):
            q = 1 + 0.3 * math.sin(k * t + ph)
            pts.append((cx - rx * math.cos(t) * q, cy + ry * math.sin(t) * (1 + 0.22 * math.cos((k - 1) * t + ph))))
    pts = [(min(max(u, 0.05), W - 0.05), min(max(v, 0.05), H - 0.05)) for u, v in pts]
    for (u0, v0), (u1, v1) in zip(pts, pts[1:]):
        p, q = e.at(a + u0, 0.012), e.at(a + u1, 0.012)
        if math.dist((u0, v0), (u1, v1)) > 0.01:
            m.beam(mat, (p[0], R.y + y0 + v0, p[1]), (q[0], R.y + y0 + v1, q[1]), 2 * r, 0.012)


def ryder_lobby(R):
    """Dining room at the north doors: sandwich counter in yellow and green, brick, a long drawing on the wall, grey felt booths; the red canopy goes on under the ceiling."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    for x in (34.67, 39.9):
        R.clear((x, 4.7), 2.4, 8.6)
    e = side(R, "e")
    clad(R, e, "int_wall_mustard", 0.0, 3.3, 1.4, 0.02)
    E.station(R, (x1 - 2.4, z0 + 0.9), (x1 - 2.4, z1 - 1.5), "BRICKYARD SANDWICHES", "int_wall_mustard", "int_wall_green", "int_wood_white", "salad", back=2.35, titles=("BREAD", "FILLING", "SOUP", "DRINKS"),
              menu=("RYE", "TURKEY", "TOMATO", "CIDER", "SOURDOUGH", "FALAFEL", "CHOWDER", "COLD BREW", "WRAP", "BRISKET", "LENTIL", "TEA"), gear=("drink", "coffee", "soup"), wall="int_wall_mustard")
    w = side(R, "w")
    if w is not None:
        fr = max(w.free(0, 3.0, 0.1), key=lambda t: t[1] - t[0])
        panel(R, w, fr[0], fr[1], 0.0, 1.45, BRICK, 0.02)
        panel(R, w, fr[0], fr[1], 1.45, 1.5, "int_wall_mustard", 0.03)
        one_line(R, w, fr[0] + 0.2, fr[1] - 0.2, 1.58, 3.2)
    for i in range(4):
        high_booth(R, (x0 + 1.05, z0 + 1.3 + i * 2.12), math.radians(90), "fabric_grey", "int_fabric_charcoal", "plastic_white", 1.7)
    cafe(R, x0 + 2.3, z0 + 0.4, 33.3, z1 - 0.3, chair=("chair_shell_white", "chair_shell_yellow"))
    high_bar(R, ((37.3, z0 + 1.9), (37.3, z1 - 0.7)), "stool_bar", "int_wall_mustard", depth=0.8, side=0)
    cafe(R, 41.2, z0 + 0.4, x1 - 3.3, z1 - 0.2, "table_cafe", ("chair_shell_yellow", "chair_shell_white"), 2, 1.9)
    # folded canopy
    X = np.linspace(33.2, 41.4, 9)
    t = R.s.top
    top_ = lambda i, z: t - (0.18 if i % 2 else 0.62) - (z - z0) * 0.02
    f = lambda i: z0 + 5.6 + (0.9 if i % 2 else 0.0)
    for i in range(8):
        a, b = X[i], X[i + 1]
        q = [(a, top_(i, z0), z0 + 0.03), (b, top_(i + 1, z0), z0 + 0.03), (b, top_(i + 1, f(i + 1)), f(i + 1)), (a, top_(i, f(i)), f(i))]
        n = np.cross(np.subtract(q[1], q[0]), np.subtract(q[3], q[0]))
        n = n / np.linalg.norm(n) * (-1 if n[1] > 0 else 1)
        nr = np.tile(n, (4, 1))
        m.tris("drywall_red", q, nr, [(0, 0), (1, 0), (1, 5), (0, 5)], m._wind(q, nr, np.array([(0, 1, 2), (0, 2, 3)])))
        q2 = [(v[0], v[1] + 0.02, v[2]) for v in q]
        m.tris("drywall_red", q2, -nr, [(0, 0), (1, 0), (1, 5), (0, 5)], m._wind(q2, -nr, np.array([(0, 1, 2), (0, 2, 3)])))
        m.beam("int_glow_white", (X[i + 1], top_(i + 1, z0) - 0.005, z0 + 0.4), (X[i + 1], top_(i + 1, f(i + 1)) - 0.005, f(i + 1) - 0.2), 0.03, 0.01) if i % 2 == 0 else None
    things(R, "kiosk_info", "notice_board", "trash_bin", "recycling_bin", "plant_pot", n=1)


def ryder_lobby_lamps(R):
    """Strips beside the red canopy, spots under it."""
    x0, z0, x1, z1 = R.net.bounds
    for x in (28.6, 31.2, 43.0, 45.6):
        for z in np.linspace(z0 + 1.4, z1 - 1.2, 3):
            R.fixture((x, z), "strip", math.pi / 2, 4.8, None, R.y + 3.0)
    for x in (34.6, 37.2, 39.9):
        for z in (z0 + 2.2, z0 + 7.9):
            R.fixture((x, z), "strip", math.pi / 2, 4.8, None, R.y + 3.0) if z > z0 + 6 else R.B.light(x, R.y + 2.7, z, R.key, 5.0, 9.0, SOFT, (0.6, 0.6))


def design_center(R):
    """Suite 180: green floor, butcher-block tables, looms, peg boards with tools, walls on wheels."""
    B, y = R.B, R.y
    x0, z0, x1, z1 = R.net.bounds
    s = side(R, "s")
    for i in range(3):
        loom(R, (x1 - 2.0, z0 + 1.6 + i * 2.5), math.radians(-90))
    for i, x in enumerate(np.arange(x0 + 2.4, x1 - 5.0, 3.6)):
        for j, z in enumerate(np.arange(z0 + 2.0, z1 - 1.6, 3.0)):
            if K.table(R, (x, z), 0.0, 2.4, 1.1, 0.9, "wood_oak", "metal_black"):
                for k in (-0.7, 0.0, 0.7):
                    for sg in (-1, 1):
                        if R.rnd.random() < 0.75:
                            R.put("stool_lab", (x + k, z + sg * 0.82), 0.0)
                if (i + j) % 2:
                    part(R, "cardboard", (x + 0.6, z), 0.9, 1.06, 0.5, 0.35, 0.3)
    for i in range(3):                                            # walls on wheels with sketches
        q = (x0 + 4.2 + i * 5.6, z1 - 3.1 if i % 2 else z0 + 3.6)
        if R.put_box(q, 2.0, 0.6, 0.35 * (i - 1), 1.95):
            a = 0.35 * (i - 1)
            part(R, "int_felt_white", q, 0.16, 1.95, 1.9, 0.06, a, "", hit=True)
            for u in (-0.7, 0.7):
                part(R, "metal_black", at(q, a, u, 0), 0.0, 0.1, 0.06, 0.6, a, "")
                part(R, "metal_black", at(q, a, u, 0), 0.1, 0.16, 0.06, 0.06, a, "tb")
            for sg in (-1, 1):
                for u in range(4):
                    k = at(q, a, -0.66 + u * 0.44, sg * 0.033)
                    r = right(a) * sg
                    R.mesh.vrect(("paper_white", "int_wall_mustard", "paper_white", "int_wall_coral")[u], k + r * 0.17, k - r * 0.17, y + 0.9 + 0.12 * (u % 2), y + 1.4 + 0.12 * (u % 2)) if sg > 0 else \
                        R.mesh.vrect("paper_white", k + r * 0.17, k - r * 0.17, y + 1.0, y + 1.5)
    if s is not None:                                             # peg boards
        for a, b in s.free(0.9, 2.3, 0.3):
            n = int((b - a) / 1.9)
            for i in range(n):
                c = a + (b - a) * (i + 0.5) / n
                panel(R, s, c - 0.85, c + 0.85, 1.05, 2.15, "plastic_white", 0.025)
                for k in range(9):
                    u, v = c - 0.7 + (k % 5) * 0.35, 1.75 if k < 5 else 1.3
                    panel(R, s, u - 0.02, u + 0.02, v - R.rnd.uniform(0.12, 0.26), v + 0.05, ("metal_brushed", "int_metal_orange", "wood_oak")[k % 3], 0.03, 0.025)
        R.on_wall("workbench", [s], n=3, low=True)
    things(R, "shelf_lab", "shelf_lab", "sink_counter", "printer", "trash_bin", "recycling_bin", n=1)


def practice(R):
    """Small teaching studio for two: grand piano, music stand, absorbers."""
    c = np.array(R.net.centroid.coords[0])
    far = R.far_corner()
    grand(R, c + (far - c) * 0.2, yaw_of(R.n if (far - c) @ R.n > 0 else -R.n))
    for e in R.walls(1.5):
        for a, b in e.free(0.6, 2.3, 0.25):
            n = int((b - a) / 1.1)
            for i in range(n):
                panel(R, e, a + (b - a) * (i + 0.5) / n - 0.42, a + (b - a) * (i + 0.5) / n + 0.42, 0.75, 2.05, "int_felt_white" if i % 2 else "int_fabric_mustard", 0.05)
    R.on_wall("chair_cafe_black", n=2, low=True)
    q = c - (far - c) * 0.25
    rod(R, "metal_black", q, 0.0, q, 1.15, 0.012)
    part(R, "metal_black", q, 1.12, 1.4, 0.45, 0.02, 0.5, "")


def band(R):
    """Band room: drums, amplifiers, piano, microphones."""
    x0, z0, x1, z1 = R.net.bounds
    far = R.far_corner()
    c = np.array(((x0 + x1) / 2, (z0 + z1) / 2))
    v = R.n if (far - c) @ R.n > 0 else -R.n
    look = yaw_of(-v)
    drum_kit(R, c + v * (R.D / 2 - 1.5), look)
    r = right(look)
    for i, s in enumerate((-1.9, -1.15, 1.5, 2.2)):
        amp(R, c + v * (R.D / 2 - 0.5) + r * s, look, 0.62, (0.6, 1.1, 0.75, 0.5)[i])
    R.on_wall("piano", low=False)
    for i, s in enumerate((-1.0, 0.4, 1.3)):
        q = c + r * s - v * 0.4 * (i % 2)
        rod(R, "metal_black", q, 0.0, q, 1.5, 0.011)
        rod(R, "metal_black", q, 1.5, q + v * 0.3, 1.55, 0.009)
        part(R, "plastic_black", q, 0.0, 0.025, 0.28, 0.28, 0.3)
    for e in R.walls(1.5):
        for a, b in e.free(0.5, 2.4, 0.2):
            n = int((b - a) / 0.95)
            for i in range(n):
                panel(R, e, a + (b - a) * (i + 0.5) / n - 0.38, a + (b - a) * (i + 0.5) / n + 0.38, 0.7, 2.3, ("int_fabric_charcoal", "int_fabric_burgundy", "fabric_grey")[i % 3], 0.055)
    things(R, "chair_cafe_black", "chair_cafe_black", "shelf_low", n=1, low=True)


def art_studio(R):
    """Studio with tall windows: easels round a model stand, basins, drying racks."""
    x0, z0, x1, z1 = R.net.bounds
    c = np.array(((x0 + x1) / 2, (z0 + z1) / 2))
    if R.put_box(c, 1.9, 1.9, 0, 0.4):
        K.prism(R.B, R.key, orect(*c, 1.9, 1.9), R.y, R.y + 0.36, "wood_ply", "wood_ply")
        R.put("chair_cafe_wood", c, 0.6, y=0.36, check=False)
        part(R, "int_fabric_burgundy", c + (0.5, 0.45), 0.36, 0.9, 0.5, 0.5, 0.3)
    n = 12
    for i in range(n):
        a = 2 * math.pi * i / n
        for rad in (2.9, 3.9):
            q = c + np.array([math.cos(a) * rad * 1.25, math.sin(a) * rad * 0.86])
            if easel(R, q, yaw_of(q - c), ("int_wall_sky", "int_wall_coral", "int_wall_lime", "int_wall_lilac")[i % 4]):
                R.put("stool_lab", q + (q - c) / np.hypot(*(q - c)) * 0.75, 0.0)
                break
    e = sorted([x for x in R.walls(2.5) if x.kind == "wall" and not x.door], key=lambda x: -x.L)
    if e:
        a, b = max(e[0].free(0, 0.95, 0.2), key=lambda t: t[1] - t[0])
        counter_wall(R, e[0], a, min(b, a + 3.6), "plastic_white", "metal_brushed", upper=False)
        for i in range(max(0, int((b - a) / 1.7))):
            picture(R, e[0], a + 0.9 + i * 1.7, 1.25, 1.2, 1.35, 60 + i)
    things(R, "shelf_lab", "shelf_lab", "carton_stack_a", "trash_bin", n=1)
    F.posters(R, 3)


def crit_studio(R):
    """Design studio: drafting tables, a wall to pin work on, models."""
    F.studio(R)
    e = max((x for x in R.walls(3.0) if x.kind == "wall" and not x.door), key=lambda x: x.L, default=None)
    if e is not None:
        for a, b in e.free(0.85, 2.4, 0.25):
            panel(R, e, a, b, 0.95, 2.35, "int_felt_white", 0.02)
            k = a + 0.15
            while k < b - 0.6:
                w, h = R.rnd.choice(((0.3, 0.42), (0.42, 0.3), (0.6, 0.42))), 0
                v = R.rnd.uniform(1.05, 1.75)
                panel(R, e, k, k + w[0], v, v + w[1], R.rnd.choice(("paper_white", "paper_white", "int_wall_sky", "int_wall_mustard", "cardboard")), 0.006, 0.02)
                k += w[0] + 0.07


def camd_makerspace(R):
    """Printers, laser cutters under a hood, a router table behind glass, vacuum former, benches; machines are marked in yellow on the floor."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    n = side(R, "n")
    # laser cutters
    for i in range(3):
        q = (x0 + 1.9 + i * 2.2, z0 + 0.75)
        if R.put_box(q, 1.6, 1.0, 0, 1.15):
            part(R, "int_metal_orange" if i == 1 else "plastic_grey", q, 0.08, 0.98, 1.5, 0.95, 0, "", hit=True)
            part(R, "glass_tinted", q, 0.98, 1.1, 1.3, 0.75, 0)
            part(R, "plastic_black", (q[0], q[1]), 0.0, 0.08, 1.3, 0.8, 0, "tb")
            part(R, "screen_on", (q[0] + 0.6, q[1] + 0.44), 0.985, 1.0, 0.16, 0.05, 0)
            m.tube("metal_galvanized", (q[0], y + 1.1, q[1] - 0.3), (q[0], R.s.top - 0.4, q[1] - 0.3), 0.09, 10)
    # router
    q = (x1 - 2.6, z0 + 2.2)
    if R.put_box(q, 3.0, 2.0, 0, 1.6):
        part(R, "metal_grey", q, 0.0, 0.7, 2.8, 1.7, 0, "", hit=True)
        part(R, "wood_ply", q, 0.7, 0.75, 2.5, 1.4, 0)
        for s in (-0.8, 0.8):
            part(R, "metal_black", (q[0] + 0.5, q[1] + s), 0.7, 1.45, 0.3, 0.12, 0, "b")
        part(R, "metal_black", (q[0] + 0.5, q[1]), 1.2, 1.45, 0.24, 1.6, 0, "", hit=True)
        part(R, "int_metal_orange", (q[0] + 0.34, q[1] + 0.2), 0.86, 1.5, 0.16, 0.22, 0, "")
    # vacuum former
    q = (x1 - 5.6, z0 + 0.7)
    if R.put_box(q, 1.0, 0.9, 0, 1.6):
        part(R, "plastic_blue", q, 0, 0.9, 0.95, 0.85, 0, hit=True)
        part(R, "metal_brushed", q, 0.9, 0.95, 0.7, 0.6, 0)
        part(R, "plastic_black", (q[0], q[1] - 0.15), 1.3, 1.45, 0.85, 0.5, 0, "")
        for s in (-0.44, 0.44):
            part(R, "metal_grey", (q[0] + s, q[1] - 0.36), 0.9, 1.45, 0.05, 0.05, 0, "tb")
    T.line_up(R, "printer_3d", (x0 + 8.0, z0 + 0.55), (x1 - 6.6, z0 + 0.55), 6, 180)
    for i, x in enumerate(np.arange(x0 + 2.6, x1 - 4.6, 4.0)):
        for j, z in enumerate((z0 + 4.0, z1 - 1.9)):
            if R.put("workbench" if (i + j) % 2 else "table_study", (x, z), 0.0, pad=0.08):
                for s in (-0.5, 0.5):
                    R.put("stool_lab", (x + s, z + (0.85 if j == 0 else -0.85)), 0.0)
    things(R, "shelf_lab", "shelf_lab", "shelf_lab", "workbench", "workbench", "whiteboard_wall_notes", "extinguisher", "trash_bin", "recycling_bin", n=1)
    F.posters(R, 2)


def media_desk(R):
    """Counter where cameras, lamps and projectors are lent; shelves with cases behind it."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    d = R.door_point()
    sg = 1 if d[1] < (z0 + z1) / 2 else -1                       # the counter runs along x, guests on the side of the door
    zc = (z0 + z1) / 2 - sg * 0.3
    a, b = (x0 + 0.03, zc), (x1 - 1.4, zc)
    g = K.counter(B, R.key, [a, b], y, 0.75, 1.04, "int_wall_orange", "int_wood_white")
    R.take_poly(g, 1.1)
    B.sign(m, "EQUIPMENT", ((a[0] + b[0]) / 2, zc - sg * 0.387), (-1, 0) if sg > 0 else (1, 0), y + 0.62, 0.2, "int_text_white")
    for s in (0.3, 0.7):
        R.put("chair_task", (a[0] + (b[0] - a[0]) * s, zc + sg * 0.85), 0.0 if sg > 0 else math.pi, check=False)
        B.prop("register_top", a[0] + (b[0] - a[0]) * s, zc, 0.0 if sg > 0 else math.pi, y + 1.04, R.key)
    e = side(R, "s" if sg > 0 else "n")
    if e is not None:
        for u, v in e.free(0, 2.1, 0.05):
            R.line(e, "shelf_lab", u, v, 1.03)
    for i in range(5):                                            # camera cases and tripods on the counter
        q = (a[0] + 0.7 + i * (b[0] - a[0] - 1.4) / 4 + 0.35, zc)
        if any(abs(q[0] - a[0] - (b[0] - a[0]) * s) < 0.6 for s in (0.3, 0.7)):
            continue
        part(R, ("plastic_black", "int_metal_yellow", "plastic_black", "fabric_grey", "plastic_black")[i], q, 1.04, 1.2, 0.34, 0.26, 0.2 * i)
    things(R, "locker_closed", "screen_tv", "notice_board", "trash_bin", n=1)


def black_box(R):
    """Theatre Lab: black walls, wooden floor, about ninety movable seats on three steps, lamps on pipes, a small set."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    top = R.s.top
    south = R.door_point()[1] > (z0 + z1) / 2
    f = -1 if south else 1                                        # seats look away from the doors' side ... the stage lies at the far end
    zs = z1 - 5.4 if f > 0 else z0 + 5.4                          # edge of the stage
    # seat steps
    rows = 6
    xa, xb = x0 + 1.5, x1 - 1.5
    for i in range(rows):
        z = zs - f * (1.7 + i * 0.95)
        h = 0.2 * (i // 2)
        if h and i % 2 == 0:
            g = rect(xa - 0.1, z + f * 0.5, xb + 0.1, z - f * (1.4 if i < rows - 1 else 1.3))
            K.prism(B, R.key, g, y, y + h, "plastic_black", "wood_dark")
            R.take(obb((xa + xb) / 2, z - f * 0.45, (xb - xa) / 2 + 0.1, 0.95, 0, 0, h))
            part(R, "int_metal_yellow", ((xa + xb) / 2, z + f * 0.485), h, h + 0.004, xb - xa + 0.2, 0.03, 0)
        n = int((xb - xa) / 0.6)
        for k in range(n):
            x = xa + (xb - xa) * (k + 0.5) / n
            if abs(x - (xa + xb) / 2) < 0.65:
                continue
            c = (x, z)
            b_ = R.box("chair_cafe_black", c, 0)
            B.prop("chair_cafe_black", x, z, math.pi if f > 0 else 0.0, y + h, R.key)
            R.take(obb(x, z, 0.24, 0.24, 0, h, h + 0.8))
    # pipes and lamps
    for z in np.arange(z0 + 1.6, z1 - 1.0, 3.2):
        m.tube("metal_black", (x0 + 0.3, top - 0.42, z), (x1 - 0.3, top - 0.42, z), 0.025, 6)
        for x in np.arange(x0 + 1.6, x1 - 1.0, 2.6):
            m.cylinder("metal_black", x, z, top - 0.78, top - 0.5, 0.1, 10)
            m.disc("light_warm", x, top - 0.779, z, 0.085, 10, False)
            m.tube("metal_black", (x, top - 0.5, z), (x, top - 0.42, z), 0.012, 4)
    for x in np.arange(x0 + 2.0, x1 - 0.6, 3.6):
        B.light(x, top - 0.85, zs + f * 2.4, R.key, 6.5, 9.0, WARM, (0.3, 0.3))
        B.light(x, top - 0.85, zs - f * 3.6, R.key, 2.4, 8.0, SOFT, (0.3, 0.3))
    # set: a door frame, two cubes, a lamp, a sofa
    c = np.array(((x0 + x1) / 2, zs + f * 2.8))
    for q, w, h, mat in ((c + (-3.2, 0.4), 2.2, 2.4, "int_wall_petrol"), (c + (3.0, 0.7), 2.6, 2.4, "int_wall_red")):
        if R.put_box(q, w, 0.3, 0.12, h):
            part(R, mat, q, 0, h, w, 0.08, 0.12, "", hit=True)
    R.put("sofa_navy", c + (0.0, f * 0.8), 0.0 if f > 0 else math.pi)
    R.put("lamp_floor", c + (1.6, f * 0.8), 0.0)
    for q in ((-1.7, -0.4), (1.9, -0.6)):
        if R.put_box(c + q, 0.6, 0.6, 0.3, 0.5):
            part(R, "wood_ply", c + q, 0, 0.5, 0.55, 0.55, 0.3, hit=True)
    things(R, "workbench", "carton_stack_b", "locker_closed", "trash_bin", n=1)


def creative_lab(R):
    """Screens, a green corner for the camera, tables with electronics."""
    x0, z0, x1, z1 = R.net.bounds
    T.pcs(R.sub(rect(x0 - 0.1, z0 - 0.1, x1 - 4.0, z1 + 0.1)), chair=("chair_task", "chair_task_orange"))
    e = side(R, "e")
    if e is not None:
        for a, b in e.free(0, 2.6, 0.3)[:1]:
            panel(R, e, a, b, 0.0, 2.6, "int_wall_lime", 0.02)
            c = e.at((a + b) / 2, 1.5)
            g = orect(c[0], c[1], b - a, 2.6, e.yaw)
            K.prism(R.B, R.key, shapely.intersection(g, R.net.buffer(-0.03)), R.y + 0.001, R.y + 0.012, "int_wall_lime", "int_wall_lime", collide=False)
            for s in (-1.3, 1.3):
                q = e.at((a + b) / 2 + s, 2.9)
                rod(R, "metal_black", q, 0, q, 2.1, 0.015)
                part(R, "light_panel", q, 1.9, 2.3, 0.5, 0.08, e.yaw + math.pi - 0.3 * s, "")
                R.take(obb(q[0], q[1], 0.25, 0.25, 0, 0, 2.1))
    things(R, "screen_tv", "printer_3d", "shelf_lab", "whiteboard_wall_notes", "server_rack", "trash_bin", n=1)


def ryder_parts(B, stair):
    """Sky light with a pattern of bars, lamps, and what is left of the old facade: window sills and lintels in the brick wall."""
    x0, z0, x1, z1 = RY_A
    top = B.floors[4]
    y1 = top.y + top.H
    g = rect(stair.x0 - 0.4, stair.z0 - 1.6, stair.x1 + 0.4, z1 - 0.9)
    K.prism(B, 4, g, y1 - 0.06, y1 - 0.02, "metal_white", "", "int_skylight", collide=False)
    K.waffle(B, 4, g, y1 - 0.07, 1.2, 0.26, 0.08, "metal_white")
    for x, z in ((46.0, 25.8), (48.6, 23.6), (51.6, 23.0), (45.2, 22.0)):
        B.light(x, y1 - 0.5, z, 4, 8.5, 17.0, DAY, (1.8, 1.8))
    for lv in (1, 2, 3):
        y = B.floors[lv].y
        for x in (45.7, 48.8, 51.9):                         # wall lamps on the brick
            m, u = B.mesh(lv), 0.4 if lv == 1 else 0.0
            m.box("metal_black", x, z0 + 0.09 + u / 10, y + 2.95 + u, y + 3.2 + u, 0.16, 0.18, 0)
            m.box("light_warm", x, z0 + 0.09 + u / 10, y + 2.93 + u, y + 2.95 + u, 0.13, 0.14, 0, "t")
            B.light(x, y + 2.85 + u, z0 + 0.4, lv, 2.8, 7.5, WARM, (0.3, 0.3))
    for lv in (2, 3):
        y, m = B.floors[lv].y, B.mesh(lv)
        for a, b in RY_WAYS:
            c, w = (a + b) / 2, b - a
            m.box("limestone", c, z0 + 0.06, y + 0.72, y + 0.86, w + 0.3, 0.1, 0)
            m.box("limestone", c, z0 + 0.05, y + 2.62, y + 2.9, w + 0.4, 0.08, 0)
            m.box("brick_dark", c, z0 + 0.02, y + 0.86, y + 2.62, w, 0.024, 0, "")
    m = B.mesh(4)                                             # the old wall ends as a ledge under the windows of the fourth floor
    zo = B.floors[4].outline.bounds[1]
    m.box("limestone", (x0 + x1) / 2, (zo + z0 + 0.06) / 2, top.y - 0.02, top.y + 0.14, x1 - x0, z0 + 0.06 - zo, 0)
    B.col.box((x0 + x1) / 2, (zo + z0) / 2, top.y - 0.4, top.y + 0.14, x1 - x0, z0 - zo, 0, TAG["stone"] if "stone" in TAG else TAG["wood"])
    m, y = B.mesh(1), B.floors[1].y                           # brick and stone lintels above the three openings
    m.box(BRICK, (x0 + x1) / 2, z0 + 0.015, y + 2.79, y + 4.05, x1 - x0 - 0.02, 0.03, 0)
    for a, b in RY_WAYS:
        m.box("limestone", (a + b) / 2, z0 + 0.05, y + 2.77, y + 3.02, b - a + 0.4, 0.08, 0)
    B.sign(m, "RYDER HALL", (47.25, z0 + 0.034), (1, 0), y + 3.5, 0.3, "int_text_white")


# ================================================================ Behrakis Health Sciences Center

GRANITE, TERRA = "limestone", "int_terrazzo_warm"
BE = dict(floor_hall="vct_beige", floor_lobby="terrazzo_light", floor_class="vct_beige", floor_lab="vct_grey", carpet="carpet_grey", ceil_lobby=WHITE, accent="int_wall_teal", rail="glass", frame="metal_grey",
          door="door_wood", door_class="door_wood_glass", hall_seat="chair_lecture_grey")
BE_C, BE_R = (31.9, 29.63), 26.75                           # centre and radius of the glass front, a little inside the ground floor
BE_V = (38.6, 7.2, 50.8, 16.2)                              # atrium, its north-east corner follows the glass
BE_ST = (39.0, 9.6, 43.4, 16.2)                             # granite stair
SEATS = ("fabric_navy", "int_fabric_teal", "int_fabric_green")


def behrakis(plan):
    from interior_builder import Builder
    B = Builder(plan, BE)
    for lv in range(1, 7):
        B.section(lv, draw=80.0)
    kw = dict(tread=GRANITE, side=GRANITE, floor=GRANITE, style="glass", lip=0.05, nose=0.03, edge="granite_dark")
    stairs = {1: K.OpenStair(B, BE_ST, "s", [1, 2, 3], **kw), 4: K.OpenStair(B, BE_ST, "s", [4, 5, 6], **kw)}
    V = rect(*BE_V).intersection(K.disc(*BE_C, BE_R, 96))
    lift_hall = rect(38.6, 16.2, 42.95, 24.6)
    front = lambda r: Polygon([(36.4, -2), (62, -2), (62, 26), (49.55, 26), (49.55, 18.3), (42.95, 18.3), (42.95, 16.2), (38.6, 16.2), (38.6, 17.35), (36.4, 17.35)]) if r else None
    tile = dict(floor="terrazzo_light", ceil=WHITE, ceil_h=3.0, light=dict(step=3.3, k=4.8))
    void = lambda lv: (V, "void", "", dict(void=True, shaft=lv in (2, 5), wall=WHITE, **({} if lv in (2, 5) else dict(ceil=WHITE, ceil_h=0))))
    lifts_ = (lift_hall, "lobby", "Elevator Lobby", dict(tile, furnish=False))
    prow = lambda lv, name, fn, **k: (front(1), "lobby" if lv in (1, 4) else "commons", name, dict(tile, furnish=fn, **k))
    zones = {
        1: [prow(1, "Behrakis Lobby", behrakis_lobby, opts=dict(entry=True)), (V, "atrium", "Lower Atrium", dict(floor="terrazzo_light", shaft=True, light=False, wall=WHITE, furnish=behrakis_atrium)), lifts_],
        4: [prow(4, "Upper Atrium Gallery", behrakis_gallery), (V, "atrium", "Upper Atrium", dict(floor="terrazzo_light", shaft=True, light=False, wall=WHITE, furnish=behrakis_atrium)), lifts_],
        7: [(Polygon([(49.55, -2), (62, -2), (62, 26), (49.55, 26), (49.55, 18.3), (42.95, 18.3), (42.95, 16.2), (49.55, 16.2)]), "commons", "Prow", dict(tile, furnish=behrakis_prow)), lifts_],
        **{lv: [prow(lv, "Atrium Gallery", behrakis_gallery), void(lv), lifts_] for lv in (2, 3, 5, 6)}}
    back, loop = [(0.5, 18.4), (38.7, 18.4)], [(13.5, 18.4), (13.5, 9.6), (35.3, 9.6), (35.3, 18.4)]
    wc = lambda lv: [S("restrooms", 44, 6.0, 7.0, at=(18.2, 22))]
    lab = lambda name, num, at_, w=9.0, **k: S("lab", w=w, name=name, num=num, at=at_, **k)
    must = {
        1: wc(1) + [S("lecture", w=9.4, name="Lecture Hall", num="114", at=(17, 12)), S("lecture", w=12.6, name="Lecture Hall", num="112", at=(28.5, 10), accent=("int_wall_teal", "outer")),
                    S("openoffice", w=9.0, name="Bouve Student Services", num="123", at=(8, 22), style="glass"), S("openoffice", w=10.0, name="Clinical Education", num="110", at=(30, 22), style="glass")],
        2: wc(2) + [S("classroom", w=10.0, num="204", at=(30, 4)), S("classroom", w=11.5, name="Case Room", num="220", at=(19, 4), furnish=lambda R: rows(R, "chair_tablet_grey"), floor="carpet_grey", accent=("int_wall_teal", "long")),
                    S("classroom", w=10.6, name="Case Room", num="215", at=(18, 14), furnish=lambda R: horseshoe(R, 1), floor="carpet_grey"),
                    S("conference", w=6.9, name="Group Room", at=(30, 14), furnish=debrief, style="glass")],
        3: wc(3) + [S("lab", w=4.4, name="Simulation Lab", num="330A", at=(16, 4), furnish=sim_lab), S("lab", w=4.4, name="Simulation Lab", num="330B", at=(20.5, 4), furnish=sim_lab),
                    S("complab", w=3.6, name="Simulation Control", num="330C", at=(24.5, 4), furnish=sim_control, wall="int_wall_mustard", floor="int_carpet_charcoal", light=dict(k=2.0, step=3.0)),
                    S("lab", w=4.4, name="Simulation Lab", num="330D", at=(28.5, 4), furnish=sim_lab), S("lab", w=4.4, name="Simulation Lab", num="330E", at=(33, 4), furnish=sim_lab),
                    S("conference", w=6.4, name="Debriefing Room", num="331", at=(18, 14), furnish=debrief, style="glass"), S("conference", w=6.4, name="Debriefing Room", num="333", at=(24.5, 14), furnish=debrief, style="glass")],
        4: wc(4) + [S("lab", w=13.0, name="Nursing Skills Lab", num="420", at=(21, 4), furnish=ward, floor="vct_grey"), S("lab", w=12.0, name="Physical Therapy Skills Lab", num="430", at=(32, 4), furnish=therapy, floor="wood_floor_maple"),
                    S("lab", w=9.8, name="Pharmacy Skills Lab", num="415", at=(18, 14), furnish=pharmacy), S("classroom", w=7.6, at=(30, 14), furnish=lambda R: rows(R, "chair_tablet_grey"))],
        5: wc(5) + [lab("Research Lab", "510", (19, 4)), lab("Research Lab", "520", (29, 4)), S("lab", w=8.0, name="Behavioral Lab", num="525", at=(19, 14), furnish=behaviour)],
        6: wc(6) + [lab("Research Lab", "610", (19, 4)), lab("Research Lab", "620", (29, 4))],
        7: wc(7) + [S("lab", w=12.0, name="Anatomy Lab", num="720", at=(44, 10), furnish=anatomy, wall="tile_white", floor="tile_white"), S("lab", w=11.0, name="Anatomy Lab", num="730", at=(20, 4), furnish=anatomy, wall="tile_white", floor="tile_white")]}
    lay(B, dict(lines={1: [back], 7: [back, loop + []], None: [back, loop]}, zones=zones, must=must, fill=pr.labs, depth={1: 17.0, None: 17.0}, after=behrakis_after(stairs)))
    B.later.append(lambda: behrakis_parts(B, V))
    return B


def behrakis_after(stairs):
    def after(B, fl, L):
        lv = fl.level
        D = hand(B, fl)
        for s in fl.spaces:
            if s.name in ("Women's Restroom", "Men's Restroom"):
                s.num = f"{lv}{'43' if s.name[0] == 'M' else '40' if lv == 3 else '41'}"
                s.name = "All-Gender Restroom"
        if lv <= 6:
            top = lv in (3, 6)
            stairs[1 if lv < 4 else 4].draw(D, "Granite Stair", **(dict(ceil=WHITE, ceil_h=0) if top else {}))
            fl.drawn = False
        if lv == 1:
            hall_doors(fl, "112", (36.4, 8.0), (-1, 0))
            hall_doors(fl, "114", (14.2, 11.7), (0.94, -0.35))
        if lv in (1, 4):                                      # rounds of dark and reddish terrazzo under the seats
            fl.inlays += [(K.disc(46.9, 12.0, 2.9, 40), TERRA), (K.ring(46.9, 12.0, 2.9, 3.35, n=40), "terrazzo_dark")]
        if lv == 3:                                           # one-way windows of the control room
            c = next((s for s in fl.spaces if s.num == "330C"), None)
            for n in ("330B", "330D"):
                o = next((s for s in fl.spaces if s.num == n), None)
                if c is not None and o is not None:
                    fl.door(o, c, None, w=3.2, h=(0.95, 2.2), leaf="glass_tinted", style="window")
    return after


def behrakis_atrium(R):
    """Foot of an atrium: tufted bench in navy, turquoise and lime in a ring, small white tables."""
    c = (46.9, 12.0)
    K.curved_sofa(R, c, 1.55, 40, 320, SEATS)
    for a in (75, 180, 285):
        q = K.arc(*c, 1.02, a, a, 1)[0]
        K.table(R, q, 0.0, 0.5, 0.5, 0.52, "plastic_white", "metal_white", None, True)
    R.put("planter_tall_b", c, 0.4)
    for q in ((44.6, 15.2), (49.2, 15.0)):
        T.armchairs(R.sub(Point(q).buffer(1.5)), ("teal", "navy"), 2.6)


def behrakis_lobby(R):
    """Seats for 26 behind the glass, information, printers, name of the building."""
    x0, z0, x1, z1 = R.net.bounds
    for d in R.doors:
        if d[3].kind == "outer":
            R.clear(d[0] + d[1] * 2.4, 3.0, 4.8, d[3].yaw)
    window_bar(R, top="int_wood_white", min_len=3.0, step=1.8)
    q = R.sub(rect(50.4, 14.6, 58.6, 24.4))
    if q is not None:
        T.rounds(q, table="table_round", chair=("chair_shell_white", "chair_cafe_white"), n=4, pitch=2.7)
    T.soft(R.sub(rect(36.6, 3.4, 44.0, 7.0)), ("teal", "navy", "grey"), 4.2, 3.4)
    e = side(R, "w")
    if e is not None:
        clad(R, e, "int_wood_birch", 0.0, 2.7, 1.1, 0.03)
        write(R, e, e.L / 2, "BEHRAKIS HEALTH SCIENCES CENTER", 2.25, 0.17, "int_text_dark", 0.036)
    things(R, "kiosk_info", "printer", "printer", "plant_pot", "plant_pot", "trash_bin", "recycling_bin", "notice_board", n=1)


def behrakis_gallery(R):
    """Seats along the glass front on the upper floors; how many, differs from floor to floor."""
    lv = R.fl.level
    n = {2: 16, 3: 25, 4: 22}.get(lv, 4)
    q = R.sub(rect(50.6, 9.0, 61.0, 24.4))
    if n > 10:
        window_bar(R, top="int_wood_white", min_len=2.6, step=1.8)
        if q is not None:
            (T.rounds(q, table="table_round", chair=("chair_shell_white", "chair_shell_green"), n=4, pitch=2.8) if lv != 3 else T.tables(q, "table_study", ("chair_shell_white", "chair_task"), 2, 3.0, 2.9))
        T.soft(R.sub(rect(37.0, 2.6, 46.0, 7.0)), ("teal", "navy", "grey"), 4.4, 3.8)
    else:
        T.armchairs(R.sub(rect(52.0, 14.0, 60.4, 22.0)), ("teal", "navy"), 3.4)
        things(R, "shelf_low", "notice_board", n=2)
    things(R, "printer", "plant_pot", "plant_pot", "whiteboard_wall_notes", "trash_bin", "recycling_bin", n=1)


def behrakis_prow(R):
    """Eight seats at the tip of the glass front."""
    T.armchairs(R.sub(rect(52.0, 9.5, 60.6, 24.0)), ("teal", "navy", "grey"), 3.2)
    things(R, "plant_pot", "plant_pot", "notice_board", "trash_bin", n=1)


def beds_on(R, e, n=9, pitch=2.6, curtains=True, margin=0.4):
    """Beds side by side along a wall, curtains between them."""
    k = 0
    for a, b in e.free(0, 1.1, margin, low=True):
        m = min(int((b - a) / pitch), n - k)
        for i in range(m):
            s = (a + b) / 2 + (i - (m - 1) / 2) * pitch
            if hospital_bed(R, e, s, ("int_fabric_teal", "int_wall_sky", "int_fabric_white")[i % 3]):
                k += 1
                if curtains and i < m - 1:
                    curtain_track(R, e.at(s + pitch / 2, 0.15), e.at(s + pitch / 2, 2.35), "int_wall_mint" if i % 2 else "int_fabric_teal")
    return k


def quiet_walls(R):
    """Inner walls without a door, the longest first; then those with one."""
    return sorted((e for e in R.walls(1.8) if e.kind == "wall"), key=lambda e: (e.door, -e.L))


def sim_lab(R):
    """Ward for training: two beds with everything round them, cupboards, a trolley."""
    w = [e for e in quiet_walls(R) if not any(h[4] == "glass" for h in e.holes)]
    if w:
        beds_on(R, w[0], 2, 2.7)
    for e in w[1:]:
        for a, b in e.free(0, 2.2, 0.2):
            if b - a > 1.6 and counter_wall(R, e, a, min(b, a + 2.2), "int_wood_birch", "plastic_white"):
                break
        else:
            continue
        break
    q = R.net.centroid.coords[0]
    if R.put_box(q, 0.75, 0.5, 0.4, 1.0):                          # crash trolley
        part(R, "plastic_red", q, 0.1, 0.92, 0.7, 0.45, 0.4, "", hit=True)
        for h in (0.3, 0.5, 0.7):
            part(R, "metal_brushed", at(q, 0.4, 0, 0.231), h, h + 0.02, 0.5, 0.012, 0.4, "")
        part(R, "plastic_white", q, 0.92, 0.95, 0.72, 0.47, 0.4)
    things(R, "chair_cafe", "sink_counter", "trash_bin", n=1, low=True)


def sim_control(R):
    """Dark room between the labs: long desks with computers under the one-way windows, head sets, screens."""
    for e in sorted(R.walls(2.0), key=lambda e: -sum(h[1] - h[0] for h in e.holes if h[4] == "glass"))[:2]:
        for a, b in e.free(0, 0.9, 0.3, low=True):
            n = int((b - a) / 1.5)
            for i in range(n):
                s = (a + b) / 2 + (i - (n - 1) / 2) * 1.5
                if R.stand(e, "desk_computer", s):
                    R.put("chair_task", e.at(s, 1.05), e.yaw + math.pi, pad=-0.04)
    things(R, "server_rack", "screen_tv", "notice_board", n=1)


def debrief(R):
    """White tables, black mesh chairs, television."""
    a = math.atan2(R.d[1], R.d[0]) + (0 if R.W > R.D else math.pi / 2)
    long_table(R, R.net.centroid.coords[0], a, max(R.W, R.D) - 2.6, 1.3, "plastic_white", "chair_task", 0.8)
    things(R, "screen_tv", "whiteboard_wall_notes", "shelf_low", "trash_bin", n=1)


def ward(R):
    """Skills lab for nurses: rows of beds, a table with instruments, cupboards."""
    w = quiet_walls(R)
    k = 0
    for e in w[:3]:
        k += beds_on(R, e, 4, 2.7)
    x0, z0, x1, z1 = R.net.bounds
    c = R.net.centroid.coords[0]
    for i, s in enumerate((-2.4, 0.0, 2.4)):
        if K.table(R, (c[0] + s, c[1]), 0.0, 1.8, 0.8, 0.9, "metal_brushed", "metal_grey"):
            for u in (-0.5, 0.0, 0.5):
                part(R, ("int_wall_ice", "plastic_white", "metal_brushed")[(i + int(u * 2)) % 3], (c[0] + s + u, c[1]), 0.9, 0.98, 0.3, 0.2, 0.2)
            for sg in (-1, 1):
                R.put("stool_lab", (c[0] + s, c[1] + sg * 0.75), 0.0)
    things(R, "sink_counter", "shelf_lab", "whiteboard_wall", "screen_tv", "trash_bin", n=1)


def therapy(R):
    """Skills lab for physical therapy: white treatment tables, parallel bars, mirror, balls, wedge."""
    x0, z0, x1, z1 = R.net.bounds
    a = 0.0 if R.D < R.W else math.pi / 2
    n = 0
    for p, i, j in T.cells(R, 2.5, 3.1, 0.7):
        if n < 9 and couch(R, p, 0.0):
            n += 1
            R.put("stool_lab", p + (0.75, 0.3), 0.0)
    e = next(iter(quiet_walls(R)), None)
    q = np.array(((x0 + x1) / 2, z1 - 1.3))
    if R.put_box(q, 3.4, 0.9, 0, 0.95):                              # parallel bars
        for s in (-0.32, 0.32):
            rod(R, "wood_oak", (q[0] - 1.6, q[1] + s), 0.9, (q[0] + 1.6, q[1] + s), 0.9, 0.022, 8)
            for u in (-1.4, 1.4):
                rod(R, "metal_brushed", (q[0] + u, q[1] + s), 0.02, (q[0] + u, q[1] + s), 0.9, 0.018, 6)
            R.B.col.box(q[0], q[1] + s, R.y + 0.8, R.y + 0.93, 3.2, 0.05, 0, TAG["wood"])
        part(R, "rubber_black", q, 0.0, 0.02, 3.3, 0.8, 0)
    things(R, "mirror_wall", "mirror_wall", "stability_ball", "stability_ball", "mats_rolled", "medicine_ball_rack", "bike_recumbent", "sink_counter", "whiteboard_wall", "trash_bin", n=1)


def pharmacy(R):
    """Counter as in a drugstore, shelves with boxes and bottles, benches to weigh and mix."""
    m, y = R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    w = quiet_walls(R)
    for e in w[:2]:
        for a, b in e.free(0, 2.1, 0.15):
            n = int((b - a) / 1.0)
            for i in range(n):
                s = a + (b - a) * (i + 0.5) / n
                if R.put_box(e.at(s, 0.19), 0.98, 0.36, e.yaw, 2.0):
                    part(R, "metal_white", e.at(s, 0.02), 0, 2.0, 0.98, 0.03, e.yaw)
                    for h in (0.1, 0.55, 1.0, 1.45, 1.9):
                        part(R, "metal_white", e.at(s, 0.19), h, h + 0.02, 0.98, 0.34, e.yaw, "")
                        if h < 1.8:
                            K.goods(R, e.at(s, 0.2), right(e.yaw), fwd(e.yaw), y + h + 0.02, 0.96, 0.26, 0.4, 0)
                    R.B.col.box(*e.at(s, 0.19), y, y + 2.0, 0.98, 0.36, e.yaw, TAG["metal"])
    c = np.array(R.net.centroid.coords[0])
    for s in (-1.7, 1.7):
        R.put("lab_bench", c + (s, 0.0), math.pi / 2 if R.D > 4.5 else 0.0)
        for k in (-0.8, 0.8):
            R.put("stool_lab", c + (s + (0.95 if s > 0 else -0.95), k), 0.0)
    things(R, "fridge", "sink_counter", "whiteboard_wall", "trash_bin", n=1)


def behaviour(R):
    """Behavioural lab: booths with screens round the walls, a table in the middle."""
    n = 0
    for e in quiet_walls(R)[:3]:
        for a, b in e.free(0, 1.5, 0.2):
            k = int((b - a) / 1.5)
            for i in range(k):
                s = a + (b - a) * (i + 0.5) / k
                if R.stand(e, "desk_computer", s):
                    R.put("chair_task", e.at(s, 1.05), e.yaw + math.pi, pad=-0.04)
                    for u in (-0.72, 0.72):
                        part(R, "fabric_grey", e.at(s + u, 0.45), 0.0, 1.45, 0.04, 0.86, e.yaw)
    R.put("table_round", R.net.centroid.coords[0], 0.0)
    things(R, "whiteboard_wall", "cabinet_file", "trash_bin", n=1)


def anatomy(R):
    """Rows of closed steel tables under lamps on arms, basins, charts, skeleton stands left out: everything is put away and covered."""
    m, y = R.mesh, R.y
    for p, i, j in T.cells(R, 2.7, 3.2, 0.9):
        if not R.put_box(p, 0.95, 2.2, 0, 1.05, 0.05):
            continue
        part(R, "metal_brushed", p, 0.1, 0.2, 0.6, 1.5, 0, "")
        part(R, "metal_brushed", p, 0.2, 0.72, 0.28, 0.9, 0, "tb")
        part(R, "metal_brushed", p, 0.72, 0.86, 0.82, 2.05, 0, "")
        g = orect(p[0], p[1], 0.7, 1.9)
        K.prism(R.B, R.key, g, y + 0.86, y + 0.98, "metal_brushed", "metal_brushed", collide=False)
        part(R, "metal_brushed", p, 0.98, 1.05, 0.42, 1.7, 0)
        for a in (-0.3, 0.3):
            for b in (-0.65, 0.65):
                part(R, "plastic_black", (p[0] + a, p[1] + b), 0.0, 0.1, 0.07, 0.1, 0, "tb")
        R.B.col.box(p[0], p[1], y, y + 1.02, 0.84, 2.05, 0, TAG["metal"])
        q = (p[0], p[1] + 0.2)                                       # lamp over the table
        m.tube("metal_white", (q[0] + 0.5, R.s.top, q[1]), (q[0] + 0.5, y + 2.35, q[1]), 0.03, 6)
        m.tube("metal_white", (q[0] + 0.5, y + 2.35, q[1]), (q[0], y + 2.2, q[1]), 0.025, 6)
        K.turned(R.B, R.key, q, y + 2.06, [(0.3, 0.0), (0.29, 0.08), (0.15, 0.14), (0.0, 0.16)], "metal_white", 16)
        m.disc("light_panel", q[0], y + 2.065, q[1], 0.27, 16, False)
        if (i + j) % 2 == 0:
            R.put("stool_lab", (p[0] + 0.85, p[1]), 0.0)
    things(R, "sink_counter", "sink_counter", "shelf_lab", "whiteboard_wall", "screen_tv", "extinguisher", "trash_bin", n=1)


def behrakis_parts(B, V):
    """Lamps of both atriums and a hanging piece of our own in each: a double line of rods that turns round itself."""
    for lo, hi in ((1, 3), (4, 6)):
        top = B.floors[hi]
        y1, y0 = top.y + top.H, B.floors[lo].y
        for x, z in ((41.2, 13.0), (45.6, 10.2), (47.8, 14.2), (44.6, 14.6)):
            m = B.mesh(hi)
            m.cylinder("metal_white", x, z, y1 - 0.12, y1, 0.5, 20)
            m.disc("light_panel", x, y1 - 0.12, z, 0.48, 20, False)
            B.light(x, y1 - 0.2, z, hi, 9.0, 17.0, (1.0, 0.96, 0.9), (0.9, 0.9))
        for lv in range(lo, hi):
            for x, z in ((45.0, 9.0), (49.4, 14.0)):
                B.light(x, B.floors[lv].y + 3.4, z, lv, 4.4, 11.0, (1.0, 0.96, 0.9), (0.6, 0.6), kind=0)
        m, c = B.mesh(lo + 1), (46.9, 12.0)
        n, ya, yb = 46, y0 + 4.3, y1 - 1.2
        last = None
        for i in range(n):
            t = i / (n - 1)
            y, a = ya + (yb - ya) * t, t * 3.6 * math.pi
            r = 0.95 + 0.25 * math.sin(t * math.pi)
            P = [(c[0] + r * math.cos(a + k), y, c[1] + r * math.sin(a + k)) for k in (0, math.pi)]
            m.tube(("int_metal_teal", "metal_white", "int_wall_lime")[i % 3], P[0], P[1], 0.016, 5)
            if last:
                for u, v in zip(last, P):
                    m.tube("metal_brushed", u, v, 0.028, 6)
            last = P
        for s in (-0.5, 0.5):
            m.tube("metal_grey", (c[0] + s, yb, c[1]), (c[0] + s, y1, c[1]), 0.005, 3)


# ================================================================ corrections on finished storeys

def shillman_after(B, fl, L):
    """Rings of colour in the grey carpet under the ring lamps."""
    if fl.level == 1:
        hall_doors(fl, "105", (8.0, 33.8), (0, -1))
        for (x, z), r, mat, h in SH_RINGS:
            c = {"int_metal_orange": "int_carpet_orange", "plastic_blue": "int_carpet_sky", "int_metal_yellow": "int_carpet_mustard"}[mat]
            fl.inlays += [(K.ring(x, z, r - 0.1, r + 0.24, n=36).intersection(SH_LOBBY.buffer(-0.3)), c)]


CP_PAV = shapely.union_all([rect(0.0, 0.0, 15.8, 9.5), rect(0.0, 9.4, 8.8, 16.5), K.disc(8.8, 9.5, 7.0, 72).intersection(rect(8.7, 9.4, 16, 17))]).buffer(0.01, join_style="mitre").buffer(-0.01, join_style="mitre")


def columbus_after(B, fl, L):
    lv = fl.level
    if lv == 1:                                               # oval carpet between doors and desk
        o = shapely.affinity.scale(K.disc(21.6, 4.4, 1.0, 48), 3.1, 2.3)
        fl.inlays += [(o, "int_carpet_burgundy"), (shapely.affinity.scale(o, 1.07, 1.1).difference(o), "int_carpet_charcoal")]
        fl.inlays.append((rect(17.2, 0.4, 22.4, 1.9), "rubber_black"))
    if lv == 6:
        D = hand(B, fl)
        s = put_room(D, CP_PAV, "commons", "Alumni Pavilion", floor="int_carpet_charcoal", ceil=WHITE, ceil_h=0, wall="int_wall_cream", furnish=pavilion, light=dict(kind="panel", step=2.9, k=5.2), group="")
        for q in ((13.75, 14.45), (15.8, 7.6), (6.9, 16.5)):
            fl.door(s, None, q, w=1.8)
        k = put_room(D, (28.1, 11.5, 33.8, 21.4), "kitchen", "Catering Kitchen", door=(31.4, 11.5))
        fl.door(k, None, (28.1, 19.6))
        a, b = fl.at(19.7, 4.0), fl.at(26.8, 4.0)
        if a is not None and b is not None and a is not b:
            fl.door(a, b, (23.6, 5.0), w=1.6)


def renaissance_after(B, fl, L):
    lv = fl.level
    if lv == 1:
        for s in [s for s in fl.spaces if s.name == "Medical Offices"]:
            for o in fl.spaces:
                if o.opts.get("of") is s:
                    o.name, o.furnish, o.floor = "Exam Room", exam, "vct_beige"
    if lv == 6:
        s = next((s for s in fl.spaces if s.name == "Hockey Performance Center"), None)
        if s is not None:
            x0, z0, x1, z1 = s.poly.bounds
            fl.inlays += [(rect(x0 + 0.15, z0 + 0.15, x0 + 3.4, z1 - 0.15), "turf_field"), (rect(x1 - 9.0, z1 - 5.4, x1 - 0.15, z1 - 0.7), "plastic_white")]


def cullinane_fill(lv):
    if lv != 1:
        return pr.offices(lv)
    p = S("study", 12, 2.8, 3.4, name="Study Room", style="glass", furnish=pod, floor="carpet_grey", opts=dict(one_door=True))
    return pr.Fill([pr.COMP, pr.CLASS, pr.SEM], [p], [pr.STO], [pr.COMP, pr.CLASS], 0)


def cullinane_after(B, fl, L):
    if fl.level == 1:
        D = hand(B, fl)
        for a, b, n in ((26.3, 30.0, "109"), (30.0, 34.0, "111")):
            put_room(D, (11.6, a, 16.4, b), "study", "Study Room", n, door=(16.4, (a + b) / 2), glass=True, floor="carpet_grey", furnish=pod)


def forsyth_after(B, fl, L):
    """Clinic in the middle of the ring on level 1: waiting room, examination rooms, a hall of its own, treatment and talks."""
    if fl.level != 1:
        return
    D = hand(B, fl)
    x0, x1 = 10.7, 26.7
    clinic = dict(floor="vct_beige", wall=WHITE)
    w = put_room(D, (x0, 19.6, x1, 26.2), "lounge", "Health and Counseling: Waiting Room", door=[(14.0, 19.6), (24.0, 19.6)], glass=True, floor="int_carpet_taupe", accent=("int_wall_mint", "long"), furnish=waiting)
    D.area((x0, 29.9, x1, 31.8), "corridor", "Clinic Hall", **clinic)
    D.area((17.8, 26.2, 19.6, 30.0), "corridor", "Clinic Hall", **clinic)
    fl.door(w, None, (18.7, 26.2), w=1.1)
    for i, (a, b) in enumerate(((x0, 14.25), (14.25, 17.8), (19.6, 23.15), (23.15, x1))):
        put_room(D, (a, 26.2, b, 29.9), "office", "Exam Room", door=((a + b) / 2, 29.9), furnish=exam, **clinic)
    for i, (a, b, nm, fn) in enumerate(((x0, 14.7, "Counseling Room", quiet_room), (14.7, 18.7, "Treatment Room", exam), (18.7, 22.7, "Treatment Room", exam), (22.7, x1, "Counseling Room", quiet_room))):
        put_room(D, (a, 31.8, b, 37.9), "office", nm, door=((a + b) / 2, 31.8), furnish=fn, **(clinic if fn is exam else dict(floor="int_carpet_sand", wall="int_wall_cream", accent=("int_wall_sky", "long"))))


# ================================================================ the table

KNOWN = {
    "ryder_hall": dict(draw=ryder),
    "behrakis_health_sciences_center": dict(draw=behrakis),
}

# Shillman Hall: classrooms only; the quarter drum behind the glass wall holds the widest of them, the lobby lies at its foot
SH_LOBBY = Polygon([(14.6, 35.9), (27.4, 35.9), (33.1, 30.2), (38.6, 31.6), (34.6, 36.3), (31.0, 39.2), (26.2, 41.6), (21.2, 42.6), (21.2, 45.5), (14.6, 45.5)])
_red = lambda num, w, at, **k: S("classroom", w=w, num=num, at=at, accent=("drywall_red", "long"), furnish=rows, **k)
KNOWN["shillman_hall"] = dict(
    zones={1: [(SH_LOBBY, "lobby", "Shillman Lobby", dict(floor="carpet_grey", ceil="acoustic_tile", ceil_h=3.3, wall=WHITE, furnish=shillman_lobby, light=dict(step=3.6, k=3.4), opts=dict(entry=True)))]},
    must={1: [S("lecture", w=15.0, name="Lecture Hall", num="105", at=(8, 30), accent=("int_wall_teal", "outer")), S("lecture", w=14.0, name="Lecture Hall", num="135", at=(31, 12), accent=("int_wall_mustard", "outer"))],
          2: [_red("210", 10.5, (8, 40)), _red("215", 9.5, (8, 29)), _red("220", 10.5, (30, 18))],
          3: [_red("305", 9.5, (8, 29)), _red("315", 9.0, (15, 29)), _red("320", 10.5, (24, 40)), _red("325", 9.5, (30, 20)), _red("335", 9.5, (30, 8))],
          4: [_red("415", 9.5, (18, 29)), _red("420", 12.5, (24, 40)), _red("425", 9.5, (30, 20))]},
    after=shillman_after)

# Columbus Place (716 Columbus Avenue): lobby and police on level 1, cafe on 2, advancement on 4, alumni centre on 6
_ring = [(8, 36.8), (8, 8.6), (34.9, 8.6), (34.9, 45.8), 1.9]
KNOWN["columbus_place"] = dict(
    lines={6: [[(34.9, 45.8), (34.9, 10.4), (16.9, 10.4), (16.9, 17.6), (8, 17.6), (8, 36.8), 2.2]], None: [_ring]},
    zones={1: [(rect(13.8, 0, 29.9, 9.55), "lobby", "Columbus Place Lobby", dict(floor="int_slate_tile", ceil=WHITE, ceil_h=3.3, wall=WHITE, furnish=cp_lobby, light=False, opts=dict(entry=True)))],
           2: [(rect(19.0, 9.55, 30.0, 21.7), "commons", "Red Line Roast", dict(floor="concrete_polished", ceil=WHITE, ceil_h=3.1, furnish=cp_cafe, light=dict(step=3.0, k=4.6)))],
           4: [(rect(26.4, 9.55, 33.95, 16.4), "lobby", "University Advancement", dict(floor="concrete_polished", ceil=WHITE, ceil_h=3.0, furnish=advancement, light=dict(step=2.8, k=4.6)))],
           6: [(rect(8.7, 9.3, 18.0, 18.7).difference(CP_PAV.buffer(0.02)), "lobby", "Alumni Center Foyer", dict(floor="wood_floor_oak", ceil=WHITE, ceil_h=3.0, furnish=lambda R: things(R, "trophy_case", "kiosk_info", "plant_pot", "plant_pot", "screen_tv", n=1)))]},
    must={1: [S("openoffice", w=6.4, name="University Police", at=(10.6, 3), furnish=police_desk), S("openoffice", w=6.6, name="Dispatch", at=(3.6, 3), furnish=command, floor="int_carpet_charcoal", light=dict(k=2.6, step=3.0)),
              S("openoffice", w=6.4, name="Holding Area", at=(12, 13), furnish=holding, floor="concrete_polished", wall="cmu_painted"), S("classroom", w=8.0, name="Briefing Room", at=(3.5, 14), furnish=lambda R: rows(R, "chair_tablet_grey"), accent=("int_wall_navy", "long")),
              S("restrooms", 44, 6.0, 7.2, at=(3.5, 26))],
          2: [S("openoffice", w=11.6, name="Police Offices", at=(14, 15)), S("lounge", w=6.0, name="Police Break Room", at=(4, 12), furnish=staff_kitchen), S("locker", w=6.0, name="Police Lockers", at=(4, 17)),
              S("office", w=3.6, name="Wellness Room", num="238", at=(4.9, 21.7), furnish=quiet_room, floor="int_carpet_sand", wall="int_wall_cream")],
          6: [S("conference", w=7.8, name="Meeting Room 3", at=(19.7, 4), furnish=conference_big), S("conference", w=6.5, name="Meeting Room 2", at=(26.8, 4), furnish=conference_big),
              S("lounge", w=9.2, name="Alumni Lounge", at=(22.6, 15), furnish=alumni_lounge, floor="int_carpet_charcoal", wall="int_wall_cream", accent=("wood_panel_oak", "long"), light=dict(k=2.6, step=3.0, color=SOFT))]},
    after=columbus_after)

# Renaissance Park (1135 Tremont Street): lobby with a guard, medical offices, the hockey teams on level 6, offices above
KNOWN["renaissance_park"] = dict(
    lines={6: [[(16.2, 4), (16.2, 46), 2.0], [(0, 46), (32.5, 46)], [(3.3, 37.2), (16.2, 37.2), 2.0]],
           None: [[(16.2, 4), (16.2, 46), 2.0], [(0, 46), (32.5, 46)], [(16.2, 28), (32.5, 28)], [(3.3, 37.2), (16.2, 37.2), 2.0]]},
    zones={1: [(rect(0.3, 22.0, 6.25, 38.2), "lobby", "Renaissance Park Lobby", dict(floor=STONE, ceil=WHITE, ceil_h=3.4, furnish=rp_lobby, light=dict(step=2.8, k=5.0), opts=dict(entry=True)))]},
    must={1: [S("openoffice", w=9.0, name="Operations Center", at=(24, 21), furnish=command, floor="int_carpet_charcoal", light=dict(k=2.6, step=3.2)), S("suite", w=13.0, name="Medical Offices", at=(24, 36)),
              S("lounge", w=8.0, name="Medical Waiting Room", at=(24, 12), furnish=waiting, floor="int_carpet_taupe", style="glass")],
          2: [S("classroom", w=9.5, at=(24, 20)), S("classroom", w=9.5, at=(24, 10)), S("lounge", w=8.0, name="Student Lounge", at=(24, 36), furnish=study_lounge(("navy", "grey"), 3.4), style="glass")],
          6: [S("fitness", w=23.0, name="Hockey Performance Center", at=(24, 15), furnish=hockey, floor="rubber_black", ceil="ceiling_exposed", ceil_h=0, light=dict(kind="strip", step=3.0, k=5.4)),
              S("locker", w=6.4, name="Women's Team Room", at=(8, 7), furnish=team_room, floor="rubber_black"), S("locker", w=6.4, name="Men's Team Room", at=(8, 14), furnish=team_room, floor="rubber_black")]},
    after=renaissance_after)

# Egan Research Center: an upper lobby before the amphitheater, board rooms one above the other, the event room 440
_board = lambda num: S("conference", w=8.0, name="Board Room", num=num, at=(20, 8), furnish=boardroom, floor="carpet_grey", accent=("wood_panel_oak", "long"))
KNOWN["egan_research_center"] = dict(
    zones={2: [(rect(0.3, 15.9, 14.0, 22.9), "lobby", "Upper Lobby", dict(floor="int_carpet_navy", ceil=WHITE, ceil_h=3.2, furnish=upper_lobby, light=dict(step=3.0, k=4.6)))]},
    must={2: [_board("206")], 3: [_board("306"), S("classroom", w=11.0, num="340", at=(5, 8))], 4: [S("classroom", w=12.5, name="Event Room", num="440", at=(6, 10), furnish=egan_440, floor="int_carpet_navy", accent=("wood_panel_oak", "outer"))]})

# Cullinane Hall: study rooms round an open hall, desk by the door
_labs_l = [[(20.6, 0), (20.6, 35.4), (0.5, 35.4)]]
KNOWN["cullinane_hall"] = dict(
    lines={1: [[(20.5, 9.0), (20.5, 35.4), 8.2, dict(type="commons", name="Open Study", furnish=open_study)], [(28.6, 35.0), (0.5, 35.4)]], None: _labs_l},
    zones={1: [(shapely.union_all([rect(12.7, 6.6, 24.6, 10.4), rect(16.4, 0, 24.6, 10.4)]), "lobby", "Cullinane Lobby", dict(floor="terrazzo_light", ceil=WHITE, ceil_h=3.0, accent=("int_wall_navy", -math.pi / 2), furnish=cul_desk, light=dict(step=3.0, k=4.8), opts=dict(entry=True)))]},
    must={1: [S("lounge", w=7.0, name="Kitchen", at=(20, 39), furnish=cul_kitchen, style="glass"), S("restroom", w=3.2, name="All-Gender Restroom", num="100T2", at=(12, 39))]},
    fill=cullinane_fill, after=cullinane_after)

# Snell Engineering Center: auditorium in the north-west corner, lounges on every floor
_loop = [(8.4, 9.5), (33.4, 9.5), (33.4, 22.5), (8.4, 22.5), (8.4, 9.5)]
KNOWN["snell_engineering_center"] = dict(
    lines={1: [[(15, 9.5), (33.4, 9.5), (33.4, 22.5), (15, 22.5), (15, 9.5)], [(1.5, 0), (1.5, 1.7), (15, 1.7), (15, 9.5)], [(15, 22.5), (8.4, 22.5)]], None: [_loop]},
    must={1: [S("lecture", w=14.0, name="Auditorium", num="108", at=(7, 10), accent=("wood_panel_oak", "outer")), S("lounge", w=8.5, name="Study Lounge", at=(38, 5), furnish=study_lounge(("navy", "grey", "orange")), style="glass")],
          2: [S("lounge", w=9.0, name="Study Lounge", num="208", at=(20, 5), furnish=study_lounge(("teal", "grey")), style="glass"), S("lounge", w=8.0, name="Study Lounge", num="268", at=(38, 26), furnish=study_lounge(("orange", "grey")), style="glass")],
          3: [S("lounge", w=5.6, name="Study Lounge", at=(38, 5), furnish=study_lounge(("navy", "grey")), style="glass")],
          4: [S("lounge", w=5.6, name="Study Lounge", at=(38, 26), furnish=study_lounge(("teal", "grey")), style="glass"), S("office", w=3.2, name="Wellness Room", num="477", at=(20, 27), furnish=quiet_room, floor="int_carpet_sand", wall="int_wall_cream"),
              S("suite", w=14.0, name="Office of the Dean", at=(20, 5))]},
    after=lambda B, fl, L: hall_doors(fl, "108", (7.0, 2.95), (0, 1)) if fl.level == 1 else None)

# Forsyth Building: the clinic of the university, workshop of the graduating engineers
KNOWN["forsyth_building"] = dict(
    must={1: [S("makerspace", w=11.4, name="Capstone Design Lab", at=(37, 24), furnish=capstone, style="glass", ceil="ceiling_exposed", ceil_h=0, light=dict(kind="strip", step=2.8, k=5.4), floor="concrete_polished")],
          2: [S("restroom", w=3.2, name="All-Gender Restroom", num="200T2", at=(5, 26))]},
    after=forsyth_after)

# Stearns Center: career design on level 1, a lounge with kitchen on 2
_wc = lambda num: S("restroom", w=3.2, name="All-Gender Restroom", num=num, at=(3.0, 15.6))
_talk = lambda z: S("conference", w=3.1, name="Interview Room", at=(13, z), style="glass", furnish=pod, opts=dict(one_door=True))
KNOWN["stearns_center"] = dict(
    zones={1: [(rect(9.55, 20.4, 17.9, 27.4), "lobby", "Stearns Lobby", dict(floor="wood_floor_maple", ceil=WHITE, ceil_h=2.9, furnish=career_desk, light=dict(step=2.8, k=4.8), opts=dict(entry=True)))]},
    must={1: [_wc("106"), _talk(6.5), _talk(9.6), _talk(12.7), _talk(15.8)], 2: [_wc("206"), S("lounge", w=11.0, name="Stearns Lounge", at=(13, 20), furnish=stearns_lounge, floor="wood_floor_maple")]})

# Latinx Student Cultural Center: a house with living room, study room, kitchen
KNOWN["latinx_center"] = dict(
    palette=dict(wall_hall="int_wall_cream", floor_hall="wood_floor_oak", floor_lobby="wood_floor_oak"),
    zones={1: [(rect(0.3, 0.2, 9.2, 8.1), "lounge", "Living Room", dict(floor="wood_floor_oak", wall="int_wall_cream", accent=("int_wall_coral", math.pi), ceil=WHITE, furnish=casa, light=dict(step=2.8, k=4.6, color=SOFT))),
               (rect(4.05, 9.9, 9.2, 21.2), "lounge", "Kitchen", dict(floor="vct_beige", wall="int_wall_cream", ceil=WHITE, furnish=cocina, light=dict(step=2.8, k=4.6, color=SOFT), opts=dict(entry=True)))]},
    must={2: [S("study", w=4.4, name="Study Room", at=(2.6, 4), wall="int_wall_cream", accent=("int_wall_coral", "long"), floor="wood_floor_oak"), S("lounge", w=3.6, name="Kitchen", num="202", at=(6.3, 13), furnish=cocina, wall="int_wall_cream", floor="vct_beige")]})

# Dana Research Center: physics and the centre for the teaching of science; where they lie in the building is not known
KNOWN["dana_research_center"] = dict(
    must={1: [S("openoffice", w=9.0, name="Center for STEM Education", at=(22, 3), style="glass", accent=("int_wall_teal", "long")), S("lab", w=9.0, name="Physics Teaching Lab", at=(24, 14))],
          2: [S("suite", w=13.0, name="Physics Department", at=(22, 3))]})


# Restrooms: the common scheme has none, so every storey gets them here, one above the other. Where they lie is only known for the numbered ones.
_wcs = lambda x, z: S("restrooms", 44, 6.0, 7.2, at=(x, z))
_one = lambda x, z: S("restroom", w=3.2, name="All-Gender Restroom", at=(x, z))
for _id, _levels, _room in (("shillman_hall", (1, 2, 3, 4), _wcs(40.5, 16)), ("columbus_place", (2, 3, 4, 5, 6), _wcs(3.5, 26)), ("renaissance_park", (1, 2, 3, 4, 5, 6, 9), _wcs(10, 41.5)),
                            ("egan_research_center", (1, 2, 3, 4), _wcs(36, 20)), ("snell_engineering_center", (1,), _wcs(24, 12.5)), ("snell_engineering_center", (2, 3, 4), _wcs(14, 12.5)),
                            ("dana_research_center", (1, 2, 3, 4, 5), _wcs(16.5, 11.5)), ("forsyth_building", (1,), _wcs(5, 26)), ("cullinane_hall", (2,), _one(12, 39.5)), ("stearns_center", (3, 4, 5), _one(3.0, 15.6))):
    _m = KNOWN[_id].setdefault("must", {})
    for _lv in _levels:
        _m[_lv] = list(_m.get(_lv) or []) + [_room]
