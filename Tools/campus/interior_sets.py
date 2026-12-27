"""Furniture for parts of open spaces. Every function takes a Room (usually a part of one, see Room.sub) and fills it."""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import interior_furnish as F
import interior_kit as K
import interior_props as props
from interior_geom import TAG, fwd, polygons, right, yaw_of

COLORS = F.COLORS


def cells(R, pu, pv, margin=0.3, stagger=False):
    """Centres of a regular grid over the room, with row and column."""
    nu, nv = max(1, int((R.W - 2 * margin) / pu + 0.2)), max(1, int((R.D - 2 * margin) / pv + 0.2))
    for j in range(nv):
        for i in range(nu):
            o = 0.25 * (1 if j % 2 else -1) if stagger and nu > 1 else 0.0
            yield R.uv(R.u0 + margin + (R.W - 2 * margin) * (i + 0.5 + o) / nu, R.v0 + margin + (R.D - 2 * margin) * (j + 0.5) / nv), i, j


def tables(R, table="table_study", chair="chair_cafe_wood", per=2, pu=2.6, pv=2.7, sides="fb", skip=0.05, margin=0.3, quarter=False):
    """Tables with chairs in straight rows; the long side runs along the room's axis."""
    a = math.atan2(R.d[1], R.d[0]) + (math.pi / 2 if quarter else 0)
    w, d, _ = props.size(props.pick(table))
    ch = chair if isinstance(chair, (tuple, list)) else (chair,)
    for p, i, j in cells(R, pu, pv, margin):
        if R.rnd.random() < skip:
            continue
        if R.put(table, p, a, pad=0.03):
            F.chairs_at(R, ch[(i + j) % len(ch)], p, a, w, d, sides, per)


def rounds(R, table="table_round", chair="chair_cafe", n=4, pitch=2.45, margin=0.2, skip=0.05):
    ch = chair if isinstance(chair, (tuple, list)) else (chair,)
    for p, i, j in cells(R, pitch, pitch * 0.96, margin, True):
        if R.rnd.random() >= skip:
            F.round_table(R, p, table, ch[(i + 2 * j) % len(ch)], n)


def soft(R, colors=COLORS, pu=4.3, pv=3.7, margin=0.2, tables_=("table_cafe", "table_cafe_wood")):
    """Groups of a sofa, two armchairs and a small table, facing each other row by row."""
    a = yaw_of(R.n)
    for p, i, j in cells(R, pu, pv, margin):
        c, c2 = R.rnd.choice(colors), R.rnd.choice(colors)
        yaw = a + (math.pi if (i + j) % 2 else 0)
        f, r = fwd(yaw), right(yaw)
        q = p - f * 0.95
        if R.put(f"sofa_{c}", q, yaw):
            R.put(R.rnd.choice(tables_), q + f * 1.08, yaw + 0.1)
            for sg in (-1, 1):
                R.put(f"armchair_{c2}", q + f * 1.75 + r * sg * 0.8, yaw + math.pi + sg * 0.25 + R.rnd.uniform(-0.1, 0.1))


def armchairs(R, colors=COLORS, pitch=2.6, margin=0.2):
    """Pairs of armchairs with a side table, turned towards each other."""
    for p, i, j in cells(R, pitch, pitch * 0.9, margin, True):
        a = R.rnd.uniform(-0.4, 0.4) + yaw_of(R.n)
        c = colors[(i + j) % len(colors)]
        r = right(a)
        for sg in (-1, 1):
            R.put(f"armchair_{c}", p + r * sg * 0.82, a + sg * -0.45)
        R.put("table_cafe", p + fwd(a) * 0.55, a, pad=-0.1)


def poufs(R, n=6, mats=("fabric_red", "fabric_navy", "drywall_yellow", "fabric_grey")):
    """Round upholstered stools."""
    for _ in range(n):
        for _ in range(12):
            p = R.uv(R.rnd.uniform(R.u0 + 0.4, R.u1 - 0.4), R.rnd.uniform(R.v0 + 0.4, R.v1 - 0.4))
            if R.put_box(p, 0.72, 0.72, 0, 0.44, 0.05):
                K.prism(R.B, R.key, K.disc(p[0], p[1], 0.36, 14), R.y + 0.03, R.y + 0.44, R.rnd.choice(mats), collide=False)
                R.B.col.box(p[0], p[1], R.y, R.y + 0.44, 0.62, 0.62, 0, TAG["fabric"])
                break


def pcs(R, pitch=1.45, row=3.1, margin=0.4, chair=("chair_task", "chair_task", "chair_task_orange")):
    """Computer desks back to back in rows."""
    a = math.atan2(R.d[1], R.d[0])
    for p, i, j in cells(R, pitch, row, margin):
        for sg in (-1, 1):
            q = p + R.n * sg * 0.39
            if R.put("desk_computer", q, a + (math.pi if sg < 0 else 0) + math.pi):
                R.put(R.rnd.choice(chair), q + R.n * sg * 0.7, a + (0 if sg > 0 else math.pi) + R.rnd.uniform(-0.4, 0.4), pad=-0.04)


def carrels(R, pitch=1.3, row=2.5, margin=0.4):
    """Study desks back to back with felt screens between them."""
    a = math.atan2(R.d[1], R.d[0])
    m, y = R.mesh, R.y
    for p, i, j in cells(R, pitch, row, margin):
        if not R.put_box(p, 1.24, 1.3, a, 1.25):
            continue
        r, f = right(a), fwd(a)
        for w, d, o, h in ((1.24, 0.04, 0, 1.3), (0.04, 1.3, -0.62, 1.3), (0.04, 1.3, 0.62, 1.3)):
            k = p + r * o
            m.box("fabric_navy", k[0], k[1], y + 0.05, y + h, w, d, a, "b")
        for sg in (-1, 1):
            k = p + f * sg * 0.34
            m.box("wood_oak", k[0], k[1], y + 0.71, y + 0.74, 1.2, 0.62, a)
            R.put("chair_cafe_wood" if (i + j) % 3 else "chair_task", p + f * sg * 0.92, a + (math.pi if sg > 0 else 0) + R.rnd.uniform(-0.3, 0.3), pad=-0.04)
        R.B.col.box(p[0], p[1], y, y + 0.74, 1.24, 1.3, a, TAG["wood"])
        R.B.col.box(p[0], p[1], y, y + 1.3, 1.24, 0.05, a, TAG["fabric"])


def ranges(R, pitch=1.86, end=1.2, cross=11, shelf="shelf_books"):
    """Book stacks: ranges along the axis, aisles of about 1.2 m, cross aisles."""
    w, d, _ = props.size(shelf)
    m, k = int((R.D - 0.2) / pitch), int((R.W - 2 * end) / w)
    yaw = yaw_of(R.n)
    for i in range(m):
        v = R.v0 + (R.D - m * pitch) / 2 + (i + 0.5) * pitch
        for j in range(k):
            if cross and k > cross and j % cross in (cross // 2, cross // 2 + 1):
                continue
            R.put(shelf, R.uv(R.u0 + (R.W - k * w) / 2 + (j + 0.5) * w, v), yaw)


def bar(R, line=None, stool="stool_bar", top="wood_oak", back=True, depth=0.46, step=0.72, side=1):
    """High counter with stools, along `line` or along the middle of the area. side: on which side of the line the stools stand (0 both)."""
    if line is None:
        c = R.uv((R.u0 + R.u1) / 2, (R.v0 + R.v1) / 2)
        line = [c - R.d * (R.W / 2 - 0.4), c + R.d * (R.W / 2 - 0.4)]
    p, q = (np.asarray(x, float) for x in line)
    L = float(np.hypot(*(q - p)))
    if L < 1.0:
        return
    d = (q - p) / L
    n, a, c = np.array([-d[1], d[0]]), math.atan2(d[1], d[0]), (p + q) / 2
    if not R.put_box(c, L, depth, a, 1.06):
        return
    m, y = R.mesh, R.y
    m.box(top, c[0], c[1], y + 1.01, y + 1.06, L, depth, a)
    k = max(1, round(L / 1.8))
    for i in range(k + 1):
        b = p + d * (0.06 + (L - 0.12) * i / k)
        m.box("metal_black", b[0], b[1], y, y + 1.01, 0.05, depth * 0.8, a, "tb")
    R.B.col.box(c[0], c[1], y, y + 1.06, L, depth, a, TAG["wood"])
    for i in range(int(L / step)):
        for sg in ((1,) if side > 0 else (-1,) if side < 0 else (1, -1)):
            if R.rnd.random() < 0.88:
                turn = R.rnd.uniform(-0.12, 0.12)                    # a stool that stands askew would touch the counter and be left out
                R.put(stool, p + d * (L / 2 + (i - (int(L / step) - 1) / 2) * step) + n * sg * (depth / 2 + 0.25), a + turn + (math.pi if sg > 0 else 0), pad=-0.03)


def window_bar(R, min_len=2.5, off=0.27, **kw):
    """High counter along every facade stretch of the area."""
    for e in R.E:
        if e.kind == "outer" and e.L > min_len:
            for a, b in e.free(0, 1.06, 0.25, low=True):
                if b - a > 1.6:
                    bar(R, (e.at(b, off), e.at(a, off)), side=-1, **kw)


def lockers(R, a=None, n=99, every=3):
    """Bank of lockers along the longest wall of the area; every third one can be searched."""
    for e in sorted(R.walls(1.0), key=lambda e: -e.L)[:a or 1]:
        for x, y in e.free(0, 1.85, 0.08):
            k = min(int((y - x) / 0.39), n)
            for i in range(k):
                s = (x + y) / 2 + (i - (k - 1) / 2) * 0.39
                R.container(2, e, s) if i % every == 1 else R.stand(e, "locker_closed", s, 0.03)


def things(R, *names, n=1, **kw):
    """Single props along the walls."""
    for k in names:
        R.on_wall(k, n=n, **kw)


def have(*names):
    """The first of the names whose model exists."""
    return next((n for n in names if props.exists(props.pick(n))), None)


def line_up(R, names, p, q, n, yaw, turn=None, **kw):
    """n props of the given kinds (used in turn) from p to q. yaw: direction they face, in degrees, or a function(point) -> radians."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    names = [names] if isinstance(names, str) else names
    done = 0
    for i in range(n):
        c = p + (q - p) * ((i + 0.5) / n)
        k = names[i % len(names)]
        k = have(*k) if isinstance(k, tuple) else have(k)
        if k:
            done += bool(R.put(k, c, yaw(c) if callable(yaw) else math.radians(yaw), **kw))
    return done


def props_at(R, *items, check=True):
    """(name, x, z, yaw in degrees) in plan coordinates."""
    for name, x, z, a in items:
        R.put(name, (x, z), math.radians(a), check=check)


def built(R, fn):
    """Anything drawn by a function that takes the room."""
    fn(R)


def many(R, *fs):
    for f in fs:
        f(R)
