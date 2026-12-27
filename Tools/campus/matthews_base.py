"""Measures, plan geometry and drawing helpers of Matthews Arena, see matthews.py.

Section of a long side, distances from the inner face of the boards: walkway at ice level to 1.35, eight rows of seats 0.92
deep to 8.71, walkway to the wall. The concourse lies below the last rows, at ice level. The balcony starts at 3.0.
"""
import json
import math
import os
import random
from types import SimpleNamespace

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union

import interior_kit as kit
import interior_text as text
import matthews_plan as M
from interior_builder import Builder
from interior_geom import TAG, Frame, Mesh, polygons, rect, triangulate
from matthews_plan import BALCONY, EAVE, F0, L, RIDGE, TOP

ICE = 16                                            # surface tag
CONC, BRICK, METAL, WOOD, GLASS, TILE, PLASTIC = (TAG[k] for k in ("concrete", "brick", "metal", "wood", "glass", "tile", "plastic"))
PI = math.pi

# ---------------------------------------------------------------- the ice sheet, 200 x 90 ft
A, W, R0 = 30.48, 13.715, 8.53                      # half length, half width, corner radius
CX, CZ = A - R0, W - R0
YI = F0 + 0.02                                      # surface of the ice
X1, Z1 = 40.8, 23.6                                 # inner faces of the hall
STEP = 18                                           # chords per rounded corner

# seats: distance of the front edge and height of every row
TREAD = 0.92
LOW0, LOWR, LOWN = 1.35, 0.38, 8
low_d = lambda k: LOW0 + TREAD * k
low_y = lambda k: L - 1.90 + LOWR * k               # row 5 is level with the lobby, row 8 is the walkway
BF = BALCONY - 2.64                                 # floor of the first balcony row
EDGE, BAL0, BALR, BALN = 3.0, 3.25, 0.44, 6
bal_d = lambda j: BAL0 + TREAD * j
bal_y = lambda j: BF + BALR * j                     # row 6 is level with the walkway
soffit = lambda d: BF - 0.60 + np.clip(np.asarray(d, float) - BAL0, 0, TREAD * BALN) * BALR / TREAD
CONCOURSE = low_d(5)                                # inner wall of the concourse
AISLE = 1.15

FRAMES = [-28.5, -17.1, -5.7, 5.7, 17.1, 28.5]      # roof trusses
SLOPE = (RIDGE - EAVE) / 24.05
under = lambda z: EAVE - 0.35 + (24.05 - abs(z)) * SLOPE          # roof boards seen from below
VOM = (-14.0, 0.0, 14.0)                            # openings from the concourse, on both long sides
PORTAL = (-8.0, 8.0)                                # ways in from the lobby
TUNNEL = (-6.8, -3.0)                               # way to the locker rooms and the resurfacer
BENCH, BOX = 12.6, 5.3                              # half length of the team benches and of the penalty boxes
TOWER = 5.1


# ---------------------------------------------------------------- plan geometry

def ring(d):
    """Outline of the ice sheet moved outwards by d."""
    p = []
    for sx, sz, a in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for t in np.radians(np.linspace(a, a + 90, STEP + 1)):
            p.append((sx * CX + (R0 + d) * math.cos(t), sz * CZ + (R0 + d) * math.sin(t)))
    return Polygon(p)


def dist(p):
    """Distance from the boards of plan points, positive outside."""
    p = np.asarray(p, float)
    qx, qz = np.abs(p[..., 0]) - CX, np.abs(p[..., 1]) - CZ
    return np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - R0


def outward(p):
    """Unit vectors that point away from the ice."""
    p = np.asarray(p, float)
    qx, qz = np.maximum(np.abs(p[..., 0]) - CX, 0), np.maximum(np.abs(p[..., 1]) - CZ, 0)
    n = np.stack([qx * np.sign(p[..., 0]), qz * np.sign(p[..., 1])], -1)
    return n / np.maximum(np.hypot(n[..., 0], n[..., 1]), 1e-9)[..., None]


def is_floor(y):
    return min(abs(y - v) for v in (0.0, F0, L, TOP, BALCONY)) < 1e-3


def disc(cx, cz, r, n=48):
    return Polygon([(cx + r * math.cos(a), cz + r * math.sin(a)) for a in np.linspace(0, 2 * PI, n + 1)[:-1]])


HALL = rect(-X1, -Z1, X1, Z1)
TOWERS = {(sx, sz): rect(sx * X1, sz * Z1, sx * (X1 - TOWER), sz * (Z1 - TOWER)) for sx in (-1, 1) for sz in (-1, 1)}
CORNERS = unary_union(list(TOWERS.values()))
BENCH_ZONE, BOX_ZONE = rect(-BENCH - 0.12, -W - 9, BENCH + 0.12, -W), rect(-BOX - 0.12, W, BOX + 0.12, W + 9)
ZONES = unary_union([BENCH_ZONE, BOX_ZONE])
VOMS = [rect(x - 1.1, s * (W + LOW0 - 0.02), x + 1.1, s * (W + CONCOURSE)) for x in VOM for s in (-1, 1)]
TUNNEL_CUT = rect(-X1, TUNNEL[0] - 0.2, -A, TUNNEL[1] + 0.2)
PORTAL_CUT = unary_union([rect(CX, z - 1.35, X1, z + 1.35) for z in PORTAL])


def aisles(balcony):
    """Strips through the seats."""
    h, out = AISLE / 2, []
    for x in (-19.5, -7.0, 7.0, 19.5) if not balcony else (-20.4, -13.6, -6.8, 0.0, 6.8, 13.6, 20.4):
        for s in (-1, 1):
            out.append(rect(x - h, s * W, x + h, s * Z1))
    for sx in (-1, 1):
        for sz in (-1, 1):
            for a in (20, 55) if not balcony else (27, 58):                          # degrees from the long side towards the end
                t = math.radians(a)
                f, r = np.array([math.sin(t) * sx, math.cos(t) * sz]), np.array([math.cos(t) * sz, -math.sin(t) * sx])
                c = np.array([sx * CX, sz * CZ])
                out.append(Polygon([c + f * R0 + r * h, c + f * 21 + r * h, c + f * 21 - r * h, c + f * R0 - r * h]))
    if balcony:
        return out + [rect(s * A, z - h, s * X1, z + h) for s in (-1, 1) for z in (-3.4, 3.4)]
    return out + [rect(A, z - h, X1, z + h) for z in (0.0, *PORTAL)] + [rect(-A, 4.6 - h, -X1, 4.6 + h)]


def along(p):
    """Position round the ring for sorting, 0 to 8, whole numbers at the ends of the straights and corners."""
    x, z = p
    if abs(x) <= CX:
        return 2 + (CX - x) / (2 * CX) if z > 0 else 6 + (x + CX) / (2 * CX)
    if abs(z) <= CZ:
        return (z / (2 * CZ) if z >= 0 else 8 + z / (2 * CZ)) if x > 0 else 4 + (CZ - z) / (2 * CZ)
    a = math.degrees(math.atan2(abs(z) - CZ, abs(x) - CX)) / 90                       # 0 at the end, 1 at the long side
    return {(True, True): 0.5 + a, (False, True): 4 - a, (False, False): 5 + a, (True, False): 7.5 - a / 2}[(x > 0, z > 0)]


# ---------------------------------------------------------------- upright polygons: s to the right for somebody who looks at them, y up

def rt(n):
    return np.array([n[1], -n[0]], float)


def vpoly(m, mat, g, p, n, d=0.0):
    """Flat polygon g (s, y) on the upright plane through p that faces n."""
    t = triangulate(g)
    if not len(t):
        return
    u, inv = np.unique(np.round(t.reshape(-1, 2), 4), axis=0, return_inverse=True)
    r = rt(n)
    pos = np.stack([p[0] + r[0] * u[:, 0] + n[0] * d, u[:, 1], p[1] + r[1] * u[:, 0] + n[1] * d], 1)
    nr = np.tile((float(n[0]), 0.0, float(n[1])), (len(u), 1))
    m.tris(mat, pos, nr, np.stack([u[:, 0], -u[:, 1]], 1), m._wind(pos, nr, inv.reshape(-1, 3)))


def vrim(m, mat, pts, p, n, d0, d1, centre=None, out=True, smooth=40.0):
    """Band of depth d0..d1 along a line (s, y) of such a plane. It faces away from `centre`, or towards it with out=False. Without
    a centre the line runs with the solid on its left."""
    c = np.asarray(pts, float)
    e = np.diff(c, axis=0)
    k = np.hypot(*e.T)
    c = np.concatenate([c[:1], c[1:][k > 1e-5]])
    e, k = e[k > 1e-5], k[k > 1e-5]
    if not len(e):
        return
    q = np.stack([e[:, 1], -e[:, 0]], 1) / k[:, None]
    if centre is not None:
        f = np.einsum("ij,ij->i", q, (c[:-1] + c[1:]) / 2 - np.asarray(centre, float))
        q = np.where(((f < 0) == out)[:, None], -q, q)
    a, b = q.copy(), q.copy()
    for i in range(len(q) - 1):
        if q[i] @ q[i + 1] > math.cos(math.radians(smooth)):
            v = q[i] + q[i + 1]
            b[i] = a[i + 1] = v / np.hypot(*v)
    r = rt(n)
    P = lambda s, d: np.stack([p[0] + r[0] * s[:, 0] + n[0] * d, s[:, 1], p[1] + r[1] * s[:, 0] + n[1] * d], 1)
    N = lambda v: np.stack([r[0] * v[:, 0], v[:, 1], r[1] * v[:, 0]], 1)
    u = np.concatenate([[0], np.cumsum(k)])
    h = len(q)
    pos = np.concatenate([P(c[:-1], d0), P(c[1:], d0), P(c[1:], d1), P(c[:-1], d1)])
    nr = np.concatenate([N(a), N(b), N(b), N(a)])
    uv = np.concatenate([np.stack([x, np.full(h, d)], 1) for x, d in ((u[:-1], d0), (u[1:], d0), (u[1:], d1), (u[:-1], d1))])
    i = np.arange(h)
    m.tris(mat, pos, nr, uv, m._wind(pos, nr, np.concatenate([np.stack([i, i + h, i + 2 * h], 1), np.stack([i, i + 2 * h, i + 3 * h], 1)])))


def vsolid(m, mat, g, p, n, d0, d1, back=False):
    """Such a polygon with thickness: front at d1, sides down to d0."""
    for q in polygons(g):
        q = shapely.orient_polygons(q)
        vpoly(m, mat, q, p, n, d1)
        if back:
            vpoly(m, mat, affinity.scale(q, -1, 1, origin=(0, 0)), p, (-n[0], -n[1]), -d0)
        for r in (q.exterior, *q.interiors):
            vrim(m, mat, list(r.coords), p, n, d0, d1)


def arch(c, y0, spring, r, n=20):
    """Opening with a round top."""
    return Polygon([(c - r, y0), (c + r, y0)] + [(c + r * math.cos(a), spring + r * math.sin(a)) for a in np.linspace(0, PI, n + 1)])


def arc(c, y, r, n=20, a0=0.0, a1=180.0):
    return [(c + r * math.cos(a), y + r * math.sin(a)) for a in np.radians(np.linspace(a0, a1, n + 1))]


# ---------------------------------------------------------------- lettering

_glyphs = None


def lettering(s, h, space=0.0):
    """(polygon, width) of a line of plain capitals; base line y = 0, starts at s = 0."""
    global _glyphs
    if _glyphs is None:
        _glyphs = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "glyphs.json")))
    x, out = 0.0, []
    for c in s:
        g = _glyphs.get(c) or _glyphs[" "]
        if g["t"]:
            v = np.array(g["v"]) * h + (x, 0)
            out.append(unary_union([Polygon(v[t]).buffer(2e-5) for t in g["t"]]))
        x += (g["w"] + space) * h
    return (shapely.simplify(unary_union(out), 0.004 * h) if out else Polygon()), x - space * h


def serif(s, h, slant=0.24):
    """The same in slanted roman capitals of our own drawing, for the name above the entrance."""
    thick, thin, foot = 0.155, 0.06, 0.05
    bar = lambda a, b, w: LineString([a, b]).buffer(w / 2, cap_style="flat")
    base = lambda x, y, w: rect(x - w / 2, y, x + w / 2, y + foot)

    def bow(c, r, a0, a1, w0, w1, sy=1.0):
        t = np.radians(np.linspace(a0, a1, 13))
        w = np.interp(np.abs(np.cos(t)), [0, 1], [w0, w1])
        o = [(c[0] + (r + k / 2) * math.cos(a), c[1] + (r + k / 2) * sy * math.sin(a)) for a, k in zip(t, w)]
        i = [(c[0] + (r - k / 2) * math.cos(a), c[1] + (r - k / 2) * sy * math.sin(a)) for a, k in zip(t, w)]
        return Polygon(o + i[::-1]).buffer(0)
    draw = {
        "M": (1.06, [bar((.17, 0), (.17, 1), thin), bar((.17, 1), (.53, .04), thick), bar((.53, .04), (.88, 1), thin), bar((.88, 0), (.88, 1), thick), base(.17, 0, .28), base(.88, 0, .34), base(.12, .95, .22), base(.94, .95, .22)]),
        "A": (0.92, [bar((.12, 0), (.45, 1), thin), bar((.45, 1), (.80, 0), thick), bar((.24, .34), (.68, .34), thin), base(.12, 0, .28), base(.80, 0, .32)]),
        "T": (0.82, [bar((.41, 0), (.41, 1), thick), rect(.05, .94, .77, 1), base(.41, 0, .36), rect(.05, .76, .10, 1), rect(.72, .76, .77, 1)]),
        "H": (1.00, [bar((.22, 0), (.22, 1), thick), bar((.78, 0), (.78, 1), thick), bar((.22, .52), (.78, .52), thin), *[base(x, y, .36) for x in (.22, .78) for y in (0, .95)]]),
        "E": (0.80, [bar((.22, 0), (.22, 1), thick), rect(.08, 0, .70, .055), rect(.08, .945, .68, 1), bar((.22, .52), (.55, .52), thin), rect(.65, 0, .70, .24), rect(.63, .78, .68, 1), rect(.52, .40, .57, .64)]),
        "W": (1.22, [bar((.16, 1), (.42, 0), thick), bar((.42, 0), (.62, .92), thin), bar((.60, 1), (.86, 0), thick), bar((.86, 0), (1.08, 1), thin), base(.14, .95, .30), base(.60, .95, .28), base(1.08, .95, .24)]),
        "R": (0.92, [bar((.22, 0), (.22, 1), thick), base(.22, 0, .36), rect(.08, .945, .46, 1), rect(.22, .455, .48, .51), bow((.45, .7275), .215, -90, 90, thin, thick, 1.12), bar((.44, .48), (.80, .02), thick), base(.84, 0, .20)]),
        "N": (0.98, [bar((.18, 0), (.18, 1), thin), bar((.18, 1), (.80, 0), thick), bar((.80, 0), (.80, 1), thin), base(.18, 0, .28), base(.12, .95, .24), base(.80, .95, .28)]),
        "S": (0.70, [bow((.35, .735), .205, 20, 270, thin, thick, 1.12), bow((.35, .262), .215, -160, 90, thin, thick, 1.12), rect(.52, .70, .565, .97), rect(.115, .03, .16, .30)]),
    }
    x, out = 0.0, []
    for c in s:
        w, parts = draw.get(c, (0.5, []))
        if parts:
            g = unary_union([q.buffer(1e-4) for q in parts])
            out.append(shapely.transform(g, lambda v, x=x: np.stack([(v[:, 0] + slant * v[:, 1] + x) * h, v[:, 1] * h], 1)))
        x += w + 0.16
    return unary_union(out), (x - 0.16) * h


class Outside:
    """One part of the exterior: `base` is drawn near and half far, `near` only near, `mid` only half far, `shut` closes the doorways
    when the inside is not drawn, `far` stands for everything from far away."""

    def __init__(self):
        self.base, self.near, self.mid, self.shut, self.far = Mesh(), Mesh(), Mesh(), Mesh(), Mesh()


# ---------------------------------------------------------------- drawing

class Base:
    """Drawing helpers on top of the interior kit."""

    def __init__(self):
        stub = SimpleNamespace(id=M.ID, footprint=M.footprint(), cores=[], wall=M.WALL, floors=[], openings=[], doors=[])
        self.B = B = Builder(stub, palette=dict(rail_metal="bld_arena_red", rail="rails", light=(1.0, 0.96, 0.90)), angle=M.THETA)
        B.frame = Frame(*M.ORIGIN, M.THETA)
        B.default_draw = 60.0
        self.C, self.rnd = B.col, random.Random(238)
        self.ext = {k: Outside() for k in ("hall", "front", "annex")}
        self.keep, self.blocks = [], []                    # polygons that seats avoid; (number, middle) of the seating blocks
        self.none = Mesh()

    # -- small helpers -------------------------------------------------------------------------------------------------
    def m(self, key, name=None, draw=None, floor=None):
        return self.B.section(key, name, floor, draw)

    def flat(self, m, mat, g, y, up=True, tag=None):
        m.flat(mat, g, y, up)
        if tag is not None:
            self.C.flat(g, y, tag)

    def lift(self, m, mat, g, f, up=True, tag=None):
        """Sloping surface over the plan polygon g; f is its height as a function of the distance to the boards."""
        t = triangulate(g)
        if not len(t):
            return
        u, inv = np.unique(np.round(t.reshape(-1, 2), 4), axis=0, return_inverse=True)
        d = dist(u)
        y, o = f(d), outward(u)
        c = d.mean()
        k = float(f(c + 0.01) - f(c - 0.01)) / 0.02
        n = np.stack([-k * o[:, 0], np.ones(len(u)), -k * o[:, 1]], 1)
        n *= (1 if up else -1) / np.linalg.norm(n, axis=1)[:, None]
        pos = np.stack([u[:, 0], y, u[:, 1]], 1)
        i = m._wind(pos, n, inv.reshape(-1, 3))
        m.tris(mat, pos, n, u, i)
        if tag is not None:
            for a, b, c in pos[i]:
                self.C.tri(a, b, c, tag)

    def riser(self, m, mat, d, y0, y1, cut=None, clip=None, inward=True, tag=CONC):
        """Upright band along the ring at distance d."""
        ln = LineString(list(ring(d).exterior.coords)).intersection(HALL)
        if cut is not None:
            ln = ln.difference(cut)
        if clip is not None:
            ln = ln.intersection(clip)
        for s in getattr(ln, "geoms", [ln]):
            if s.is_empty or s.geom_type != "LineString":
                continue
            c = np.array(s.coords)
            for a, b in zip(c, c[1:]):
                r = b - a
                if np.hypot(*r) < 1e-3:
                    continue
                o = outward((a + b) / 2)
                if (-r[1] * o[0] + r[0] * o[1] > 0) == inward:
                    a, b = b, a
                m.vrect(mat, a, b, y0, y1, 0.0)
                if tag is not None:
                    self.C.quad((a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1]), tag)

    def wall(self, p, q, y0, y1, t, mo, mi, holes=(), ko=None, ki=None, kr=None, reveal=None, tag=CONC, col=True):
        """Wall from p to q, left to right for somebody outside; the face runs through p and q. holes: (s0, s1, y0, y1)."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        w = float(np.hypot(*(q - p)))
        r = (q - p) / w
        o = np.array([r[1], -r[0]]) * t
        holes = sorted((max(a, 0), min(b, w), max(c, y0), min(d, y1)) for a, b, c, d in holes)
        if mo:
            ko.face(mo, p, q, y0, y1, holes, 0.0)
        if mi:
            ki.face(mi, q + o, p + o, y0, y1, [(w - b, w - a, c, d) for a, b, c, d in holes], 0.0)
        k, rv = kr or ki or ko or self.none, reveal or mi or mo or "bld_arena_white"
        for a, b, c, d in holes:
            pa, pb = p + r * a, p + r * b
            if a > 1e-3:
                k.vrect(rv, pa, pa + o, c, d, 0.0)
            if b < w - 1e-3:
                k.vrect(rv, pb + o, pb, c, d, 0.0)
            g = Polygon([pa, pb, pb + o, pa + o])
            if d < y1 - 1e-3:
                k.flat(rv, g, d, False)
            if c > y0 + 1e-3 and not is_floor(c):                                    # thresholds belong to the floors
                k.flat(rv, g, c, True)
        if col:
            s = sorted({0.0, w, *[h[0] for h in holes], *[h[1] for h in holes]})
            for a, b in zip(s, s[1:]):
                if b - a < 1e-3:
                    continue
                ys = [y0]
                for h in sorted((h for h in holes if h[0] < (a + b) / 2 < h[1]), key=lambda h: h[2]):
                    ys += [h[2], h[3]]
                ys.append(y1)
                for c, d in zip(ys[::2], ys[1::2]):
                    if d - c > 1e-3:
                        self.C.wall(p + r * a + o / 2, p + r * b + o / 2, c, d, t, tag)

    def wx(self, z, x0, x1, out, y0, y1, t, mo, mi, holes=(), **k):
        """Wall along x whose face at z looks towards +z (out = 1) or -z. Holes in x."""
        if out > 0:
            self.wall((x0, z), (x1, z), y0, y1, t, mo, mi, [(a - x0, b - x0, c, d) for a, b, c, d in holes], **k)
        else:
            self.wall((x1, z), (x0, z), y0, y1, t, mo, mi, [(x1 - b, x1 - a, c, d) for a, b, c, d in holes], **k)

    def wz(self, x, z0, z1, out, y0, y1, t, mo, mi, holes=(), **k):
        """Wall along z whose face at x looks towards +x (out = 1) or -x. Holes in z."""
        if out > 0:
            self.wall((x, z1), (x, z0), y0, y1, t, mo, mi, [(z1 - b, z1 - a, c, d) for a, b, c, d in holes], **k)
        else:
            self.wall((x, z0), (x, z1), y0, y1, t, mo, mi, [(a - z0, b - z0, c, d) for a, b, c, d in holes], **k)

    def wedge(self, m, p, q, t, y0, ya, yb, mat, cap=None, tag=CONC):
        """Wall with a sloping top, centre line p to q, top from ya to yb."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        w = float(np.hypot(*(q - p)))
        r = (q - p) / w
        n = np.array([-r[1], r[0]])                                                 # to the right of somebody who goes from p to q
        for s in (1, -1):
            a, ha, hb = (p, ya, yb) if s > 0 else (q, yb, ya)
            vpoly(m, mat, Polygon([(0, y0), (w, y0), (w, hb), (0, ha)]), a + n * s * t / 2, n * s)
        for e, h, d in ((p, ya, -r), (q, yb, r)):
            f = rt(d) * t / 2
            m.vrect(mat, e - f, e + f, y0, h, 0.0)
        P = lambda s, a, y: (*(p + r * s + n * a)[:1], y, *(p + r * s + n * a)[1:])
        k = np.array([-(yb - ya) * r[0], w, -(yb - ya) * r[1]])
        k = np.tile(k / np.linalg.norm(k), (4, 1))
        c = [P(0, -t / 2, ya), P(0, t / 2, ya), P(w, t / 2, yb), P(w, -t / 2, yb)]
        m.tris(cap or mat, c, k, [(0, 0), (t, 0), (t, w), (0, w)], m._wind(c, k, [(0, 1, 2), (0, 2, 3)]))
        self.C.quad(*c, tag)
        for a in (-t / 2, t / 2):
            self.C.quad(P(0, a, y0), P(w, a, y0), P(w, a, yb), P(0, a, ya), tag)
        for s, h in ((0, ya), (w, yb)):
            self.C.quad(P(s, -t / 2, y0), P(s, t / 2, y0), P(s, t / 2, h), P(s, -t / 2, h), tag)

    def rail(self, m, line, y, h=0.95, rails=(0.45,), post=1.6, mat="bld_arena_red", y1=None, w=0.045, solid=True):
        """Pipe railing along a plan line; y at its start, y1 at its end."""
        c = np.asarray(line, float)
        k = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
        if k[-1] < 0.1:
            return
        Y = lambda s: y + ((y1 if y1 is not None else y) - y) * s / k[-1]
        P = lambda s, q: (np.interp(s, k, c[:, 0]), Y(s) + q, np.interp(s, k, c[:, 1]))
        for a, b in zip(k, k[1:]):
            for q, d in ((h, w), *[(q, w * 0.75) for q in rails]):
                m.beam(mat, P(a, q), P(b, q), d, d, skip="e" if len(c) > 2 else "")
            if solid:
                self.C.quad(P(a, 0), P(b, 0), P(b, h), P(a, h), METAL)
        n = max(1, round(k[-1] / post))
        for i in range(n + 1):
            m.beam(mat, P(k[-1] * i / n, 0), P(k[-1] * i / n, h - w / 2), w * 0.9, w * 0.9, skip="e")

    def solid(self, m, mat, x0, z0, x1, z1, y0, y1, skip="", tag=CONC, col=True):
        """Box along the plan axes."""
        x0, x1, z0, z1 = min(x0, x1), max(x0, x1), min(z0, z1), max(z0, z1)
        m.box(mat, (x0 + x1) / 2, (z0 + z1) / 2, y0, y1, x1 - x0, z1 - z0, 0.0, skip)
        if col:
            self.C.box((x0 + x1) / 2, (z0 + z1) / 2, y0, y1, x1 - x0, z1 - z0, 0.0, tag)

    def room(self, name, type, floor, g, y0, y1):
        g = self.B.frame.world_geom(g)
        b = g.bounds
        self.B.rooms.append(dict(name=name, type=type, floor=floor, bounds=dict(min=[round(b[0], 3), round(float(y0), 3), round(b[1], 3)], max=[round(b[2], 3), round(float(y1), 3), round(b[3], 3)]),
                                 outline=[[round(x, 2), round(z, 2)] for x, z in g.exterior.coords[:-1]]))

    def write(self, m, s, p, n, y, h, mat):
        """Flat lettering on a wall: p the middle in plan, n the way the wall faces, y the middle height."""
        n = np.asarray(n, float)
        r, w = rt(n), text.width(s, h)
        text.write(m, mat, s, np.asarray(p, float) + n * 0.012 - r * w / 2, r, y - h / 2, h)

    def raised(self, m, s, p, n, y, h, mat, depth=0.04, space=0.0, italic=False, gap=0.0):
        """Raised letters centred on p with the base line at y."""
        g, w = serif(s, h) if italic else lettering(s, h, space)
        vsolid(m, mat, affinity.translate(g, -w / 2, y), p, n, gap, gap + depth)

    def lamp(self, key, x, z, y, k, rng, size=0.36, color=None):
        """Flat round fitting on a ceiling, with its light."""
        m = self.m(key)
        m.cylinder("metal_white", x, z, y - 0.05, y + 0.02, size / 2 + 0.02, 12)
        m.disc("light_panel", x, y - 0.05, z, size / 2 + 0.02, 12, up=False)
        self.B.light(x, y - 0.10, z, key, k, rng, color, (0.4, 0.4))

    def tube_light(self, key, x, z, y, yaw=0.0, k=5.0, rng=9.0, w=1.25):
        m = self.m(key)
        m.box("metal_white", x, z, y - 0.03, y + 0.06, w, 0.16, yaw, "t")
        m.box("light_panel", x, z, y - 0.045, y - 0.03, w - 0.05, 0.12, yaw, "t")
        self.B.light(x, y - 0.08, z, key, k, rng, None, (w, 0.14), yaw=yaw)

    # -- walls with round-headed openings ------------------------------------------------------------------------------
    def pierced(self, p, n, w, y0, y1, t, mo, mi, ko, ki, arches=(), holes=(), inner=None, reveal=None, tag=CONC, top=None, blind=False):
        """p: left end of the outer face for somebody who looks at it, n: the way it faces, s runs to the right from p.
        arches: (middle, sill, spring, radius); holes: (s0, s1, y0, y1); inner: heights of the inner face; top: more wall above y1;
        blind: the round heads are closed (collision)."""
        p, n = np.asarray(p, float), np.asarray(n, float)
        cut = unary_union([arch(*a) for a in arches] + [rect(a, c, b, d) for a, b, c, d in holes])
        g = rect(0, y0, w, y1)
        vpoly(ko, mo, (g if top is None else unary_union([g, top])).difference(cut), p, n)
        if mi:
            a, b = inner or (y0, y1)
            vpoly(ki, mi, affinity.scale(rect(0, a, w, b).difference(cut), -1, 1, origin=(0, 0)), p - n * t, -n)
        for q in polygons(cut):
            line = list(shapely.orient_polygons(q).exterior.coords)[:-1][::-1]
            k = next((i for i, (u, v) in enumerate(zip(line, line[1:] + line[:1])) if abs(u[1] - v[1]) < 1e-6 and is_floor(u[1])), None)
            vrim(ko, reveal or mo, line + line[:1] if k is None else line[k + 1:] + line[:k + 1], p, n, -t, 0.0)
        self.wall(p, p + rt(n) * w, y0, y1, t, None, None, [(c - r, c + r, s, k + (0 if blind else 0.75 * r)) for c, s, k, r in arches] + list(holes), tag=tag)

    def glazing(self, m, p, n, c, sill, spring, r, depth, frame="window_frame_white", bars=2, step=0.62, glass="glass_clear", fan=5):
        """Window with a round head, its glass `depth` behind the outer face."""
        p, n, w = np.asarray(p, float), np.asarray(n, float), 0.07
        out, small = arch(c, sill, spring, r), arch(c, sill + w, spring, r - w)
        lines = [rect(c - r, spring - 0.03, c + r, spring + 0.03)]
        for i in range(bars):
            x = c - r + 2 * r * (i + 1) / (bars + 1)
            lines.append(rect(x - 0.02, sill, x + 0.02, spring))
        for i in range(1, max(1, round((spring - sill) / step))):
            y = sill + (spring - sill) * i / round((spring - sill) / step)
            lines.append(rect(c - r, y - 0.02, c + r, y + 0.02))
        for i in range(1, fan):
            a = PI * i / fan
            lines.append(LineString([(c + 0.3 * r * math.cos(a), spring + 0.3 * r * math.sin(a)), (c + r * math.cos(a), spring + r * math.sin(a))]).buffer(0.02, cap_style="flat"))
        lines.append(Polygon(arc(c, spring, 0.32 * r, 12)).difference(Polygon(arc(c, spring, 0.32 * r - 0.04, 12))))
        vsolid(m, frame, unary_union([out.difference(small), *lines]).intersection(out), p, n, -depth - 0.04, -depth + 0.04, True)
        r2, q = rt(n), p - n * depth
        m.vrect(glass, q + r2 * (c - r), q + r2 * (c + r), sill, spring)
        head = Polygon(arc(c, spring, r))
        vpoly(m, glass, head, p, n, -depth)
        P = lambda s, y: (q[0] + r2[0] * s, y, q[1] + r2[1] * s)
        self.C.quad(P(c - r, sill), P(c + r, sill), P(c + r, spring), P(c - r, spring), GLASS)
        for a in triangulate(head):
            self.C.tri(*[P(*v) for v in a], GLASS)


def lathe(m, mat, cx, cz, prof, n=16):
    """Turned body; prof: (radius, height) from the top down."""
    f = np.asarray(prof, float)
    d = np.gradient(f, axis=0)
    k = np.stack([-d[:, 1], d[:, 0]], 1)
    k /= np.maximum(np.hypot(*k.T), 1e-9)[:, None]
    a = np.linspace(0, 2 * PI, n + 1)
    c, s, o = np.cos(a), np.sin(a), np.ones(n + 1)
    pos = np.stack([cx + f[:, :1] * c, f[:, 1:] * o, cz + f[:, :1] * s], -1).reshape(-1, 3)
    nr = np.stack([k[:, :1] * c, k[:, 1:] * o, k[:, :1] * s], -1).reshape(-1, 3)
    uv = np.stack([f[:, :1] * a, f[:, 1:] * o], -1).reshape(-1, 2)
    i = np.array([(j * (n + 1) + q, j * (n + 1) + q + 1, (j + 1) * (n + 1) + q + 1, (j + 1) * (n + 1) + q) for j in range(len(f) - 1) for q in range(n)])
    t = np.concatenate([i[:, [0, 1, 2]], i[:, [0, 2, 3]]])
    e = np.linalg.norm(np.cross(pos[t[:, 1]] - pos[t[:, 0]], pos[t[:, 2]] - pos[t[:, 0]]), axis=1)
    m.tris(mat, pos, nr, uv, m._wind(pos, nr, t[e > 1e-9]))
