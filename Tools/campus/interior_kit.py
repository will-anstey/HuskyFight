"""Building blocks for the hand-drawn interiors: prisms, slabs, open stairs, ramps, curved counters, lamps, ceilings and fittings.

All functions take the Builder, a section key and plan coordinates; heights are world heights. Everything brings its own collision.
"""
import math

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon

from interior_geom import TAG, fwd, multi, polygons, right, tag_of, yaw_of


LIP = 0.006         # how far the top riser of a flight stands in front of the floor edge


# ---------------------------------------------------------------- shapes

def arc(cx, cz, r, a0, a1, n=None):
    """Points on a circle; degrees, 0 = +x, 90 = +z."""
    n = n or max(3, int(abs(a1 - a0) / 12) + 1)
    t = np.radians(np.linspace(a0, a1, n + 1))
    return [(cx + r * math.cos(a), cz + r * math.sin(a)) for a in t]


def ring(cx, cz, r0, r1, a0=0, a1=360, n=None):
    """Ring or sector as a polygon."""
    if a1 - a0 >= 360:
        o = Polygon(arc(cx, cz, r1, 0, 360, n or 32)[:-1])
        return o.difference(Polygon(arc(cx, cz, r0, 0, 360, n or 32)[:-1])) if r0 > 0 else o
    return Polygon(arc(cx, cz, r1, a0, a1, n) + (arc(cx, cz, r0, a1, a0, n) if r0 > 0 else [(cx, cz)]))


def disc(cx, cz, r, n=24):
    return Polygon(arc(cx, cz, r, 0, 360, n)[:-1])


def path(pts, w, round_=False):
    """Strip of width w along a line."""
    return LineString(pts).buffer(w / 2, cap_style="round" if round_ else "flat", join_style="round" if round_ else "mitre")


# ---------------------------------------------------------------- solids

def prism(B, key, g, y0, y1, side, top=None, under=None, collide=True, smooth=35.0, tag=None):
    """Upright block over a plan polygon. Sides that turn gently are shaded smooth."""
    m, C, tag = B.mesh(key), B.col, tag_of(side) if tag is None else tag
    for p in polygons(g):
        p = shapely.orient_polygons(p)
        for r in (p.exterior, *p.interiors):
            c = shapely.get_coordinates(r)[:-1]
            n = len(c)
            d = np.roll(c, -1, 0) - c
            L = np.hypot(*d.T)
            keep = L > 1e-4
            c, d, L = c[keep], d[keep], L[keep]
            n = len(c)
            nr = np.stack([d[:, 1], -d[:, 0]], 1) / L[:, None]
            soft = np.einsum("ij,ij->i", nr, np.roll(nr, 1, 0)) > math.cos(math.radians(smooth))
            v = np.where(soft[:, None], nr + np.roll(nr, 1, 0), nr)               # at the start of edge i
            w = np.where(np.roll(soft, -1)[:, None], nr + np.roll(nr, -1, 0), nr)  # at its end
            v, w = v / np.hypot(*v.T)[:, None], w / np.hypot(*w.T)[:, None]
            u = np.concatenate([[0], np.cumsum(L)])
            q = np.roll(c, -1, 0)
            pos = np.stack([np.stack([k[:, 0], np.full(n, y), k[:, 1]], 1) for k, y in ((q, y0), (c, y0), (c, y1), (q, y1))], 1).reshape(-1, 3)
            nm = np.stack([np.stack([k[:, 0], np.zeros(n), k[:, 1]], 1) for k in (w, v, v, w)], 1).reshape(-1, 3)
            uv = np.stack([np.stack([k, np.full(n, -y)], 1) for k, y in ((u[1:], y0), (u[:-1], y0), (u[:-1], y1), (u[1:], y1))], 1).reshape(-1, 2)
            i = np.arange(n)[:, None] * 4
            m.tris(side, pos, nm, uv, np.concatenate([i + (0, 1, 2), i + (0, 2, 3)], 1).reshape(-1, 3))
            if collide:
                for a, b in zip(c, q):
                    C.quad((a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1]), tag)
        if top != "":
            m.flat(top or side, p, y1, True)
        if under:
            m.flat(under, p, y0, False)
        if collide:
            C.flat(p, y1, tag if top in (None, "") else tag_of(top))


def slab(B, key, g, y, t=0.25, top="carpet_grey", side="drywall_white", under="drywall_white", rails=(), style="glass"):
    """Floor plate or landing with its top at y; `rails` are the edges (p, q) that need a guard."""
    m, C = B.mesh(key), B.col
    prism(B, key, g, y - t, y, side, top, under)
    C.flat(g, y - t, tag_of(under))
    for p, q in rails:
        B.railing(None, p, q, style, m, y=y)


def flight(B, key, p, q, w, y0, y1, tread="wood_oak", side="drywall_white", rails="lr", style="glass", under=None, rise=0.172, closed=False, lip=0.0, riser=None, nose=0.0, edge="rubber_black"):
    """Straight flight from the foot p (y0) to the head q (y1), w wide. The last riser ends at q. `rails`: l and r as you go up.
    closed: the space below is walled up. lip and nose: edge of every step in a colour of its own (`edge`), so wide on the tread and
    so high on the riser, which tells the steps apart from above and from below."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    d = (q - p) / L
    r = np.array([-d[1], d[0]])
    m, C, tag, under = B.mesh(key), B.col, tag_of(tread), under or side
    n = max(2, math.ceil((y1 - y0) / rise - 1e-6))
    h, td, hw = (y1 - y0) / n, L / (n - 1), w / 2
    A = lambda s, a: p + d * s + r * a
    P = lambda s, a, y: (*A(s, a)[:1], y, *A(s, a)[1:])
    for i in range(n):
        s = i * td
        if i == n - 1:                                               # the edge of the floor above lies in this plane: stand just in front of it
            s -= LIP
            m.quad(edge if nose or lip else riser or tread, P(s, -hw, y1), P(s, hw, y1), P(L, hw, y1), P(L, -hw, y1), (0, 1, 0), ((0, LIP), (w, LIP), (w, 0), (0, 0)))
        m.vrect(riser or tread, A(s, -hw), A(s, hw), y0 + i * h, y0 + (i + 1) * h - nose)
        if nose:
            m.vrect(edge, A(s, -hw), A(s, hw), y0 + (i + 1) * h - nose, y0 + (i + 1) * h)
        if i < n - 1:
            y = y0 + (i + 1) * h
            if lip:                                                  # edge, let into the tread
                m.quad(edge, P(s, -hw, y), P(s, hw, y), P(s + lip, hw, y), P(s + lip, -hw, y), (0, 1, 0), ((0, lip), (w, lip), (w, 0), (0, 0)))
            m.quad(tread, P(s + lip, -hw, y), P(s + lip, hw, y), P(s + td, hw, y), P(s + td, -hw, y), (0, 1, 0), ((0, td), (w, td), (w, lip), (0, lip)))
    lo0, lo1 = (y0, y0) if closed else (y0 - 0.0, y1 - h - 0.22)
    hi0, hi1 = y0 + h + 0.04, y1 + 0.04
    b0 = min(0.22 / h * td, L * 0.4) if not closed else 0.0                   # the stringer starts on the floor
    for sg in (-1, 1):
        for a, out in ((sg * (hw + 0.045), 1), (sg * hw, -1)):
            c = [P(0, a, lo0), P(b0, a, y0), P(L, a, lo1), P(L, a, hi1), P(0, a, hi0)]
            uv = [(0, -lo0), (b0, -y0), (L, -lo1), (L, -hi1), (0, -hi0)]
            nn = np.array([r[0] * sg * out, 0, r[1] * sg * out])
            i = np.array([(0, 1, 4), (1, 3, 4), (1, 2, 3)]) if b0 > 1e-6 else np.array([(1, 2, 3), (1, 3, 4)])
            m.tris(side, c, np.tile(nn, (5, 1)), uv, m._wind(c, np.tile(nn, (5, 1)), i))
        a0, a1 = sorted((sg * hw, sg * (hw + 0.045)))
        k = np.array([d[0] * (hi0 - hi1), L, d[1] * (hi0 - hi1)])
        k /= np.linalg.norm(k)
        m.quad(side, P(0, a0, hi0), P(0, a1, hi0), P(L, a1, hi1), P(L, a0, hi1), k, ((0, 0), (0.045, 0), (0.045, L), (0, L)))
    if not closed:
        k = np.array([d[0] * (lo1 - y0), -(L - b0), d[1] * (lo1 - y0)])
        k /= np.linalg.norm(k)
        e = hw + 0.045
        c = [P(b0, -e, y0), P(b0, e, y0), P(L, e, lo1), P(L, -e, lo1)]
        m.tris(under, c, np.tile(k, (4, 1)), [(0, 0), (2 * e, 0), (2 * e, L), (0, L)], m._wind(c, np.tile(k, (4, 1)), np.array([(0, 1, 2), (0, 2, 3)])))
        m.quad(under, P(0, -e, y0), P(0, e, y0), P(b0, e, y0), P(b0, -e, y0), (0, -1, 0), ((0, 0), (2 * e, 0), (2 * e, b0), (0, b0)))      # seen where it starts in the air
        m.vrect(under, A(L, e), A(L, -e), lo1, y1)
    else:
        m.vrect(under, A(L, hw + 0.045), A(L, -hw - 0.045), y0, y1)
        for sg in (-1, 1):
            C.quad(P(0, sg * hw, y0), P(L, sg * hw, y0), P(L, sg * hw, y1), P(0, sg * hw, y0 + h), tag)
        C.quad(P(L, -hw, y0), P(L, hw, y0), P(L, hw, y1 - 0.1), P(L, -hw, y1 - 0.1), tag)
    e = hw + 0.03
    C.steps(P(0, 0, y0), d, hw, h, td, n, tag, 0.03)
    C.quad(P(L, -e, y1), P(L, e, y1), P(L + 0.06, e, y1), P(L + 0.06, -e, y1), tag)
    for k, sg in (("l", -1), ("r", 1)):
        if k in rails:
            B.railing(None, A(0, sg * (hw + 0.02)), A(L, sg * (hw + 0.02)), style, m, y=y0 + h * 0.8, y1=y1 + h * 0.2)


class OpenStair:
    """Switchback stair in an open well. rect = the two flights and the turning landings, without the floor in front; `entry` = where it is entered
    (n: low z, s: high z, w: low x, e: high x) = `entry`, levels = storeys it serves. Left flight goes up first."""

    def __init__(self, B, rect, entry, levels, gap=0.24, land=None, open_="lrf", style="glass", **kw):
        x0, z0, x1, z1 = rect
        self.B, self.rect, self.levels, self.gap, self.open, self.style, self.kw = B, rect, list(levels), gap, open_, style, kw
        self.yaw = dict(n=math.pi, s=0.0, w=math.pi / 2, e=-math.pi / 2)[entry]
        self.w, self.d = (x1 - x0, z1 - z0) if entry in "ns" else (z1 - z0, x1 - x0)
        self.r, self.f = right(self.yaw), fwd(self.yaw)
        self.o = np.array([(x0 + x1) / 2, (z0 + z1) / 2]) - self.f * self.d / 2
        self.land = land or (self.w - gap) / 2
        B.later.append(self.build)

    def P(self, a, b):
        return self.o + self.r * a + self.f * b

    def poly(self, a0, a1, b0, b1):
        return Polygon([self.P(a0, b0), self.P(a1, b0), self.P(a1, b1), self.P(a0, b1)])

    def draw(self, D, name="Main Stair", **kw):
        """Puts the stair into the plan of one storey."""
        lv, w = D.lv, self.w / 2
        g = self.poly(-w, w, 0, self.d)
        if lv == self.levels[0]:
            return D.room(g, "lobby", name, group="circ", furnish=False, light=False, shaft=True, loot=0, opts=dict(no_plate=True), **kw)
        if lv in self.levels:
            gate = [LineString([self.P(-w, 0), self.P(w, 0)])]
            return D.void(g, gates=gate, shaft=lv != self.levels[-1], **kw)

    def build(self):
        B, w, gap, kw = self.B, self.w / 2, self.gap / 2, dict(self.kw)
        fw = w - gap
        top, side = kw.pop("floor", kw.get("tread", "wood_oak")), kw.get("side", "drywall_white")
        lamp = kw.pop("lamps", True)
        Y = [B.floors[l].y for l in self.levels]
        for i, (y0, y1) in enumerate(zip(Y, Y[1:])):
            key, h, L = self.levels[i], (y0 + y1) / 2, self.d - self.land
            # the well is on the right hand of both flights
            a = gap + fw / 2
            flight(B, key, self.P(-a, 0), self.P(-a, L), fw, y0, h, rails=("l" if "l" in self.open else "") + "r", style=self.style, **kw)
            flight(B, key, self.P(a, L), self.P(a, 0), fw, h, y1, rails="r" + ("l" if "r" in self.open else ""), style=self.style, **kw)
            rl = [(self.P(-w, self.d), self.P(w, self.d))] if "f" in self.open else []
            rl += [(self.P(-w, L), self.P(-w, self.d))] if "l" in self.open else []
            rl += [(self.P(w, L), self.P(w, self.d))] if "r" in self.open else []
            rl += [(self.P(-gap, L), self.P(gap, L))] if self.gap > 0.3 else []
            slab(B, key, self.poly(-w, w, L, self.d), h, 0.22, top, side, side, rl, self.style)
            if lamp:
                p = self.P(0, L + self.land / 2)
                B.prop("light_strip", p[0], p[1], self.yaw, h - 0.22, key)
                B.light(p[0], h - 0.3, p[1], key, 2.6, 8.0, size=(1.4, 0.12), yaw=self.yaw)
        B.railing(None, self.P(-w, -0.03), self.P(-gap, -0.03), self.style, B.mesh(self.levels[-1]), y=Y[-1])


def spiral(B, key, c, r0, r1, a0, sweep, y0, y1, tread="metal_white", side="metal_white", rail="glass", rise=0.17, t=0.24):
    """One turn or part of a spiral stair around c; angles in degrees, positive sweep = clockwise seen from above (from +x to +z)."""
    m, C, tag = B.mesh(key), B.col, tag_of(tread)
    n = math.ceil((y1 - y0) / rise - 1e-6)
    h, da = (y1 - y0) / n, math.radians(sweep) / n
    c = np.asarray(c, float)
    A0 = math.radians(a0)
    P = lambda a, r, y: (c[0] + r * math.cos(a), y, c[1] + r * math.sin(a))
    up = lambda *q: q if sweep < 0 else q[::-1]
    for i in range(n):
        a, b, y = A0 + i * da, A0 + (i + 1) * da, y0 + (i + 1) * h
        q = [P(a, r0, y), P(b, r0, y), P(b, r1, y), P(a, r1, y)]
        uv = [(k[0], k[2]) for k in q]
        N = np.tile((0, 1.0, 0), (4, 1))
        m.tris(tread, q, N, uv, m._wind(q, N, np.array([(0, 1, 2), (0, 2, 3)])))
        nn = np.array([math.sin(a), 0, -math.cos(a)]) * (1 if sweep > 0 else -1)      # risers face the way you come from
        q = [P(a, r0, y - h), P(a, r1, y - h), P(a, r1, y), P(a, r0, y)]
        N = np.tile(nn, (4, 1))
        m.tris(tread, q, N, [(r0, h), (r1, h), (r1, 0), (r0, 0)], m._wind(q, N, np.array([(0, 1, 2), (0, 2, 3)])))
        # soffit
        q = [P(a, r0, y - h - t), P(b, r0, y - t), P(b, r1, y - t), P(a, r1, y - h - t)]
        N = np.tile((0, -1.0, 0), (4, 1))
        m.tris(side, q, N, [(k[0], k[2]) for k in q], m._wind(q, N, np.array([(0, 1, 2), (0, 2, 3)])))
        for r, sg in ((r0, -1), (r1, 1)):
            for k in (sg, -sg):                                     # string board with both faces
                rr = r + (0.05 * sg if k == sg else 0)
                q = [P(a, rr, y - h - t), P(b, rr, y - t), P(b, rr, y + 0.04), P(a, rr, y - h + 0.04)]
                N = np.array([(math.cos(x) * k, 0, math.sin(x) * k) for x in (a, b, b, a)])
                m.tris(side, q, N, [(a * r, t), (b * r, t), (b * r, 0), (a * r, 0)], m._wind(q, N, np.array([(0, 1, 2), (0, 2, 3)])))
    # guard: glass or bars with a hand rail, one post every four steps
    k = max(1, round(n / 4))
    for r in (r0, r1):
        for j in range(k):
            u, v = j / k, (j + 1) / k
            a, b = A0 + math.radians(sweep) * u, A0 + math.radians(sweep) * v
            p, q = P(a, r, 0), P(b, r, 0)
            B.railing(None, (p[0], p[2]), (q[0], q[2]), rail, m, y=y0 + h * 0.6 + (y1 - y0) * u, y1=y0 + h * 0.6 + (y1 - y0) * v)
    s = max(6, round(abs(sweep) / 15))
    o = 0.5 / n
    for j in range(s):
        u, v = j / s, (j + 1) / s
        a, b = A0 + math.radians(sweep) * (u - o), A0 + math.radians(sweep) * (v - o)
        C.quad(P(a, r0, y0 + (y1 - y0) * u), P(a, r1, y0 + (y1 - y0) * u), P(b, r1, y0 + (y1 - y0) * v), P(b, r0, y0 + (y1 - y0) * v), tag)
    a, b = A0 + math.radians(sweep) * (1 - o), A0 + math.radians(sweep) + math.copysign(0.05, sweep)
    C.quad(P(a, r0, y1), P(a, r1, y1), P(b, r1, y1), P(b, r0, y1), tag)


def ramp(B, key, p, q, w, y0, y1, mat="carpet_grey", side="drywall_white", rails="", style="glass"):
    """Sloped floor from p (y0) to q (y1)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    d = (q - p) / L
    r = np.array([-d[1], d[0]]) * w / 2
    m, C = B.mesh(key), B.col
    K = lambda a, y: (a[0], y, a[1])
    n = np.array([-d[0] * (y1 - y0), L, -d[1] * (y1 - y0)])
    n /= np.linalg.norm(n)
    c = [K(p - r, y0), K(p + r, y0), K(q + r, y1), K(q - r, y1)]
    m.quad(mat, *c, n, ((0, L), (w, L), (w, 0), (0, 0)))
    C.quad(*c, tag_of(mat))
    lo = min(y0, y1) - 0.02
    for a, sg in ((r, 1), (-r, -1)):
        c = [K(p + a, lo), K(q + a, lo), K(q + a, y1), K(p + a, y0)]
        nn = np.tile(np.array([a[0], 0, a[1]]) / (w / 2), (4, 1))
        m.tris(side, c, nn, [(0, -lo), (L, -lo), (L, -y1), (0, -y0)], m._wind(c, nn, np.array([(0, 1, 2), (0, 2, 3)])))
        if ("r" if sg > 0 else "l") in rails:
            B.railing(None, p + a, q + a, style, m, y=y0, y1=y1)


def pit(B, key, g, y, depth, floor="carpet_grey", side="wood_oak", steps=0, tread=0.45, under=None):
    """Sunken floor inside the polygon g (cut the same polygon out of the storey's floor). `steps` rings of seats lead down to it."""
    m, C = B.mesh(key), B.col
    n = max(1, steps)
    h, cur = depth / n, g
    for i in range(n):
        inner = shapely.buffer(cur, -tread, join_style="mitre") if i < n - 1 else None
        yt, yb = y - i * h, y - (i + 1) * h
        for p in polygons(cur):
            p = shapely.orient_polygons(p)
            c = shapely.get_coordinates(p.exterior)
            for a, b in zip(c, c[1:]):
                m.vrect(side, a, b, yb, yt)
                C.quad((a[0], yb, a[1]), (b[0], yb, b[1]), (b[0], yt, b[1]), (a[0], yt, a[1]), tag_of(side))
        flat = shapely.difference(cur, inner) if inner is not None else cur
        m.flat(side if inner is not None else floor, flat, yb, True)
        C.flat(flat, yb, tag_of(side if inner is not None else floor))
        cur = inner
    if under:
        m.flat(under, g, y - depth - 0.2, False)


def tribune(B, key, p, q, d, rows, y0, rise=0.42, tread=0.85, top="wood_oak", side="wood_oak", back=True):
    """Seating steps: the lowest one runs from p to q, the others rise in direction d."""
    p, q, d = np.asarray(p, float), np.asarray(q, float), np.asarray(d, float)
    for i in range(rows):
        a = d * tread * i
        e = d * tread * rows
        g = Polygon([p + a, q + a, q + e, p + e])
        prism(B, key, g, y0 + rise * i, y0 + rise * (i + 1), side, top if i == rows - 1 else top)


# ---------------------------------------------------------------- steps, waffle ceilings, portals, clocks, sculpture

def steps(B, key, p, q, d, y, n, rise=0.15, tread=0.35, mat="terrazzo_light", side=None, edge="rubber_black", e=0.05):
    """Solid steps down from the floor edge p-q at height y in the direction d: n risers, so n - 1 treads in front of the edge."""
    p, q, d = np.asarray(p, float), np.asarray(q, float), np.asarray(d, float)
    low, m = y - n * rise, B.mesh(key)
    for i in range(1, n):
        a, b, yt = tread * (i - 1), tread * i, y - i * rise
        strip = lambda u, v: Polygon([p + d * u, q + d * u, q + d * v, p + d * v])
        prism(B, key, strip(a, b), low, yt, side or mat, "")
        if edge:
            m.flat(mat, strip(a, b - e), yt, True)
            m.flat(edge, strip(b - e, b), yt, True)
        else:
            m.flat(mat, strip(a, b), yt, True)


def waffle(B, key, g, y, pitch=1.5, h=0.25, rib=0.24, mat="drywall_white", border=0.0, axis=0.0):
    """Coffered ceiling: ribs in both directions under the ceiling at height y, inside the polygon g. Returns the centres of the coffers."""
    m = B.mesh(key)
    g = shapely.buffer(g, -border, join_style="mitre") if border else g
    g = shapely.affinity.rotate(g, -axis, origin=(0, 0)) if axis else g
    x0, z0, x1, z1 = g.bounds
    nx, nz = max(1, round((x1 - x0) / pitch)), max(1, round((z1 - z0) / pitch))
    px, pz = (x1 - x0) / nx, (z1 - z0) / nz
    a = math.radians(axis)
    turn = lambda x, z: (x * math.cos(a) - z * math.sin(a), x * math.sin(a) + z * math.cos(a))
    for k, n, o, p, lo, hi in (("x", nx, x0, px, z0, z1), ("z", nz, z0, pz, x0, x1)):
        for i in range(n + 1):
            c = o + p * i
            c = min(max(c, o + rib / 2), o + p * n - rib / 2)
            ln = LineString([(c, lo), (c, hi)] if k == "x" else [(lo, c), (hi, c)])
            for s in getattr(shapely.intersection(ln, g), "geoms", [shapely.intersection(ln, g)]):
                if s.is_empty or s.length < 0.2:
                    continue
                u, v = (turn(*q) for q in (s.coords[0], s.coords[-1]))
                hh = h if k == "x" else h - 0.012                      # the two directions do not share a plane
                m.box(mat, (u[0] + v[0]) / 2, (u[1] + v[1]) / 2, y - hh, y, s.length, rib, math.atan2(v[1] - u[1], v[0] - u[0]), "tlr")
    out = []
    for i in range(nx):
        for j in range(nz):
            c = (x0 + px * (i + 0.5), z0 + pz * (j + 0.5))
            if g.contains(shapely.Point(c)):
                out.append(turn(*c))
    return out


def portal(B, key, a, b, y0, y1, w=0.9, t=0.4, mat="drywall_red", glow="int_glow_white"):
    """Gate of flat red boards with a line of light in the middle: posts at a and b, beam between them. w along the way through."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.hypot(*(b - a)))
    d = (b - a) / L
    n, th = np.array([-d[1], d[0]]), math.atan2(d[1], d[0])
    m, C = B.mesh(key), B.col
    for p, sg in ((a, 1), (b, -1)):
        c = p + d * sg * t / 2
        m.box(mat, c[0], c[1], y0, y1, t, w, th, "tb")
        C.box(c[0], c[1], y0, y1, t, w, th, TAG["wood"])
        q = p + d * sg * (t + 0.012)                                  # light on the inner side
        m.box(glow, q[0], q[1], y0 + 0.1, y1 - t - 0.02, 0.024, 0.07, th, "tb")
        for s in (-1, 1):                                             # and on both fronts
            q = c + n * s * (w / 2 + 0.008)
            m.box(glow, q[0], q[1], y0 + 0.1, y1 - t / 2 - 0.035, 0.05, 0.016, th, "b")
    c = (a + b) / 2
    m.box(mat, c[0], c[1], y1 - t, y1, L - 2 * t, w, th, "lr")
    m.box(glow, c[0], c[1], y1 - t - 0.024, y1 - t, L - 2 * t - 0.1, 0.07, th, "t")
    for s in (-1, 1):
        q = c + n * s * (w / 2 + 0.008)
        m.box(glow, q[0], q[1], y1 - t / 2 - 0.025, y1 - t / 2 + 0.025, L - t, 0.016, th, "")


def turned(B, key, c, y, prof, mat, n=14):
    """Turned body: profile points (radius, height) from the bottom up."""
    m, A = B.mesh(key), np.linspace(0, 2 * math.pi, n + 1)
    C, S_ = np.cos(A), np.sin(A)
    i = np.arange(n)[:, None]
    for (r0, h0), (r1, h1) in zip(prof, prof[1:]):
        k = math.hypot(r1 - r0, h1 - h0) or 1.0
        a, b = (h1 - h0) / k, (r0 - r1) / k
        nr = np.stack([C * a, np.full(n + 1, b), S_ * a], 1)
        pos = np.concatenate([np.stack([c[0] + C * r, np.full(n + 1, y + h), c[1] + S_ * r], 1) for r, h in ((r0, h0), (r1, h1))])
        nr = np.concatenate([nr, nr])
        m.tris(mat, pos, nr, np.stack([np.tile(A * max(r0, r1), 2), np.repeat([0, k], n + 1)], 1), m._wind(pos, nr, np.concatenate([i + (0, 1, n + 2), i + (0, n + 2, n + 1)])))


def clock(B, key, c, n, y, r=0.3, at=(10, 9)):
    """Round clock on a wall or a column; n points towards the viewer."""
    m, n = B.mesh(key), np.asarray(n, float) / np.hypot(*n)
    d = np.array([n[1], -n[0]])                                       # to the right as seen by the viewer
    c = np.asarray(c, float)
    P = lambda a, b, o: (c[0] + d[0] * a + n[0] * o, y + b, c[1] + d[1] * a + n[1] * o)
    k, nn = 24, (n[0], 0, n[1])
    for rr, o, mat in ((r, 0.05, "metal_black"), (r * 0.93, 0.054, "plastic_white")):
        t = np.linspace(0, 2 * math.pi, k + 1)
        pos = [P(0, 0, o)] + [P(rr * math.sin(a), rr * math.cos(a), o) for a in t[:-1]]
        nr = np.tile(nn, (k + 1, 1))
        m.tris(mat, pos, nr, [(0, 0)] * (k + 1), m._wind(pos, nr, np.array([(0, i + 1, (i + 1) % k + 1) for i in range(k)])))
    t = np.linspace(0, 2 * math.pi, k + 1)
    for a, b in zip(t, t[1:]):                                        # rim
        q = [P(r * math.sin(a), r * math.cos(a), 0), P(r * math.sin(b), r * math.cos(b), 0), P(r * math.sin(b), r * math.cos(b), 0.05), P(r * math.sin(a), r * math.cos(a), 0.05)]
        v = [math.sin((a + b) / 2) * d[0], math.cos((a + b) / 2), math.sin((a + b) / 2) * d[1]]
        nr = np.tile(v, (4, 1))
        m.tris("metal_black", q, nr, [(0, 0)] * 4, m._wind(q, nr, np.array([(0, 1, 2), (0, 2, 3)])))

    def hand(a, l0, l1, w, o, mat="metal_black"):
        s, u = np.array([math.sin(a), math.cos(a)]), np.array([math.cos(a), -math.sin(a)])
        q = [P(*(s * l0 - u * w), o), P(*(s * l0 + u * w), o), P(*(s * l1 + u * w), o), P(*(s * l1 - u * w), o)]
        nr = np.tile(nn, (4, 1))
        m.tris(mat, q, nr, [(0, 0)] * 4, m._wind(q, nr, np.array([(0, 1, 2), (0, 2, 3)])))
    for i in range(12):
        hand(math.pi * i / 6, r * 0.74, r * 0.87, r * (0.03 if i % 3 == 0 else 0.015), 0.057)
    hand(math.pi * (at[0] % 12 + at[1] / 60) / 6, -r * 0.1, r * 0.5, r * 0.035, 0.06)
    hand(math.pi * at[1] / 30, -r * 0.12, r * 0.78, r * 0.024, 0.063)


def wires(B, key, c, y0, y1, r=2.4, n=5, seed=3, mats=("metal_brushed", "metal_red"), top=None, k=40, t=0.018):
    """Hanging sculpture of our own: closed loops of bent steel rod that turn into each other, on thin cables."""
    import random
    rnd, m = random.Random(seed), B.mesh(key)
    for i in range(n):
        a, b = rnd.uniform(0, 6.3), rnd.uniform(0, 6.3)
        rr, hy, cy = r * rnd.uniform(0.55, 1.0), (y1 - y0) / 2 * rnd.uniform(0.5, 0.95), (y0 + y1) / 2 + rnd.uniform(-0.1, 0.1) * (y1 - y0)
        f1, f2 = rnd.choice((1, 2)), rnd.choice((2, 3))
        ox, oz = rnd.uniform(-0.25, 0.25) * r, rnd.uniform(-0.5, 0.5) * r
        pts = []
        for j in range(k):
            s = 2 * math.pi * j / k
            q = rr * (1 + 0.28 * math.cos(f2 * s + b))
            pts.append((c[0] + ox + q * math.cos(s), cy + hy * math.sin(f1 * s + a) * 0.8 + hy * 0.2 * math.sin(3 * s + b), c[1] + oz + q * 1.35 * math.sin(s)))
        for u, v in zip(pts, pts[1:] + pts[:1]):
            m.tube(mats[i % len(mats)], u, v, t, 5)
        if top:
            for j in (0, k // 3, 2 * k // 3):
                m.tube("metal_grey", pts[j], (pts[j][0], top, pts[j][2]), 0.004, 3)


def curved_sofa(R, c, r, a0, a1, mats=("fabric_red", "int_fabric_charcoal"), depth=0.82, inside=True):
    """Upholstered bench in an arc around c (degrees). inside: people look at the centre."""
    n = max(2, round(abs(a1 - a0) / 360 * 2 * math.pi * r / 1.05))
    for i in range(n):
        u, v = a0 + (a1 - a0) * i / n + 0.5, a0 + (a1 - a0) * (i + 1) / n - 0.5
        m = mats[i % len(mats)]
        r0, r1 = (r, r + depth) if inside else (r - depth, r)
        b0, b1 = (r1 - 0.24, r1) if inside else (r0, r0 + 0.24)
        g, k = ring(*c, r0, r1, u, v, 4), ring(*c, b0, b1, u, v, 4)
        if any(o[6] < 0.8 and o[7] > 0.05 and shapely.Point(o[0], o[1]).distance(g) < 0.1 for o in R.occ):
            continue
        prism(R.B, R.key, g, R.y + 0.04, R.y + 0.43, m, m, collide=False)
        prism(R.B, R.key, k, R.y + 0.43, R.y + 0.78, m, m, collide=False)
        prism_col(R.B, g, R.y, R.y + 0.43, TAG["fabric"])
        prism_col(R.B, k, R.y + 0.43, R.y + 0.78, TAG["fabric"])
        R.take_poly(g, 0.78, 0.4)


def panel_column(B, key, c, s, y0, y1, mat="drywall_red", joint="plastic_white", rows=0.62, gap=0.018, yaw=0.0):
    """Cladding of a square column: flat panels with white joints. The column itself comes from Draw.columns with the size s."""
    m, n = B.mesh(key), max(1, round((y1 - y0) / rows))
    h = (y1 - y0) / n
    for i in range(n):
        m.box(mat, c[0], c[1], y0 + i * h + gap / 2, y0 + (i + 1) * h - gap / 2, s + 0.05, s + 0.05, yaw, "" if i else "b")


def table(R, p, yaw, w, d, h=0.74, top="int_wall_lime", leg="metal_black", edge=None, round_=False, pad=0.0):
    """Table built on the spot: plate on one or two steel feet. Returns False when there is no room."""
    p = np.asarray(p, float)
    k = 0.72 if round_ else 1.0  # chairs stand between the corners of a round table
    if not R.put_box(p, w * k, d * k, yaw, h, pad):
        return False
    m, y, r = R.mesh, R.y, right(yaw)
    if round_:
        prism(R.B, R.key, disc(p[0], p[1], w / 2, 18), y + h - 0.035, y + h, edge or top, top, "plastic_black", collide=False)
    else:
        m.box(top, p[0], p[1], y + h - 0.035, y + h, w, d, yaw)
    for o in ((-w * 0.32, w * 0.32) if w > 1.5 and not round_ else (0.0,)):
        q = p + r * o
        m.box(leg, q[0], q[1], y + 0.02, y + h - 0.035, 0.07, 0.07, yaw, "tb")
        m.box(leg, q[0], q[1], y, y + 0.022, 0.5 if round_ or w <= 1.5 else 0.12, min(0.5, d * 0.7), yaw, "b")
    R.B.col.box(p[0], p[1], y, y + h, w * (0.86 if round_ else 1), d * (0.86 if round_ else 1), yaw, TAG["wood"])
    return True


def fan_vault(B, key, c, cell, y0, y1, r0=0.32, rmax=2.8, mat="wood_ply", n=24, k=7, rib="int_wood_white"):
    """Timber vault that grows out of a column like a fan and meets its neighbours along the edges of the cell (half widths)."""
    m, (hx, hz) = B.mesh(key), cell
    A = [2 * math.pi * i / n for i in range(n + 1)]
    R_ = lambda a: min(hx / max(abs(math.cos(a)), 1e-6), hz / max(abs(math.sin(a)), 1e-6), rmax)
    T = [math.pi / 2 * i / k for i in range(k + 1)]
    F = lambda a, t: (c[0] + math.cos(a) * (r0 + (R_(a) - r0) * (1 - math.cos(t))), y0 + (y1 - y0) * math.sin(t), c[1] + math.sin(a) * (r0 + (R_(a) - r0) * (1 - math.cos(t))))
    for a, b in zip(A, A[1:]):
        for t, u in zip(T, T[1:]):
            q = [F(a, t), F(b, t), F(b, u), F(a, u)]
            v = np.cross(np.subtract(q[1], q[0]), np.subtract(q[3], q[0]))
            if np.linalg.norm(v) < 1e-9:
                v = np.cross(np.subtract(q[2], q[1]), np.subtract(q[3], q[1]))
            v = v / max(np.linalg.norm(v), 1e-9)
            if v[0] * math.cos((a + b) / 2) + v[2] * math.sin((a + b) / 2) - v[1] < 0:
                v = -v                                                # seen from below and outside
            s = [r0 * a * 3, r0 * b * 3]
            nr = np.tile(v, (4, 1))
            m.tris(mat, q, nr, [(s[0], t * 2.2), (s[1], t * 2.2), (s[1], u * 2.2), (s[0], u * 2.2)], m._wind(q, nr, np.array([(0, 1, 2), (0, 2, 3)])))
        if rib:                                                       # fins along the folds
            for t, u in zip(T, T[1:]):
                p, q = np.array(F(a, t)), np.array(F(a, u))
                o = np.array([math.cos(a), -0.6, math.sin(a)]) * 0.05
                w = np.array([-math.sin(a), 0, math.cos(a)]) * 0.018
                for sg in (1, -1):
                    f = [p + w * sg, q + w * sg, q + w * sg + o, p + w * sg + o]
                    nr = np.tile(w / 0.018 * sg, (4, 1))
                    m.tris(rib, f, nr, [(0, 0), (0.4, 0), (0.4, 0.05), (0, 0.05)], m._wind(f, nr, np.array([(0, 1, 2), (0, 2, 3)])))
                f = [p + w + o, q + w + o, q - w + o, p - w + o]
                nr = np.tile(o / np.linalg.norm(o), (4, 1))
                m.tris(rib, f, nr, [(0, 0), (0.4, 0), (0.4, 0.04), (0, 0.04)], m._wind(f, nr, np.array([(0, 1, 2), (0, 2, 3)])))


def slats(B, key, p, q, y0, y1, pitch=0.12, w=0.045, d=0.08, mat="wood_ply", gaps=()):
    """Wall of upright wood slats in front of the line p-q, seen with p on the left. gaps: (s0, s1) along the line that stay open."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    r = (q - p) / L
    n, th, m = np.array([-r[1], r[0]]), math.atan2(r[1], r[0]), B.mesh(key)
    k = int(L / pitch)
    for i in range(k):
        s = L * (i + 0.5) / k
        if any(a <= s <= b for a, b in gaps):
            continue
        c = p + r * s + n * d / 2
        m.box(mat, c[0], c[1], y0, y1, w, d, th, "tb")


# ---------------------------------------------------------------- balconies, climbing walls, courts

def lip(B, key, line, y, out=0.1, h=0.6, up=0.05, mat="drywall_white", foot="metal_black"):
    """Thick fascia in front of a floor edge, with a dark lower edge. `line` runs so that the opening lies on its left (seen in plan, +z down)."""
    g = LineString(line).buffer(-out, cap_style="flat", join_style="mitre", single_sided=True)
    prism(B, key, g, y - h, y + up, mat, mat, None, collide=False)
    f = LineString(line).buffer(-out - 0.012, cap_style="flat", join_style="mitre", single_sided=True)
    prism(B, key, f, y - h - 0.09, y - h, foot, None, foot, collide=False)


def hang(B, key, x, z, top, y, r=0.22, h=0.34, k=12.0, rng=12.0, mat="metal_black", color=None, n=14):
    """Lamp on a long cord: drum with a glowing underside at height y."""
    m = B.mesh(key)
    m.tube("metal_black", (x, y + h, z), (x, top, z), 0.008, 4)
    m.cylinder(mat, x, z, y, y + h, r, n)
    m.disc(mat, x, y + h, z, r, n, True)
    m.disc("light_warm", x, y + 0.02, z, r * 0.94, n, False)
    m.cylinder("light_warm", x, z, y, y + 0.02, r * 0.94, n, inside=True)
    B.light(x, y - 0.05, z, key, k, rng, color, (r * 1.4, r * 1.4))


def climbing_wall(B, key, p, q, y0, y1, seed=1, lean=0.75, cell=1.5, mats=("int_wall_slate", "int_wood_white", "int_wall_charcoal", "drywall_red"), holds=9):
    """Faceted wall with coloured holds in front of a flat one. The climber sees p on the left and q on the right."""
    import random
    rnd, m = random.Random(seed), B.mesh(key)
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    d = (q - p) / L
    n = np.array([-d[1], d[0]])
    nu, nv = max(2, round(L / cell)), max(2, round((y1 - y0) / cell))
    off = np.zeros((nu + 1, nv + 1))
    for i in range(nu + 1):
        for j in range(nv + 1):
            t = j / nv
            bulge = math.sin(i / nu * math.pi * 2.3 + seed) * 0.5 + 0.5
            off[i, j] = 0.14 if j == 0 else 0.14 + lean * (t ** 1.3) * (0.35 + 0.65 * bulge) + rnd.uniform(-0.12, 0.16)
    off = np.clip(off, 0.1, 1.3)
    P = lambda i, j: np.array([*(p + d * L * i / nu + n * off[i, j])[:1], y0 + (y1 - y0) * j / nv, *(p + d * L * i / nu + n * off[i, j])[1:]])
    lines = ("plastic_red", "int_metal_yellow", "plastic_blue", "int_metal_teal", "plastic_white", "int_metal_orange")
    ref = np.array([n[0], 0.0, n[1]])
    for i in range(nu):
        for j in range(nv):
            a, b, c, e = P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)
            split = ((a, b, c), (a, c, e)) if (i + j) % 2 else ((a, b, e), (b, c, e))
            for t in split:
                N = np.cross(t[1] - t[0], t[2] - t[0])
                if N @ ref < 0:
                    N, t = -N, (t[0], t[2], t[1])
                N = N / np.linalg.norm(N)
                u = np.array([d[0], 0, d[1]])
                mat = mats[0] if rnd.random() < 0.5 else rnd.choice(mats[1:]) if rnd.random() < 0.6 else mats[2]
                uv = [((k - a) @ u, -k[1]) for k in t]
                m.tris(mat, np.array(t), np.tile(N, (3, 1)), uv, m._wind(np.array(t), np.tile(N, (3, 1)), np.array([(0, 1, 2)])))
                B.col.tri(*[tuple(k) for k in t], TAG["wood"])
                # holds: little six-sided knobs, one colour for each route
                v = np.cross(N, u)
                for _ in range(holds // 2):
                    w = np.array([rnd.random() for _ in range(3)]) + 0.15
                    o = (np.array(t) * (w / w.sum())[:, None]).sum(0)
                    r0, r1, h, a0 = rnd.uniform(0.045, 0.1), rnd.uniform(0.02, 0.05), rnd.uniform(0.04, 0.085), rnd.random() * 6
                    k = np.arange(5) * 2 * math.pi / 5 + a0
                    e0 = o + np.outer(np.cos(k) * r0, u) + np.outer(np.sin(k) * r0 * 0.7, v)
                    e1 = o + N * h + np.outer(np.cos(k) * r1, u) + np.outer(np.sin(k) * r1 * 0.7, v)
                    c0 = lines[int((i / nu) * 6 + rnd.random() * 1.6) % 6]
                    pos = np.concatenate([e0, e1])
                    nr = np.concatenate([(e0 - o) + N * 0.03, (e1 - o)])
                    nr /= np.linalg.norm(nr, axis=1)[:, None]
                    idx = [(x, (x + 1) % 5, 5 + (x + 1) % 5) for x in range(5)] + [(x, 5 + (x + 1) % 5, 5 + x) for x in range(5)] + [(5, 6, 7), (5, 7, 8), (5, 8, 9)]
                    m.tris(c0, pos, nr, np.zeros((10, 2)) + 0.5, m._wind(pos, nr, np.array(idx)))
    for i, x in enumerate((0, nu)):                                       # closed ends and the top
        s = -1 if i == 0 else 1
        w = p + d * L * x / nu
        c = [(w[0], y0, w[1])] + [tuple(P(x, j)) for j in range(nv + 1)] + [(w[0], y1, w[1])]
        N = np.tile([d[0] * s, 0, d[1] * s], (len(c), 1))
        idx = np.array([(0, k, k + 1) for k in range(1, len(c) - 1)])
        m.tris(mats[1], np.array(c), N.astype(float), [(0, -k[1]) for k in c], m._wind(np.array(c), N.astype(float), idx))
    for i in range(nu):
        a, b = P(i, nv), P(i + 1, nv)
        w0, w1 = p + d * L * i / nu, p + d * L * (i + 1) / nu
        m.facing(mats[1], (w0[0], y1, w0[1]), (w1[0], y1, w1[1]), tuple(b), tuple(a), (0, 1, 0), ((0, 0), (1, 0), (1, 1), (0, 1)))
    for i in range(1, nu, 2):                                            # belay lines
        a = P(i, nv)
        m.box("metal_red", a[0] + n[0] * 0.1, a[2] + n[1] * 0.1, y1 - 0.25, y1 - 0.02, 0.2, 0.24, math.atan2(d[1], d[0]))
        m.tube(rnd.choice(("plastic_blue", "plastic_red", "int_metal_yellow")), (a[0] + n[0] * 0.2, y1 - 0.2, a[2] + n[1] * 0.2), (a[0] + n[0] * 0.24, y0 + rnd.uniform(1.0, 1.6), a[2] + n[1] * 0.24), 0.009, 4)
    return off.max()


def court_lines(c, d, L, W, w=0.05):
    """Outlines of a basketball court as one polygon for Floor.inlays; d is the long direction."""
    c, d = np.asarray(c, float), np.asarray(d, float)
    n = np.array([-d[1], d[0]])
    P = lambda a, b: c + d * a + n * b
    st = lambda *pts: LineString([P(*p) for p in pts]).buffer(w / 2, cap_style="square", join_style="mitre")
    circ = lambda a, b, r, t0, t1, k=18: LineString([P(a + math.cos(t) * r, b + math.sin(t) * r) for t in np.linspace(t0, t1, k + 1)]).buffer(w / 2, cap_style="flat")
    g = [st((-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2), (-L / 2, -W / 2)), st((0, -W / 2), (0, W / 2)), circ(0, 0, 1.8, 0, 2 * math.pi, 28)]
    for s in (-1, 1):
        e, h = s * L / 2, 0 if s < 0 else math.pi
        g += [st((e, -2.45), (e - s * 5.8, -2.45), (e - s * 5.8, 2.45), (e, 2.45)), circ(e - s * 5.8, 0, 1.8, h - math.pi / 2, h + math.pi / 2)]
        r, x = min(6.6, W / 2 - 0.9), 1.6
        g += [circ(e - s * x, 0, r, h - math.pi / 2, h + math.pi / 2, 24), st((e, -r), (e - s * x, -r)), st((e, r), (e - s * x, r))]
    return shapely.union_all(g, grid_size=1e-3)


# ---------------------------------------------------------------- counters and fittings

def counter(B, key, line, y, depth=0.62, h=1.06, front="wood_panel_oak", top="marble_light", over=0.06, kick=True):
    """Counter along a plan line (centre line), straight or curved."""
    g = path(line, depth)
    if kick:
        prism(B, key, path(line, depth - 0.12), y, y + 0.1, "plastic_black", "", collide=False)
    prism(B, key, g, y + (0.1 if kick else 0), y + h - 0.045, front, "", front if kick else None, collide=False)
    t = path(line, depth + 2 * over)
    prism(B, key, t, y + h - 0.045, y + h, top, top, top, collide=False)
    prism_col(B, g, y, y + h, tag_of(front))
    return g


def prism_col(B, g, y0, y1, tag=0):
    """Collision of a prism alone."""
    for p in polygons(g):
        for r in (p.exterior, *p.interiors):
            c = shapely.get_coordinates(shapely.simplify(r, 0.03))
            for a, b in zip(c, c[1:]):
                B.col.quad((a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1]), tag)
        B.col.flat(p, y1, tag)


def gates(R, p, q, n=None):
    """Row of access gates from p to q: waist-high housings with glass wings that stand open."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    d = (q - p) / L
    n = n or max(1, int(L / 1.05))
    yaw, step = math.atan2(d[1], d[0]), L / n
    f = np.array([-d[1], d[0]])
    m = R.mesh
    for i in range(n + 1):
        c = p + d * step * i
        R.solid_box("metal_brushed", c, 0, 0.98, 0.18, 1.35, yaw)
        m.box("plastic_black", c[0], c[1], R.y + 0.98, R.y + 1.0, 0.2, 1.38, yaw, "b")
        for s in (-0.55, 0.55):
            k = c + f * s
            m.box("led_blue", k[0], k[1], R.y + 1.0, R.y + 1.006, 0.05, 0.12, yaw, "b")
        if i < n:
            for sg, o in ((1, c), (-1, c + d * step)):
                k = o + d * sg * 0.1 + f * 0.12
                m.box("glass_frosted", k[0], k[1], R.y + 0.25, R.y + 0.95, 0.02, 0.36, yaw)
            R.clear(c + d * step / 2, step - 0.2, 3.2, yaw)


def ring_lamp(R, c, r, y, k=1.6, w=0.12, color=None, n=28, rose=0.0, wire=0.005):
    """Ring of light hanging from the ceiling: glowing underside, white housing. rose: radius of the plate at the ceiling that its cables come from, if any. wire: half their thickness."""
    m, key = R.mesh, R.key
    t = np.linspace(0, 2 * math.pi, n + 1)
    e = np.stack([np.cos(t), np.zeros(n + 1), np.sin(t)], 1)
    o = np.array([c[0], y, c[1]])
    i = np.arange(n)
    idx = np.concatenate([np.stack([i, i + 1, i + n + 2], 1), np.stack([i, i + n + 2, i + n + 1], 1)])
    for mat, r0, y0, r1, y1, nn in (("light_panel", r - w / 2, 0, r + w / 2, 0, (0, -1, 0)), ("metal_white", r + w / 2, 0, r + w / 2, 0.09, None),
                                    ("metal_white", r - w / 2, 0, r - w / 2, 0.09, -1), ("metal_white", r - w / 2, 0.09, r + w / 2, 0.09, (0, 1, 0))):
        pos = np.concatenate([o + e * r0 + (0, y0, 0), o + e * r1 + (0, y1, 0)])
        nr = np.tile(nn, (2 * n + 2, 1)) if isinstance(nn, tuple) else np.concatenate([e, e]) * (nn or 1)
        m.tris(mat, pos, nr.astype(float), np.concatenate([np.stack([t * r, t * 0], 1), np.stack([t * r, t * 0 + 0.1], 1)]), m._wind(pos, nr, idx))
    top = R.s.top
    for a in (0.5, 2.6, 4.7):
        q = (c[0] + math.cos(a) * r, c[1] + math.sin(a) * r)
        m.tube("metal_grey", (q[0], y + 0.08, q[1]), (c[0] + math.cos(a) * 0.1, top, c[1] + math.sin(a) * 0.1), wire, 3 if wire < 0.006 else 5)
    if rose:
        m.cylinder("metal_white", c[0], c[1], top - 0.035, top, rose, 20)
        m.disc("metal_white", c[0], top - 0.035, c[1], rose, 20, False)
    s = max(3, round(2 * math.pi * r / 1.5))
    for j in range(s):
        a = 2 * math.pi * j / s
        R.B.light(c[0] + math.cos(a) * r, y - 0.04, c[1] + math.sin(a) * r, key, k * 3.4 / s, 7.5, color or (1.0, 0.95, 0.88), (0.3, 0.3))


def baffles(R, g, y, h=0.3, pitch=0.6, axis=0.0, mat="fabric_grey", t=0.035):
    """Felt baffles or wood slats: parallel upright boards under the ceiling, inside the polygon g."""
    a = math.radians(axis)
    d, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = shapely.get_coordinates(g)
    u, v = c @ d, c @ n
    m = R.mesh
    for x in np.arange(v.min() + pitch / 2, v.max(), pitch):
        ln = shapely.intersection(g, LineString([d * (u.min() - 1) + n * x, d * (u.max() + 1) + n * x]))
        for s in getattr(ln, "geoms", [ln]):
            q = shapely.get_coordinates(s)
            if len(q) > 1 and np.hypot(*(q[-1] - q[0])) > 0.3:
                m.beam(mat, (q[0][0], y + h / 2, q[0][1]), (q[-1][0], y + h / 2, q[-1][1]), t, h, skip="t")


def cloud(R, g, y, mat="acoustic_tile", side="metal_white", t=0.06):
    """Floating ceiling panel."""
    prism(R.B, R.key, g, y, y + t, side, side, mat, collide=False)


def pool_table(R, p, yaw, lamp=True):
    """Pool table of 2.6 x 1.45 m with pockets, cushions, round balls and a cue, about 300 triangles."""
    p = np.asarray(p, float)
    if not R.put_box(p, 2.64, 1.5, yaw, 0.85):
        return False
    m, y, r, f, rnd = R.mesh, R.y, right(yaw), fwd(yaw), R.rnd
    P = lambda a, b: p + r * a + f * b
    m.box("wood_dark", p[0], p[1], y + 0.58, y + 0.77, 2.44, 1.28, yaw)
    for a in (-1, 1):
        for b in (-1, 1):
            k = P(a * 0.98, b * 0.44)
            m.box("wood_dark", k[0], k[1], y, y + 0.58, 0.17, 0.17, yaw, "tb")
    m.facing("carpet_blue", *[(k[0], y + 0.79, k[1]) for k in (P(-1.2, -0.62), P(1.2, -0.62), P(1.2, 0.62), P(-1.2, 0.62))], (0, 1, 0), ((0, 0), (2.4, 0), (2.4, 1.24), (0, 1.24)))
    for a, b, w, d in ((0, 0.685, 2.64, 0.13), (0, -0.685, 2.64, 0.13), (1.255, 0, 0.13, 1.24), (-1.255, 0, 0.13, 1.24)):
        k = P(a, b)
        m.box("wood_dark", k[0], k[1], y + 0.74, y + 0.84, w, d, yaw)
    for a, b, w, d in ((-0.59, 0.6, 1.0, 0.05), (0.59, 0.6, 1.0, 0.05), (-0.59, -0.6, 1.0, 0.05), (0.59, -0.6, 1.0, 0.05), (1.17, 0, 0.05, 1.0), (-1.17, 0, 0.05, 1.0)):      # cushions between the pockets
        k = P(a, b)
        m.box("carpet_blue", k[0], k[1], y + 0.79, y + 0.828, w, d, yaw, "b")
    for a in (-1, 0, 1):
        for b in (-1, 1):
            k = P(a * 1.15, b * (0.585 if a else 0.61))
            m.disc("plastic_black", k[0], y + 0.794, k[1], 0.058, 10)
    q, mats = [], ("plastic_white", "plastic_red", "drywall_yellow", "plastic_blue", "plastic_black", "int_wall_orange", "int_wall_green", "int_wall_purple", "plastic_red")
    while len(q) < len(mats):
        k = (rnd.uniform(-1.02, 1.02), rnd.uniform(-0.46, 0.46))
        if all(math.hypot(k[0] - o[0], k[1] - o[1]) > 0.09 for o in q):
            q.append(k)
    for k, mat in zip(q, mats):
        b = 0.03
        turned(R.B, R.key, P(*k), y + 0.79 + b, [(0.0, -b), (0.8 * b, -0.6 * b), (b, 0.0), (0.8 * b, 0.6 * b), (0.0, b)], mat, 8)
    a, b = P(-0.5, 0.18), P(0.95, 0.78)
    m.tube("wood_oak", (a[0], y + 0.845, a[1]), (b[0], y + 0.862, b[1]), 0.012, 5)
    R.B.col.box(p[0], p[1], y, y + 0.84, 2.64, 1.5, yaw, TAG["wood"])
    if lamp:
        R.fixture(p, "pendant", yaw, 2.4)
    return True


def booth(R, p, yaw, mat="metal_black", inside="fabric_grey"):
    """Single phone booth with a glass front; opens towards -forward, like all furniture."""
    p = np.asarray(p, float)
    if not R.put_box(p, 1.1, 1.1, yaw, 2.2):
        return False
    m, y, r, f = R.mesh, R.y, right(yaw), fwd(yaw)
    at = lambda a, b: p + r * a - f * b                                    # b > 0 towards the back
    for a, b, w, d in ((-0.52, 0, 0.06, 1.1), (0.52, 0, 0.06, 1.1), (0, 0.52, 1.0, 0.06)):
        k = at(a, b)
        m.box(mat, k[0], k[1], y, y + 2.2, w, d, yaw, "b")
        i = at(a * 0.93, b * 0.93)
        m.box(inside, i[0], i[1], y + 0.02, y + 2.1, w * 0.95 if w > 0.5 else 0.012, d * 0.95 if d > 0.5 else 0.012, yaw, "tb")
    m.box(mat, p[0], p[1], y + 2.1, y + 2.2, 1.0, 1.0, yaw)
    k = at(0, -0.5)
    m.box("glass_clear", k[0], k[1], y + 0.03, y + 2.08, 0.96, 0.015, yaw, "tblr")
    k = at(0, 0.3)
    m.box("wood_oak", k[0], k[1], y + 1.02, y + 1.05, 0.96, 0.36, yaw)
    m.box("light_panel", p[0], p[1], y + 2.085, y + 2.1, 0.3, 0.3, yaw, "tlrfk")
    R.B.light(p[0], y + 2.05, p[1], R.key, 1.2, 3.0, size=(0.3, 0.3))
    R.B.col.box(p[0], p[1], y, y + 2.2, 1.1, 1.1, yaw, TAG["metal"])
    return True


def letters(R, text, p, r, y, h, mat="int_text_dark"):
    """Large lettering on a wall or a fascia: p = plan point of the centre, r = reading direction, y = height of the middle."""
    R.B.sign(R.mesh, text, p, r, y, h, mat)


# ---------------------------------------------------------------- shop fittings

GOODS = ("plastic_red", "plastic_blue", "int_metal_yellow", "int_metal_orange", "int_metal_teal", "plastic_white", "cardboard", "int_wall_green", "int_wall_pink", "int_wall_navy", "int_wall_lime", "paper_white")


def goods(R, c, r, f, y, L, depth, h, n):
    """Row of packages on a shelf. c: middle of the shelf, r: along it, f: towards the customer."""
    m, x = R.mesh, -L / 2 + 0.03
    a = math.atan2(r[1], r[0])
    while x < L / 2 - 0.1:
        w = R.rnd.uniform(0.08, 0.2)
        if x + w > L / 2 - 0.02:
            break
        if R.rnd.random() > 0.07:
            k, hh = c + r * (x + w / 2) - f * R.rnd.uniform(0, 0.05), h * R.rnd.uniform(0.45, 0.9)
            m.box(R.rnd.choice(GOODS), k[0], k[1], y, y + hh, w - 0.012, depth * 0.8, a, "b")
        x += w


def gondola(R, p, L, yaw, h=1.45, mat="metal_white"):
    """Free-standing shop shelf, open on both sides; its long side runs across the direction yaw."""
    p = np.asarray(p, float)
    if not R.put_box(p, L, 0.86, yaw, h):
        return False
    m, y, r, f = R.mesh, R.y, right(yaw), fwd(yaw)
    m.box(mat, p[0], p[1], y, y + 0.14, L, 0.84, yaw, "b")
    m.box(mat, p[0], p[1], y + 0.14, y + h, L, 0.04, yaw, "b")
    tiers = 4 if h > 1.3 else 3
    for t in range(tiers):
        yy, d = y + 0.14 + t * (h - 0.2) / tiers, 0.38 if t == 0 else 0.33
        for s in (1, -1):
            k = p + f * s * (0.02 + d / 2)
            if t:
                m.box(mat, k[0], k[1], yy - 0.025, yy, L, d, yaw, "")
                e = p + f * s * (0.02 + d + 0.004)
                q, w = e + r * s * -L / 2, e + r * s * L / 2
                m.vrect("plastic_red", *((q, w) if s < 0 else (w, q))[::-1], yy - 0.035, yy + 0.012)
            goods(R, k, r, f * s, yy, L, d, (h - 0.2) / tiers - 0.03, 0)
    R.B.col.box(p[0], p[1], y, y + h, L, 0.8, yaw, TAG["metal"])
    return True


def coolers(R, e, a, b, w=0.8, h=2.05, d=0.72):
    """Row of glass-door refrigerators along the wall e between a and b."""
    n = int((b - a) / w)
    m, y = R.mesh, R.y
    for i in range(n):
        s = (a + b) / 2 + (i - (n - 1) / 2) * w
        p = e.at(s, d / 2 + 0.03)
        if not R.put_box(p, w, d, e.yaw, h):
            continue
        r, f = right(e.yaw), fwd(e.yaw)
        for o, ww, dd, y0, y1 in ((r * (w / 2 - 0.02), 0.04, d, 0, h), (r * -(w / 2 - 0.02), 0.04, d, 0, h), (f * -(d / 2 - 0.02), w, 0.04, 0, h), (f * 0, w, d, 0, 0.2), (f * 0, w, d, h - 0.2, h)):
            k = p + o
            m.box("metal_black" if y1 - y0 > 1 else "plastic_black", k[0], k[1], y + y0, y + y1, ww, dd, e.yaw, "b" if y0 == 0 else "")
        for t in range(4):
            yy = y + 0.24 + t * 0.4
            m.box("metal_white", *(p - f * 0.05), yy - 0.015, yy, w - 0.08, d - 0.16, e.yaw, "")
            for q in range(5):
                if R.rnd.random() > 0.06:
                    k = p + r * ((q - 2) * 0.138) + f * (d / 2 - 0.24)
                    m.box(GOODS[(i * 3 + t * 2 + q // 2) % 6], k[0], k[1], yy, yy + (0.2 if (t + i) % 2 else 0.28), 0.085, 0.24, e.yaw, "b")
        k = p - f * (d / 2 - 0.045)
        m.box("light_panel", k[0] + f[0] * 0.02, k[1] + f[1] * 0.02, y + h - 0.24, y + h - 0.21, w - 0.12, 0.05, e.yaw)
        q = p + f * (d / 2 - 0.012)
        m.vrect("glass_clear", q + r * (w / 2 - 0.05), q - r * (w / 2 - 0.05), y + 0.22, y + h - 0.22)
        g = q + r * (w / 2 - 0.09) + f * 0.03
        m.box("chrome", g[0], g[1], y + 0.8, y + 1.3, 0.02, 0.03, e.yaw)
        R.B.sign(m, ("COLD DRINKS", "MILK + JUICE", "SNACKS", "SANDWICHES")[i % 4], p + f * (d / 2 + 0.003), -r, y + h - 0.1, 0.07, "int_text_white")
        R.B.col.box(p[0], p[1], y, y + h, w, d, e.yaw, TAG["metal"])
        if i % 2 == 0:
            R.B.light(p[0] + f[0] * 0.5, y + 1.7, p[1] + f[1] * 0.5, R.key, 1.1, 3.5, (0.85, 0.95, 1.0), (0.6, 0.6))
