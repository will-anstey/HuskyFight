"""Pedestrian bridges over the railway: the weathering-steel bridge from Snell Library to the upper floors of the science buildings with its
curved platform, ramp, stairs and elevator, the concrete footbridge at Columbus Garage and the one at Camden Street.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import outdoor_frame as F
from outdoor_mesh import COOL, WARM, dir_yaw
from outdoor_osm import resample, smooth
from outdoor_parts import column, decal, glass_rail, railing, shaft, slab, stair, unit

K = "isec_bridge"
DK, UN = (K, "deck"), (K, "below")
RUST, DECK, STONE = "world_weathering_steel", "concrete_sidewalk", "granite_grey"
Y_NORTH = 4.60                                  # 27 risers above the plaza at Snell Library
HALF, LEAN = 3.05, math.tan(math.radians(10))
MAIN = [(10.04, 104.35), (13.23, 112.17), (16.97, 119.49), (20.89, 125.88), (24.61, 131.16), (29.6, 137.1), (34.1, 141.9), (39.2, 146.3), (45.2, 150.7), (51.5, 154.6), (55.9, 156.9), (59.5, 158.4), (64.5, 160.7)]     # 1.5 m west of the map at the library, whose corner would stand in the deck
ARC = [(64.5, 160.7), (71.0, 154.7), (76.8, 148.6), (80.1, 143.1), (82.7, 136.8), (86.8, 130.5), (91.9, 126.5), (95.9, 125.8), (100.9, 128.0), (106.2, 132.2)]
RAMP = [(73.3, 165.9), (88, 174), (105, 188), (112, 204), (117.9, 227.9)]
HEAD = np.array([10.04, 104.35]), unit(np.array([11.5, 104.0]) - np.array([7.2, 86.3]))      # north end of the deck, direction of climbing
STAIR_TOP, STAIR_DOWN = np.array([78.4, 164.9]), unit(np.array([22.3, 5.8]))
SIDE = np.array([STAIR_DOWN[1], -STAIR_DOWN[0]])
LANDING = 1.6                                   # level part between the stair and the span
SOLID = 2.3                                     # ramps lower than this stand on solid walls
OVER = 3.6                                      # height of the two concrete footbridges
GARAGE = [(164.1, 47.6), (158.4, 44.1), (137.7, 25.3), (135.8, 23.4)]
G_RAMP = [(158.4, 44.1), (133.5, 71.6), (135.5, 73.5), (152.6, 54.8)]
C_RAMP = [(135.8, 23.4), (160.3, -1.9), (162.2, -0.1), (139.6, 23.3)]
CAMDEN = [(299.6, -160.3), (323.4, -137.3)]


class Way:
    """Walkway with a height along its centreline. pts: (x, z, y)."""

    def __init__(self, pts, half, step=1.5, rounds=2, cut=2.2):
        p = np.array(pts, float)
        self.xz, self.t, self.s = resample(smooth(p[:, :2], rounds, cut) if len(p) > 2 and rounds else p[:, :2], step)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
        self.y = np.interp(self.s * s[-1] / self.s[-1], s, p[:, 2])
        self.r, self.half = np.c_[-self.t[:, 1], self.t[:, 0]], half

    def at(self, d, dy=0.0, i=slice(None)):
        """Points at the offset d to the right and dy above the surface."""
        q = self.xz + self.r * d
        return np.c_[q[:, 0], self.y + dy, q[:, 1]][i]

    def point(self, s, d=0.0, dy=0.0):
        q = [np.interp(s, self.s, v) for v in (self.xz[:, 0], self.xz[:, 1], self.r[:, 0], self.r[:, 1], self.y)]
        return np.array([q[0] + q[2] * d, q[4] + dy, q[1] + q[3] * d])

    def flat(self, s, d=0.0):
        return self.point(s, d)[[0, 2]]

    def poly(self, a=None, b=None, i=slice(None)):
        a, b = self.at(-self.half if a is None else a, 0, i), self.at(self.half if b is None else b, 0, i)
        return Polygon(np.r_[a, b[::-1]][:, [0, 2]]).buffer(0)


def levels(plans):
    """Second floors of the two science buildings: the bridge and the Arc, and the terrace of the café."""
    return float(plans["isec"].floor(2).y), float(plans["exp"].floor(2).y)


def ways(plans):
    y, e = levels(plans)
    run = lambda p: np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(p), axis=0).T))]
    leg = lambda pts, k: [(*p, v) for p, v in zip(pts, k)]
    s = run(RAMP)
    return dict(main=Way(leg(MAIN, np.interp(run(MAIN), (0, 12, 45, 68, 81), (Y_NORTH, Y_NORTH + 0.06, y + 0.28, y + 0.06, y))), HALF), arc=Way(leg(ARC, [y] * len(ARC)), 3.0),
                link=Way([(64.5, 160.7, y), (73.3, 165.9, e)], 1.7), ramp=Way(leg(RAMP, e * (1 - s / s[-1])), 1.5),
                garage=Way(leg(GARAGE, [OVER] * 4), 1.25, rounds=0), g_ramp=Way(leg(G_RAMP, (OVER, 1.52, 1.40, 0.0)), 1.2, rounds=0), c_ramp=Way(leg(C_RAMP, (OVER, 1.82, 1.70, 0.0)), 1.2, rounds=0),
                camden=Way(leg(CAMDEN, [OVER] * 2), 1.25))


def quad(o, f, a0, a1, b0, b1):
    """Rectangle from o: a along f, b to the left of it."""
    n = np.array([f[1], -f[0]])
    return Polygon([o + f * a + n * b for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))])


def head(a, b):
    """Point at the north end: a along the deck, b to the left of somebody who walks up."""
    o, f = HEAD
    return o + f * a + np.array([f[1], -f[0]]) * b


# stairs of the footbridges: top (x, z), direction down
_down = lambda p, d: (np.array(p) + unit(np.array(d)) * 1.25, unit(np.array(d)))
SMALL = dict(garage=_down((158.4, 44.1), (9.8, -10.7)), campus=_down((135.8, 23.4), (-0.696, 0.718)), north=_down(CAMDEN[0], (-0.69, 0.72)), south=_down(CAMDEN[1], (-0.69, 0.72)))
FLIGHT = 9 * 0.31 + 1.91 + 10 * 0.31            # run of these stairs with one landing


def risers(y):
    n = int(math.ceil(y / 0.171))
    return [n - 2 * (n // 3), n // 3, n // 3]


def granite_run(y):
    return (sum(risers(y)) - 3) * 0.33 + 2 * 2.2


def plates_of(plans):
    """Outlines of the two level parts between the buildings."""
    w = ways(plans)
    main, arc, link, ramp = (w[k] for k in ("main", "arc", "link", "ramp"))
    built = shapely.union_all([plans[i].footprint for i in ("isec", "exp")]).buffer(0.03, join_style="mitre")
    e1 = main.flat(main.s[-1], HALF)
    top = STAIR_TOP + SIDE * 1.75, STAIR_TOP - SIDE * 1.75
    cut = shapely.union_all([main.poly(), link.poly(), built]).buffer(0.004).union(ramp.poly(-ramp.half - 0.045, ramp.half + 0.045))
    upper = Polygon([main.flat(main.s[-1]), (73.2, 157.1), STAIR_TOP + SIDE * 5.4, *top, (74.6, 165.4), link.flat(link.s[-1])])
    cafe = Polygon([e1, link.flat(link.s[-1]), *[ramp.flat(s, 1.0) for s in np.linspace(0.5, 15.5, 11)], ramp.flat(15.5, 1.5), (83.0, 182.6), (69.3, 170.7)])
    big = lambda g: max(shapely.get_parts(g), key=shapely.area)
    return big(shapely.union_all([arc.poly(-3.0, 3.3), upper.buffer(0.01)]).difference(cut)), big(cafe.buffer(0).difference(cut))


def feet(plans):
    """Everything that stands on the ground as a solid block. The terrain leaves these places out."""
    w = ways(plans)
    out = [quad(*HEAD, -18.2, -LANDING + 0.02, -2.2, 2.2), quad(*HEAD, 0.41 - 1.2, 0.41 + 1.2, 5.77 - 1.2, 5.77 + 1.2)]
    for k in ("ramp", "g_ramp", "c_ramp"):
        i = np.where(w[k].y < SOLID)[0]
        out.append(w[k].poly(i=slice(i[0], i[-1] + 1)))
    out += [quad(o, d, 0.0, FLIGHT, -1.0, 1.0) for o, d in SMALL.values()]
    return out + [quad(STAIR_TOP, STAIR_DOWN, 0.02, granite_run(levels(plans)[0]), -1.75, 7.2)]


def outlines(plans):
    """All decks and stairs for the map."""
    w = ways(plans)
    return [w[k].poly() for k in ("main", "link", "ramp", "garage", "g_ramp", "c_ramp", "camden")] + [*plates_of(plans), quad(*HEAD, -18.2, 0, -2.2, 2.2), quad(STAIR_TOP, STAIR_DOWN, 0, granite_run(levels(plans)[0]), -1.75, 1.75)] + \
        [quad(o, d, 0.0, FLIGHT, -1.0, 1.0) for o, d in SMALL.values()]


class Bridges:
    def __init__(self, S, l):
        self.S, self.l, self.P = S, l, S.furniture.p
        self.w, (self.y, self.e) = ways(l.plans), levels(l.plans)
        self.upper, self.cafe = plates_of(l.plans)
        S.names[K] = "Pedestrian bridge"
        S.section(DK, "exterior")
        S.section(UN, "exterior", 260)
        self.rng = np.random.default_rng(3)

    def build(self):
        w = self.w
        self.main()
        self.north()
        self.plaza()
        self.ramp(w["ramp"], RUST, DECK, 1.12)
        self.granite()
        self.garage()
        self.camden()
        for g in (w["main"].poly(-HALF - 0.9, HALF + 0.9), self.upper, self.cafe, w["link"].poly(), w["garage"].poly(), w["camden"].poly(), *(w[k].poly(i=w[k].y >= SOLID) for k in ("ramp", "g_ramp", "c_ramp"))):
            self.P.block(g, 12.0, 2.9)

    # ---- parts -----------------------------------------------------------------------------------------------------
    def tone(self):
        return (int(self.rng.integers(205, 256)), int(self.rng.integers(10, 110)), 0, int(self.rng.integers(70, 190)))

    def plates(self, w, side, height, below, s0, s1, pitch, width, turn, mat=RUST):
        """Overlapping upright steel plates that lean outwards, each turned a little so that the edges throw shadows."""
        S, n = self.S, max(1, int(round((s1 - s0) / pitch)))
        p = (s1 - s0) / n
        for k in range(n):
            a = s0 + k * p
            b = min(a + width * p / pitch, s1)
            h = height((a + b) / 2) + self.rng.uniform(-0.05, 0.05)
            q = lambda s, o, dy: w.point(s, side * (w.half + o + LEAN * dy), dy)
            out = np.array([q(a, 0.05, -below), q(b, 0.05 + turn, -below)]), np.array([q(a, 0.05, h), q(b, 0.05 + turn, h)])
            ins = np.array([q(a, 0.0, -below), q(b, turn, -below)]), np.array([q(a, 0.0, h), q(b, turn, h)])
            C = self.tone()
            S.strip(DK, mat, *out, flip=side < 0, C=C)
            S.strip(DK, mat, *ins, flip=side > 0, C=C)
            S.strip(DK, mat, out[1], ins[1], flip=side < 0, C=C)
            for i in (0, 1):
                S.flat(DK, mat, [out[0][i], ins[0][i], ins[1][i], out[1][i]], double=True, C=C)
            S.cquad(K, ins[0][0], ins[0][1], ins[1][1], ins[1][0], "metal")

    def main(self):
        """The span: concrete deck between two leaning parapets, girders below, warm light at the foot of the tall side."""
        S, w = self.S, self.w["main"]
        L = w.s[-1]
        S.strip(DK, DECK, w.at(-HALF), w.at(HALF), flip=True, tag="concrete")
        S.strip(UN, RUST, w.at(-HALF, -0.36), w.at(HALF, -0.36), tag="metal")
        for sg, h in ((1, 1.05), (-1, 0.75)):
            S.wall(UN, RUST, w.xz, sg * 2.75 - 0.24, sg * 2.75 + 0.24, w.y - h, w.y - 0.34, sides="ab", under=True, tag="metal")
        for s in np.arange(1.2, L, 3.1):
            S.beam(UN, RUST, w.point(s, -2.5, -0.6), w.point(s, 2.5, -0.6), 0.24, 0.5)
        tall = lambda s: float(np.interp(s, (0, 9, 26, 42, 60, 72, L), (1.25, 1.5, 3.3, 5.3, 5.0, 2.6, 1.45)))
        low = lambda s: float(np.interp(s, (0, 14, 42, 62, L), (1.25, 1.35, 2.15, 2.0, 1.35)))
        self.plates(w, 1, tall, 0.95, 0.0, L, 1.22, 1.27, 0.09)
        near = self.upper.buffer(0.02)
        end = next((s for s in np.arange(L - 12, L, 0.1) if near.distance(Point(w.flat(s, -HALF))) < 0.05), L)
        s0, n = 1.8, int(round((end - 1.8) / 1.04))
        p = (end - s0) / n
        self.plates(w, -1, low, 0.62, s0, end, p, 0.44, 0.17)
        for k in range(n):                                           # laminated glass between the narrow plates
            a, b = s0 + k * p + 0.40, min(s0 + (k + 1) * p + 0.03, end)
            h = low((a + b) / 2) - 0.12
            q = lambda s, dy: w.point(s, -(HALF + 0.09 + LEAN * dy), dy)
            S.strip(DK, "glass_clear", np.array([q(a, 0.06), q(b, 0.06)]), np.array([q(a, h), q(b, h)]), flip=True, tag="glass")
        for sg, a, b in ((1, 0.2, L - 0.1), (-1, 2.0, end - 0.1)):
            P = np.array([w.point(s, sg * (HALF - 0.09)) for s in np.linspace(a, b, int((b - a) / 1.6) + 1)])
            S.tube(DK, "metal_brushed", P + (0, 0.93, 0), 0.022, 7)
            for q in P[::2]:
                S.box(DK, "metal_brushed", q + (0, 0.46, 0), (0.012, 0.46, 0.012), skip="-y+y")
        for s in np.arange(2.2, L - 1, 3.9):
            a, b = [np.array([w.point(q, HALF - 0.012, y) for q in (s - 1.7, s + 1.7)]) for y in (0.05, 0.12)]
            S.strip(DK, "light_warm", a, b, flip=True)
            S.light(DK, w.point(s, HALF - 0.3, 0.22), WARM, 3.2, 6.5)
        # piers: at the lawn, before the wall of the cut, between the Orange Line and track 3, behind the other wall
        for s, y, a, b in ((14.5, -0.3, 0.35, 2.1), (37.2, -0.3, 0.45, 2.5), (51.4, F.BALLAST - 0.2, 0.32, 2.3), (75.2, -0.3, 0.45, 2.5)):
            c, t = w.point(s), w.point(s + 0.5) - w.point(s - 0.5)
            u = F.ST if y < -1 else np.array([-t[2], t[0]])         # the pier in the cut runs along the tracks
            top = c[1] - 1.05
            S.box(UN, "concrete_board", (c[0], (y + top) / 2, c[2]), (a, (top - y) / 2, b), yaw=dir_yaw(*unit(u)), tag="concrete", skip="-y+y")
            S.beam(UN, "concrete_board", w.point(s, -2.9, -1.2), w.point(s, 2.9, -1.2), 1.0, 0.34, tag="concrete")
        for s, d in ((22.0, 2.45), (61.0, -2.4), (44.0, 2.4)):
            S.add_loot(K, *w.point(s, d), 0.8)

    def rest(self, mat, side, o, d, a0, a1, half, y):
        """Landing between two flights: its body stands 2 cm behind the last riser, so that no two faces share a plane."""
        self.S.prism(DK, mat, quad(o, d, a0, a1, -half, half), -0.3, y, walls=False, tag="concrete")
        self.S.prism(DK, side, quad(o, d, a0 + 0.02, a1 - 0.02, -half, half), -0.3, y, top=False, tag="concrete")

    def skins(self, w, mat, low, h, thick=0.09, tag="concrete", i=slice(None), sides=(-1, 1), caps=(0, -1)):
        """Side walls of a ramp: from the heights low up to h above its surface."""
        S = self.S
        for sg in sides:
            o, n, top = w.at(sg * (w.half + thick), 0, i), w.at(sg * w.half, 0, i), w.y[i] + h
            hi = lambda p: np.c_[p[:, 0], top, p[:, 2]]
            S.strip(DK, mat, np.c_[o[:, 0], low, o[:, 2]], hi(o), flip=sg < 0, tag=tag)
            S.strip(DK, mat, n, hi(n), flip=sg > 0, tag=tag)
            S.strip(DK, mat, hi(o), hi(n), flip=sg < 0)
            for k in caps:
                S.flat(DK, mat, [(o[k][0], low[k], o[k][2]), (n[k][0], low[k], n[k][2]), hi(n)[k], hi(o)[k]], double=True)

    def ramp(self, w, mat, deck, h, thick=0.36, piers=9.0):
        """Ramp that stands on solid walls where it is low and on columns where people fit below."""
        S = self.S
        S.strip(DK, deck, w.at(-w.half), w.at(w.half), flip=True, tag="concrete")
        k = int(np.where(w.y >= SOLID)[0][-1])
        i, j = slice(0, k + 1), slice(k, None)
        self.skins(w, mat, w.y[i] - thick - 0.1, h, i=i, caps=(0,))
        self.skins(w, mat, np.full(len(w.y) - k, -0.3), h, i=j)
        S.strip(UN, "concrete_smooth", w.at(-w.half, -thick, i), w.at(w.half, -thick, i), tag="concrete")
        a, b = w.at(-w.half)[k], w.at(w.half)[k]
        q = [np.array([a[0], -0.3, a[2]]), np.array([b[0], -0.3, b[2]]), b - (0, 0.05, 0), a - (0, 0.05, 0)]
        S.flat(UN, "concrete_board", q, double=True)
        S.cquad(K, *q, "concrete")
        for s in np.arange(piers * 0.6, w.s[k] - 2.5, piers):
            c = w.point(s)
            column(S, UN, "concrete_smooth", c[0], c[2], -0.2, c[1] - thick, 0.28, 14)
        for sg in (-1, 1):
            S.tube(DK, "metal_brushed", w.at(sg * (w.half - 0.08), 0.9), 0.021, 6)

    def side_stair(self, o, d, y, mat="concrete_smooth", side="concrete_panel"):
        """Straight stair with a landing half way. o: top (x, z), d: direction down."""
        S, h = self.S, y / 21
        f = o + d * FLIGHT
        m = stair(S, DK, mat, (f[0], 0.0, f[1]), -d, 2.0, 10 * h, 0.31, 10, sides="solid", nosing="tactile_yellow", side_mat=side)
        g = np.array([m[0], m[2]]) - d * 1.91
        self.rest(mat, side, np.array([m[0], m[2]]), -d, 0.0, 1.91, 1.0, m[1])
        t = stair(S, DK, mat, (g[0], m[1], g[1]), -d, 2.0, 11 * h, 0.31, 11, sides="solid", nosing="tactile_yellow", side_mat=side)
        S.prism(DK, side, quad(g, -d, 0.02, 3.09, -0.98, 0.98), -0.3, m[1], top=False, tag="concrete")
        e = np.array([-d[1], d[0]])
        for sg in (-1, 1):
            c = e * sg * 0.94
            railing(S, DK, "metal_galvanized", [(f[0] + c[0], h, f[1] + c[1]), (m[0] + c[0], m[1], m[2] + c[1]), (g[0] + c[0], m[1], g[1] + c[1]), (t[0] + c[0], t[1], t[2] + c[1])], 1.05, rails=(1.05, 0.7, 0.35), post=1.55)

    # ---- north end -------------------------------------------------------------------------------------------------
    def north(self):
        """Stair of 27 risers with two landings, elevator, level part in front of the span."""
        S, (o, f), y, w = self.S, HEAD, Y_NORTH, 4.2
        ring = [head(a, b) for a, b in ((-LANDING, -3.05), (0.9, -3.05), (0.9, 3.05), (1.75, 3.05), (1.75, 4.45), (-0.92, 4.45), (-0.92, 3.05), (-LANDING, 3.05))]
        slab(S, DK, Polygon(ring).difference(self.w["main"].poly().buffer(0.003)), y, 0.4, DECK, side=RUST, under="concrete_smooth", tag="concrete", angle=math.atan2(f[1], f[0]) + math.pi / 2)
        rise, going = y / 27, 0.36
        run = 8 * going
        gap = (18.2 - LANDING - 3 * run) / 2
        a, h = -18.22, 0.0
        line = [(a, rise)]
        for k in range(3):
            p = head(a, 0)
            stair(S, DK, STONE, (p[0], h, p[1]), f, w, 9 * rise, going, 9, sides="solid", side_mat=STONE)
            if k:                                                     # fill below the upper flights
                S.prism(DK, STONE, quad(o, f, a + 0.02, a + run, -w / 2 + 0.01, w / 2 - 0.01), -0.3, h, top=False, tag="concrete")
            a, h = a + run, h + 9 * rise
            line.append((a, h))
            if k < 2:
                self.rest(STONE, STONE, o, f, a, a + gap, w / 2, h)
                a += gap
                line.append((a, h))
        S.prism(DK, STONE, quad(o, f, a, -LANDING, -w / 2, w / 2), y - 0.1, y, walls=False, tag="concrete")
        path = lambda b: np.array([(*head(q, b), v) for q, v in line])[:, [0, 2, 1]]
        for sg in (-1, 1):
            P = path(sg * (w / 2 + 0.05))
            lo, hi, n = np.c_[P[:, 0], np.full(len(P), -0.3), P[:, 2]], P + (0, 1.05, 0), np.array([f[1], 0, -f[0]]) * sg * 0.03
            S.strip(DK, RUST, lo + n, hi + n, flip=sg > 0, tag="metal")
            S.strip(DK, RUST, lo - n, hi - n, flip=sg < 0, tag="metal")
            S.strip(DK, RUST, hi + n, hi - n, flip=sg > 0)
            for k in (0, -1):
                S.flat(DK, RUST, [lo[k] - n, lo[k] + n, hi[k] + n, hi[k] - n], double=True)
            S.tube(DK, "metal_brushed", P - n * 4.5 + (0, 0.92, 0), 0.021, 7)
        railing(S, DK, "metal_brushed", path(0), 0.92, rails=(0.92, 0.72), post=1.7)
        lift = lambda q: np.array([(p[0], y, p[1]) for p in q])
        for q in ([(-LANDING, 2.2), (-LANDING, 3.0), (-0.94, 3.0)], [(1.78, 4.4), (1.78, 3.1)], [(-LANDING, -2.2), (-LANDING, -3.0), (0, -3.0)]):
            glass_rail(S, K, DK, lift([head(*p) for p in q]))
        shaft(S, K, DK, "Bridge elevator", head(0.41, 5.77), -np.array([f[1], -f[0]]), [(1, "G", 0.0), (2, "2", y)])
        for a, b in ((-0.8, -2.5), (-0.8, 2.5)):
            p = head(a, b)
            column(S, UN, "concrete_smooth", p[0], p[1], -0.2, y - 0.4, 0.3, 14)
        p = head(3.5, 1.6)
        S.add_loot(K, p[0], self.P.y(*p), p[1], 0.4)

    # ---- upper plaza between the science buildings -----------------------------------------------------------------
    def plaza(self):
        """The Arc and, half a metre lower, the terrace of the café: plates on columns, level with the second floors."""
        S, l, y, e = self.S, self.l, self.y, self.e
        arc, main, ramp, link = (self.w[k] for k in ("arc", "main", "ramp", "link"))
        built = shapely.union_all([l.plans[i].footprint for i in ("isec", "exp")])
        for g, h in ((self.upper, y), (self.cafe, e)):
            slab(S, DK, g, h, 0.45, "world_paver_light", side=RUST, under="concrete_smooth", tag="concrete", angle=0.62)
        S.strip(DK, DECK, link.at(-link.half), link.at(link.half), flip=True, tag="concrete")
        S.strip(UN, "concrete_smooth", link.at(-link.half, -0.45), link.at(link.half, -0.45))
        for sg in (-1, 1):
            S.strip(DK, RUST, link.at(sg * link.half, -0.46), link.at(sg * link.half), flip=sg < 0, tag="metal")
        # solid steel wall towards the railway, down to the ground
        start = next(s for s in np.arange(0.5, 12, 0.1) if main.poly().distance(Point(arc.flat(s, -3.0))) > 0.3)
        self.plates(arc, -1, lambda s: 1.3, y + 0.3, start - 0.5, start + 40, 1.3, 1.35, 0.07)
        wall = LineString([arc.flat(s, -3.0) for s in np.linspace(start - 1.5, start + 40, 60)])
        top = STAIR_TOP + SIDE * 1.75, STAIR_TOP - SIDE * 1.75
        shut = shapely.union_all([LineString(top).buffer(0.2), wall.buffer(0.2), built.buffer(0.3), main.poly().buffer(0.06), link.poly().buffer(0.06), ramp.poly().buffer(0.2)])
        for g, h, other in ((self.upper, y, self.cafe), (self.cafe, e, self.upper)):
            free = shut.union(other.buffer(0.1))
            ring = np.array(shapely.segmentize(g.exterior, 1.0).coords)
            runs, cur = [], []
            for a, b in zip(ring[:-1], ring[1:]):
                if free.contains(Point((a + b) / 2)):
                    cur = []
                    continue
                if not cur:
                    cur = [a]
                    runs.append(cur)
                cur.append(b)
            if len(runs) > 1 and np.allclose(runs[0][0], runs[-1][-1]):
                runs[0] = runs.pop()[:-1] + runs[0]
            inner = g.buffer(-0.07).exterior
            for q in runs:
                q = np.array([inner.interpolate(inner.project(Point(p))).coords[0] for p in q])
                q = np.array(shapely.simplify(LineString(q), 0.03).coords)
                if LineString(q).length > 0.5:
                    glass_rail(S, K, DK, np.c_[q[:, 0], np.full(len(q), h), q[:, 1]])
        # columns below, clear of doors and of the way through
        keep = shapely.union_all([built.buffer(0.9), *(a.buffer(0.8) for _, a in l.aprons), quad(STAIR_TOP, STAIR_DOWN, -0.4, 16, -2.2, 7.8)])
        spots = [arc.flat(s, d) for s in np.arange(5.5, 52, 7.5) for d in (-1.9, 2.2)] + [(66.9, 164.4), (72.6, 163.2), (76.4, 161.4), (74.4, 170.6), (79.6, 174.2), (83.9, 177.4)]
        for p in spots:
            for g, h in ((self.upper, y), (self.cafe, e)):
                if g.buffer(-0.5).contains(Point(p)) and not keep.contains(Point(p)):
                    column(S, UN, "concrete_smooth", p[0], p[1], -0.2, h - 0.45, 0.33, 16)
        for p in [arc.flat(s, 0.2) for s in (6, 15, 24, 33, 42)] + [(70.6, 168.2), (78.0, 172.4)]:
            h = y if self.upper.contains(Point(p)) else e
            S.box(UN, "light_panel", (p[0], h - 0.48, p[1]), (0.6, 0.03, 0.14), yaw=0.6, skip="+y")
            S.light(UN, (p[0], h - 0.55, p[1]), COOL, 7.0, 12, kind=2, size=(1.2, 0.28))
        # planted oval with two conifers, seats, tables
        c, u = np.array([72.3, 160.5]), unit(np.array([0.77, -0.64]))
        v = np.array([-u[1], u[0]])
        el = lambda k: Polygon([c + u * math.cos(t) * 2.5 * k + v * math.sin(t) * 1.25 * k for t in np.linspace(0, 2 * math.pi, 25)[:-1]])
        S.prism(DK, RUST, el(1.0).difference(el(0.965)), y, y + 0.55, tag="metal", smooth=True)
        S.prism(DK, "mulch", el(0.97), y, y + 0.46, walls=False, tag="dirt")
        for d, s in ((-1.1, 0.42), (0.9, 0.36)):
            p = c + u * d
            S.put(DK, "tree_pine", p[0], y + 0.44, p[1], s * 9, s)
        for a in np.linspace(0, 6.28, 9)[:-1]:
            p = c + u * math.cos(a) * 1.75 + v * math.sin(a) * 0.85
            S.put(DK, "shrub", p[0], y + 0.42, p[1], a * 3, 0.6)
        S.put(DK, "phone_blue_light", 75.9, y, 158.4, dir_yaw(-0.77, 0.64))
        for s in (13.5, 22.0, 31.0):
            S.put(DK, "bench_campus_wood", *arc.point(s, -2.3), dir_yaw(*arc.r[int(np.argmin(abs(arc.s - s)))]))
        S.put(DK, "trash_bin", *arc.point(17.8, -2.4), 0.4)
        for x, z in ((75.0, 170.6), (79.6, 173.6)):
            S.put(DK, "table_cafe", x, e, z)
            for a in (0.5, 2.6, 4.7):
                S.put(DK, "chair_cafe", x + math.sin(a) * 0.66, e, z - math.cos(a) * 0.66, a + math.pi)
        for x, z in ((72.4, 169.3), (83.0, 175.8)):
            S.put(DK, "planter", x, e, z, 0.75)
        for p, a in (((70.0, y + (e - y) * 0.625 + 0.02, 162.0), 0.4), ((83.6, e, 178.0), 2.0), (arc.point(26, -2.2), 1.0), (arc.point(41, 1.4), 2.2)):
            S.add_loot(K, *p, a)
        for x, z in ((79.0, 151.0), (74.0, 167.4)):
            if self.P.free(x, z, 0.4):
                S.add_loot(K, x, self.P.y(x, z), z, 0.7)

    def granite(self):
        """Wide granite stair from the upper plaza down to the lower one, beside two lawn steps."""
        S, y, o, d = self.S, self.y, STAIR_TOP, STAIR_DOWN
        n = risers(y)
        h = y / sum(n)
        a, z = granite_run(y), 0.0
        line = [(a, h)]
        for k, m in enumerate(n):
            p = o + d * a
            stair(S, DK, STONE, (p[0], z, p[1]), -d, 3.5, m * h, 0.33, m, sides="solid", side_mat="concrete_panel")
            if k:
                S.prism(DK, "concrete_panel", quad(o, d, a - (m - 1) * 0.33, a - 0.02, -1.74, 1.74), -0.3, z, top=False, tag="concrete")
            a, z = a - (m - 1) * 0.33, z + m * h
            line.append((a, z))
            if k < 2:
                self.rest(STONE, "concrete_panel", o, d, a - 2.2, a, 1.75, z)
                a -= 2.2
                line.append((a, z))
        for b in (-1.66, 1.66):
            railing(S, DK, "metal_brushed", np.array([(*(o + d * q + SIDE * b), v) for q, v in line])[:, [0, 2, 1]], 0.95, rails=(0.95, 0.72), post=1.6)
        for a0, a1, t in ((0.03, 5.4, y * 0.62), (5.42, granite_run(y) - 0.6, y * 0.28)):
            q = quad(o, d, a0, a1, 1.82, 7.2).difference(self.l.plans["isec"].footprint.buffer(0.3))
            core = q.buffer(-0.3, join_style="mitre")
            S.prism(DK, "grass_lawn", core, -0.3, t, walls=False, tag="grass")
            S.prism(DK, STONE, q.difference(core), -0.3, t + 0.02, tag="concrete")

    # ---- concrete footbridges --------------------------------------------------------------------------------------
    def span(self, w, piers, mesh):
        """Simple concrete span with solid parapets and wire mesh above the tracks."""
        S = self.S
        S.strip(DK, "concrete_smooth", w.at(-w.half), w.at(w.half), flip=True, tag="concrete")
        S.strip(UN, "concrete_smooth", w.at(-w.half, -0.42), w.at(w.half, -0.42), tag="concrete")
        i0, i1 = (np.argmin(abs(w.s - q)) for q in mesh)              # the parapets leave the ends open for ramps and stairs
        self.skins(w, "concrete_panel", w.y[i0:i1 + 1] - 0.5, 1.05, i=slice(i0, i1 + 1))
        a, b = w.s[i0], w.s[i1]
        for sg in (-1, 1):
            P = np.array([w.point(s, sg * (w.half + 0.045), 1.05) for s in np.linspace(a, b, max(2, int((b - a) / 2.5)))])
            S.strip(DK, "world_chain_link", P, P + (0, 1.35, 0))
            for q in P:
                S.box(DK, "metal_galvanized", q + (0, 0.7, 0), (0.025, 0.7, 0.025), skip="-y")
            S.tube(DK, "metal_galvanized", P + (0, 1.38, 0), 0.022, 6)
            m, u = (P[0] + P[-1]) / 2, P[-1] - P[0]
            S.cbox(K, m + (0, 0.68, 0), (0.03, 0.68, np.linalg.norm(u) / 2), dir_yaw(u[0], u[2]), "metal")
        for s, y in piers:
            c = w.point(s)
            S.box(UN, "concrete_board", (c[0], (y + c[1] - 0.42) / 2, c[2]), (0.3, (c[1] - 0.42 - y) / 2, 0.95), yaw=F.STATION_YAW, tag="concrete", skip="-y+y")
        for s in np.arange(4.0, w.s[-1] - 2, 9.0):
            S.box(DK, "light_panel", w.point(s, w.half - 0.02, 0.86), (0.03, 0.05, 0.25), yaw=dir_yaw(*w.t[int(np.argmin(abs(w.s - s)))]))
            S.light(DK, w.point(s, w.half - 0.25, 0.9), COOL, 3.5, 7)

    def rim(self, pts, y):
        glass = np.array([(x, y, z) for x, z in pts])
        railing(self.S, DK, "metal_galvanized", glass, 1.05, rails=(1.05, 0.7, 0.35), post=1.3)

    def landing(self, c, d, r=1.25, y=OVER):
        """Square platform at the end of a footbridge. d: a direction along one of its sides."""
        g = quad(np.array(c), unit(np.array(d)), -r, r, -r, r)
        slab(self.S, DK, g, y + 0.012, 0.42, "concrete_smooth", tag="concrete")
        return g

    def garage(self):
        S, w = self.S, self.w["garage"]
        L, n = w.s[-1], w.t[-1]
        self.span(w, [(5.2, -0.3), (22.95, F.BALLAST - 0.2), (33.6, -0.3)], (8.4, 33.4))
        # from the end of the bridge through the wall onto the second level of the garage
        p = self.l.plans["columbus_garage"]
        a, b, m = p.opening_points(next(o for o in p.openings if o.group == "way"))
        a, b, m = np.array(a), np.array(b), np.array(m)
        ends = [w.flat(0.6, sg * (w.half - 0.01)) for sg in (-1, 1)]
        sill = shapely.MultiPoint([a, b, a + m * p.wall, b + m * p.wall, *ends]).convex_hull.difference(shapely.union_all([w.poly(), Polygon(p.footprint.exterior).difference(Polygon([a - m, b - m, b + m * p.wall, a + m * p.wall]))]))
        slab(S, DK, max(shapely.get_parts(sill), key=shapely.area), OVER, 0.42, "concrete_smooth")
        for k in ("g_ramp", "c_ramp"):
            self.ramp(self.w[k], "concrete_panel", "concrete_smooth", 1.05)
        for k in ("garage", "campus"):
            self.side_stair(*SMALL[k], OVER)
        for c, d in (((158.4, 44.1), SMALL["garage"][1]), ((135.8, 23.4), SMALL["campus"][1])):
            self.landing(c, d)
        e = np.array(GARAGE[-1]) + n * 1.22
        r = np.array([-n[1], n[0]])
        self.rim([e - r * 1.2, e + r * 1.2], OVER)
        for sg in (-1, 1):
            self.rim([w.flat(0.2, sg * 1.2), w.flat(5.2, sg * 1.2)], OVER)
        self.mural()
        for q in (self.w["g_ramp"].point(38.4), self.w["c_ramp"].point(36.2), w.point(18, 0.7)):
            S.add_loot(K, *q, 0.4)

    def mural(self):
        """Our own painting on the ramp wall towards the campus: winter hills, a low sun and a flight of birds."""
        S = self.S
        a, b = np.array(C_RAMP[0]), np.array(C_RAMP[1])
        d = unit(b - a)
        o = a + d * 24.0 + np.array([d[1], -d[0]]) * (1.2 + 0.09)
        r = np.array([-d[0], 0, -d[1]])
        x = np.linspace(-7.5, 7.5, 61)
        field = shapely.box(-7.5, 0.15, 7.5, 2.45)
        put = lambda m, g, k: decal(S, DK, m, g.intersection(field), (o[0], 0.0, o[1]), r, 0.012 + 0.006 * k)
        put("world_paint_navy", field, 0)
        put("world_paint_gold", Point(3.4, 1.55).buffer(0.62, 24), 1)
        for k, (y, amp, f, m) in enumerate(((1.35, 0.30, 0.75, "world_paint_teal"), (0.95, 0.26, 1.1, "world_paint_cream"), (0.55, 0.2, 1.6, "world_paint_red"))):
            t = y + amp * np.sin(x * f + 1.3 * k) + 0.12 * np.sin(x * f * 2.7 + k)
            put(m, Polygon(np.r_[np.c_[x, t], [(7.5, 0), (-7.5, 0)]]), 2 + k)
        for k in range(7):
            c = np.array([-5.6 + k * 0.95, 1.85 + 0.22 * math.sin(k * 1.2)])
            put("world_paint_cream", LineString([c + (-0.3, 0.1), c + (-0.1, 0.17), c, c + (0.12, 0.16), c + (0.32, 0.07)]).buffer(0.028), 5)

    def camden(self):
        S, w = self.S, self.w["camden"]
        L, t = w.s[-1], w.t[0]
        r = np.array([-t[1], t[0]])
        self.span(w, [(1.0, -0.3), (9.9, F.BALLAST - 0.2), (L - 1.0, -0.3)], (2.6, L - 2.6))
        for k, c, sg in (("north", CAMDEN[0], -1), ("south", CAMDEN[1], 1)):
            d = SMALL[k][1]
            self.side_stair(*SMALL[k], OVER)
            self.landing(c, d)
            e = np.array(c)
            f = -d                                                   # closed towards the side without a stair and at the end
            self.rim([e + f * 1.2 - t * sg * 1.2, e + f * 1.2 + t * sg * 1.2, e + d * 1.2 + t * sg * 1.2], OVER)
        S.add_loot(K, *w.point(L * 0.5, 0.6), 1.2)


def build(S, layout, ground):
    b = Bridges(S, layout)
    b.build()
    return b
