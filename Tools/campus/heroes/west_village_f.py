"""West Village F: walls of pale stone with corners, lounges and a stair of glass, a roof terrace on the wide middle part in front of storey 7, and a steel
stair that leads from there along the wall up to the roof of the north bar, as in the floor plan.

Storeys 3 to 7 have the outlines of the floor plans, the two below them that of the map, so the walls of the two differ by up to a hand's width. A string
course covers that joint, and all strips where one storey stands back from the next or reaches over it are closed, however narrow.
"""
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

import plan as P
import wvf_plan
from meshkit import DOWN, FRONT, LEFT, RIGHT, TAGS

MITRE = dict(join_style="mitre", mitre_limit=4)
ROOF = ("roof",)
STONE, STEEL, TREAD = "limestone", "bld_panel_slate", "metal_galvanized"
RAIL = 1.07


def build(b):
    way = Way(b)
    free, keep = b.zone_for_kit, {7: way.terrace.buffer(0.8), 8: way.arrival}
    b.zone_for_kit = lambda d: free(d).difference(keep[d.level]) if d.level in keep else free(d)        # no fans and coolers where people walk and sit
    close_parapets(b)
    cut_parapets(b)
    b.facades()
    glass_corners(b)
    b.bands()
    b.roofs(b.p.decks)                                                           # only these: the ledges follow
    parapet_ends(b)
    ledges(b)
    string_course(b)
    b.overhangs()
    b.penthouse()
    b.kit()
    b.entrances()
    b.doors()
    b.names()
    stair(b, way)
    terrace(b, way)


# ---------------------------------------------------------------- walls

def close_parapets(b):
    """The parapet also goes along the shortest walls, which the shell leaves out."""
    for i, t in b.tops.items():
        ln = b.p.edge_info[i].length
        k = b.tops[b.prev[i]][-1][2]
        if ln < 0.6 and t == [(0.0, ln, None)] and k is not None and k is b.tops[b.next[i]][0][2]:
            b.tops[i] = [(0.0, ln, k)]


def cut_parapets(b, lap=0.02):
    """A parapet that meets the wall of a storey above ends there, with the slant of that wall. The shell cuts it on the half angle of the corner, as if it went
    on round it: a long tip of stone would stand on the sill of a glass wall and in the room behind it."""
    p, ext, slant = b.p, b.ext, {}
    for i, t in b.tops.items():
        e, st = p.edge_info[i], b.styled(i)
        if e.band + 1 == len(p.bands):
            continue
        wall, pt, (cm, ch, cp) = p.bands[e.band + 1].polygon.buffer(-lap, **MITRE), st["pt"], st["coping"]
        for s, j, x in ((0, b.prev[i], 0.0), (-1, b.next[i], e.length)):
            k, g = t[s][2], 1 if s else -1
            if k is None or b.tops[j][-1 - s][2] is k:
                continue

            def reach(d):
                line = LineString([b.fr_point(i, q, d) for q in (e.length / 2, x + g * 0.7)])
                hit = line.intersection(wall)
                return x if hit.is_empty else e.length / 2 + g * Point(line.coords[0]).distance(hit)
            a, c = g * max(g * reach(0.0), g * x + 0.001), reach(pt)
            if g * (ext(i, *t[s][:2], pt)[-s] - c) < 0.05:                              # it ends in front of the wall, or in it
                continue
            t[s] = (a, t[s][1], k) if g < 0 else (t[s][0], a, k)
            slant[i, a] = v = (c - a) / pt
            for y0, y1, m, d0, d1 in ((k.y, k.y + k.parapet - ch, b.skin(k.y - 0.1, st), 0.0, pt), (k.y + k.parapet - ch, k.y + k.parapet, cm, -cp, pt + 0.03)):
                (x0, z0), (x1, z1) = (b.fr_point(i, a + v * d, d) for d in (d0, d1)[::g])       # its end, seen through the glass
                b.mesh(b.cell[i]).quads(m, [[(x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0)]])

    def cut(i, x0, x1, d):
        a, c = ext(i, x0, x1, d)
        return x0 + d * slant[i, x0] if (i, x0) in slant else a, x1 + d * slant[i, x1] if (i, x1) in slant else c
    b.ext = cut


def parapet_ends(b):
    """Where the tip of a wall above cuts a low parapet in two, one looks into its ends: a face for each."""
    for i, t in b.tops.items():
        ln, st = b.p.edge_info[i].length, b.styled(i)
        for x, side, k in [q for x0, x1, k in t if k for q in ((x0, LEFT, k), (x1, RIGHT, k))]:
            if 0.01 < x < ln - 0.01:
                b.faces.add((b.cell[i], "full"), b.skin(k.y - 0.1, st), i, side, x, x, k.y, k.y + k.parapet - st["coping"][1], 0.0, st["pt"])


def glass_corners(b):
    """Metal over the slim piers between two glass walls that meet at an angle, through all storeys that have glass there."""
    p, st = b.p, b.st
    m, at = st["frame"], {}
    for i, e in enumerate(p.edges):
        j, l = b.prev[i], p.bands[p.edge_info[i].band].l0
        o = next((o for o in b.by_edge.get((i, l), []) if o.group == "curtain" and o.x0 < 0.4), None)
        q = next((q for q in b.by_edge.get((j, l), []) if q.group == "curtain" and q.x1 > p.edge_info[j].length - 0.4), None)
        if l >= wvf_plan.FIRST and o and q and o.x0 > 0.005:
            at.setdefault(l, []).append((e[:2], i, j, o, q))
    for l, row in at.items():
        band = p.bands[p.edge_info[row[0][1]].band]
        for c, i, j, o, q in row:
            over, under = (any(math.dist(c, k[0]) < 0.1 for k in at.get(n, ())) for n in (l + 1, l - 1))
            y0, y1 = band.y0 if under else b.floor[l].y + o.sill, band.y1 if over else b.floor[l].y + o.head
            ln, lap, out, f = p.edge_info[j].length, 0.012, 0.012, st["depth"] - st["groups"]["curtain"]["proud"]
            for w, x0, x1, side in ((i, 0.0, o.x0 + lap, RIGHT), (j, q.x1 - lap, ln, LEFT)):
                a, c_ = b.ext(w, x0, x1, -out)
                ends = ("" if over else "u") + ("" if under else "d")
                b.faces.course((b.cell[w], "full"), m, w, a, c_, x0, x1, y0, y1, -out, 0.0, "f" + ends)
                b.faces.add((b.cell[w], "full"), m, w, side, x1 if side == RIGHT else x0, x1 if side == RIGHT else x0, y0, y1, -out, f)
                b.faces.add((b.cell[w], "mid"), m, w, FRONT, a, c_, y0, y1, -out)


def strips(g):
    """All polygons of a shape that are wider than a few millimetres."""
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and not q.buffer(-0.002).is_empty]


def roofed(b, lo):
    """What the flat roofs on top of a storey cover: the shell draws them a little beyond the deck, up to the walls."""
    return unary_union([k.polygon.buffer(0.03, **MITRE) for k in b.p.decks if k.level == lo.l1 + 1]).intersection(lo.polygon)


def ledges(b):
    """Narrow strips where a storey stands back from the one below it or reaches over it get a cover or an underside of stone. The flat roofs and the large
    undersides are drawn by the shell, the joint above storey 2 by the string course."""
    m, bands = b.mesh(ROOF), b.p.bands
    for lo, hi in zip(bands[1:], bands[2:]):
        for q in strips(lo.polygon.difference(hi.polygon).difference(roofed(b, lo))):
            m.flat(b.st["coping"][0], q, lo.y1 + 0.001)
        big = [q for q in P.polygons(hi.polygon.difference(lo.polygon.buffer(0.05, join_style="mitre"))) if not q.buffer(-0.02, join_style="mitre").is_empty]
        drawn = unary_union([q.buffer(0.12, join_style="mitre") for q in big]) if big else Polygon()
        for q in strips(hi.polygon.difference(lo.polygon).difference(drawn)):
            m.flat(b.st["coping"][0], q, hi.y0 - 0.001, up=False)


def string_course(b, h=0.2):
    """A band of limestone below storey 3. Its front follows both outlines at once, its top and its underside reach back to the walls."""
    lo, hi = b.p.bands[:2]
    both = unary_union([lo.polygon, hi.polygon])
    ring = P.orient(P.largest(both.buffer(0.25, **MITRE).buffer(-0.19, **MITRE)).simplify(0.03), -1.0)
    y0, y1, m = hi.y0 - h, hi.y0, b.mesh(ROOF)
    c = list(ring.exterior.coords)
    for a, e in zip(c, c[1:]):
        f = b.fr.add(a, e)
        for g in ("full", "mid"):
            b.faces.add((b.cell_of((a[0] + e[0]) / 2, (a[1] + e[1]) / 2), g), STONE, f, FRONT, 0.0, b.fr.len[f], y0, y1, 0.0)
    for q in strips(ring.difference(hi.polygon).difference(roofed(b, lo))):
        m.flat(STONE, q, y1 + 0.001)
    for q in strips(ring.difference(lo.polygon)):
        m.flat(STONE, q, y0, up=False)


# ---------------------------------------------------------------- the stair outside

class Way:
    """Measures of the stair, and what has to stay free of machines. at(t, u, y): the point at distance t along the wall of the stair, u in front of it and at
    height y. The lowest riser stands at t0, the highest one at t1, and the landing reaches from there to t2."""

    def __init__(self, b):
        p, s = b.p, wvf_plan.STAIR
        self.wall, self.t0, self.t1, corner, g0, g1 = wvf_plan.roof_stair(p)
        self.a, self.d, self.out, self.length = p.edge_frame(self.wall)
        self.low, self.high = (next(k for k in p.decks if k.level == l) for l in (7, 8))
        self.n, self.td, self.t2 = s["n"], s["tread"], self.t1 + s["landing"]
        self.u0, self.u1, self.h = 0.04, 0.04 + s["w"], (self.high.y - self.low.y) / s["n"]
        self.yaw, self.slope = math.atan2(self.d[1], self.d[0]), self.h / self.td
        self.arrival = Point(b.fr_point(corner, (g0 + g1) / 2, 0.0)).buffer(3.6)
        self.terrace = P.largest(self.low.polygon.buffer(-b.st["pt"] - 0.02, **MITRE).intersection(self.area(-30.0, self.t2 + 1.7, -4.0, 12.3)))
        self.top = P.largest(self.area(self.t1, self.t2, -1.2, self.u1).difference(p.bands[p.floor(7).band].polygon))              # the landing, up to the wall behind it

    def at(self, t, u, y=0.0):
        return np.array([self.a[0] + self.d[0] * t + self.out[0] * u, y, self.a[1] + self.d[1] * t + self.out[1] * u])

    def area(self, t0, t1, u0, u1):
        return Polygon([self.at(t, u)[[0, 2]] for t, u in ((t0, u0), (t1, u0), (t1, u1), (t0, u1))])

    def nose(self, t):
        """Height of the line over the front edges of the treads."""
        return self.low.y + self.h + (t - self.t0) * self.slope

    def back(self, t):
        """How far in front of the wall the landing begins, negative where the wall turns away."""
        return self.u1 - LineString([self.at(t, -1.2)[[0, 2]], self.at(t, self.u1)[[0, 2]]]).intersection(self.top).length


def stair(b, w):
    """Steel stair with open risers between two stringers, its landing, and the guards. It rests on posts and on the wall."""
    m, far, col, at, nose = b.mesh(ROOF), b.mesh(ROOF, "far"), b.col, w.at, w.nose
    t0, t1, t2, u0, u1, y0, y1 = w.t0, w.t1, w.t2, w.u0, w.u1, w.low.y, w.high.y
    middle, half = (u0 + u1) / 2, (u1 - u0) / 2 - 0.05
    for q in range(w.n - 1):
        m.box(TREAD, at(t0 + (q + 0.5) * w.td - 0.01, middle, y0 + (q + 1) * w.h - 0.02), (w.td / 2 + 0.01, 0.02, half), w.yaw, "tbew")
    k = math.hypot(1.0, w.slope)
    for u in (u0 + 0.025, u1 - 0.025):                                            # the upper edge of the stringers is the line over the treads
        a, e = t0 - 0.06, t1 + 0.135 * w.slope / k
        m.beam(STEEL, at(a, u, nose(a) - 0.135 * k), at(e, u, nose(e) - 0.135 * k), 0.05, 0.27)
    far.quads(STEEL, [[at(t0, u1, y0), at(t1, u1, y1 - 0.2), at(t1, u1, y1), at(t0, u1, y0 + w.h)], [at(t0, u0, y0 + w.h), at(t0, u1, y0 + w.h), at(t1, u1, y1), at(t1, u0, y1)],
                      [at(t1, u0, y1 - 0.2), at(t1, u1, y1 - 0.2), at(t0, u1, y0), at(t0, u0, y0)]])
    for g in (m, far):
        g.flat(TREAD, w.top, y1)
        g.flat(STEEL, w.top, y1 - 0.06, up=False)
    end = w.back(t2 - 0.03)
    m.beam(STEEL, at(t1, u1 - 0.018, y1 - 0.105), at(t2, u1 - 0.018, y1 - 0.105), 0.05, 0.27)
    m.beam(STEEL, at(t2 - 0.025, end, y1 - 0.105), at(t2 - 0.025, u1 - 0.043, y1 - 0.105), 0.05, 0.27, caps=False)
    m.beam(STEEL, at(t1 + 0.025, w.back(t1 + 0.03), y1 - 0.13), at(t1 + 0.025, u1 - 0.043, y1 - 0.13), 0.05, 0.22, caps=False)
    for t, u, y in ((t0 + (t1 - t0) * 0.55, u1 - 0.025, None), (t1 + 0.06, u1 - 0.06, y1 - 0.2), (t2 - 0.06, u1 - 0.06, y1 - 0.2)):
        (x, _, z), y = at(t, u), y or nose(t) - 0.2
        m.box(STEEL, (x, (y0 + y) / 2, z), (0.045, (y - y0) / 2, 0.045), w.yaw, "tnsew")
        m.box(STEEL, (x, y0 + 0.015, z), (0.12, 0.015, 0.12), w.yaw, "tnsew")
        col.box((x, (y0 + y) / 2, z), (0.045, (y - y0) / 2, 0.045), w.yaw, "metal")
    # guards: on the open side of the flight and round the landing, and a rail on the wall
    u, z = u1 - 0.025, t2 - 0.025
    for v, t in ((RAIL, 0.05), (0.80, 0.022), (0.55, 0.022), (0.30, 0.022)):
        k = t2 if v == RAIL else z                                                # only the top rail covers the post at the corner
        for a, e in ((at(t0 + 0.03, u, nose(t0 + 0.03)), at(t1, u, y1)), (at(t1, u, y1), at(k, u, y1)), (at(z, u - 0.025, y1), at(z, end, y1))):
            m.beam(STEEL, a + (0, v, 0), e + (0, v, 0), t, caps=v == RAIL)
    for q in [*(at(t, u, nose(t)) for t in np.linspace(t0 + 0.05, t1, 5)), at(z, u, y1), at(z, end + 0.0225, y1)]:
        m.beam(STEEL, q - (0, 0.03, 0), q + (0, RAIL, 0), 0.045)
    lean(col, at(t0, u, nose(t0)), at(t1, u, y1), RAIL)
    for a, e, turn in ((at(t1, u, y1), at(t2, u, y1), 0.0), (at(z, u, y1), at(z, end, y1), math.pi / 2)):
        col.box((a + e) / 2 + (0, RAIL / 2, 0), (math.dist(a, e) / 2, RAIL / 2, 0.03), w.yaw + turn, "metal")
    a, e = t0 + 0.05, w.length - 0.15
    m.beam(STEEL, at(a, 0.09, nose(a) + 0.92), at(e, 0.09, nose(e) + 0.92), 0.04)
    for t in np.linspace(a + 0.3, e - 0.3, 4):
        m.beam(STEEL, at(t, 0.0, nose(t) + 0.86), at(t, 0.09, nose(t) + 0.905), 0.022, caps=False)
    lamp(b, w.wall, 0.55, y0 + 2.5)
    # what one walks on
    col.steps(at(t0, middle, y0), w.d[:2], half, w.h, w.td, w.n, "metal", 0.05)
    col.flat(w.top.buffer(0.03, **MITRE), y1, "metal")


def lamp(b, i, x, y):
    """Flat light on a wall that shines down."""
    c, o = b.cell[i][:2], b.fr.point(i, x, -0.3)
    b.faces.box((c, "full"), STEEL, i, x - 0.15, x + 0.15, y, y + 0.09, -0.16, 0.0, sides="flru")
    b.faces.add((c, "full"), "light_warm", i, DOWN, x - 0.15, x + 0.15, y, y, -0.16, 0.0)
    b.light(0, (o[0], y - 0.1, o[1]), 7.0, (1.0, 0.80, 0.55), 2.0, c)


def lean(col, a, e, h, thick=0.03):
    """Collision of a guard over the sloped line from a to e: a box that leans with it."""
    v, m = e - a, (a + e) / 2
    run = math.hypot(v[0], v[2])
    turn, lift = -math.atan2(v[2], v[0]) / 2, math.atan2(v[1], run) / 2             # half angles, for the quaternion
    (s, c), (z, k) = (math.sin(turn), math.cos(turn)), (math.sin(lift), math.cos(lift))
    col.boxes.append(tuple(float(q) for q in (m[0], m[1] + h / 2, m[2], math.hypot(run, v[1]) / 2, h * math.cos(2 * lift) / 2, thick, s * z, s * k, c * z, c * k)))
    col.btag.append(TAGS["metal"])


# ---------------------------------------------------------------- the terrace

BEDS = ((-266.3, 168.4, 5.0, 1.3, 2), (-251.6, 168.9, 5.6, 1.3, -2))                      # x, z, length, depth, turn in degrees
SEATS = (("chair_adirondack_cream", -272.9, 165.2, 250), ("chair_adirondack", -273.6, 166.9, 246), ("chair_adirondack_cream", -274.3, 168.7, 252),
         ("bench_campus_wood", -251.0, 170.2, 178), ("bench_campus_wood", -266.6, 166.9, 2), ("planter", -268.4, 164.2, 40), ("planter", -245.2, 164.6, 95),
         ("planter", -245.4, 167.7, 85), ("trash_bin", -264.6, 161.65, 0))                 # prop, x, z, where it faces in degrees
TABLES = ((-257.9, 166.6, 20), (-253.9, 165.9, 75), (-249.4, 166.2, 130))


def terrace(b, w):
    """Grey pavers with a light walk from the door to the stair, two raised beds, tables and chairs, and a rail on top of the parapet. The way from the door
    to the stair stays free, more than 2.5 m wide, and the east part of the roof is for the machines."""
    d, m, y = w.low, b.mesh(ROOF), w.low.y + 0.015
    walk = w.terrace.intersection(w.area(-9.4, w.t0 + 0.2, 0.25, 2.25))
    m.flat("world_paver_light", walk, y)
    m.flat("paver_grey", w.terrace.difference(walk), y)
    edge = LineString([w.at(w.t2 + 1.67, u)[[0, 2]] for u in (0.0, 20.0)]).intersection(w.terrace)                   # east of it the bare roof goes on
    m.beam(STEEL, *[(x, d.y + 0.01, z) for x, z in edge.coords], 0.05, 0.03)
    for x, z, k, dp, a in BEDS:
        bed(b, x, z, k, dp, math.radians(a), y)
    for name, x, z, a in SEATS:
        put(b, name, x, z, y, math.radians(a))
    for k, (x, z, a) in enumerate(TABLES):
        put(b, "table_round", x, z, y, math.radians(a))
        for j in range(3):
            g = math.radians(a + 120 * j + 9 * (j - k))
            put(b, "chair_cafe_black", x + 0.84 * math.sin(g), z - 0.84 * math.cos(g), y, g + math.pi)
    rail(b, d)
    for o in b.p.openings:
        if o.group == "roof":
            lamp(b, o.edge, (o.x0 + o.x1) / 2, d.y + o.head + 0.3)
            b.faces.box((ROOF, "full"), TREAD, o.edge, o.x0, o.x1, d.y, d.y + 0.009, -0.05, b.p.wall, sides="fbu")          # threshold, just below the leaf


def bed(b, x, z, w, dp, yaw, y, h=0.5, t=0.03):
    """Raised bed of rusty steel with shrubs."""
    m, (c, s) = b.mesh(ROOF), (math.cos(yaw), math.sin(yaw))
    at = lambda u, v, k: (x + c * u - s * v, y + k, z + s * u + c * v)
    for u, v, p, q in ((0, t - dp / 2, w / 2, t), (0, dp / 2 - t, w / 2, t), (t - w / 2, 0, t, dp / 2 - 2 * t), (w / 2 - t, 0, t, dp / 2 - 2 * t)):
        m.box("world_weathering_steel", at(u, v, h / 2), (p, h / 2, q), yaw, "tnsew" if p > t else "tew")
    m.flat("mulch", Polygon([at(u, v, 0)[::2] for u, v in ((-w / 2, -dp / 2), (w / 2, -dp / 2), (w / 2, dp / 2), (-w / 2, dp / 2))]), y + h - 0.06)
    b.col.box(at(0, 0, h / 2), (w / 2, h / 2, dp / 2), yaw, "metal")
    for k, u in enumerate(np.linspace(0.7 - w / 2, w / 2 - 0.7, 4)):
        put(b, "shrub", *at(u, 0.12 * (-1) ** k, 0)[::2], y + h - 0.06, 1.9 * k + x, 0.75 + 0.08 * (k % 3))


def put(b, name, x, z, y, yaw, k=1.0):
    """A prop on the roof; yaw 0 faces north."""
    c, s = math.cos(yaw) * k, math.sin(yaw) * k
    b.section(ROOF)
    b.part.instances.append((name, (c, 0.0, -s, x, 0.0, k, 0.0, y, s, 0.0, c, z), list(b.secs).index(ROOF)))


def rail(b, d, h=1.12, w=0.02):
    """Slim rail on the parapet round a roof."""
    y0, y1, c = d.y + d.parapet, d.y + h, b.st["pt"] / 2
    for i, tops in b.tops.items():
        for x0, x1, k in tops:
            if k is not d:
                continue
            a, e = b.ext(i, x0, x1, c)
            b.faces.box((ROOF, "full"), STEEL, i, a - w / 2, e + w / 2, y1 - 2 * w, y1, c - w, c + w, sides="fbud")
            x = np.linspace(a, e, max(1, round((e - a) / 1.9)) + 1)[:-1] + 0.03
            for q in x:
                b.faces.box((ROOF, "full"), STEEL, i, q - w, q + w, y0, y1 - 2 * w, c - w, c + w, sides="fblr")
            b.col.frame_box(b.fr, i, x0, x1, y0, y1, c - 0.05, c + 0.05, "metal")
