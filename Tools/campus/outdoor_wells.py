"""Ways out of yards that houses enclose completely.

Whoever drops into such a yard from the sky would be stuck. Yards with room for it get a steel fire escape up to a roof from
which one can jump into the street; narrow shafts between houses are roofed over at the height of the lowest parapet.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, box

from outdoor_mesh import dir_yaw
from outdoor_parts import railing, stair, unit
from outdoor_site import At

L = ("tile", "wells")
WARM = (1.0, 0.84, 0.62)
STEEL, TREAD = "metal_black", "metal_galvanized"
GO, LAND, LANE = 0.27, 1.3, 1.2
DEEP = 2 * LANE + 0.15
STEPS = [(0.03, 167.88, -45.0)]                 # x, z, degrees: a barrier in front of a low wall, to climb out of the wedge between busway ramp and railway


def find(l, bounds):
    """(polygon, [(top, polygon of the house, open to the street)]) of every enclosed yard."""
    houses = [(p.height, p.footprint) for k, p in l.plans.items() if k != "ruggles_station"] + [(m.y + m.h, m.poly) for m in l.masses]
    solid = shapely.union_all([g.buffer(0) for _, g in houses]).buffer(0.32, join_style="mitre")          # nobody fits through 64 cm
    free = [g for g in shapely.get_parts(box(*bounds).difference(solid)) if g.area > 0.6]
    street = max(free, key=lambda g: g.area)
    doors = shapely.MultiPoint([(d.position[0], d.position[2]) for p in l.plans.values() for d in p.doors])
    out = []
    for g in free:
        if g is street or g.distance(doors) < 1.2:
            continue
        near = sorted(((h, q, q.distance(street) < 0.7) for h, q in houses if q.distance(g) < 0.7), key=lambda v: v[0])
        if near:
            out.append((g, near))
    return out


def place(yard, near):
    """The best wall for a fire escape: (height, middle, direction out of the wall, number of flights, length of a flight)."""
    room = yard.buffer(0.30, join_style="mitre")
    for top, house, street in near:
        if not street or top > 26:
            continue
        n = max(1, math.ceil(top / 3.2))
        run = (math.ceil(top / n / 0.19) - 1) * GO
        c, best = np.array(shapely.geometry.polygon.orient(room, 1.0).exterior.coords), None
        for p, q in zip(c[:-1], c[1:]):
            ln = np.linalg.norm(q - p)
            if ln < run + 2 * LAND + 0.4 or house.distance(Point((p + q) / 2)) > 0.12:
                continue
            u = (q - p) / ln
            v = np.array([-u[1], u[0]])                              # counter-clockwise ring: the yard is on the left
            for s in (0.5, 0.3, 0.7):
                m = p + u * np.clip(ln * s, run / 2 + LAND + 0.2, ln - run / 2 - LAND - 0.2)
                e = u * (run / 2 + LAND)
                if room.buffer(0.02).contains(shapely.Polygon([m - e + v * 0.05, m + e + v * 0.05, m + e + v * (DEEP + 0.9), m - e + v * (DEEP + 0.9)])):
                    if best is None or ln > best[0]:
                        best = (ln, (top, m, v, n, run))
                    break
        if best:
            return best[1]
    return None


def plan_(l):
    """[(yard, houses, stair or None)] of all enclosed yards, worked out once."""
    if not hasattr(l, "wells"):
        from outdoor import PLAY
        l.wells = [(g, near, place(g, near) if g.area > 32 else None) for g, near in find(l, PLAY)]
    return l.wells


def footprints(l):
    """Ground that the fire escapes need, for the furniture to keep away from."""
    out = []
    for _, _, way in plan_(l):
        if way:
            _, m, v, _, run = way
            e = np.array([v[1], -v[0]]) * (run / 2 + LAND + 0.3)
            out.append(shapely.Polygon([m - e, m + e, m + e + v * (DEEP + 1.4), m - e + v * (DEEP + 1.4)]))
    return out


def escape(S, P, top, m, v, n, run):
    """Zigzag stair of steel along a wall; local axes: a along the wall, b into the wall."""
    y = P.y(*m)
    t = At(S, L, m[0], y, m[1], dir_yaw(*v))
    top = top + 0.03 - y
    h, x = top / n, run / 2
    lane = (-0.05 - LANE - 0.05 - LANE / 2, -0.05 - LANE / 2)
    for i in range(n):
        sg, b = (1, lane[0]) if i % 2 == 0 else (-1, lane[1])
        stair(S, L, TREAD, t.p(-sg * x, i * h, b), t.dir(sg, 0), LANE, h, GO, int(round(run / GO)) + 1, nosing="tactile_yellow", side_mat=STEEL, tag="metal", thick=0.22)
        yy, last = (i + 1) * h, i == n - 1
        c = sg * (x + LAND / 2)
        b0, b1 = -DEEP, (0.62 if last else -0.05)
        t.box(TREAD, (c, yy - 0.04, (b0 + b1) / 2), (LAND / 2, 0.04, (b1 - b0) / 2), tag="metal")
        for bb in (b0 + 0.05, -0.10):
            t.box(STEEL, (c, yy - 0.15, bb), (LAND / 2, 0.07, 0.04))
        e = sg * (x + LAND - 0.04)
        railing(S, L, STEEL, t.pts([(sg * (x + 0.05), yy, b0 + 0.04), (e, yy, b0 + 0.04), (e, yy, -0.12)]), rails=(1.05, 0.55))
        for q in ((lane[0] - LANE / 2 + 0.04,) if i % 2 == 0 else (lane[1] - LANE / 2 + 0.02,)):
            railing(S, L, STEEL, t.pts([(-sg * x, i * h + 0.12, q), (sg * x, yy, q)]), rails=(1.05, 0.55), post=2.0)
        if last:                                                    # nobody falls down between the lanes
            railing(S, L, STEEL, t.pts([(sg * (x + 0.02), yy, b0 + 0.04), (sg * (x + 0.02), yy, lane[0] + LANE / 2)] if i % 2 else [(sg * (x + 0.02), yy, lane[1] - LANE / 2), (sg * (x + 0.02), yy, -0.10)]), rails=(1.05, 0.55))
    for a in (-x - LAND + 0.05, -x, x, x + LAND - 0.05):
        t.box(STEEL, (a, top / 2 - 0.05, -DEEP + 0.03), (0.045, top / 2 - 0.05, 0.045), tag="metal", skip="-y")
    t.box("light_warm", (x + 0.9, 2.55, -0.07), (0.10, 0.07, 0.06))
    S.light(L, t.p(x + 0.9, 2.45, -0.3), WARM, 14.0, 13)
    P.block(t.rect(-x - LAND - 0.2, x + LAND + 0.2, -DEEP - 1.2, 0.1), top)
    return t


def furnish(S, P, yard, rng):
    """A few bins and planters as cover. No loot: nobody gets in here on foot."""
    inner = yard.buffer(-1.6)
    if inner.is_empty:
        return
    ring = max(shapely.get_parts(inner), key=lambda g: g.area).exterior
    kinds = ["dumpster", "trash_bin", "planter", "dumpster", "trash_bin"]
    for k in range(min(len(kinds), int(yard.area / 60) + 1)):
        for _ in range(12):
            s = rng.uniform(0, ring.length)
            q, w = ring.interpolate(s), ring.interpolate(s + 0.5)
            if P.put(L, kinds[k], q.x, q.y, dir_yaw(*unit(np.array([-(w.y - q.y), w.x - q.x]))), 0.4, cover=1.2):
                break


def build(S, l, ground):
    P, rng = S.furniture.p, np.random.default_rng(61)
    S.section(L, "exterior", 900)
    stairs, roofs = [], []
    for yard, near, way in plan_(l):
        c = yard.representative_point()
        if way:
            escape(S, P, *way)
            furnish(S, P, yard, rng)
            stairs.append((round(c.x), round(c.y), round(way[0])))
        elif yard.area < 160:
            top, g = near[0][0], yard.buffer(0.31, join_style="mitre")
            S.prism(L, "roof_gravel", g, top - 0.35, top + 0.01, side="metal_grey", tag="concrete")
            roofs.append((round(c.x), round(c.y), round(top)))
        else:
            print("  outdoor: enclosed yard without a way out at", round(c.x), round(c.y), round(yard.area), "m2")
    for x, z, a in STEPS:
        S.put(L, "barrier", x, P.y(x, z), z, math.radians(a))
        P.block(Point(x, z).buffer(1.0), 1.0)
    print("  outdoor: fire escapes", *stairs, "| roofed shafts", *roofs)
