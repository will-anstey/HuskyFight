"""The court between Behrakis Center and West Village E: a garden on the roof of the parking garage, one storey above the street, with a walk in
the shape of an eye, lawns, trees, benches and lamps, and the two stairs outside that lead up to it.

Where walks and stairs run follows OpenStreetMap; planting, benches and lamps are our own. The paving is the roof of the garage (shell.py).
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, box

import garages
from outdoor_mesh import dir_yaw
from outdoor_parts import railing, stair

ID, K = "west_village_garage", "west_village_court"
LAWN, STEPS = (K, "lawn"), (K, "steps")
STONE = "granite_grey"

# Walks in the axes of the garage (metres): (width, points)
WEST = 3.4, [(6.1, 1.0), (5.4, 12.0), (4.8, 18.7), (4.4, 24.4)]
NORTH = 2.5, [(5.8, 5.4), (12.4, 5.8), (20.6, 8.2), (28.0, 11.6), (32.9, 13.2), (37.8, 13.9), (43.9, 14.0), (49.6, 13.1), (54.2, 11.4), (58.1, 9.0), (64.8, 4.6)]
SOUTH = 2.5, [(4.8, 18.7), (14.8, 20.6), (22.4, 20.9), (31.9, 21.6), (37.2, 22.4), (42.9, 22.5), (49.1, 21.0), (54.3, 17.8), (60.4, 12.7), (64.9, 7.2), (66.2, 4.4)]
CROSS = 2.2, [(14.8, 20.6), (20.6, 8.2)]
EAST = 2.4, [(64.6, 5.0), (70.5, 4.3), (77.2, 3.4)]
STAIR_HOUSE = box(24.4, 20.5, 28.6, 22.4)          # in front of the stair that comes up from the garage
TREES = [("tree_locust", 34.5, 17.6, 0.72), ("tree_small", 41.6, 18.5, 1.0), ("tree_locust", 48.6, 17.2, 0.68), ("tree_small", 27.0, 16.2, 0.95),
         ("tree_small", 11.0, 13.0, 1.0), ("tree_elm", 70.6, 14.2, 0.62), ("tree_small", 74.2, 20.6, 1.0), ("tree_small", 64.0, 20.8, 0.95), ("tree_small", 33.0, 7.0, 0.8), ("tree_small", 45.5, 7.4, 0.85)]
SHRUBS = [(x, 27.0) for x in np.arange(31.0, 70.0, 2.6)] + [(x, 2.3) for x in np.arange(22.0, 58.0, 3.1)]


def feet(plans):
    """Blocks of the stairs. The terrain leaves these places out."""
    out = []
    for c in plans[ID].climbs if ID in plans else ():
        o, n, h = c["top"], c["out"], c["w"] / 2
        r = np.array([-n[1], n[0]])
        out.append(shapely.Polygon([o + r * h, o - r * h, o - r * h + n * c["run"], o + r * h + n * c["run"]]))
    return out


class Court:
    def __init__(self, S, l):
        self.S, self.l, self.P, self.p = S, l, S.furniture.p, l.plans[ID]
        self.f, self.y = garages.frame(self.p), self.p.height
        S.names[K] = "West Village Court"
        S.section(LAWN, "exterior", 420)
        S.section(STEPS, "exterior", 420)

    def build(self):
        for c in self.p.climbs:
            self.climb(c)
        self.garden()

    def climb(self, c):
        """Granite stair from the street up to a gap in the parapet, with a handrail on both sides."""
        S, o, n, w = self.S, c["top"], c["out"], c["w"]
        q = o + n * c["run"]
        y = self.P.y(*(q + n * 0.4))
        stair(S, STEPS, STONE, (q[0], y, q[1]), -n, w, self.y - y, garages.GOING, c["n"], sides="solid", side_mat="concrete_smooth")
        r = np.array([-n[1], n[0]])
        for sg in (-1, 1):
            a, b = q + r * sg * (w / 2 - 0.07), o + r * sg * (w / 2 - 0.07)
            railing(S, STEPS, "metal_black", [(a[0], y + 0.08, a[1]), (b[0], self.y, b[1])], 0.95, rails=(0.95, 0.5), post=1.5)

    def garden(self):
        S, f, y, P = self.S, self.f, self.y, self.P
        deck = max(self.p.decks, key=lambda d: d.polygon.area).polygon
        walk = shapely.union_all([LineString(p).buffer(w / 2, cap_style="square" if w > 3 else "round") for w, p in (WEST, NORTH, SOUTH, CROSS, EAST)] + [Point(66.4, 5.8).buffer(3.6), Point(5.4, 12.0).buffer(3.0), STAIR_HOUSE])
        core = shapely.union_all([box(*c[1]).buffer(0.45, join_style="mitre") for c in garages.SPEC[ID]["cores"]])
        green = f.local_geom(deck).buffer(-0.75, join_style="mitre").difference(walk.union(core))
        beds = [g for g in shapely.get_parts(green.buffer(-0.6).buffer(0.6)) if g.area > 6.0]
        for g in beds:
            q = f.world_geom(g.simplify(0.02))
            lawn = q.buffer(-0.14, join_style="mitre")
            S.prism(LAWN, STONE, q.difference(lawn), y - 0.02, y + 0.12, tag="concrete")
            S.prism(LAWN, "grass_lawn", lawn, y, y + 0.09, walls=False, tag="grass")
        soil = shapely.union_all(beds).buffer(-0.5)
        for kind, x, z, k in TREES:
            if soil.contains(Point(x, z)):
                P.put(LAWN, P.model(kind, *f.world((x, z))), *f.world((x, z)), P.rng.uniform(0, 6.28), 0.5, 0, k, y + 0.07, force=True)
        for x, z in SHRUBS:
            if soil.contains(Point(x, z)):
                P.put(LAWN, "shrub", *f.world((x, z + P.rng.uniform(-0.2, 0.2))), P.rng.uniform(0, 6.28), 0.4, 0, P.rng.uniform(0.75, 1.0), y + 0.06, force=True)
        for (w, pts), side, off in ((NORTH, 1, 9.0), (SOUTH, -1, 13.0), (WEST, -1, 9.0)):
            ln = LineString(pts)
            for i, s in enumerate(np.arange(off, ln.length - 5.0, 7.5)):
                a, b = np.array(ln.interpolate(s - 0.5).coords[0]), np.array(ln.interpolate(s + 0.5).coords[0])
                r = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a) * side
                q = (a + b) / 2 + r * (w / 2 - (0.42 if i % 2 else 0.30))
                if walk.difference(ln.buffer(w / 2)).distance(Point(q)) < 1.0 or not walk.contains(Point(q)):
                    continue
                t = f.world(q - r) - f.world(q)                                           # towards the middle of the walk
                P.put(LAWN, "bench_campus_wood" if i % 2 else "lamp_campus", *f.world(q), dir_yaw(*t), 0.5, y=y, force=True)
        for x, z in ((8.6, 9.4), (63.4, 8.6)):
            P.put(LAWN, "trash_bin", *f.world((x - 0.4, z - 0.4)), 0.3, 0.4, y=y, force=True)
        for x, z in ((5.4, 14.6), (31.0, 14.4), (44.0, 19.6), (59.0, 10.6), (67.6, 6.8), (72.5, 17.5), (17.6, 14.4)):
            q = f.world((x, z))
            S.add_loot(K, q[0], y + (0.09 if shapely.union_all(beds).contains(Point(x, z)) else 0.0), q[1], P.rng.uniform(0, 6.28))


def build(S, layout, ground):
    if ID in layout.plans:
        Court(S, layout).build()
