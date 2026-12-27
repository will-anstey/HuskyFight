"""Everything that stands on the ground: trees, hedges, lamps, benches, bicycles, signs, cars, cover and loot spots.

Positions come from OpenStreetMap where it has them (benches, bicycle stands, bins, trees, signals) and otherwise from
rules along the paths, plazas and streets. `Placer` keeps things apart and out of walls, doors, paths and roads.
"""
import math
from collections import defaultdict

import numpy as np
import shapely
from shapely import STRtree

import outdoor_murals
import outdoor_wells
from outdoor_check import SLICES, Prop
from shapely.geometry import LineString, Point, Polygon

import outdoor_frame as F
import outdoor_sites as S
from outdoor_ground import X0, X1, Z0, Z1
from outdoor_mesh import PROPS, dir_yaw, yaw_dir
from outdoor_osm import resample
from outdoor_parts import unit

T, G, V = ("tile", "trees"), ("tile", "furniture"), ("tile", "vehicles")
GREEN = {"lawn", "bed", "wall_bed", "campus_lawn", "park", "housing_green", "front_garden", "field", "median_green", "island_green", "circle_green", "tree_pit"}
SOFT = GREEN - {"bed", "wall_bed", "front_garden", "tree_pit"}
HARD = {"walk", "walk_core", "walk_edge", "sidewalk", "walk_band", "forecourt", "yard", "door_walk", "sign_plaza", "median_walk", "platform", "isec_bands", "island"}
ROADS = {"road", "crosswalk", "line_white", "line_yellow", "bus_lane", "stop_line", "manhole", "brick_crossing", "tram_bed", "track_panel", "island_cut", "ramp", "ramp_flare", "tactile",
         "drive", "parking", "stall_line", "cabot_lane", "kerb"}

CARS = ["car_sedan", "car_sedan_black", "car_sedan_white", "car_sedan_red", "car_sedan_blue", "car_suv", "car_suv_white", "car_suv_red", "car_suv_blue", "car_suv_silver", "van"]
CAR_P = np.array([14, 11, 12, 5, 8, 12, 10, 4, 7, 11, 2], float)
CAR_P /= CAR_P.sum()
CHAIRS = ["chair_adirondack", "chair_adirondack_green", "chair_adirondack_blue", "chair_adirondack_red", "chair_adirondack_cream"]
CHAIRS = [c for c in CHAIRS if PROPS.get(c)["exists"]] or CHAIRS[:1]


# Several models of one species: neighbours never share one, so that rows do not look cloned.
# What may stand on a carriageway
ON_ROADS = ("car_", "van", "bus", "truck", "cone", "traffic", "barrier", "barricade", "manhole", "sign_", "lamp_street", "fence", "bollard", "bike_", "scooter", "dumpster", "snow")
VARIANTS = {k: [k] + [v for v in (k + "_b", k + "_c") if PROPS.get(v)["exists"]] for k in ("tree_locust", "tree_oak", "tree_maple", "tree_elm")}


class Placer:
    def __init__(self, scene, layout, ground, seed=7):
        self.S, self.l, self.g = scene, layout, ground
        self.rng = np.random.default_rng(seed)
        self.cell = defaultdict(list)
        self.names = np.array([r.name for r in ground.regions] + ["none"])
        l = layout
        self.walls = shapely.union_all([l.solid, l.void.buffer(0.35), l.train_zone])
        self.keep = shapely.union_all(outdoor_wells.footprints(l) + outdoor_murals.footprints() + [a.buffer(0.45) for _, a in l.aprons] + [q.buffer(0.3) for q in [f for f, *_ in l.ramps]] + [e["pad"] for e in l.exits]
                                      + [LineString(p).buffer(0.9, cap_style="flat") for _, p, _ in l.links])
        self.solid, self.track, self.track_tree = l.solid.buffer(-0.02), l.train_zone, l.train_zone.buffer(0.6)
        way_in = [self.front(d, deep=self.reach(plan, d)) for plan in l.plans.values() for d in plan.doors if len(plan.aprons)]
        self.doors = shapely.union_all([self.front(d) for plan in l.plans.values() for d in plan.doors]      # nothing stands in front of a door
                                       + [g.difference(l.asphalt) for g in way_in])                         # or at the foot of its stairs
        self.taken = defaultdict(list)        # (cell, cell, height band) -> [(outline, is a tree, is a bush)]
        for g in (self.walls, self.keep, self.solid, self.track, self.doors):
            shapely.prepare(g)
        self.species = defaultdict(list)      # 24 m cell -> [(x, z, species, model)]
        self.cover = []                       # (x, z, radius, facing) of things to hide behind
        self.count = defaultdict(int)
        self.off_road = []                    # props that would have stood on a carriageway
        for p in l.posts:
            self.mark(*p)

    @staticmethod
    def front(d, side=0.4, deep=3.0):
        """The ground in front of a door: its width and 0.4 m more on both sides, 3 m deep."""
        o, (x, _, z) = -yaw_dir(d.yaw), d.position
        n, w = np.array([-o[1], o[0]]), d.width / 2 + side
        return Polygon([(x + o[0] * a + n[0] * b, z + o[1] * a + n[1] * b) for a, b in ((-0.1, -w), (deep, -w), (deep, w), (-0.1, w))])

    @staticmethod
    def reach(plan, d):
        """From a door over its landing and stairs to 2.2 m beyond their foot."""
        o, p = -yaw_dir(d.yaw), np.array([d.position[0], d.position[2]])
        a = next((a for a in plan.aprons if a.buffer(0.1).contains(Point(p + o * 0.7))), None)
        far = [] if a is None else [float(np.dot(np.array(c[:2]) - p, o)) for g in shapely.get_parts(LineString([p, p + o * 40]).intersection(a)) for c in g.coords]
        return max(3.0, min(max(far), 14.0) + 2.2) if far else 3.0

    # ---- queries ---------------------------------------------------------------------------------------------------
    def at(self, x, z):
        """Names of the surfaces at points."""
        return self.names[self.g.locate(x, z)]

    def name(self, x, z):
        return self.at(x, z)[0]

    def y(self, x, z):
        return float(self.g.height(x, z)[0])

    def near(self, x, z, r):
        """True when something stands closer than the sum of the radii."""
        k = int(math.ceil((r + 3.2) / 4))
        i, j = int(x // 4), int(z // 4)
        for a in range(i - k, i + k + 1):
            for b in range(j - k, j + k + 1):
                for u, v, q in self.cell.get((a, b), ()):
                    if (u - x) ** 2 + (v - z) ** 2 < (q + r) ** 2:
                        return True
        return False

    def free(self, x, z, r, wall=0.0, keep=True):
        if not (X0 + 4 < x < X1 - 4 and Z0 + 4 < z < Z1 - 4):
            return False
        p = Point(x, z)
        if shapely.dwithin(self.walls, p, r + wall) or (keep and shapely.dwithin(self.keep, p, r * 0.8)):
            return False
        return not self.near(x, z, r)

    # ---- real outlines ---------------------------------------------------------------------------------------------
    def shapes(self, prefab, x, z, yaw, scale):
        """[(height band, polygon)] of a prop in the world."""
        f = float(scale) if np.isscalar(scale) else 1.0
        q = 1.0 if not prefab.startswith("tree_") and abs(f - 1) < 0.35 else f
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, s], [-s, c]]) * (f / max(round(q, 1), 0.1))
        return [(k, shapely.polygons(h @ R + (x, z))) for k, h in enumerate(Prop.get(prefab).hulls(q)) if h is not None]

    def clash(self, prefab, x, z, yaw, scale=1.0):
        """True when the prop would stand in a wall, in the way of a train or in another prop."""
        tree = prefab.startswith("tree_")
        soft = prefab in ("shrub", "hedge")
        for k, g in self.shapes(prefab, x, z, yaw, scale):
            w = g.buffer(-0.45) if tree and k > 2 else g
            if not w.is_empty and self.solid.intersects(w):
                return True
            if SLICES[k][0] < 4.7 and (self.track_tree if tree else self.track).intersects(g):
                return True
            if SLICES[k][0] < 2.1 and self.doors.intersects(g):
                return True
            b = g.bounds
            for i in range(int(b[0] // 8), int(b[2] // 8) + 1):
                for j in range(int(b[1] // 8), int(b[3] // 8) + 1):
                    for h, o_tree, o_soft in self.taken.get((i, j, k), ()):
                        if tree and o_tree and k > 0 or soft and o_soft or k == 0 and (soft and o_tree or tree and o_soft):
                            continue
                        if g.intersects(h):
                            return True
        return False

    def register(self, prefab, x, z, yaw, scale=1.0):
        for k, g in self.shapes(prefab, x, z, yaw, scale):
            b = g.bounds
            for i in range(int(b[0] // 8), int(b[2] // 8) + 1):
                for j in range(int(b[1] // 8), int(b[3] // 8) + 1):
                    self.taken[(i, j, k)].append((g, prefab.startswith("tree_"), prefab in ("shrub", "hedge")))

    def block(self, poly, top=1.0, bottom=0.0):
        """Keeps props out of a shape that is not a prefab, between two heights."""
        b = poly.bounds
        for k, (lo, hi) in enumerate(SLICES):
            if lo < top and hi > bottom:
                for i in range(int(b[0] // 8), int(b[2] // 8) + 1):
                    for j in range(int(b[1] // 8), int(b[3] // 8) + 1):
                        self.taken[(i, j, k)].append((poly, False, False))

    def tree(self, layer, prefab, x, z, scale=1.0, r=0.6, wall=0.6, cover=0.5, on=None):
        """Plants a tree that has room for its crown: smaller or of a slimmer kind when the first choice does not fit."""
        if (on is not None and self.name(x, z) not in on) or not self.free(x, z, r, wall):
            return False
        yaw = self.rng.uniform(0, 6.28)
        models = {}
        tries = [(prefab, scale), (prefab, scale * 0.8)] + [(k, f) for k, f in (("tree_locust", 0.75), ("tree_elm", 0.6), ("tree_small", 0.85), ("tree_small", 0.65)) if k != prefab]
        for k, f in tries:
            f = max(f, 0.55)
            k = models.setdefault(k, self.model(k, x, z))
            if not self.clash(k, x, z, yaw, f):
                return self.put(layer, k, x, z, yaw, r, wall, f, cover=cover, checked=True)
        return False

    def model(self, kind, x, z):
        """One of the models of a species that the nearest trees of the same species do not have."""
        v = VARIANTS.get(kind)
        if not v or len(v) < 2:
            return kind
        i, j = int(x // 24), int(z // 24)
        near = sorted((math.hypot(a - x, b - z), m) for u in (i - 1, i, i + 1) for w in (j - 1, j, j + 1) for a, b, k, m in self.species.get((u, w), ()) if k == kind)
        used = {m for d, m in near[:len(v) - 1] if d < 24}
        return str(self.rng.choice([m for m in v if m not in used] or v))

    # ---- placing ---------------------------------------------------------------------------------------------------
    def mark(self, x, z, r):
        self.cell[(int(x // 4), int(z // 4))].append((x, z, r))

    def put(self, layer, prefab, x, z, yaw=0.0, r=0.5, wall=0.0, scale=1.0, y=None, keep=True, force=False, tilt=None, cover=0.0, on=None, checked=False):
        """Places a prefab when there is room. on: allowed surface names."""
        if on is not None and self.name(x, z) not in on:
            return False
        if prefab in VARIANTS and not checked:
            prefab = self.model(prefab, x, z)
        if not force and self.name(x, z) in ("road", "drive", "bike_track", "bike_line", "bike_green") and not prefab.startswith(ON_ROADS):
            self.off_road.append((prefab, round(x), round(z)))
            return False
        if not force and not checked and (not self.free(x, z, r, wall, keep) or self.clash(prefab, x, z, yaw, scale)):
            return False
        self.S.put(layer, prefab, x, self.y(x, z) if y is None else y, z, yaw, scale, tilt)
        self.register(prefab, x, z, yaw, scale)
        self.mark(x, z, r)
        self.count[prefab] += 1
        if prefab.startswith("tree_"):
            base = prefab[:-2] if prefab[-2:] in ("_b", "_c") else prefab
            self.species[(int(x // 24), int(z // 24))].append((x, z, base, prefab))
        if cover:
            self.cover.append((x, z, cover, yaw))
        return True

    def pick(self, items, p=None):
        return items[int(self.rng.choice(len(items), p=p))]


def poisson(poly, d, rng, tries=3):
    """Random points in a polygon that keep the distance d."""
    x0, z0, x1, z1 = poly.bounds
    n = int((x1 - x0) * (z1 - z0) / (d * d) * tries) + 4
    P = np.c_[rng.uniform(x0, x1, n), rng.uniform(z0, z1, n)]
    P = P[shapely.contains_xy(poly, P[:, 0], P[:, 1])]
    grid, out = {}, []
    for p in P:
        i, j = int(p[0] // d), int(p[1] // d)
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= d * d for a in (-1, 0, 1) for b in (-1, 0, 1) for q in grid.get((i + a, j + b), ())):
            grid.setdefault((i, j), []).append(p)
            out.append(p)
    return out


class Furniture:
    def __init__(self, scene, layout, ground, limit=None):
        self.S, self.l, self.g, self.o = scene, layout, ground, layout.osm
        scene.section(T, "exterior")
        scene.section(G, "exterior", 260)
        scene.section(V, "exterior")
        self.p = Placer(scene, layout, ground)
        self.rng = self.p.rng
        self.campus = shapely.union_all([Polygon(q) for q in S.CAMPUS])
        shapely.prepare(self.campus)
        self.seats = []

    def build(self):
        self.landmarks()
        self.mapped()
        self.iron()
        self.signals()
        self.lamps()
        self.fences()
        self.cars()
        self.mapped_trees()
        self.street_trees()
        self.beds()
        self.trees()
        self.benches()
        self.doors()
        self.lawn_life()
        self.loot()
        return self

    # ---- fixed places ----------------------------------------------------------------------------------------------
    def landmarks(self):
        """Things with a known position."""
        P = self.p
        c, r, o = S.SIGN_ARC["center"], S.SIGN_ARC["radius"], np.array(S.SIGN_ARC["out"])
        q = np.array(c) + o * (r - 1.2)
        P.put(G, "sign_campus_wall", q[0], q[1], dir_yaw(*-o), 1.6, force=True, cover=3.6)
        for prefab, x, z, yaw, rad in S.OBJECTS:
            P.put(G if not prefab.startswith(("van", "bus", "truck", "car", "train")) else V, prefab, x, z, yaw, rad, force=True, cover=rad if rad > 0.7 else 0)


    def mapped(self):
        """Benches, bicycle stands, bins, letter boxes and trees that OpenStreetMap knows."""
        P, o = self.p, self.o
        lines = [l for l, _, _ in self.l.walk_lines] + [r.line for r in self.l.roads]
        tree = STRtree(lines)

        def towards(x, z):
            g = lines[tree.nearest(Point(x, z))]
            q = np.array(g.interpolate(g.project(Point(x, z))).coords[0]) - (x, z)
            return unit(q) if np.linalg.norm(q) > 0.05 else np.array([0, -1.0])

        def shifted(x, z, r, allowed=None):
            """The mapped point or a free spot close to it."""
            for d in (0, 0.6, 1.2, 1.8, 2.6):
                for a in np.arange(0, 6.28, 0.785):
                    u, v = x + math.cos(a) * d, z + math.sin(a) * d
                    if (allowed is None or P.name(u, v) in allowed) and P.free(u, v, r):
                        return u, v
                    if d == 0:
                        break
            return None
        off = lambda n: n not in ROADS and n not in ("building", "other_building", "bridge_solid", "none", "rail_cut", "water")
        ok = {n for n in set(P.names.tolist()) if off(n)}
        for n in o.nodes:
            x, z = n.pts[0]
            if abs(x) > 600 or not -470 < z < 600:
                continue
            a = n["amenity"]
            if a == "bench":
                s = shifted(x, z, 0.75, ok)
                if s:
                    P.put(G, "bench_campus" if self.rng.random() < 0.5 else "bench_campus_wood", *s, dir_yaw(*towards(*s)), 0.75, cover=0.9)
                    self.seats.append(s)
            elif a in ("waste_basket", "recycling"):
                s = shifted(x, z, 0.35, ok)
                if s:
                    P.put(G, "trash_bin" if a == "waste_basket" else "recycling_bin", *s, dir_yaw(*towards(*s)), 0.35)
            elif a == "post_box":
                s = shifted(x, z, 0.4, ok)
                if s:
                    P.put(G, "mailbox", *s, dir_yaw(*towards(*s)), 0.4)
            elif n["highway"] == "bus_stop" and n["shelter"] == "yes":
                s = shifted(x, z, 1.4, ok)
                if s:
                    P.put(G, "bus_shelter", *s, dir_yaw(*towards(*s)), 1.7, cover=1.8)
        for f in o.all:
            if f["amenity"] == "bicycle_parking" and f["indoor"] != "yes" and f["covered"] != "yes":
                x, z = f.point.coords[0]
                if abs(x) > 600 or not -470 < z < 600:
                    continue
                s = shifted(x, z, 1.1, ok)
                if s:
                    self.bikes(*s, dir_yaw(*towards(*s)), min(12, int(f["capacity"] or 6)))

    def bikes(self, x, z, yaw, capacity):
        """A row of stands with some bicycles."""
        P = self.p
        n = max(1, min(3, round(capacity / 6)))
        u = yaw_dir(yaw + math.pi / 2)
        for k in range(n):
            q = np.array([x, z]) + u * (k - (n - 1) / 2) * 2.5
            if P.put(G, "bike_rack", *q, yaw, 0.95, cover=0.7):
                for j in (-1, 0, 1):
                    if self.rng.random() < 0.45:
                        b = q + u * (j * 0.75 + 0.27)
                        v = (P.pick(["bike", "bike_red", "bike_green", "bike_silver", "bike_yellow"]), yaw + (0 if self.rng.random() < 0.6 else math.pi))
                        if P.doors.intersects(Point(b).buffer(1.0)):
                            continue
                        self.S.put(G, v[0], b[0], P.y(*b), b[1], v[1])
                        P.register(v[0], *b, v[1])

    def mapped_trees(self):
        """Trees of OpenStreetMap, moved up to 3 m when their crown would touch a wall or a lamp."""
        P = self.p
        for n in self.o.nodes:
            x, z = n.pts[0]
            if n["natural"] != "tree" or abs(x) > 600 or not -470 < z < 600:
                continue
            kind, f = self.species(x, z), self.rng.uniform(0.85, 1.1)
            for d in (0, 0.8, 1.6, 2.4, 3.2):
                if any(P.tree(T, kind, x + math.cos(a) * d, z + math.sin(a) * d, f, on=GREEN | HARD) for a in np.arange(0, 6.2, 0.785 if d else 7)):
                    break

    # ---- streets ---------------------------------------------------------------------------------------------------
    def iron(self):
        """Manhole covers and gully grates. They lie flush with the road, so cars and people pass over them."""
        P = self.p
        for name, x, z, yaw in self.l.streets.iron:
            y = [P.y(x + a, z + b) for a, b in ((0, 0), (0.35, 0), (-0.35, 0), (0, 0.35), (0, -0.35))]
            if P.name(x, z) != "road" or max(y) - min(y) > 0.006:
                continue
            P.S.put(G, name, x, y[0], z, yaw)
            P.count[name] += 1

    def signals(self):
        """Signals beside the signalled crossings, stop signs and street names at the corners."""
        P, l = self.p, self.l
        edge = l.asphalt
        done = []
        for c in l.crossings:
            if not c["signal"]:
                continue
            for p, out in c["ends"]:
                v = np.array([-out[1], out[0]])
                for sg in (1, -1):
                    q = p + out * 0.75 + v * sg * (c["width"] / 2 + 0.9)
                    if any(math.hypot(*(q - d)) < 4.5 for d in done) or P.name(*q) in ROADS or not P.free(*q, 0.3, keep=False):
                        continue
                    # red faces the drivers who stop at this crossing: they come along the road, across the crossing
                    P.put(G, "traffic_light", *q, dir_yaw(*(v * sg)), 0.35, keep=False)
                    done.append(q)
                    break
        for n in self.o.nodes:
            if n["highway"] == "stop":
                x, z = n.pts[0]
                r = min(l.roads, key=lambda r: r.line.distance(Point(x, z)))
                if r.line.distance(Point(x, z)) > 2:
                    continue
                s = r.line.project(Point(x, z))
                u = unit(np.array(r.line.interpolate(min(s + 1, r.line.length)).coords[0]) - np.array(r.line.interpolate(max(s - 1, 0)).coords[0]))
                if n["direction"] == "backward":
                    u = -u
                k = r.spec["r"] if n["direction"] != "backward" else r.spec["l"]
                q = np.array([x, z]) + np.array([-u[1], u[0]]) * (k + 0.6)
                P.put(G, "sign_stop", *q, dir_yaw(*-u), 0.25)
        names = {"Columbus Avenue": "columbus", "Camden Street": "camden", "Gainsborough Street": "gainsborough", "Greenleaf Street": "greenleaf", "Hemenway Street": "hemenway", "Leon Street": "leon",
                 "Opera Place": "opera", "Parker Street": "parker", "Ruggles Street": "ruggles", "Saint Stephen Street": "ststephen", "Tremont Street": "tremont"}
        roads = [r for r in l.roads if r.name]
        seen = []
        for i, a in enumerate(roads):
            for b in roads[i + 1:]:
                if a.name == b.name or not a.line.intersects(b.line):
                    continue
                x = np.array(shapely.get_coordinates(a.line.intersection(b.line))[0])
                if any(math.hypot(*(x - s)) < 25 for s in seen):
                    continue
                corner = min((np.array(q) for g in shapely.get_parts(edge.boundary) for q in np.array(g.coords)[::1] if abs(q[0] - x[0]) < 16 and abs(q[1] - x[1]) < 16),
                             key=lambda q: abs(math.hypot(*(q - x)) - 9), default=None)
                if corner is None:
                    continue
                o = unit(corner - x)
                q = corner + o * 0.9
                s = a.line.project(Point(x))
                u = unit(np.array(a.line.interpolate(min(s + 2, a.line.length)).coords[0]) - np.array(a.line.interpolate(max(s - 2, 0)).coords[0]))
                kind = names.get(a.name) or names.get(b.name)
                if P.put(G, "sign_street" + ("_" + kind if kind else ""), *q, dir_yaw(*u), 0.25, keep=False):
                    seen.append(x)

    def lamps(self):
        """Lamps along campus walks and around plazas, street lamps at the kerbs."""
        P, l = self.p, self.l
        spots = []

        def lonely(q, d):
            return all((q[0] - a) ** 2 + (q[1] - b) ** 2 > d * d for a, b in spots)
        shut = GREEN | HARD | {"apron"}
        shut |= set(l.plazas)
        for line, w, inside in l.walk_lines:
            if line.length < 7:
                continue
            step, k = (17.0 if inside else 25.0), 0
            for s in np.arange(min(step / 2, line.length / 2), line.length, step):
                c = np.array(line.interpolate(s).coords[0])
                u = unit(np.array(line.interpolate(min(s + 0.6, line.length)).coords[0]) - np.array(line.interpolate(max(s - 0.6, 0)).coords[0]))
                n = np.array([-u[1], u[0]])
                for sg in ((1, -1) if k % 2 else (-1, 1)):
                    q = c + n * sg * (w / 2 + 0.5)
                    if P.name(*q) in SOFT | {"bed", "wall_bed"} and lonely(q, 12 if inside else 18) and P.free(*q, 0.3):
                        P.put(G, "lamp_campus", *q, dir_yaw(*(-n * sg)), 0.35)
                        spots.append(q)
                        break
                k += 1
        for name, poly in l.plazas.items():
            for g in shapely.get_parts(poly.buffer(-0.7)):
                if g.geom_type != "Polygon" or g.area < 60:
                    continue
                ring = g.exterior
                for s in np.arange(4, ring.length, 15.0):
                    q = np.array(ring.interpolate(s).coords[0])
                    if lonely(q, 13) and P.name(*q) in shut and P.free(*q, 0.35, 0.3):
                        P.put(G, "lamp_campus", *q, self.rng.uniform(0, 6.28), 0.35)
                        spots.append(q)
        self.lamp_spots = spots
        for r in l.roads:
            if r.way["highway"] == "busway" or r.line.length < 12:
                continue
            step = 27.0 if r.name else 40.0
            main = r.name in ("Huntington Avenue", "Forsyth Street", "Columbus Avenue")
            sides = [(1, "r")] if r.spec["one"] and r.name == "Huntington Avenue" else [(1, "r"), (-1, "l")]
            for i, (sg, k) in enumerate(sides):
                for s in np.arange(8 + i * step / 2, r.line.length - 3, step):
                    c = np.array(r.line.interpolate(s).coords[0])
                    u = unit(np.array(r.line.interpolate(min(s + 0.6, r.line.length)).coords[0]) - np.array(r.line.interpolate(max(s - 0.6, 0)).coords[0]))
                    n = np.array([-u[1], u[0]]) * sg
                    for da in (0, 2.5, -2.5):
                        q = c + u * da + n * (r.spec[k] + 0.55)
                        if P.name(*q) not in ROADS and lonely(q, 15) and P.free(*q, 0.3, 0.2):
                            P.put(G, "lamp_street_banner" if main and self.rng.random() < 0.6 else "lamp_street", *q, dir_yaw(*-n), 0.4)
                            spots.append(q)
                            break

    def street_trees(self):
        P = self.p
        for x, z, street in self.l.pits:
            kinds = {"Huntington Avenue": ["tree_locust", "tree_elm"], "Forsyth Street": ["tree_oak", "tree_elm"], "Columbus Avenue": ["tree_maple", "tree_locust"]}.get(street, ["tree_locust", "tree_elm", "tree_locust", "tree_maple"])
            P.tree(T, P.pick(kinds), x, z, self.rng.uniform(0.62, 0.9), 0.5, 0.4, cover=0.4)

    # ---- planting --------------------------------------------------------------------------------------------------
    def species(self, x, z):
        r = self.rng.random()
        if x < -280 and z < -150:                    # Back Bay Fens
            kinds, p = ["tree_oak", "tree_maple", "tree_elm", "tree_pine", "tree_locust"], [.28, .28, .24, .06, .14]
        elif 60 < x < 170 and 130 < z < 230:         # science plaza: conifers and small trees
            kinds, p = ["tree_pine", "tree_small", "tree_locust"], [.3, .45, .25]
        elif x < -250 and z > 0:                     # West Village: young, thin trees
            kinds, p = ["tree_locust", "tree_small", "tree_maple"], [.5, .35, .15]
        else:
            kinds, p = ["tree_locust", "tree_oak", "tree_maple", "tree_elm", "tree_small"], [.30, .24, .20, .14, .12]
        return kinds[int(np.searchsorted(np.cumsum(p), r))]

    def beds(self):
        """Shrubs and clipped hedges in the planted strips along the walls and in the beds."""
        P, l = self.p, self.l
        for g in shapely.get_parts(l.foundation):
            if g.geom_type != "Polygon" or g.area < 2:
                continue
            hedge = self.rng.random() < 0.35
            for piece in shapely.get_parts(g.buffer(-0.62)):
                if piece.geom_type != "Polygon" or piece.is_empty:
                    continue
                ring, s = piece.exterior, 0.5
                while s < ring.length - 0.3:
                    q = np.array(ring.interpolate(s).coords[0])
                    u = unit(np.array(ring.interpolate(s + 0.3).coords[0]) - np.array(ring.interpolate(max(s - 0.3, 0)).coords[0]))
                    if hedge:
                        e = np.array(ring.interpolate(min(s + 2, ring.length)).coords[0])
                        straight = np.linalg.norm(e - q) > 1.96
                        m = (q + e) / 2
                        if straight and P.free(*m, 0.6, -0.5, keep=True):
                            P.put(G, "hedge", *m, dir_yaw(*unit(e - q)) + math.pi / 2, 0.85, -0.7, scale=(1, self.rng.uniform(0.92, 1.02), 1), cover=1.0)
                        s += 2.0
                    else:
                        a = self.rng.uniform(0, 6.28)
                        any(P.put(G, "shrub", *q, a, 0.5, -0.45, scale=f) for f in (self.rng.uniform(0.75, 1.15), 0.8, 0.66))
                        s += self.rng.uniform(1.25, 2.6)
        for g in shapely.get_parts(l.beds):
            if g.geom_type != "Polygon" or g.area < 5:
                continue
            for q in poisson(g.buffer(-0.7), 2.3, self.rng, 2):
                if self.rng.random() < 0.7:
                    P.put(G, "shrub", *q, self.rng.uniform(0, 6.28), 0.55, 0.1, scale=self.rng.uniform(0.7, 1.25), cover=0.5)
            if g.area > 45:
                for q in poisson(g.buffer(-1.6), 7.5, self.rng, 2):
                    P.tree(T, "tree_small", *q, self.rng.uniform(0.75, 1.05), 0.5, 1.6, cover=0.4)

    def trees(self):
        """Rows beside the campus walks and groups in the lawns and parks."""
        P, l = self.p, self.l
        open_ = shapely.union_all([Polygon(q) if not hasattr(q, "geom_type") else q for q in S.OPEN_LAWNS])
        shapely.prepare(open_)
        far = {"campus": 8.0, "park": 9.0}

        def plant(q, d, wall=1.6, scale=(0.8, 1.12)):
            if P.name(*q) not in SOFT or shapely.contains_xy(open_, *q) or not (abs(q[0]) < 560 and -480 < q[1] < 540):
                return False
            if P.near(*q, d - 0.6) and any(True for _ in self._trees_near(q, d)):
                return False
            # the trunk keeps clear of paving
            a = np.linspace(0, 2 * math.pi, 7)[:-1]
            if not np.isin(P.at(q[0] + np.cos(a) * 0.9, q[1] + np.sin(a) * 0.9), list(GREEN)).all():
                return False
            kind = self.species(*q)
            if P.tree(T, kind, *q, self.rng.uniform(*scale), 0.6, wall):
                self.treed.setdefault((int(q[0] // 10), int(q[1] // 10)), []).append(q)
                return True
            return False
        self.treed = {}
        for line, w, inside in l.walk_lines:
            if line.length < 12:
                continue
            for sg in (-1, 1):
                for s in np.arange(self.rng.uniform(2, 9), line.length - 1, self.rng.uniform(9.5, 12.5)):
                    if self.rng.random() < (0.72 if inside else 0.45):
                        c = np.array(line.interpolate(s).coords[0])
                        u = unit(np.array(line.interpolate(min(s + 0.6, line.length)).coords[0]) - np.array(line.interpolate(max(s - 0.6, 0)).coords[0]))
                        plant(c + np.array([-u[1], u[0]]) * sg * (w / 2 + self.rng.uniform(1.7, 2.6)), 7.0)
        lawns = [g for g in shapely.get_parts(l.lawns) if g.geom_type == "Polygon" and g.area > 40]
        for g in lawns:
            for q in poisson(g.buffer(-1.4), 8.0, self.rng, 2):
                plant(q, 7.5)
        fens = l.fens.difference(l.water.buffer(1.5))
        for q in poisson(fens.buffer(-2.5), 9.0, self.rng, 2):
            plant(q, 8.0, scale=(0.9, 1.25))
        rest = shapely.union_all([g for g in shapely.get_parts(l.parks) if g.geom_type == "Polygon" and g.area > 60 and not g.intersects(l.fens)])
        for q in poisson(rest.buffer(-1.5), 10.5, self.rng, 2):
            plant(q, 9.0)

    def _trees_near(self, q, d):
        i, j = int(q[0] // 10), int(q[1] // 10)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for t in self.treed.get((i + a, j + b), ()):
                    if (t[0] - q[0]) ** 2 + (t[1] - q[1]) ** 2 < d * d:
                        yield t

    # ---- things people use -----------------------------------------------------------------------------------------
    def benches(self):
        """Benches with a bin at every other one, beside the walks and at the edges of the lawns that face paving."""
        P, l = self.p, self.l
        k = 0
        alone = lambda q: all((q[0] - a) ** 2 + (q[1] - b) ** 2 > 81 for a, b in self.seats)
        for line, w, inside in l.walk_lines:
            if line.length < 14 or w < 2.2:
                continue
            for s in np.arange(self.rng.uniform(6, 14), line.length - 4, 23 if inside else 36):
                c = np.array(line.interpolate(s).coords[0])
                u = unit(np.array(line.interpolate(min(s + 0.6, line.length)).coords[0]) - np.array(line.interpolate(max(s - 0.6, 0)).coords[0]))
                n = np.array([-u[1], u[0]]) * (1 if self.rng.random() < 0.5 else -1)
                for m in (n, -n):
                    q = c + m * (w / 2 + 0.55)
                    if P.name(*q) in SOFT and alone(q) and P.free(*q, 0.95):
                        self.seats.append(q)
                        P.put(G, "bench_campus" if k % 3 else "bench_campus_wood", *q, dir_yaw(*-m), 0.95, cover=0.9)
                        if k % 2:
                            b = q + u * 1.7
                            P.put(G, "trash_bin" if k % 4 == 1 else "recycling_bin", *b, dir_yaw(*-m), 0.35)
                        k += 1
                        break
        for g in shapely.get_parts(l.lawns):
            if g.geom_type != "Polygon" or g.area < 60 or not self.campus.contains(g.representative_point()):
                continue
            ring = g.buffer(0.62).exterior
            for s in np.arange(self.rng.uniform(4, 10), ring.length, 14.5):
                q = np.array(ring.interpolate(s).coords[0])
                u = unit(np.array(ring.interpolate(min(s + 0.4, ring.length)).coords[0]) - np.array(ring.interpolate(max(s - 0.4, 0)).coords[0]))
                n = np.array([-u[1], u[0]])
                if g.distance(Point(q + n)) < g.distance(Point(q - n)):
                    n = -n
                a = [q + n * d + u * e for d in (0.6, 1.8, 2.8) for e in (-0.8, 0.8)]
                hard = HARD | set(l.plazas)
                if all(x in hard for x in P.at([v[0] for v in a], [v[1] for v in a])) and alone(q) and P.free(*q, 0.95):
                    self.seats.append(q)
                    P.put(G, "bench_stone" if self.rng.random() < 0.3 else "bench_campus", *q, dir_yaw(*n), 0.95, cover=0.9)

    def doors(self):
        """Bins, planters and blue lights near the entrances of the campus buildings."""
        P, l = self.p, self.l
        for plan, a in l.aprons:
            c = np.array(a.centroid.coords[0])
            near = np.array(plan.footprint.exterior.interpolate(plan.footprint.exterior.project(Point(c))).coords[0])
            n = unit(c - near) if np.linalg.norm(c - near) > 0.05 else np.array([0, 1.0])
            t = np.array([-n[1], n[0]])
            pts = np.array(a.exterior.coords)[:-1] - c
            half, deep = np.abs(pts @ t).max(), np.abs(pts @ n).max()
            hard = HARD | set(l.plazas) | SOFT
            for sg in (-1, 1):
                q = c + t * sg * (half + 1.3) + n * (deep * 0.2)
                if P.name(*q) in hard and self.rng.random() < 0.55:
                    P.put(G, "planter", *q, dir_yaw(*n), 0.8, 0.25, cover=0.9)
                q = c + t * sg * (half + 0.9) + n * (deep + 0.4)
                if P.name(*q) in hard and self.rng.random() < 0.4:
                    P.put(G, "trash_bin" if sg < 0 else "recycling_bin", *q, dir_yaw(*n), 0.35, 0.2)
        for g in S.PHONES:                                       # exactly there or as near as something allows
            yaw = self.rng.uniform(0, 6.28)
            if not any(P.name(g[0] + d * math.cos(a), g[1] + d * math.sin(a)) not in ROADS and P.put(G, "phone_blue_light", g[0] + d * math.cos(a), g[1] + d * math.sin(a), yaw, 0.4)
                       for d in np.arange(0, 6.1, 0.6) for a in np.linspace(0, 2 * math.pi, 1 + int(d * 5), endpoint=False)):
                print("  outdoor: no room for the phone at", g)
        # dumpsters in the service yards
        for q in poisson(l.drives.buffer(3.0).difference(l.drives.buffer(0.7)), 26, self.rng, 2):
            if P.name(*q) in ("yard", "forecourt", "parking") and shapely.distance(l.solid, Point(q)) < 3.4:
                w = np.array(shapely.shortest_line(Point(q), l.solid).coords)
                P.put(G, "dumpster", *q, dir_yaw(*unit(w[0] - w[1])), 1.25, cover=1.5)

    def cars(self):
        """Parked cars along the streets and in the car parks."""
        P, l = self.p, self.l
        bad = shapely.union_all([l.junctions.buffer(2.0), l.drives.buffer(0.6), *[g.buffer(2.7) for g in l.gateways]] + [LineString([c["a"], c["b"]]).buffer(c["width"] / 2 + 3.4) for c in l.crossings] + [l.track_islands.buffer(0.3)])
        road = l.asphalt.buffer(0)
        shapely.prepare(bad)
        shapely.prepare(road)
        shapely.prepare(l.void)
        for r in l.roads:
            for sg, k in ((-1, "l"), (1, "r")):
                if k not in r.spec["p"]:
                    continue
                fill = 0.62 if r.name in ("Hemenway Street", "Saint Botolph Street", "Gainsborough Street", "Saint Stephen Street") else 0.5
                for s in np.arange(5.0, r.line.length - 4, 6.3):
                    if self.rng.random() > fill:
                        continue
                    s = s + self.rng.uniform(-0.4, 0.4)
                    c = np.array(r.line.interpolate(s).coords[0])
                    u = unit(np.array(r.line.interpolate(min(s + 1.5, r.line.length)).coords[0]) - np.array(r.line.interpolate(max(s - 1.5, 0)).coords[0]))
                    n = np.array([-u[1], u[0]]) * sg
                    q = c + n * (r.spec[k] - 1.2)
                    if shapely.contains_xy(bad, *q) or shapely.dwithin(l.void, Point(q), 2.6) or P.name(*q) not in ROADS or not shapely.contains_xy(road, *q):
                        continue
                    back = sg < 0 and not r.spec["one"]
                    P.put(V, P.pick(CARS, CAR_P), *q, dir_yaw(*(-u if back else u)) + self.rng.normal(0, 0.012), 2.35, keep=False, cover=2.6)
        for m, d, lot in l.stalls:
            if self.rng.random() < 0.52 and P.free(*m, 1.0, 0.25, keep=False):
                v = (P.pick(CARS, CAR_P), dir_yaw(*(d if self.rng.random() < 0.7 else -d)) + self.rng.normal(0, 0.015))
                if P.clash(v[0], *m, v[1]):
                    continue
                self.S.put(V, v[0], m[0], P.y(*m), m[1], v[1])
                P.register(v[0], *m, v[1])
                P.mark(*m, 1.15)
                P.count["cars in lots"] += 1
                P.cover.append((m[0], m[1], 2.6, 0.0))

    # ---- fences ----------------------------------------------------------------------------------------------------
    def run(self, prefab, pts, width, gaps=(), closed=False, y=None):
        """Fence panels along a polyline; the last post closes the run. gaps: (x, z, radius) openings."""
        pts = np.asarray(pts, float)
        for a, b in zip(pts[:-1], pts[1:]):
            l = np.linalg.norm(b - a)
            n = max(1, int(round(l / width)))
            u = (b - a) / max(l, 1e-9)
            for k in range(n):
                m = a + (b - a) * (k + 0.5) / n
                if any(math.hypot(m[0] - g[0], m[1] - g[1]) < g[2] for g in gaps) or shapely.dwithin(self.l.solid, Point(m), 0.3) or self.p.name(*m) in ("road", "crosswalk", "none"):
                    continue
                if shapely.dwithin(self.p.keep, Point(m), 0.8):
                    continue
                self.S.put(G, prefab, m[0], self.p.y(*m) if y is None else y, m[1], dir_yaw(*u) - math.pi / 2, scale=(l / n / width, 1, 1))
                self.p.register(prefab, *m, dir_yaw(*u) - math.pi / 2)
                self.p.mark(*m, 0.6)
                self.p.count[prefab] += 1

    def fences(self):
        for prefab, width, pts, gaps in S.FENCES:
            self.run(prefab, pts, width, gaps)
        for q in self.l.court_area:                                   # tennis courts
            ring = np.array(q.exterior.coords)
            i = int(np.argmax(np.hypot(*np.diff(ring, axis=0).T)))
            self.run("fence_chain", ring, 3.0, [(*((ring[i] + ring[i + 1]) / 2), 1.7)])
        # iron fence between the tracks of the light rail stop
        for w, q in self.l.platforms:
            pass

    def lawn_life(self):
        """Lawn chairs in loose groups, picnic tables, games on the grass."""
        P = self.p
        for x, z, n, spread in S.CHAIR_GROUPS:
            for k in range(n):
                a, d = self.rng.uniform(0, 6.28), spread * math.sqrt(self.rng.uniform(0.05, 1))
                q = (x + math.cos(a) * d, z + math.sin(a) * d)
                P.put(G, P.pick(CHAIRS), *q, dir_yaw(x - q[0], z - q[1]) + self.rng.normal(0, 0.5), 0.65, cover=0.7)
        for x, z, n, spread in S.TABLE_GROUPS:
            for k in range(n):
                for _ in range(8):
                    a, d = self.rng.uniform(0, 6.28), spread * math.sqrt(self.rng.uniform(0.02, 1))
                    if P.put(G, "table_picnic_red" if self.rng.random() < 0.5 else "table_picnic", x + math.cos(a) * d, z + math.sin(a) * d, self.rng.uniform(0, 3.14), 1.3, 0.3, cover=1.3):
                        break

    # ---- loot ------------------------------------------------------------------------------------------------------
    def loot(self):
        """Spots behind cover, sparser than indoors, and bins that can be searched."""
        P, S_ = self.p, self.S
        got = []
        import outdoor_wells
        from outdoor import PLAY
        shut = shapely.union_all([g.buffer(0.5) for g, *_ in outdoor_wells.plan_(self.l)]).union(shapely.box(-2000, -2000, 2000, 2000).difference(shapely.box(*PLAY).buffer(-2)))
        shapely.prepare(shut)                                     # yards that no way leads into, and the land beyond the border
        lonely = lambda q, d: all((q[0] - a) ** 2 + (q[1] - b) ** 2 > d * d for a, b in got)
        order = self.rng.permutation(len(P.cover))
        for i in order:
            x, z, r, yaw = P.cover[i]
            if not (-450 < x < 450 and -360 < z < 500):
                continue
            q = np.array([x, z])
            if not lonely(q, 25.0):
                continue
            for a in self.rng.permutation(8) * math.pi / 4:
                e = q + yaw_dir(a) * (r * 0.75 + 0.75)
                if P.name(*e) not in ROADS | {"water", "none", "rail_cut", "building", "other_building", "bridge_solid"} and P.free(*e, 0.35, 0.15) and P.y(*e) > -0.6 and not shapely.contains_xy(shut, *e):
                    S_.add_loot("tile", e[0], P.y(*e), e[1], dir_yaw(*(q - e)), "floor")
                    got.append(e)
                    break
        P.count["loot floor"] = len(got)
        bins = 0
        for plan, a in self.l.aprons:
            c = np.array(a.centroid.coords[0])
            for k in range(10):
                w = self.rng.uniform(0, 6.28)
                q = c + yaw_dir(w) * self.rng.uniform(3.5, 6.5)
                if lonely(q, 9) and not shapely.contains_xy(shut, *q) and P.name(*q) not in ROADS and P.name(*q) not in ("none", "water", "building", "other_building", "bridge_solid") and P.free(*q, 0.55, 0.12) and shapely.distance(self.l.solid, Point(q)) < 2.2:
                    n = np.array(shapely.shortest_line(Point(q), self.l.solid).coords)
                    S_.add_loot("tile", q[0], P.y(*q), q[1], dir_yaw(*unit(n[0] - n[1])), "bin")
                    P.mark(*q, 0.6)
                    got.append(q)
                    bins += 1
                    break
        P.count["loot bin"] = bins
