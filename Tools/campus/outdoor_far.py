"""Everything beyond the ground tiles: the land up to the horizon, the city around the campus with the towers of the Back Bay at
their true places, Huntington Avenue with its tram tracks on the way west, and collision for the houses at the border."""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from outdoor_ground import X0, X1, Z0, Z1
from outdoor_mesh import dir_yaw
from outdoor_parts import rail, unit

FAR = ("backdrop", "land")
REACH = 2600.0                                  # half size of the land around the campus
LOW = -0.10                                     # its height, just below the streets
FLOOR, BAY = 3.4, 3.4                           # one cell of the facade textures in texture metres; 8 x 8 cells repeat
RIVER = Polygon([(-2600, -1560), (-1500, -1500), (-900, -1330), (0, -1480), (700, -1600), (1500, -1950), (2000, -2400), (2150, -2600), (1000, -2600), (700, -2300), (-100, -2000), (-900, -1780), (-1500, -1640), (-2600, -1680)])

BRICK, STONE, BAND, GLASS = ("world_far_brick_1", "world_far_brick_2", "world_far_brick_3"), ("world_far_stone_1", "world_far_stone_2"), ("world_far_band_1", "world_far_band_2"), ("world_far_glass_1", "world_far_glass_2")
ROW = [(BRICK[0], 0.42), (BRICK[1], 0.18), (BRICK[2], 0.16), (STONE[0], 0.13), (STONE[1], 0.11)]
MIX = [(BRICK[0], 0.22), (BRICK[1], 0.12), (STONE[0], 0.2), (STONE[1], 0.14), (BAND[0], 0.18), (BAND[1], 0.06), (GLASS[0], 0.08)]
CORE = [(BAND[0], 0.30), (BAND[1], 0.15), (STONE[0], 0.17), (STONE[1], 0.14), (GLASS[0], 0.13), (GLASS[1], 0.11)]
# name, centre, direction of the long streets, block (along, across), street width, mean height, spread, facades, big buildings instead of rows
DISTRICTS = [
    ("Back Bay", (900, -1000), (0.956, -0.292), (128, 58), 20, 17, 4, ROW, False), ("South End", (1000, -350), (0.66, -0.75), (112, 52), 16, 14, 2.5, ROW, False),
    ("Downtown", (2150, -1750), (0.80, -0.60), (88, 66), 16, 48, 30, CORE, True), ("Lower Roxbury", (650, 650), (0.66, -0.75), (112, 60), 18, 11, 3.5, ROW, False),
    ("South Bay", (1750, 350), (0.45, -0.89), (130, 80), 24, 10, 3, MIX, True), ("Dorchester", (1600, 1500), (0.55, -0.83), (120, 56), 16, 10, 2, ROW, False),
    ("Roxbury", (150, 1450), (0.90, 0.43), (110, 56), 16, 10, 2.5, ROW, False), ("Mission Hill", (-900, 850), (0.88, 0.47), (104, 52), 15, 11, 2.5, ROW, False),
    ("Longwood", (-1300, 150), (0.88, -0.47), (100, 78), 20, 34, 18, CORE, True), ("Fenway", (-850, -620), (0.93, -0.36), (116, 56), 18, 19, 5, MIX, False),
    ("Brookline", (-1900, -700), (0.97, -0.25), (120, 58), 18, 13, 3, ROW, False), ("Jamaica Plain", (-1700, 1600), (0.80, 0.60), (124, 58), 18, 10, 2, ROW, False),
    ("Kenmore", (-300, -1150), (0.956, -0.292), (122, 58), 19, 17, 4, MIX, False), ("Cambridge", (0, -2350), (0.90, -0.44), (126, 70), 20, 17, 9, MIX, True),
]
LAMP = ("backdrop", "lights")


def build(S, layout, ground):
    S.section(FAR, "backdrop")
    A = Avenue(S, layout)
    land(S, ground, A.area)
    A.build()
    walls(S, layout)
    C = City(S)
    marks = landmarks(C)
    C.rows(A.sides, A.area)
    C.blocks([m.poly for m in layout.masses], A.area.union(shapely.union_all(marks).buffer(16)))
    C.write()


# -------------------------------------------------------------------------------------------------------------------- land
def land(S, ground, gap):
    """A slope from the edge of the tiles to a wide plain; the avenue and the river are left out."""
    c, k = np.array([(X0 + X1) / 2, (Z0 + Z1) / 2]), 1.022
    e = [np.unique(np.r_[np.arange(a, b, 8.0), b]) for a, b in ((X0, X1), (Z0, Z1))]
    sides = [np.c_[e[0], np.full(len(e[0]), Z0)], np.c_[np.full(len(e[1]), X1), e[1]], np.c_[e[0], np.full(len(e[0]), Z1)], np.c_[np.full(len(e[1]), X0), e[1]]]
    tone = (255, 40, 0, 128)
    for p in sides:
        q = np.clip(p, (X0 + 0.02, Z0 + 0.02), (X1 - 0.02, Z1 - 0.02))
        y = np.nan_to_num(np.asarray(ground.height(q[:, 0], q[:, 1]), float), nan=LOW)
        r = c + (p - c) * k
        a, b = np.c_[p[:, 0], y, p[:, 1]], np.c_[r[:, 0], np.full(len(r), LOW), r[:, 1]]
        cell = shapely.polygons(np.stack([p[:-1], p[1:], r[1:], r[:-1]], 1))
        free = ~shapely.intersects(cell, gap)
        for g in np.split(np.arange(len(free)), np.flatnonzero(np.diff(free.astype(int))) + 1):
            if free[g[0]]:
                j = np.r_[g, g[-1] + 1]
                up = np.cross(a[j[1]] - a[j[0]], b[j[0]] - a[j[0]])[1] > 0
                S.strip(FAR, "world_far_ground", a[j], b[j], flip=not up, normal=(0, 1, 0), C=tone)
        for i in np.flatnonzero(~free):                           # the cells beside the avenue are cut exactly
            for g in shapely.get_parts(cell[i].difference(gap)):
                if g.geom_type == "Polygon" and g.area > 0.01:
                    S.prism(FAR, "world_far_ground", g, 0, float(np.clip(y[i:i + 2].min(), -0.4, LOW)), walls=False, C=tone)
    inner = Polygon([c + (np.array(p) - c) * k for p in ((X0, Z0), (X1, Z0), (X1, Z1), (X0, Z1))])
    plain = box(-REACH, -REACH, REACH, REACH).difference(shapely.union_all([inner, gap, RIVER]))
    S.prism(FAR, "world_far_ground", plain, 0, LOW, walls=False, C=tone)
    S.prism(FAR, "water", RIVER, 0, -1.1, walls=False)


# ------------------------------------------------------------------------------------------------------------------ avenue
class Avenue:
    """Huntington Avenue from the edge of the tiles to the bend, down to the hall where the trams disappear."""
    HALF, EDGE = 15.5, 21.0                                       # building line of the pavement, end of the paved ground

    def __init__(self, S, layout):
        self.S = S
        w, e = [np.array(next(t for t in layout.trains if n in t["name"])["path"], float) for n in ("Heath", "Medford")]
        e = e[::-1]
        w, e = w[w[:, 0] < X0 + 30], e[e[:, 0] < X0 + 30]
        we, ee = LineString(w[:, [0, 2]]), LineString(e[:, [0, 2]])
        s = np.linspace(0, we.length, int(we.length / 5) + 1)
        a = shapely.get_coordinates(we.interpolate(s))
        b = shapely.get_coordinates(ee.interpolate(ee.project(shapely.points(a))))
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(w[:, [0, 2]], axis=0).T))]
        y = np.interp(s, d, w[:, 1])
        m, half = (a + b) / 2, np.linalg.norm(a - b, axis=1) / 2
        i = np.argmax(m[:, 0] < X0)                              # begin exactly at the edge of the tiles
        f = (X0 - m[i - 1, 0]) / (m[i, 0] - m[i - 1, 0])
        first = lambda v: v[i - 1] + (v[i] - v[i - 1]) * f
        self.m, self.y, self.half = np.r_[[first(m)], m[i:]], np.r_[first(y), y[i:]], np.r_[first(half), half[i:]]
        t = np.gradient(self.m, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        t[0] = unit(self.m[1] - self.m[0])
        self.t, self.r = t, np.c_[-t[:, 1], t[:, 0]]
        # the first cross-section follows the edge of the tiles, so that both meshes meet without a gap
        self.first = self.r[0] / self.r[0][1] * np.sign(self.r[0][1])
        ring = lambda o: self.at(o)[:, [0, 2]]
        self.area = Polygon(np.r_[ring(-self.EDGE), ring(self.EDGE)[::-1]]).buffer(0)
        self.sides = self.houses()

    def at(self, o, h=0.0, i=slice(None)):
        r = self.r.copy()
        r[0] = self.first * np.sign(np.dot(self.first, self.r[0]))
        o = np.broadcast_to(np.asarray(o, float), len(self.m))
        return np.c_[self.m[:, 0] + r[:, 0] * o, self.y + h, self.m[:, 1] + r[:, 1] * o][i]

    def build(self):
        S = self.S
        tone = (255, 60, 0, 128)
        band = lambda mat, a, b, ha, hb=None: S.strip(FAR, mat, self.at(a, ha), self.at(b, ha if hb is None else hb), flip=True, C=tone)
        band("gravel_ballast", -3.9, 3.9, -0.15)
        for sg in (-1, 1):
            q = lambda mat, a, b, h, k=None: band(mat, *((a, b) if sg > 0 else (-b, -a)), *((h, k if k is not None else h) if sg > 0 else (k if k is not None else h, h)))
            up = lambda mat, o, a, b, inward: S.strip(FAR, mat, self.at(sg * o, a), self.at(sg * o, b), flip=(sg > 0) == inward, C=tone)
            up("granite_curb", 3.9, -0.15, 0.02, True)
            q("granite_curb", 3.9, 4.2, 0.02)
            q("asphalt", 4.2, 11.6, 0.0)
            up("granite_curb", 11.6, 0.0, 0.15, True)
            q("concrete_sidewalk", 11.6, self.EDGE, 0.15)
            up("concrete_smooth", self.EDGE, -1.2, 0.15, False)
            for k in range(2, len(self.m) - 1, 2):                # dashes between the two lanes
                S.strip(FAR, "road_marking_white", self.at(sg * 7.85 - 0.07, 0.008, slice(k, k + 2)), self.at(sg * 7.85 + 0.07, 0.008, slice(k, k + 2)), flip=True)
            for g in (-1, 1):
                rail(S, FAR, self.m, self.y, sg * float(self.half.mean()) + g * 0.7525, 0.15)
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(self.m, axis=0).T))]
        for s in np.arange(14.0, L[-1] - 66, 34.0):               # poles and wires
            k = int(np.argmin(abs(L - s)))
            w = max(3.3, float(self.half[k]) + 1.80)                # clear of the cars, also where the tracks lie further apart
            p = [self.at(o, 0.0, k) for o in (-w, w)]
            for q in p:
                S.tube(FAR, "metal_black", [q - (0, 0.2, 0), q + (0, 6.9, 0)], 0.09, 6)
            S.tube(FAR, "metal_black", [p[0] + (0, 6.6, 0), p[1] + (0, 6.6, 0)], 0.03, 4, caps=False)
        for sg in (-1, 1):
            S.tube(FAR, "metal_black", self.at(sg * float(self.half.mean()), 5.5)[::3], 0.011, 3, caps=False)
        self.hall(L)

    def hall(self, L):
        """The last 60 m run through a tram hall; its gate is dark."""
        S = self.S
        k = int(np.argmin(abs(L - (L[-1] - 58))))
        a, b, y = self.m[k], self.m[-1], float(self.y[k:].mean())
        u = unit(b - a)
        yaw, half = dir_yaw(*u), np.linalg.norm(b - a) / 2 + 6
        c = a + u * (half + 0.0)
        r = np.array([-u[1], u[0]])
        p = lambda s, o, h: (c[0] + u[0] * s + r[0] * o, y + h, c[1] + u[1] * s + r[1] * o)
        for o in (-1, 1):
            S.box(FAR, "brick_red", p(0, o * 9.0, 4.6), (4.0, 5.2, half), yaw=yaw, skip="-y")
        S.box(FAR, "brick_red", p(0, 0, 8.0), (5.0, 1.8, half), yaw=yaw, skip="-x+x")
        S.box(FAR, "rubber_black", p(half - 1.0, 0, 3.0), (5.0, 3.6, 0.4), yaw=yaw, skip="-x+x-y")
        S.box(FAR, "world_far_roof_1", p(0, 0, 10.0), (13.4, 0.25, half + 0.4), yaw=yaw)
        S.box(FAR, "concrete_smooth", p(-half - 0.06, 0, 6.35), (5.4, 0.3, 0.1), yaw=yaw)
        self.hall_area = Polygon([(q[0], q[2]) for q in (p(-half, -14, 0), p(half, -14, 0), p(half, 14, 0), p(-half, 14, 0))])

    def houses(self):
        """Places of the houses on both sides: (centre, direction, half length, half depth, base)."""
        out = []
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(self.m, axis=0).T))]
        for sg in (-1, 1):
            p = self.at(sg * (self.HALF + 7.6))
            line = LineString(p[:, [0, 2]])
            s, rng = 6.0, np.random.default_rng(40 + sg)
            while s < line.length - 8:
                w = rng.uniform(13, 22)
                a, b = [np.array(line.interpolate(v).coords[0]) for v in (s, min(s + w, line.length))]
                k = int(np.argmin(np.hypot(*(self.m - (a + b) / 2).T)))
                if L[k] < L[-1] - 64:
                    out.append(((a + b) / 2, unit(b - a), np.linalg.norm(b - a) / 2 + 0.4, 7.0, float(self.y[k]) - 0.6))
                s += w + (rng.uniform(8, 16) if rng.random() < 0.12 else 0.0)
        return out


# -------------------------------------------------------------------------------------------------------------------- city
class City:
    """Collects simple houses and writes them as one mesh per material and sector."""

    def __init__(self, S):
        self.S, self.rng, self.data, self.used = S, np.random.default_rng(617), {}, []

    def add(self, x, z, material, P, N, UV, T):
        key = (int((math.atan2(z, x) + math.pi) / (2 * math.pi) * 10) % 10, material)
        self.data.setdefault(key, []).append((P, N, UV, T))

    def tower(self, poly, y0, y1, wall, roof="world_far_roof_1", bay=3.0, floor=3.4, top=True):
        """Extruded outline (counter-clockwise or not) with whole windows on every side."""
        p = np.array(shapely.geometry.polygon.orient(poly, 1.0).exterior.coords)
        a, b = p[:-1], p[1:]
        w = np.hypot(*(b - a).T)
        n = np.maximum(1, np.round(w / bay))
        f = max(1, round((y1 - y0) / floor)) * FLOOR
        u0, v0 = self.rng.integers(0, 8, len(a)) * BAY, int(self.rng.integers(0, 8)) * FLOOR
        k = len(a)
        P = np.stack([np.c_[a[:, 0], np.full(k, y0), a[:, 1]], np.c_[b[:, 0], np.full(k, y0), b[:, 1]], np.c_[b[:, 0], np.full(k, y1), b[:, 1]], np.c_[a[:, 0], np.full(k, y1), a[:, 1]]], 1).reshape(-1, 3)
        N = np.repeat(np.c_[(b - a)[:, 1] / w, np.zeros(k), -(b - a)[:, 0] / w], 4, 0)
        UV = np.stack([np.c_[u0, np.full(k, v0 + f)], np.c_[u0 + n * BAY, np.full(k, v0 + f)], np.c_[u0 + n * BAY, np.full(k, v0)], np.c_[u0, np.full(k, v0)]], 1).reshape(-1, 2)
        i = np.arange(k)[:, None] * 4
        c = poly.centroid
        self.add(c.x, c.y, wall, P, N, UV, np.r_[i + (0, 2, 1), i + (0, 3, 2)])
        if top:
            from outdoor_mesh import triangulate
            t, _ = triangulate([poly])
            q = t.reshape(-1, 2)
            a2 = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])
            T = np.arange(len(q)).reshape(-1, 3)
            self.add(c.x, c.y, roof, np.c_[q[:, 0], np.full(len(q), y1), q[:, 1]], np.tile((0.0, 1.0, 0.0), (len(q), 1)), q, np.where((a2 < 0)[:, None], T, T[:, ::-1]))

    def slab(self, c, d, hw, hd, y0, y1, wall, roof, **k):
        d, n = np.asarray(d, float), np.array([-d[1], d[0]])
        g = Polygon([np.asarray(c) + d * a * hw + n * b * hd for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        self.tower(g, y0, y1, wall, roof, **k)
        return g

    def kind(self, table):
        return table[self.rng.choice(len(table), p=np.array([p for _, p in table]) / sum(p for _, p in table))][0]

    def roof(self):
        return ("world_far_roof_1", "world_far_roof_2", "world_far_roof_3")[self.rng.choice(3, p=(0.5, 0.2, 0.3))]

    def rows(self, sides, area):
        for c, d, hw, hd, y in sides:
            self.used.append(self.slab(c, d, hw, hd, y, y + self.rng.uniform(11.5, 17.5), self.kind(ROW), self.roof()))

    def tree(self, x, z, r):
        """A crown of eight faces."""
        y = LOW + r * 1.5
        a = self.rng.uniform(0, 1.5)
        q = np.array([(x + r * math.cos(a + k * math.pi / 2), y - r * 0.15, z + r * math.sin(a + k * math.pi / 2)) for k in range(4)])
        P, N = [], []
        for tip in (y + r * 1.15, LOW + 0.3):
            for k in range(4):
                f = [q[k], q[(k + 1) % 4], np.array([x, tip, z])]
                n = np.cross(f[1] - f[0], f[2] - f[0])
                if n[1] * (1 if tip > y else -1) < 0:
                    f, n = [f[1], f[0], f[2]], -n
                P += f
                N += [n / np.linalg.norm(n)] * 3
        self.add(x, z, f"world_far_leaf_{1 + self.rng.choice(3, p=(0.4, 0.25, 0.35))}", np.array(P), np.array(N), np.zeros((24, 2)), np.arange(24).reshape(-1, 3))

    def blocks(self, near, gap):
        """City blocks in the street grids of the districts around the campus."""
        rng, seeds = self.rng, np.array([d[1] for d in DISTRICTS], float)
        solid = shapely.union_all([box(X0 - 6, Z0 - 6, X1 + 6, Z1 + 6), gap.buffer(3), RIVER.buffer(26), *[g.buffer(9) for g in near if not box(X0, Z0, X1, Z1).contains(g)]])
        shapely.prepare(solid)
        n = 0
        for i, (_, seed, d, (bl, bd), street, mean, spread, table, big) in enumerate(DISTRICTS):
            d, seed = unit(np.array(d)), np.array(seed, float)
            e = np.array([-d[1], d[0]])
            for a in np.arange(-2400, 2400, bl + street):
                for b in np.arange(-2400, 2400, bd + street):
                    c = seed + d * a + e * b
                    far = math.hypot(*c)
                    if far > REACH - 90 or np.argmin(np.hypot(*(seeds - c).T)) != i:
                        continue
                    plot = Polygon([c + d * u * bl / 2 + e * v * bd / 2 for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                    if shapely.contains(solid, plot):
                        continue
                    free = not solid.intersects(plot)
                    n += 1
                    if free:
                        q = np.array(plot.buffer(-1.5, join_style="mitre").exterior.coords)[:-1]
                        self.add(*c, "world_far_yard", np.c_[q[:, 0], np.full(4, LOW + 0.14), q[:, 1]], np.tile((0.0, 1.0, 0.0), (4, 1)), q, np.array([(0, 1, 2), (0, 2, 3)]) if np.cross(np.r_[q[1] - q[0], 0], np.r_[q[2] - q[0], 0])[2] < 0 else np.array([(0, 2, 1), (0, 3, 2)]))
                    detail = far < 1350
                    if big:
                        m = int(rng.integers(1, 4 if detail else 3))
                        w = bl / m
                        for k in range(m):
                            if rng.random() < 0.12:
                                continue
                            h = max(9.0, mean + spread * rng.normal() * (1 if rng.random() < 0.7 else 1.8))
                            self.house(c + d * (-bl / 2 + (k + 0.5) * w), d, w / 2 - rng.uniform(1.5, 6), bd / 2 - rng.uniform(1, 12), h, table, solid, free, crown=h > 45)
                        continue
                    for sg in (-1, 1):
                        m = int(rng.integers(3, 6)) if detail else int(rng.integers(1, 3))
                        cut = np.sort(np.r_[0, rng.uniform(0.12, 0.88, m - 1), 1]) * bl - bl / 2
                        base, wall = mean + rng.normal() * spread, self.kind(table)
                        for u, v in zip(cut[:-1], cut[1:]):
                            if v - u < 6 or rng.random() < 0.05:
                                continue
                            wall = self.kind(table) if rng.random() < 0.45 else wall
                            self.house(c + d * (u + v) / 2 + e * sg * (bd / 2 - 6.8), d, (v - u) / 2, 6.6, max(7.0, base + rng.normal() * spread * 0.4), None, solid, free, wall=wall)
                    if far < 1500:
                        for k in range(int(rng.integers(2, 6))):
                            q = c + d * rng.uniform(-0.48, 0.48) * bl + e * (rng.choice((-1, 1)) * (bd / 2 + 4.0) if rng.random() < 0.6 else rng.uniform(-6, 6))
                            if not solid.contains(Point(q)):
                                self.tree(*q, rng.uniform(2.6, 4.4))
        print(f"  outdoor: {n} city blocks beyond the map")

    def house(self, c, d, hw, hd, h, table, solid, free, wall=None, crown=False):
        n = np.array([-d[1], d[0]])
        g = Polygon([c + d * a * hw + n * b * hd for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        if not free and solid.intersects(g):
            return
        wall = wall or self.kind(table)
        self.tower(g, -0.9, h, wall, self.roof(), bay=3.2 if h < 30 else 3.6, floor=3.3 if h < 30 else 3.8)
        if crown:
            self.slab(c + d * hw * self.rng.uniform(-0.3, 0.3), d, hw * 0.45, hd * 0.5, h, h + self.rng.uniform(4, 8), "world_far_band_2", "world_far_roof_1")

    def write(self):
        n = 0
        for (k, material), parts in sorted(self.data.items()):
            layer = ("backdrop", f"city{k}")
            self.S.section(layer, "backdrop")
            at = np.cumsum([0] + [len(p[0]) for p in parts])
            P, N, UV = (np.concatenate([p[j] for p in parts]) for j in range(3))
            T = np.concatenate([p[3] + a for p, a in zip(parts, at)])
            self.S.mesh(layer, material, P, N, UV, T, (255, 30, 0, 128))
            n += len(T)
        print(f"  outdoor: city beyond the map {n} triangles")


# --------------------------------------------------------------------------------------------------------------- landmarks
def landmarks(C):
    """The towers that everybody knows from the skyline, at their true places and heights. Outlines simplified, no signs."""
    S, out = C.S, []
    S.section(LAMP, "backdrop")
    g1, g2 = GLASS
    bb = unit(np.array([0.956, -0.292]))                          # street grid of the Back Bay
    hu = unit(np.array([0.88, -0.475]))                           # Huntington Avenue

    def beacon(x, y, z, r=0.7):
        S.box(LAMP, "led_red", (x, y, z), (r, r, r))

    def mast(x, y, z, h, r=0.5):
        S.tube(LAMP, "metal_galvanized", [(x, y, z), (x, y + h * 0.6, z)], r, 6)
        S.tube(LAMP, "metal_white", [(x, y + h * 0.6, z), (x, y + h, z)], r * 0.45, 6)
        beacon(x, y + h + 0.6, z)

    # Prudential Tower, 228 m: square shaft in an aluminium grid, dark band below the roof, antennas
    c = np.array([494.0, -905.0])
    out.append(C.slab(c, bb, 24, 24, -1, 206, BAND[0], "world_far_roof_1", bay=3.0, floor=4.0))
    C.slab(c, bb, 23.2, 23.2, 206, 214, "world_far_roof_1", "world_far_roof_1")
    C.slab(c, bb, 24, 24, 214, 226, STONE[1], "world_far_roof_3", bay=3.0, floor=6.0)
    C.slab(c, bb, 14, 14, 226, 231, "world_far_roof_3", "world_far_roof_1")
    for a, b, h in ((-6, 5, 46), (7, -6, 34), (0, 0, 22)):
        p = c + bb * a + np.array([-bb[1], bb[0]]) * b
        mast(p[0], 231, p[1], h)
    out.append(C.slab(c + (30, 52), bb, 95, 34, -1, 15, BAND[1], "world_far_roof_2"))
    # One Dalton, 226 m: soft triangle of glass
    c = np.array([275.0, -729.0])
    tri = Polygon([c + 27.5 * np.array([math.cos(a), math.sin(a)]) for a in (0.45, 0.45 + 2.094, 0.45 + 4.189)]).buffer(-6).buffer(12.5, 5)
    C.tower(tri, -1, 219, g1, bay=2.6, floor=3.6)
    C.tower(tri.buffer(-3.5), 219, 226, g2, bay=2.6)
    out.append(tri)
    beacon(c[0], 227, c[1])
    # 200 Clarendon, 241 m: thin rhomboid of mirror glass with a notch in both short ends
    c = np.array([1111.0, -1133.0])
    n = np.array([-bb[1], bb[0]])
    P = lambda a, b: c + bb * a + n * b
    out.append(Polygon([P(-46, -21), P(38, -10.5), P(40.5, 2), P(44, 5), P(46, 21), P(-38, 10.5), P(-40.5, -2), P(-44, -5)]))
    C.tower(out[-1], -1, 241, g1, bay=3.0, floor=3.9)
    beacon(c[0], 242, c[1])
    # 111 Huntington Avenue, 169 m: glass between stone corners, winter garden crown under an open dome
    c = np.array([576.0, -855.0])
    out.append(C.slab(c, bb, 20, 27, -1, 148, g2, "world_far_roof_1", bay=3.0, floor=4.0))
    for a in (-1, 1):
        for b in (-1, 1):
            C.slab(c + bb * a * 19 + n * b * 26, bb, 3.4, 3.4, -1, 160, STONE[0], "world_far_roof_2")
    ring = [np.array([(c[0] + 17 * math.cos(a) * math.cos(t), 148 + 22 * math.sin(t), c[1] + 17 * math.sin(a) * math.cos(t)) for a in np.linspace(0, 2 * math.pi, 17)]) for t in np.linspace(0, math.pi / 2 * 0.96, 6)]
    for a, b in zip(ring[:-1], ring[1:]):
        S.strip(LAMP, "metal_panel_silver", a, b, flip=True, smooth=True)
    # the old insurance tower with its stepped top and weather light, 151 m
    c = np.array([1251.0, -1189.0])
    for h0, h1, r in ((-1, 92, 21), (92, 108, 16), (108, 118, 11)):
        g = C.slab(c, bb, r, r, h0, h1, STONE[0], "world_far_roof_3")
        out += [g] if h0 < 0 else []
    top = [np.array([(c[0] + r * math.cos(a), h, c[1] + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)]) for h, r in ((118, 10), (134, 2.0))]
    S.strip(LAMP, "world_far_roof_3", *top, flip=True)
    mast(c[0], 134, c[1], 16)
    # hotels, offices and flats of the Back Bay and the Fenway
    for x, z, w, d, h, m in ((405, -770, 24, 10, 105, BAND[0]), (352, -800, 34, 9, 98, BAND[1]), (455, -800, 12, 12, 90, STONE[1]), (823, -889, 30, 13, 116, STONE[1]), (930, -1000, 14, 26, 112, STONE[0]), (640, -770, 40, 11, 38, STONE[0]),
                             (1010, -1110, 26, 20, 103, g2), (1165, -1290, 24, 24, 100, STONE[0]), (1070, -1290, 22, 22, 88, STONE[0]), (880, -1090, 18, 18, 72, BAND[0]), (1240, -1010, 16, 24, 84, g1), (720, -960, 22, 14, 62, BAND[1]),
                             (-770, -690, 18, 34, 84, g1), (-690, -760, 16, 30, 66, BAND[0]), (-880, -640, 20, 30, 98, g2), (-960, -740, 18, 26, 74, STONE[1]), (-330, -1010, 14, 20, 58, BAND[1]), (-560, -1020, 26, 12, 64, STONE[1]),
                             (-1500, -1240, 20, 20, 80, BAND[1]), (-1250, -1290, 12, 12, 70, STONE[1]), (760, 980, 12, 22, 58, BAND[1]), (-150, 900, 14, 30, 47, BAND[0]), (-1420, 560, 14, 24, 64, BAND[1])):
        out.append(C.slab((x, z), bb if x > -400 else unit(np.array([0.93, -0.36])), w, d, -1, h, m, "world_far_roof_1", floor=3.6))
        C.slab((x, z), bb if x > -400 else unit(np.array([0.93, -0.36])), w * 0.5, d * 0.5, h, h + 5, "world_far_roof_3", "world_far_roof_1")
        if h > 80:
            beacon(x, h + 6, z)
    # the financial district, 2.7 km away
    for x, z, w, d, h, m in ((2304, -1844, 18, 18, 208, g1), (2420, -1680, 20, 24, 187, BAND[0]), (2360, -1560, 22, 16, 160, STONE[0]), (2230, -1980, 20, 14, 176, BAND[1]), (2450, -1800, 16, 26, 198, g2), (2150, -1700, 16, 20, 118, STONE[1]),
                             (2390, -1960, 24, 18, 182, BAND[0]), (2280, -1700, 14, 24, 145, g1), (2090, -1880, 20, 16, 104, BAND[1]), (2200, -1560, 18, 22, 132, g2), (2440, -1480, 16, 18, 120, STONE[0]), (2160, -2060, 18, 18, 128, STONE[1])):
        out.append(C.slab((x, z), (0.8, -0.6), w, d, -1, h, m, "world_far_roof_1", floor=3.9))
        beacon(x, h + 1.5, z)
    # the ballpark behind the Fenway: stands, high left wall, six light towers
    c = np.array([-716.0, -870.0])
    A = np.linspace(math.radians(-35), math.radians(215), 27)
    oval = lambda r, h: np.array([(c[0] + r * 1.12 * math.cos(a), h, c[1] + r * math.sin(a)) for a in A])
    S.strip(LAMP, "world_far_brick_1", oval(86, -1), oval(86, 17), flip=False)
    S.strip(LAMP, "concrete_smooth", oval(86, 17), oval(54, 2.2), flip=False)
    S.box(LAMP, "world_paint_teal", (c[0] - 4, 5.5, c[1] - 58), (42, 5.7, 0.7), yaw=0.25)
    S.prism(LAMP, "world_far_yard", Point(*c).buffer(60, 8), 0, 0.3, walls=False)
    for a in (0.1, 0.9, 1.7, 2.5, 3.2, 4.4):
        x, z = c[0] + 92 * math.cos(a), c[1] + 84 * math.sin(a)
        S.tube(LAMP, "metal_galvanized", [(x, -1, z), (x, 38, z)], 0.6, 6)
        S.box(LAMP, "light_panel", (x, 40, z), (5.0, 2.6, 0.5), yaw=dir_yaw(c[0] - x, c[1] - z))
    out.append(Point(*c).buffer(112, 8))
    return out


# --------------------------------------------------------------------------------------------------------------- collision
def walls(S, layout):
    """The distant versions of the houses have no collision. Where players reach them they get walls and a roof here."""
    from outdoor import PLAY
    area = box(PLAY[0] - 3, PLAY[1] - 3, PLAY[2] + 3, PLAY[3] + 3)
    n = 0
    for m in layout.masses:
        if m.near or not m.poly.intersects(area):
            continue
        n += 1
        p = np.array(m.poly.exterior.coords)
        lo, hi = np.c_[p[:, 0], np.full(len(p), -0.5), p[:, 1]], np.c_[p[:, 0], np.full(len(p), m.y + m.h), p[:, 1]]
        for i in range(len(p) - 1):
            S.cquad("tile", lo[i], lo[i + 1], hi[i + 1], hi[i], "brick")
        S.croof("tile", m.poly, m.y + m.h, "concrete")
    print(f"  outdoor: collision for {n} houses at the border")
