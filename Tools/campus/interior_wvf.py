"""West Village F: flats for students on floors 3 to 7, room by room after the floor plan of the building.

The plan was measured once and lies in Data/plans/west_village_f.json, in campus metres (see wvf_plan.py and docs/research/interiors.md): the
shape of every room, doors, free wall ends, glass, walls of unusual thickness and the places of the furniture. This module makes spaces of the
generator out of it and adds what a plan does not tell: heights, the steps of the inner stairs, materials, lamps. The furniture is put up by
interior_wvf_rooms.py. Floors 1 and 2 (classrooms, offices) follow the common scheme, see interior_known_halls.py; floor 8, the plant storey, is in interior_wvf_plant.py.

In the south wing two storeys belong to one flat each (422 to 428 and 622 to 628): living room and one bedroom below, two bedrooms above, half of
the living room two storeys high. Their stairs, and the open one between the lounges, are drawn step by step after the lines of the plan.
"""
import functools
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import interior_generic as G
import interior_kit as K
import interior_known as known
import steps
import wvf_plan
import wvf_walls
from interior_builder import Builder
from interior_geom import TAG, Mesh, clean, multi, polygons, tag_of
from interior_hero import Draw
from interior_stairs import SHAFT, Shaft
from interior_wvf_halls import STYLE, Halls
from interior_wvf_plant import plant
from interior_wvf_rooms import Furniture, look
from wvf_walls import GUARD

G1 = dict(grid_size=1e-3)
MITRE = dict(join_style="mitre", mitre_limit=6)
WHITE = "drywall_white"
FLAT, WET, UNDER = 2.6, 2.4, 2.4                             # ceilings of flats and bathrooms, and below the last steps of an inner stair
RAIL = "woodbars"
LOW = {4: ("422", "424", "426", "428"), 6: ("622", "624", "626", "628")}      # flats with a second storey above
LIP = 0.006
LOOT = dict(bedroom=1.9, living=1.6, bath=0.9, laundry=2.0, study=1.9, lounge=1.8, lobby=1.5, corridor=0.8)      # flats have no lockers and no bins: more lies about


# ---------------------------------------------------------------- the plan in local axes

def stitch(shapes, tol=0.0025):
    """Rooms of a storey share their edges. The corners of each are also set into the edges of its neighbours that pass through them: once
    everything is rounded to millimetres, a slanted edge would miss them otherwise. shapes: lists of rings, each an array of corners."""
    P = np.unique(np.concatenate([r for s in shapes for r in s]), axis=0)
    tree, out = shapely.STRtree(shapely.points(P)), []
    for s in shapes:
        rings = []
        for c in s:
            ring = []
            for a, b in zip(c, np.roll(c, -1, 0)):
                L = float(np.hypot(*(b - a)))
                if L < 1e-6:
                    continue
                k = tree.query(LineString([a, b]), predicate="dwithin", distance=tol)
                t = (P[k] - a) @ (b - a) / L
                ok = (t > tol) & (t < L - tol)
                ring += [a, *P[k[ok][np.argsort(t[ok])]]]
            rings.append(ring)
        g = Polygon(rings[0], rings[1:])
        out.append(g if g.is_valid else multi(polygons(shapely.make_valid(g))))
    return out


@functools.lru_cache(None)
def rooms(theta, ox, oz, lv):
    """{key: (type, name, polygon in local axes)} of a storey."""
    from interior_geom import Frame
    F, R = Frame(ox, oz, theta), wvf_plan.data()["levels"][str(lv)]["rooms"]
    rings = [[np.round(F.local(np.array(r, float)), 3) for r in (q["shape"], *(q.get("holes") or ()))] for q in R]
    return {q["key"]: (q["type"], q.get("name", ""), g) for q, g in zip(R, stitch(rings))}


def unit(key):
    return key[:3] if key and key[:3].isdigit() else key


def grain(g):
    """By how much the walls of a room are turned against the axes of the building, -45 to 45 degrees in radians: its planks and tiles run along them."""
    c = shapely.get_coordinates(max(polygons(g), key=lambda p: p.area).exterior)
    d = np.diff(c, axis=0)
    L, a = np.hypot(*d.T) ** 2, 4 * np.arctan2(d[:, 1], d[:, 0])
    t = math.atan2(float((L * np.sin(a)).sum()), float((L * np.cos(a)).sum())) / 4
    return t if abs(t) > 0.005 else None


def opened(g, r):
    """g without its parts that are narrower than 2 r."""
    return multi(polygons(shapely.intersection(shapely.buffer(shapely.buffer(g, -r, **MITRE), r + 0.004, **MITRE), g, **G1)))


# ---------------------------------------------------------------- stairs

class Flight:
    """Inner stair. risers: (left end, right end) of every riser as one climbs, the last one is the edge of the floor above. runs: (first, last)
    of the straight parts; between them the steps turn. ext: how far the steps run on into the walls, left and right, for every riser."""

    def __init__(self, risers, runs=None, ext=(0.14, 0.14), ends=()):
        self.R = [(np.asarray(a, float), np.asarray(b, float)) for a, b in risers]
        self.n = len(self.R)
        self.runs = runs or [(0, self.n - 1)]
        self.ext = [dict(ends).get(i, ext) for i in range(self.n)]

    @classmethod
    def straight(cls, foot, top, n, w, **kw):
        f, t = np.asarray(foot, float), np.asarray(top, float)
        d = (t - f) / np.hypot(*(t - f))
        r = np.array([-d[1], d[0]]) * w / 2
        return cls([(f + (t - f) * i / (n - 1) - r, f + (t - f) * i / (n - 1) + r) for i in range(n)], **kw)

    def local(self, B):
        o = Flight([(B.frame.local(a), B.frame.local(b)) for a, b in self.R], self.runs)
        o.ext = self.ext
        return o

    def dir(self, i):
        """Right hand and the way up at riser i."""
        a, b = self.R[i]
        r = (b - a) / np.hypot(*(b - a))
        return r, np.array([r[1], -r[0]])

    def at(self, s, side=0.0):
        """Point on a straight flight: s metres from the foot, side to the right of its middle."""
        r, d = self.dir(0)
        return (self.R[0][0] + self.R[0][1]) / 2 + d * s + r * side

    @property
    def length(self):
        a, b = self.R[0], self.R[-1]
        return float(np.hypot(*((b[0] + b[1]) / 2 - (a[0] + a[1]) / 2)))

    def strip(self, s0, s1, left, right):
        return Polygon([self.at(s0, -left), self.at(s0, right), self.at(s1, right), self.at(s1, -left)])

    def wide(self, i):
        (a, b), (r, _), (l, k) = self.R[i], self.dir(i), self.ext[i]
        return a - r * l, b + r * k

    def build(self, B, key, y0, y1, region, tread="wood_oak", riser=WHITE, edge="wood_dark"):
        """Steps with their walking surface. region: where they may lie; they end inside the walls round it."""
        m, C, n = B.mesh(key), B.col, self.n
        h, tag = (y1 - y0) / n, tag_of(tread)
        shapely.prepare(region)
        for i in range(n):
            p, q = self.wide(i)
            r, d = self.dir(i)
            y = y0 + (i + 1) * h
            if i == n - 1:                                                   # just in front of the edge of the floor above
                o = d * LIP
                m.flat(tread, multi(polygons(shapely.intersection(Polygon([p - o, q - o, q, p]), region))), y, True)
                p, q = p - o, q - o
            c = shapely.get_coordinates(shapely.intersection(LineString([p, q]), region))
            if len(c) < 2:
                continue
            c = c[np.argsort((c - p) @ r)]
            m.vrect(riser, c[0], c[-1], y - h, y - 0.03)
            m.vrect(edge, c[0], c[-1], y - 0.03, y)
            if i < n - 1:
                u, v = self.wide(i + 1)
                g = shapely.intersection(Polygon([p, q, v, u]).buffer(0), region)
                b = shapely.intersection(g, Polygon([p, q, q + d * 0.03, p + d * 0.03]))
                m.flat(edge, multi(polygons(b)), y, True)
                m.flat(tread, multi(polygons(shapely.difference(g, b))), y, True)
        k3 = lambda p, y: (float(p[0]), float(y), float(p[1]))
        slopes = []
        for i, j in self.runs:
            a, b = self.R[i]
            foot, (_, d), k = (a + b) / 2, self.dir(i), j - i + 1
            td = float(np.hypot(*((self.R[j][0] + self.R[j][1]) / 2 - foot))) / (k - 1)
            slope = k3(foot, y0 + i * h), d, np.hypot(*(b - a)) / 2, h, td, k
            C.steps(*slope, tag, 0.03)
            q = steps.surface(*slope, 0.03)
            slopes.append((np.array(q[0][:2]), np.array(q[-1][:1:-1])))           # its lower and its upper edge, each from left to right
        for (_, j), (q, _), (_, a), (b, _) in zip(self.runs, self.runs[1:], slopes, slopes[1:]):
            # round the corner over the middles of the turning risers: a screw, level from wall to wall. In one piece for each step it would be too steep near the pole
            S = [a] + [np.array([k3(p, y0 + (e + 0.5) * h) for p in self.R[e]]) for e in range(j + 1, q)] + [b]
            S = [u + (v - u) * s / 3 for u, v in zip(S, S[1:]) for s in range(3)] + [b]
            S = [[u + (v - u) * s for s in (0, 0.3, 0.5, 0.7, 0.85, 1)] for u, v in S]
            for u, v in zip(S, S[1:]):
                for e in range(5):
                    C.quad(u[e], u[e + 1], v[e + 1], v[e], tag)

    def side(self, B, key, y0, y1, i, j, sg, mat=WHITE, t=0.045, low=None, end=None):
        """Closed cheek below the steps i to j on the right (sg 1) or left (-1): from the floor (or `low`) to just above the steps.
        end: it stops this far from the foot of the flight."""
        m, h = B.mesh(key), (y1 - y0) / self.n
        k = 1 if sg > 0 else 0
        p, q = self.R[i][k], self.R[j][k]
        ya, yb = y0 + (i + 1) * h + 0.04, y0 + (j + 1) * h + 0.04
        L = float(np.hypot(*(q - p)))
        d = (q - p) / L
        if end is not None and end < L:
            q, yb, L = p + d * end, ya + (yb - ya) * end / L, end
        o, lo = np.array([-d[1], d[0]]) * sg, y0 if low is None else low
        k3 = lambda a, y: (float(a[0]), float(y), float(a[1]))
        for s, nn in ((t, o), (0.0, -o)):
            c = [k3(p + o * s, lo), k3(q + o * s, lo), k3(q + o * s, yb), k3(p + o * s, ya)]
            N = np.tile((nn[0], 0, nn[1]), (4, 1))
            m.tris(mat, c, N, [(0, -lo), (L, -lo), (L, -yb), (0, -ya)], m._wind(c, N, np.array([(0, 1, 2), (0, 2, 3)])))
        a, b = (p, p + o * t)
        m.vrect(mat, *((a, b) if np.array([-(b - a)[1], (b - a)[0]]) @ d < 0 else (b, a)), lo, ya)
        n = np.array([-d[0] * (yb - ya), L, -d[1] * (yb - ya)])
        m.facing("wood_oak", k3(p, ya), k3(p + o * t, ya), k3(q + o * t, yb), k3(q, yb), n / np.linalg.norm(n), ((0, 0), (t, 0), (t, L), (0, L)))
        B.col.quad(k3(p + o * t, lo), k3(q + o * t, lo), k3(q + o * t, yb), k3(p + o * t, ya), tag_of(mat))
        return p + o * t / 2, q + o * t / 2, ya - 0.04 - h * 0.2, yb - 0.04 + h * 0.2 - 0.0

    def handrail(self, B, key, y0, y1, i, j, sg, net, above=None):
        """Round rail on the wall beside the steps i to j. net: the lane between its walls, above: the same on the next storey, where the wall may stand further inside."""
        k, h = (1 if sg > 0 else 0), (y1 - y0) / self.n
        walls = [shapely.buffer(g, 0.02, **MITRE) for g in ((net,) if above is None else (net, above))]
        m, o, ends, net = B.mesh(key), self.dir(i)[0] * sg, [], walls[0] if above is None else shapely.intersection(*walls)
        for e in (i, j):
            mid = (self.R[e][0] + self.R[e][1]) / 2
            c = shapely.get_coordinates(shapely.intersection(LineString([mid, mid + o * 1.2]), net))
            ends.append(mid + o * (min(float(((c - mid) @ o).max()) - 0.02, np.hypot(*(self.R[e][1] - mid)) + 0.1) - 0.06))        # where the wall has ended: beside the step
        p, q = ends
        a, b = y0 + (i + 1) * h + 0.88, y0 + (j + 1) * h + 0.88
        k = Mesh()
        k.tube("wood_oak", (p[0], a, p[1]), (q[0], b, q[1]), 0.021, 8, True)
        for P, N, U, I in k.t["wood_oak"]:                                      # its grain runs along it
            m.tris("wood_oak", P, N, np.asarray(U)[:, ::-1], I)
        L = float(np.hypot(*(q - p)))
        for t in np.linspace(0.12, 0.88, max(2, round(L / 1.1))):
            c, y = p + (q - p) * t, a + (b - a) * t
            w = shapely.get_coordinates(shapely.intersection(LineString([c, c + o * 0.3]), walls[-1 if y > y1 else 0]))
            w = min(max(float(((w - c) @ o).max(initial=0.0)) - 0.015, 0.06), 0.2)
            m.tube("metal_black", (c[0], y - 0.02, c[1]), (c[0] + o[0] * w, y - 0.05, c[1] + o[1] * w), 0.007, 5)


def lerp(a, b, n):
    """n risers in equal steps from a to b."""
    a, b = np.array(a, float), np.array(b, float)
    return [tuple(a + (b - a) * i / (n - 1)) for i in range(n)]


# After the lines of the plan, in campus metres. By the last two figures of the flat.
FLIGHTS = {
    "26": Flight.straight((-268.9862, 186.7306), (-268.5141, 183.1651), 15, 0.90, ext=(0.25, 0.0)),
    "24": Flight.straight((-260.0228, 187.5809), (-259.7302, 183.9888), 15, 0.90, ext=(0.25, 0.0)),
    "22": Flight(lerp(((-253.032, 180.208), (-253.104, 181.097)), ((-250.436, 180.27), (-250.521, 181.17)), 11) + [((-249.469, 180.279), (-250.401, 181.095))]
                 + [((-249.54, 181.233), (-250.478, 181.213)), ((-249.553, 181.492), (-250.494, 181.461)), ((-249.586, 181.751), (-250.525, 181.718)), ((-249.613, 182.001), (-250.542, 181.97))],
                 [(0, 10), (12, 15)], (0.3, 0.1), {11: (0.3, 0.12)}),
    "28": Flight([((-279.006, 182.124), (-278.889, 181.184)), ((-279.264, 182.047), (-279.152, 181.187)), ((-279.518, 182.004), (-279.406, 181.144)), ((-279.766, 181.96), (-279.664, 181.102)),
                  ((-280.028, 181.918), (-279.918, 181.058)), ((-280.278, 181.882), (-280.18, 181.017)),
                  ((-281.113, 181.672), (-280.214, 180.98)), ((-281.018, 180.868), (-280.214, 180.98)), ((-280.914, 180.063), (-280.214, 180.98)),
                  ((-280.072, 180.194), (-280.169, 180.978)), ((-279.817, 180.238), (-279.915, 181.022)), ((-279.562, 180.282), (-279.664, 181.058)), ((-279.301, 180.315), (-279.401, 181.099)),
                  ((-279.048, 180.35), (-279.146, 181.142)), ((-278.784, 180.391), (-278.883, 181.183)), ((-278.529, 180.434), (-278.631, 181.218))],
                 [(0, 5), (9, 15)], (0.3, 0.0)),
    "34": Flight.straight((-226.596, 156.8605), (-231.5205, 157.995), 19, 1.12, ext=(0.25, 0.25)),
}
BOX_END = {"26": 3.1075, "24": 3.1915, "34": 3.50}           # wall under the steps, metres from the foot; behind it the next room has a low ceiling
GUARD_END = {"26": 3.30, "24": 3.32}                         # the railing of the open side ends at the wall of the bedroom above


# ---------------------------------------------------------------- storeys 3 to 7

class Storey(Draw):
    def __init__(self, B, lv):
        super().__init__(B, lv)
        self.L = wvf_plan.data()["levels"][str(lv)]
        self.t = {frozenset(w[:2]): w[2] for w in self.L["walls"]}
        self.fl.exact, self.fl.no_auto, self.fl.bends, self.fl.on_lines = self.thick, True, self.bends, self.on_lines
        f = B.frame
        self.R = rooms(f.theta, *f.o, lv)
        self.up = rooms(f.theta, *f.o, lv + 1) if lv in (3, 4, 5, 6) else {}
        self.pt = lambda p: f.local(np.asarray(p, float))
        self.steps = {k: v.local(B) for k, v in FLIGHTS.items()}
        self.lanes = []                                       # (flight, region of the steps) that start on this storey
        self.F, self.H = Furniture(self), Halls(self)

    # -- helpers --------------------------------------------------------------------------------------------------------
    def thick(self, a, b):
        t = [s.wall_t for s in (a, b) if s.wall_t]
        if t:
            return max(t)
        k = [s.opts.get("plan") for s in (a, b)]
        t = self.t.get(frozenset(k))
        if t:
            return t
        if a.solid or b.solid or not all(k) or unit(k[0]) != unit(k[1]):
            return 0.18
        return 0.13

    def guard(self, w):
        """Is this wall the board between the steps of 22 or 28 and the room?"""
        k = {s.opts.get("plan") or "" for s in (w.a, w.b)} if w.a is not None else {""}
        u = min(k)
        return u[1:] in ("22", "28") and k == {u, u + "s"} and abs(w.d @ self.steps[u[1:]].dir(0)[1]) > 0.9

    def bends(self, walls):
        return wvf_walls.bends(self, walls)

    def on_lines(self, walls, meet):
        wvf_walls.on_lines(self, walls, meet)

    def shape_of(self, k):
        return self.R[k][2]

    def add(self, key, g, type, name="", num="", **kw):
        kw["opts"] = dict(kw.get("opts") or {}, plan=key)
        if type in ("living", "bedroom", "bath"):
            u = unit(key)
            kw["opts"]["grain"] = grain(self.R[key if type == "bath" else u if u in self.R else u + "h"][2])      # one direction for the whole flat
        kw.setdefault("furnish", False)
        if type in LOOT:
            kw.setdefault("loot", LOOT[type])
        return self.fl.add(g, type, name, num, **kw)

    def parts(self, *keys):
        return [s for s in self.fl.spaces if s.opts.get("plan") in keys]

    def piece(self, key, p):
        """The part of a room that a door at p leads into."""
        if key.startswith("Stair "):
            return key
        q = Point(p).buffer(0.32)
        return max(self.parts(key, key + "u"), key=lambda s: (shapely.intersection(s.poly.boundary, q).length, -s.poly.distance(Point(p))), default=None)

    # -- all of it ------------------------------------------------------------------------------------------------------
    def draw(self):
        fl, R, lv = self.fl, self.R, self.lv
        low, upper = LOW.get(lv, ()), LOW.get(lv - 1, ())
        for k, (t, name, g) in R.items():                     # the large rooms first, the others are stamped onto them
            if t == "living":
                self.flat(k, shapely.union_all([g, R[k + "s"][2]], **G1) if k in low else g)
            elif t in ("corridor", "lobby", "lounge"):
                self.public(k, t, name, g)
        for u in low:
            self.maisonette(u)
        for u in upper:
            self.gallery(u)
        if lv in (3, 5):
            self.lounge_below()
        for k, (t, name, g) in R.items():
            if t in ("bedroom", "bath", "solid", "closet", "vestibule", "storage", "study", "laundry", "case", "niche"):
                getattr(self, t)(k, name, g)
            elif t == "void" and k == "void":
                self.add(k, g, "void", void=True, group="circ", ceil=WHITE, ceil_h=0, opts=dict(rail="glass"))
        for u in low:
            self.under(u)
            if u[1:] == "22":                                 # box in the corner between the front door and the window
                self.solid("pier", "", Polygon(self.pt([(-254.553, 179.80), (-254.245, 179.80), (-254.27, 180.125), (-254.575, 180.12)])))
        self.landings()
        self.bays()
        if lv in (3, 5):
            self.open_stair()
        elif lv in (4, 6):
            self.open_stair_top()
        self.doors()
        self.details()
        self.F.floors()
        self.H.floors()
        fl.fittings.append(self.finish)
        return self

    # -- rooms ----------------------------------------------------------------------------------------------------------
    def flat(self, k, g, **kw):
        """Living room of a flat, or the hall upstairs."""
        u = unit(k)
        if len(k) == 3:
            kw.setdefault("accent", (look(u).wall, "long"))
        return self.add(k, g, "living", "Unit", u, group=u, ceil_h=FLAT, floor="wood_floor_oak", furnish=self.F.living, light=self.F.living_lamps, **kw)

    def tread(self, k, g, u, group=None):
        """Part of the lane of an inner stair."""
        return self.add(k, g, "living", "Unit", u, group=group or u, shaft=True, floor="wood_floor_oak", light=self.F.living_lamps, loot=0)

    def public(self, k, t, name, g):
        self.add(k, g, t, name, group="circ", ceil=WHITE, **self.H.kind(k, t))

    def bedroom(self, k, name, g):
        self.add(k, g, "bedroom", "Bedroom", k, group=k, ceil_h=FLAT, floor="int_carpet_taupe", furnish=self.F.bedroom, light=self.F.bedroom_lamps)

    def bath(self, k, name, g):
        self.add(k, g, "bath", "Bathroom " + unit(k), group=k, ceil_h=WET, furnish=self.F.bath, light=self.F.bath_lamps)

    def solid(self, k, name, g):
        self.add(k, g, "solid", solid=True)

    def closet(self, k, name, g):
        self.solid(k, name, g)

    def vestibule(self, k, name, g):
        self.add(k, g, "vestibule", name, group=k, ceil=WHITE, floor="carpet_grey", furnish=self.H.vestibule)

    def storage(self, k, name, g):
        self.add(k, g, "mech" if "Electric" in name or "Mechanical" in name else "storage", name, group=k, ceil=WHITE, ceil_h=2.7, furnish=self.F.storage)

    def study(self, k, name, g):
        self.add(k, g, "study", name, "406" if self.lv == 4 else "606", group=k, style="glass", ceil=WHITE, furnish=self.F.study)

    def laundry(self, k, name, g):
        self.add(k, g, "laundry", name, "306" if self.lv == 3 else "506", group=k, ceil=WHITE, furnish=self.F.laundry)

    def case(self, k, name, g):
        self.add(k, g, "void", void=True, group=k, style="glass", ceil=WHITE, ceil_h=2.5, opts=dict(glass_top=2.4))

    def niche(self, k, name, g):
        self.add(k, g, "corridor", name, group="circ", ceil=WHITE, ceil_h=2.4, furnish=self.F.niche)

    # -- flats on two storeys -------------------------------------------------------------------------------------------
    def above(self, u):
        """(hall, opening) of the upper storey of a flat, with the edge of its floor exactly at the last riser."""
        U = self.R if u + "h" in self.R else self.up
        h, v, s = (U[u + x][2] for x in "hvs")
        all_ = shapely.union_all([h, v, s], **G1)
        hall = max(polygons(opened(h, 0.07)), key=lambda p: p.area)
        f = self.steps[u[1:]]
        (a, b), (r, d) = f.R[-1], f.dir(f.n - 1)
        a, b = a - r * 0.3, b + r * 0.3
        land, lane = Polygon([a, b, b + d * 0.5, a + d * 0.5]), Polygon([a, b, b - d * 0.5, a - d * 0.5])
        hall = shapely.union_all([shapely.difference(hall, lane, **G1), shapely.intersection(all_, land, **G1)], **G1)
        if u[1:] == "22":                                         # the wall between the last steps and the washstand
            hall = shapely.difference(hall, Polygon(self.pt([(-250.545, 181.05), (-249.20, 181.05), (-249.20, 181.99), (-250.625, 181.975)])), **G1)
            hall = shapely.union_all([hall, shapely.intersection(all_, Polygon(self.pt([(-250.545, 181.21), (-250.625, 181.975), (-250.9, 181.975), (-250.9, 181.21)])), **G1)], **G1)
        hall = max(polygons(opened(hall, 0.04)), key=lambda p: p.area)
        return hall, multi(polygons(shapely.difference(all_, hall, **G1)))

    def maisonette(self, u):
        """Lower storey: the part below the opening goes up to the ceiling of the next one; the lane of the stair is a space of its own."""
        k, f = u[1:], self.steps[u[1:]]
        room = shapely.union_all([s.poly for s in self.parts(u)], **G1)
        hall, V = self.above(u)
        rim = [shapely.intersection(V.boundary, g.boundary, **G1) for q, (t, _, g) in self.up.items() if q[:3] != u or t in ("bedroom", "bath") if g.intersects(V)]
        rim = [shapely.buffer(e, 0.065, cap_style="flat", **MITRE) for e in rim if not e.is_empty]        # the walls up there stand on the edge of their floor
        rest = opened(shapely.difference(room, shapely.difference(V, shapely.union_all(rim), **G1), **G1), 0.11)
        rest = multi([p for p in polygons(rest) if p.area > 1.0])                              # small corners below the rooms up there: see seams
        self.flat(u, shapely.difference(room, rest, **G1), shaft=True)
        if k in ("24", "26"):
            lane = f.strip(0.0, BOX_END[k], 0.9, 0.5)
            self.tread(u + "s", lane, u)
        elif k == "22":
            box = [(-253.06, 179.95), (-249.355, 179.95), (-249.355, 181.2287), (-250.565, 181.169), (-253.115, 181.104)]      # up to the low wall in under()
            self.tread(u + "s", Polygon(self.pt(box)), u, u + "s")
            foot = [(-253.45, 179.95), (-253.06, 179.95), (-253.115, 181.104), (-253.50, 181.094)]
            self.tread(u + "f", Polygon(self.pt(foot)), u)
        else:
            south = [(-278.947, 181.655), (-278.918, 181.21), (-280.214, 180.99), (-281.3, 180.9), (-281.4, 181.721), (-281.179, 181.757), (-279.0, 182.115)]
            north = [(-280.214, 180.99), (-278.918, 181.21), (-278.58, 181.267), (-278.44, 180.30), (-281.1, 179.80), (-281.3, 180.9)]
            foot = [(-278.918, 181.21), (-279.0, 182.115), (-278.60, 182.181), (-278.50, 181.28)]
            for x, g in (("s", south), ("n", north)):
                self.tread(u + x, Polygon(self.pt(g)), u, u + "s")
            self.add(u + "f", Polygon(self.pt(foot)), "living", "Unit", u, group=u, ceil_h=FLAT, floor="wood_floor_oak", light=False, loot=0)      # below a wall up there: with the ceiling of the kitchen

    def under(self, u):
        """The entrance of the bedroom, below the last steps: a lower ceiling, and towards the steps a wall that ends there."""
        k, f, fl = u[1:], self.steps[u[1:]], self.fl
        S, low = self.parts(u + "s"), None
        if k in ("24", "26"):
            bed, end = u + "A", BOX_END[k]
            a, o = f.at(end), f.dir(0)[0]
            side = lambda g, s0, s1, sg: max(float((c - a) @ o) * sg for c in shapely.get_coordinates(shapely.intersection(g, f.strip(s0, s1, 2, 2))))
            old = max(S, key=lambda s: s.poly.area)
            left = side(old.poly, end - 0.6, end - 0.25, -1)
            g = max(polygons(shapely.intersection(f.strip(end, f.length + 2, left, 0.8), shapely.union_all([s.poly for s in self.parts(bed)]), **G1)), key=lambda p: p.area)
            right = side(g, end + 0.2, end + 0.6, 1)
            # both reach exactly to the low wall between them
            box = shapely.union_all([old.poly, f.strip(end - 0.3, end, left, 0.5)], **G1)
            fl.spaces.remove(old)
            S = [self.tread(u + "s", box, u)]
            low = self.add(bed + "u", shapely.union_all([g, f.strip(end, end + 0.2, left, right)], **G1), "bedroom", "Bedroom", bed, group=bed, ceil_h=UNDER, floor="int_carpet_taupe",
                           furnish=self.F.bedroom, light=False, loot=0, opts=dict(under=True))
            wall = [f.at(end, -left), f.at(end, right + 0.065)]
            t = 0.2 if k == "24" else 0.12
        elif k == "22":
            g = [(-250.565, 181.169), (-249.268, 181.233), (-249.338, 182.022), (-250.565, 181.969)]      # as far as the wall beside the kitchen
            low = self.add(u + "u", Polygon(self.pt(g)), "living", "Unit", u, group=u, ceil_h=UNDER, floor="wood_floor_oak", light=False, loot=0, opts=dict(under=True))
            wall, t = [self.pt((-250.565, 181.169)), self.pt((-249.268, 181.233))], GUARD
        if low is not None:
            for s in S:
                fl.open(s, low)
            fl.extra.append((*wall, t, UNDER, WHITE))
        for s in S + self.parts(u + "n"):                                      # below the upper lane of 28 the side of the steps is the wall
            for q in self.parts(u + "f"):
                fl.open(s, q)
        self.lanes.append((k, u, f, S + self.parts(u + "n") + ([low] if low is not None else []), low))

    def piers(self, u, V):
        """Piers and thick walls of the storey below that stand in the opening go on up here. The opening without them."""
        down = wvf_plan.data()["levels"][str(self.lv - 1)]["walls"]
        t = {(set(w[:2]) - {u, u + "s"}).pop(): w[2] for w in down if set(w[:2]) & {u, u + "s"} and w[0] != w[1] and set(w[:2]) != {u, u + "s"}}
        for q, (kind, _, g) in rooms(self.B.frame.theta, *self.B.frame.o, self.lv - 1).items():
            if kind not in ("solid", "closet") or not g.intersects(V):
                continue
            for p in polygons(opened(shapely.intersection(g, V, **G1), 0.03)):
                if p.area > 0.05:
                    self.add(u + "p", p, "solid", solid=True, wall_t=t.get(q, 0.18))
                    V = multi(polygons(opened(shapely.difference(V, p, **G1), 0.03)))
        return V

    def gallery(self, u):
        """Upper storey: hall, and the opening above the living room with the stair."""
        k, f = u[1:], self.steps[u[1:]]
        hall, V = self.above(u)
        V = self.piers(u, V)
        self.flat(u + "h", hall, opts=dict(plate="", rail=RAIL))
        (a, b), (r, d) = f.R[-1], f.dir(f.n - 1)
        gate = LineString([a - r * 0.2, b + r * 0.2])
        kw = dict(void=True, ceil=WHITE, ceil_h=FLAT, wall=WHITE)
        if k == "22":
            s, v = sorted(polygons(V), key=lambda p: p.distance(Point(f.R[0][0])))[:2]
            self.add(u + "s", s, "void", group=u + "s", opts=dict(gates=[gate]), **kw)
            land = Polygon([a - r * 0.02, b + r * 0.02, b + r * 0.02 + d * 0.25, a - r * 0.02 + d * 0.25])
            h2 = self.flat(u + "h", land, opts=dict(plate="", rail=RAIL))
            for q in self.parts(u + "s"):
                self.fl.open(q, h2)
            self.fl.extra.append((self.pt((-250.618, 181.90)), self.pt((-250.638, 182.12)), 0.13, None, None))
            self.add(u + "v", v, "void", group=u, **kw)
        else:
            self.add(u + "v", V, "void", group=u, opts=dict(gates=[gate]), **kw)

    # -- lounge and open stair --------------------------------------------------------------------------------------------
    def lounge_below(self):
        g = shapely.intersection(self.up["void"][2], self.shape_of("lounge"), **G1)
        self.add("lounge", g, "lounge", "Lounge", group="circ", ceil=WHITE, shaft=True, **self.H.kind("lounge", "lounge"))

    def open_stair(self):
        """The stair from lounge to lounge. The laundry reaches in below its upper half."""
        f, fl, g = self.steps["34"], self.fl, self.shape_of("stair34")
        cut = f.strip(BOX_END["34"], 9.0, 3, 3)
        a, b = shapely.difference(g, cut, **G1), shapely.intersection(g, cut, **G1)
        s = self.add("stair34", max(polygons(a), key=lambda p: p.area), "lounge", "Open Stair", group="s34", shaft=True, floor="wood_floor_oak", ceil=WHITE, light=self.H.stair_lamps, loot=0)
        low = self.add("laundry", max(polygons(b), key=lambda p: p.area), "laundry", "Laundry", "306" if self.lv == 3 else "506", group="laundry", ceil=WHITE, ceil_h=1.75,
                           furnish=self.F.laundry, light=False, loot=0, opts=dict(under=True))
        low.niche = True                                          # the big dryers fill it
        fl.open(s, low)
        for q in self.parts("lounge"):
            fl.open(s, q)
        for q in self.parts("laundry"):
            for o in self.parts("lounge"):
                fl.glass(q, o)
        fl.extra.append((f.at(BOX_END["34"], -0.62), f.at(BOX_END["34"], 0.62), 0.14, 1.75, WHITE))
        self.lanes.append(("34", "stair34", f, [s, low], low))

    def open_stair_top(self):
        f = self.steps["34"]
        (a, b), (r, d) = f.R[-1], f.dir(f.n - 1)
        n0, n1 = (self.pt(p) for p in ((-226.949, 156.281), (-231.675, 157.340)))
        s0, s1 = (self.pt(p) for p in ((-226.725, 157.465), (-231.827, 158.645)))
        top = LineString([a - r * 0.6, b + r * 0.6])
        on = lambda p, q: np.array(shapely.get_coordinates(shapely.intersection(LineString([p - (q - p), q + (q - p)]), top))[0])
        self.add("corr", self.shape_of("stair34"), "corridor", self.R["corr"][1], group="circ", ceil=WHITE, **self.H.kind("corr", "corridor"))
        g = Polygon([n0, on(n0, n1), on(s0, s1), s0])
        gates = [LineString([on(n0, n1), on(s0, s1)]), LineString([s0, on(s0, s1)]), LineString([n0, s0])]        # the rail on these sides: see balustrade
        self.add("stair34", g, "void", void=True, group="circ", ceil=WHITE, ceil_h=0, opts=dict(gates=gates, rail="glass"))

    def bays(self, deep=0.6):
        """Every window opens into the room behind it, also through a deep front."""
        fl = self.fl
        for a, b, _, _, kind in fl.windows:
            a, b = np.asarray(a, float), np.asarray(b, float)
            L = float(np.hypot(*(b - a)))
            if kind != "window" or L < 0.4:
                continue
            n = np.array([-(b - a)[1], (b - a)[0]]) / L * deep
            if not fl.outline.contains(Point((a + b) / 2 + n / 2)):
                n = -n
            zone = Polygon([a - n * 0.02, b - n * 0.02, b + n, a + n])
            for s in [s for s in fl.spaces if s.solid and s.poly.intersects(zone)]:
                g = max(polygons(shapely.intersection(s.poly, zone, **G1)), key=lambda p: p.area, default=None)
                if g is None or np.ptp((shapely.get_coordinates(g) - a) @ (b - a) / L) < 0.6 * L:
                    continue
                near = [(shapely.length(shapely.intersection(shapely.buffer(g, 0.02), o.poly.boundary)), i) for i, o in enumerate(fl.spaces) if not o.solid and o.opts.get("plan") != "case" and o.poly.intersects(g)]
                if not near or max(near)[0] < 0.4 * L:
                    continue
                o = fl.spaces[max(near)[1]]
                u, rest = clean(shapely.union_all([o.poly, g], **G1)), [p for p in clean(shapely.difference(s.poly, g, **G1)) if p.area > 0.02]
                if len(u) != 1:
                    continue
                o.poly = u[0]
                fl.spaces.remove(s)
                for p in rest:
                    fl.spaces.append(fl._copy(s, p))

    def landings(self):
        """The wall with the lift doors is one straight line, without the shallow recesses of the plan."""
        fl = self.fl
        for c in self.B.cores:
            if c.kind != "elevator" or self.lv not in c.floors:
                continue
            sh = Shaft(self.B, c)
            strip = sh.rect(-sh.w / 2 - SHAFT / 2, sh.w / 2 + SHAFT / 2, -SHAFT / 2 - 0.3, -SHAFT / 2)
            host = max((s for s in fl.spaces if s.type in ("lobby", "corridor")), key=lambda s: shapely.intersection(s.poly, strip).area)
            s = self.add(host.opts["plan"], strip, host.type, host.name, group="circ", ceil=WHITE)
            u = clean(shapely.union_all([host.poly, s.poly], **G1))
            if len(u) == 1:
                host.poly = u[0]
                fl.spaces.remove(s)

    # -- doors, wall ends, columns ------------------------------------------------------------------------------------------
    def doors(self):
        for d in self.L["doors"]:
            p, into = self.pt(d["at"]), d["into"]
            out = d["b"] if d["a"] == into else d["a"]
            a, b = self.piece(out, p), self.piece(into, p)
            self.fl.door(a, b, p, w=1.0, hinge=self.pt(d["hinge"]))

    def flush(self, a, b, t):
        """A free-standing wall t thick from a to b. Below the edge of an opening in the ceiling, off its plane by less than two centimetres, it is put into it."""
        d = (b - a) / np.hypot(*(b - a))
        n = np.array([-d[1], d[0]])
        for s in self.fl.spaces:
            for p in polygons(s.poly) if s.shaft and not s.void else ():
                C = shapely.get_coordinates(p.exterior)
                for u, v in zip(C, C[1:]):
                    e = (v - u) / max(np.hypot(*(v - u)), 1e-9)
                    if abs(e @ n) > 0.04 or min((k - u) @ e for k in (a, b)) < -0.1 or max((k - v) @ e for k in (a, b)) > 0.1:
                        continue
                    m = np.array([-e[1], e[0]])
                    for sg in (-1, 1):
                        off = [float((k + n * sg * t / 2 - u) @ m) for k in (a, b)]
                        if max(map(abs, off)) < 0.025:
                            return a - m * off[0], b - m * off[1], t
        return a, b, t

    def details(self):
        fl = self.fl
        solid = shapely.union_all([s.poly for s in fl.spaces if s.solid])
        for e in self.L["ends"]:
            if e["room"].endswith("s") and e["room"][:3].isdigit():       # between the lanes of a stair
                continue
            a, b = self.pt(e["a"]), self.pt(e["b"])
            L = float(np.hypot(*(b - a)))
            if L > 0.12:
                fl.extra.append((*self.flush(a, b + (b - a) / L * 0.07, 0.12), None, None))
        for w in self.L.get("partitions", ()):                             # thin walls inside a room: around refrigerators, behind the free arm of a kitchen
            q = [self.pt(p) for p in w["line"]]
            for a, b in zip(q, q[1:]):
                fl.extra.append((*self.flush(a, b, w["t"]), None, None))
        for c in self.L["columns"]:
            p = self.pt(c["at"])
            if c.get("shape"):
                g = Polygon(self.pt(c["shape"]))
                if not shapely.buffer(solid, 0.05).covers(g):
                    fl.columns.append((g, WHITE))
            else:
                g = K.disc(*p, max(c["size"], 0.2) / 2, 14)
                if not solid.intersects(g):
                    fl.columns.append((g, "metal_white"))

    def finish(self, fl):
        """What stands on the finished shell: steps, guards."""
        B, y0, y1 = self.B, fl.y, fl.next_y
        for k, u, f, S, low in self.lanes:
            net = lane(S)
            f.build(B, fl.level, y0, y1, steps_in(S))
            if k in GUARD_END:
                self.open_side(f, k, y0, y1)
                B.later.append(lambda f=f, net=net: f.handrail(B, fl.level, y0, y1, 0, f.n - 2, -1, net, nets([s for s in B.floors[fl.level + 1].spaces if s.void and s.type != "elevator"])))
            elif k == "28":
                p, q, a, b = f.side(B, fl.level, y0, y1, 9, 15, 1, t=0.038)     # so slim that it ends behind the corner of the wall
                B.railing(None, p, q, RAIL, B.mesh(fl.level), y=a, y1=b)
                f.handrail(B, fl.level, y0, y1, 0, 5, -1, net)
            elif k == "22":
                f.handrail(B, fl.level, y0, y1, 0, 9, 1, net)
            elif k == "34":
                top = int((y1 - y0 - 1.0) / (y1 - y0) * f.n) - 1               # above that there is no wall beside it
                for sg in (-1, 1):
                    f.handrail(B, fl.level, y0, y1, 0, top, sg, net)
            if low is not None and low.net is not None:
                self.cheeks(S, low, y1)
            if k in GUARD_END:                                    # the low wall ends in a pier that carries the floor above
                K.prism(B, fl.level, f.strip(BOX_END[k] - 0.01, BOX_END[k] + (0.11 if k == "24" else 0.07), -0.452, 0.565), low.top - 0.02, y1, WHITE, WHITE)
        self.fixtures()

    # -- built in -------------------------------------------------------------------------------------------------------
    def fixtures(self):
        lv, y = self.lv, self.fl.y
        for c in self.L["closets"]:
            self.closet_door(c)
        for u in LOW.get(lv - 1, ()):
            if u[1:] == "28":                                     # between the hall and the two lanes of the stair
                self.half_wall([(-281.179, 181.757), (-278.82, 182.145)], GUARD, y, y + 0.97, 0.10)
        if lv in (4, 6):
            self.balustrade()
        if lv in (3, 5):
            self.show_case()
        if lv == 3:
            self.skylight()

    def half_wall(self, pts, t, y0, y1, cap, cut=None):
        g = K.path([self.pt(p) for p in pts], t)
        K.prism(self.B, self.lv, g, y0, y1, WHITE, "")
        K.prism(self.B, self.lv, K.path([self.pt(p) for p in pts], cap), y1, y1 + 0.035, "wood_oak", "wood_oak", "wood_oak")

    def closet_door(self, c):
        """Door of a shallow closet: it stays shut. The leaf stands on the wall between its hinge and its strike."""
        fl, m = self.fl, self.B.mesh(self.lv)
        h, k = self.pt(c["hinge"]), self.pt(c["strike"])
        L = float(np.hypot(*(k - h)))
        d, mid = (k - h) / L, (h + k) / 2
        best = None
        for s in fl.spaces:
            if s.solid or s.void or s.net is None:
                continue
            for ring in fl.edges.get(id(s), ()):
                for e in ring:
                    if e["kind"] not in ("wall", "outer") or abs(e["d"] @ d) < 0.99 or e["L"] < L * 0.8:
                        continue
                    t, off = (mid - e["p"]) @ e["d"], abs((mid - e["p"]) @ e["n"])
                    other = e["other"]
                    if off < 0.3 and L * 0.4 < t < e["L"] - L * 0.4 and (other is None or other.solid or other.niche or c["key"].endswith("s")):
                        if best is None or off < best[0]:
                            best = (off, e, t)
        if best is None:
            self.B.notes.append(f"{self.lv}: no wall for the closet door {c['key']}")
            return
        _, e, t = best
        y, n, r = fl.y, e["n"], np.array([-e["n"][1], e["n"][0]])
        t = min(max(t, L / 2 + 0.05), e["L"] - L / 2 - 0.05) if e["L"] > L + 0.1 else e["L"] / 2
        o, yaw = e["p"] + e["d"] * t, math.atan2(n[0], -n[1])
        for s in (-1, 1):
            q = o + r * s * (L / 2 + 0.0275) + n * 0.014
            m.box("wood_oak", q[0], q[1], y, y + 2.13, 0.055, 0.028, yaw, "b")
        q = o + n * 0.014
        m.box("wood_oak", q[0], q[1], y + 2.075, y + 2.13, L, 0.028, yaw, "lr")
        m.box("wood_dark", *(o + n * 0.0015), y, y + 2.075, L, 0.003, yaw, "tblrb")             # the shadow round the leaf
        for a, b in ((0.004, 0.5), (0.5, 0.996)) if L > 0.75 else ((0.004, 0.996),):
            q = o + r * (L * (a + b) / 2 - L / 2) + n * 0.009
            m.box("wood_panel_oak", q[0], q[1], y + 0.012, y + 2.069, L * (b - a) - 0.004, 0.012, yaw, "b")
        side = 1.0 if (k - o) @ r > 0 else -1.0
        q = o + r * side * (L / 2 - 0.07)
        k3 = lambda p, h: (float(p[0]), y + h, float(p[1]))
        m.tube("chrome", k3(q + n * 0.014, 1.0), k3(q + n * 0.055, 1.0), 0.011, 6)
        m.tube("chrome", k3(q + n * 0.055, 1.0), k3(q + n * 0.055 - r * side * 0.11, 1.0), 0.0095, 6, True)

    def balustrade(self):
        """Glass round the opening of the open stair, on a broad oak ledge along the corridor."""
        B, lv, y = self.B, self.lv, self.fl.y
        P = {4: [(-226.943, 156.322), (-226.635, 157.808), (-231.768, 159.001), (-231.814, 158.783)],
             6: [(-226.946, 156.316), (-226.634, 157.806), (-231.647, 158.976), (-231.693, 158.749)]}[lv]
        P = [self.pt(p) for p in P]
        i0, i1 = self.pt((-226.725, 157.465)), self.pt((-231.827, 158.645))
        d = (P[2] - P[1]) / np.hypot(*(P[2] - P[1]))
        n = np.array([-d[1], d[0]])
        n = n if (i0 - P[1]) @ n > 0 else -n
        g = Polygon([i0 + d * 0.03, i1 - d * 0.03, P[2] + n * 0.04 - d * 0.03, P[1] + n * 0.04 + d * 0.03])
        K.prism(B, lv, g, y, y + 0.42, WHITE, "")
        K.prism(B, lv, shapely.union_all([g, shapely.buffer(LineString([i0 + d * 0.03, i1 - d * 0.03]), 0.02, cap_style="flat")]), y + 0.42, y + 0.46, "wood_oak", "wood_oak", "wood_oak")
        for p, q in zip(P, P[1:]):
            B.railing(self.fl, p, q, "glass")

    def show_case(self):
        """Glass case at the bend of the corridor. Floor 3: the building itself as a model; floor 5: a husky."""
        B, lv, y, m = self.B, self.lv, self.fl.y, self.B.mesh(self.lv)
        s = next(iter(self.parts("case")), None)
        if s is None or s.net is None:
            return
        g = max(s.parts, key=lambda p: p.area)
        top = y + 0.46
        K.prism(B, lv, shapely.buffer(g, -0.004, **MITRE), y, top, "wood_panel_oak", "int_felt_white")
        c = shapely.get_coordinates(shapely.minimum_rotated_rectangle(g))
        e = [(float(np.hypot(*(b - a))), a, b) for a, b in zip(c, c[1:])]
        L, a, b = max(e, key=lambda t: t[0])
        d, W, o = (b - a) / L, min(t[0] for t in e), np.array(g.centroid.coords[0])
        yaw = math.atan2(d[1], d[0])
        m.box("light_panel", *o, y + 2.37, y + 2.385, L * 0.8, 0.09, yaw, "t")
        B.light(*o[:1], y + 2.34, *o[1:], lv, 1.7, 3.2, (1.0, 0.95, 0.86), (L * 0.8, 0.12), yaw=yaw)
        if lv == 3:
            self.model(o, d, L - 0.12, W - 0.08, top)
        else:
            face = self.glass_side(s)
            B.prop("statue_husky", *o, math.atan2(face[0], -face[1]), top, lv, 0.42, 0.42, 0.42)
            for k in (-1, 1):
                B.prop("plant_pot", *(o + d * k * L * 0.33), 0.7 * k, top, lv, 0.75, 0.75, 0.75)

    def glass_side(self, s):
        """Unit vector from a space out through its longest glass wall."""
        e = max((e for ring in self.fl.edges.get(id(s), ()) for e in ring if e["kind"] == "glass"), key=lambda e: e["L"], default=None)
        return -e["n"] if e is not None else np.array([0.0, 1.0])

    def model(self, o, d, L, W, y):
        """The building in small, out of the outlines of its storeys, standing on a green board."""
        B, D = self.B, wvf_plan.data()["levels"]
        G = [B.plan.floor(1).outline, *(multi([Polygon(r) for r in D[str(l)]["outline"]]) for l in range(3, 9))]
        r = shapely.minimum_rotated_rectangle(shapely.union_all(G, **G1))                  # the upper storeys reach out over the lowest
        c = shapely.get_coordinates(r)
        i = int(np.argmax(np.hypot(*np.diff(c, axis=0)[:2].T)))
        u = (c[i + 1] - c[i]) / np.hypot(*(c[i + 1] - c[i]))
        k = 0.92 * min(L / np.hypot(*(c[i + 1] - c[i])), W / np.hypot(*(c[(i + 2) % 4] - c[(i + 1) % 4])))
        mid, v, e = np.array(r.centroid.coords[0]), np.array([-u[1], u[0]]), np.array([-d[1], d[0]])
        put = lambda g: shapely.transform(g, lambda p: o + np.outer((p - mid) @ u, d) * k + np.outer((p - mid) @ v, e) * k)
        board = Polygon([o + d * a * L / 2 + e * b * W / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        K.prism(B, self.lv, board, y, y + 0.02, "wood_dark", "int_wall_green", collide=False)
        z, floors = y + 0.02, [(put(g), 1 if i else 2) for i, g in enumerate(G)]
        for i, (g, n) in enumerate(floors):
            h = 3.25 * k * n
            K.prism(B, self.lv, shapely.simplify(g, 0.0008), z, z + h - 0.003, "int_wood_white" if i else "int_wood_birch", "int_wood_white", collide=False)
            K.prism(B, self.lv, shapely.buffer(shapely.simplify(g, 0.0008), -0.0025, **MITRE), z + h - 0.003, z + h, "metal_grey", "", collide=False)
            z += h
        K.prism(B, self.lv, shapely.simplify(floors[-1][0], 0.0008), z, z + 0.004, "int_wood_birch", "int_wood_birch", collide=False)

    def skylight(self):
        """Raised glass over the hall of floor 2, in the lounge."""
        B, lv, y = self.B, self.lv, self.fl.y
        g = Polygon(self.pt([(-221.274, 153.371), (-220.433, 154.958), (-222.667, 156.205), (-223.523, 154.627)]))
        rim = shapely.difference(shapely.buffer(g, 0.22, **MITRE), g, **G1)
        K.prism(B, lv, shapely.buffer(g, 0.22, **MITRE), y, y + 0.36, WHITE, "")
        K.prism(B, lv, rim, y + 0.36, y + 0.40, "wood_oak", "wood_oak", "wood_oak")
        B.col.flat(g, y + 0.385, TAG["glass"])
        c = shapely.get_coordinates(g)
        (a, b), (p, q) = (c[0], c[1]), (c[3], c[2])
        w, l = np.hypot(*(p - a)), np.hypot(*(b - a))
        B.mesh(lv).facing("int_glass_floor", *((v[0], y + 0.385, v[1]) for v in (a, p, q, b)), (0, 1, 0), ((0, 0), (w, 0), (w, l), (0, l)))        # glass bricks in line with the rim
        for t in (1 / 3, 2 / 3):                                      # bars across the glass
            u, v = a + (p - a) * t, b + (q - b) * t
            B.mesh(lv).beam("metal_grey", (u[0], y + 0.392, u[1]), (v[0], y + 0.392, v[1]), 0.045, 0.012, skip="b")

    def open_side(self, f, k, y0, y1):
        B, lv = self.B, self.lv
        p, q, a, b = f.side(B, lv, y0, y1, 0, f.n - 1, 1, end=BOX_END[k])
        L, g, d = float(np.hypot(*(q - p))), GUARD_END[k], (q - p) / np.hypot(*(q - p))
        o = np.array([-d[1], d[0]])                                   # to the right as one climbs: into the room
        c, e, m, base = p + o * 0.0365, q + o * 0.0365, B.mesh(lv), B.palette["base"]
        m.vrect(base, c, e, y0, y0 + 0.1)
        m.vrect(base, c - o * 0.014, c, y0, y0 + 0.1)
        m.facing(base, *((*v, y0 + 0.1, *w) for v, w in ((c[:1], c[1:]), (e[:1], e[1:]), ((e - o * 0.014)[:1], (e - o * 0.014)[1:]), ((c - o * 0.014)[:1], (c - o * 0.014)[1:]))),
                 (0, 1, 0), ((0, 0), (L, 0), (L, 0.014), (0, 0.014)))
        q, b = p + (q - p) * g / L, a + (b - a) * g / L
        B.railing(None, p, q, RAIL, B.mesh(lv), y=a, y1=b, nose=0.055)

    def cheeks(self, S, low, y1):
        """The walls of a lower room below the last steps go on above its ceiling, up to the floor of the next storey."""
        B, m, all_ = self.B, self.B.mesh(self.lv), lane(S)
        inside = shapely.buffer(all_, -0.02)
        E = [(e["p"], e["q"]) for info in self.fl.edges.get(id(low), ()) for e in info if not inside.contains(Point((e["p"] + e["q"]) / 2))]        # not towards the steps
        for g in polygons(shapely.difference(all_, shapely.union_all([p for s in S for p in s.parts], **G1), **G1)):                    # over the low wall
            c = shapely.get_coordinates(shapely.orient_polygons(g).exterior)
            E += [(a, b) for a, b in zip(c, c[1:]) if np.hypot(*(b - a)) > 0.004 and all_.boundary.distance(Point((a + b) / 2)) < 0.003]
        for a, b in E:
            m.vrect(WHITE, a, b, low.top - 0.02, y1)
            d = (b - a) / np.hypot(*(b - a))
            o = np.array([-d[1], d[0]]) * 0.05
            B.col.wall(a - o, b - o, low.top, y1, 0.1, tag_of(WHITE))


def nets(S):
    return shapely.union_all([p for s in S for p in s.parts], **G1)


def shut(g, r=0.11):
    """g without the gaps in it that are narrower than 2 r."""
    return shapely.union_all([g, shapely.buffer(shapely.buffer(g, r, **MITRE), -r, **MITRE)], **G1)


def lane(S):
    """The spaces of a stair between their walls. The low wall below its last steps does not count."""
    return shut(nets(S))


def steps_in(S):
    """Where steps may lie: up to the faces of the walls and a little into them, but not out at their ends."""
    return multi(polygons(shapely.intersection(shapely.buffer(lane(S), 0.03, **MITRE), shut(shapely.union_all([s.poly for s in S], **G1)), **G1)))


BELT = 0.035


def seams(B, lv):
    """Openings in a floor: the walls above and below do not stand exactly on each other. A slim belt of wood round the opening, at the height
    of the floor, covers the ledge between them and is the edge of the floor where the gallery is."""
    lo, up = B.floors[lv], B.floors[lv + 1]
    lanes = B.wvf[lv].lanes
    low = shapely.union_all([nets([s for s in lo.spaces if s.shaft and s.type not in ("stair", "elevator")]), *(lane(S) for _, _, _, S, _ in lanes)], **G1)
    top = nets([s for s in up.spaces if s.void and s.type != "elevator" and "case" not in s.opts.get("plan", "")])
    m, y, oak = B.mesh(lv), up.y, "wood_oak"
    flat = lambda g: multi(polygons(g))
    cut = lambda g, *more: multi([p for p in polygons(shapely.difference(flat(g), flat(shapely.union_all(more, **G1)), **G1)) if p.area > 2e-4])
    both = flat(shapely.intersection(low, top, **G1))
    free = []                                                                  # where a stair arrives
    for k, _, f, S, _ in lanes:
        (a, b), (r, d) = f.R[-1], f.dir(f.n - 1)
        a, b, way = a - r * 0.3, b + r * 0.3, shapely.buffer(flat(shapely.intersection(both, lane(S), **G1)), -BELT, **MITRE)   # between the walls, up to the edge of the floor above
        free += polygons(shapely.intersection(Polygon([a - d * 0.9, b - d * 0.9, b + d * 0.1, a + d * 0.1]), way, **G1))
        for p in polygons(shapely.intersection(Polygon([a - d * 3 * BELT, b - d * 3 * BELT, b, a]), way, **G1)):
            c = shapely.get_coordinates(p)
            free.append(shapely.convex_hull(shapely.multipoints(np.concatenate([c, c + d * 0.13]))))
    free, near = shapely.union_all(free, **G1), shapely.buffer(both, 0.3, **MITRE)
    clear = flat(shapely.difference(near, free, **G1))
    K.prism(B, lv, cut(both, shapely.buffer(both, -BELT, **MITRE), free), y - 0.10, y + 0.018, oak, oak, oak, collide=False)
    a, b = cut(top, low), cut(low, top)
    K.prism(B, lv, cut(shapely.intersection(a, near, **G1), free), y, y + 0.018, oak, oak, collide=False)
    K.prism(B, lv, cut(shapely.intersection(b, near, **G1), free), y - 0.10, y - 0.004, oak, "", oak, collide=False)
    m.flat(WHITE, cut(a, clear, *(shapely.buffer(lane(S), 0.004, **MITRE) for _, _, _, S, _ in lanes)), y, True)
    m.flat(WHITE, cut(b, clear), y - 0.002, False)
    B.col.flat(a, y, tag_of(oak))
    return polygons(a), polygons(b)


def ledges(B):
    """Stairs A, B and C: their walls move by up to a few centimetres from storey to storey. Closes what stays open between them at the height of the floor."""
    for lv, lo in sorted(B.floors.items()):
        up = B.floors.get(lv + 1)
        for s in lo.spaces if up else ():
            t = next((t for t in up.spaces if t.type == s.type == "stair" and t.name == s.name), None)
            if t is None:
                continue
            a, b, m = nets([s]), nets([t]), B.mesh(lv)
            wide = lambda g: multi([p for p in polygons(g) if p.area > 2e-4])
            m.flat(B.palette["stair_wall"], wide(shapely.difference(a, b, **G1)), up.y, False)
            m.flat(B.palette["stair_wall"], wide(shapely.difference(b, a if t.floor_poly is None else shapely.union(a, t.floor_poly), **G1)), up.y, True)


# ---------------------------------------------------------------- the building

def draw(plan):
    spec = {**G.T[plan.id], **known.fields(plan.id)}
    B = Builder(plan, spec["palette"], spec["angle"], spec["wall_t"])
    for fl in B.floors.values():
        fl.mitre = True
    B.cut = 0.09                                                               # the way signs in the corridors are mostly seen from the side
    B.stair_look = {lv: s.wall for lv, s in STYLE.items()}                     # stairs A and C have a window where the number of the storey hangs elsewhere
    B.stair_grip = True                                                        # their hand rails end at the wall and stand on brackets
    G.draw(B, spec, levels=(1, 2))
    B.fixed = set()                                                            # (name or "loot", x, y, z) of what stands on the plan: interior_unblock leaves it alone as long as it can
    B.wvf = {lv: Storey(B, lv).draw() for lv in (3, 4, 5, 6, 7)}
    plant(Draw(B, 8))
    B.later.append(lambda: [seams(B, lv) for lv in (3, 4, 5, 6)] + [ledges(B)])
    return B
