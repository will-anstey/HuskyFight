"""Floor plans as a tiling of spaces. Walls, doors, faces, slabs, ceilings, trim and collision are derived from it.

A `Space` is a room or an open zone. All spaces of a storey together tile its outline. Two neighbouring spaces get a partition
between them unless they are open to each other. Later calls to `Floor.add` cut their area out of earlier spaces, which makes
hand-drawn plans short: start with the open floor, then stamp rooms onto it.
"""
import math
import zlib

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon

from interior_geom import TAG, clean, fwd, multi, polygons, right, tag_of, yaw_of, shrink

DOOR_W, DOOR_H = 1.0, 2.12           # clear opening for the 0.95 x 2.10 m leaves
DOUBLE_W, DOUBLE_H = 2.0, 2.32       # for a pair of door_glass_double

CIRCULATION = {"corridor", "lobby", "vestibule", "atrium", "commons", "quad", "tunnel", "balcony", "garage"}
NARROW = CIRCULATION | {"bath", "restroom", "stair", "elevator", "storage", "mech", "copy", "server", "kitchen", "servery"}

# type: (ceiling height, ceiling, floor, wall); names are resolved through the building palette first
TYPES = {
    "corridor": (2.75, "ceil", "floor_hall", "wall_hall"), "lobby": (3.0, "ceil_lobby", "floor_lobby", "wall_lobby"),
    "vestibule": (2.75, "ceil", "floor_lobby", "wall_hall"), "atrium": (3.0, "ceil_lobby", "floor_lobby", "wall_lobby"),
    "commons": (3.1, "ceil_open", "carpet", "wall"), "quad": (3.1, "ceil_open", "floor_lobby", "wall_lobby"),
    "balcony": (2.9, "ceil_lobby", "floor_hall", "wall_hall"), "lounge": (2.8, "ceil", "carpet", "wall_accent"),
    "classroom": (2.85, "ceil", "floor_class", "wall"), "seminar": (2.75, "ceil", "carpet", "wall"),
    "lecture": (3.3, "ceil", "carpet", "wall"), "complab": (2.75, "ceil", "carpet", "wall"),
    "lab": (2.95, "ceil", "floor_lab", "wall"), "studio": (3.1, "ceil_open", "floor_studio", "wall"),
    "makerspace": (3.3, "ceil_open", "concrete_polished", "wall"), "office": (2.65, "ceil", "carpet", "wall"),
    "openoffice": (2.75, "ceil", "carpet", "wall"), "conference": (2.75, "ceil", "carpet", "wall_accent"),
    "reception": (2.75, "ceil", "carpet", "wall_accent"), "copy": (2.65, "ceil", "floor_class", "wall"),
    "restroom": (2.6, "plaster", "tile_floor", "tile_wall"), "storage": (2.7, "ceil", "vct_grey", "cmu"),
    "mech": (None, "ceiling_exposed", "concrete_polished", "cmu"), "server": (2.8, "ceil", "vct_grey", "wall"),
    "stair": (None, "plaster", "stair_floor", "stair_wall"), "elevator": (2.6, "plaster", "floor_lobby", "wall"),
    "dining": (3.2, "ceil_open", "floor_dining", "wall_accent"), "servery": (2.9, "ceil", "tile_floor", "tile_subway"),
    "kitchen": (2.7, "plaster", "tile_floor", "tile_white"), "cafe": (3.0, "ceil_open", "floor_dining", "wall_accent"),
    "gym": (None, "ceiling_exposed", "wood_floor_maple", "cmu"), "fitness": (3.4, "ceil_open", "rubber_floor", "wall"),
    "dance": (3.4, "ceil_open", "wood_floor_maple", "wall"), "locker": (2.7, "plaster", "tile_floor", "tile_wall"),
    "dorm": (2.5, "plaster", "floor_dorm", "wall"), "bath": (2.4, "plaster", "tile_white", "tile_wall"),
    "living": (2.55, "plaster", "floor_dorm", "wall"), "bedroom": (2.5, "plaster", "floor_dorm", "wall"),
    "laundry": (2.7, "ceil", "vct_grey", "wall"), "mailroom": (2.8, "ceil", "floor_hall", "wall"),
    "auditorium": (None, "plaster", "carpet_red", "wood_panel_oak"), "stage": (None, "ceiling_exposed", "wood_floor_oak", "drywall_grey"),
    "stacks": (2.9, "ceil", "carpet", "wall"), "study": (2.75, "ceil", "carpet", "wall_accent"),
    "gallery": (3.0, "ceil_lobby", "floor_lobby", "wall"), "shop": (2.9, "ceil", "floor_class", "wall"),
    "tunnel": (2.45, "plaster", "floor_tunnel", "wall_tunnel"), "chapel": (3.2, "plaster", "carpet", "wall"),
    "garage": (None, "concrete_smooth", "concrete_smooth", "concrete_smooth"),
    "music": (2.75, "ceil", "carpet", "wall"), "void": (None, None, None, "wall_lobby"), "solid": (None, None, None, None),
}

PALETTE = dict(ceil="acoustic_tile", ceil_lobby="plaster_cream", ceil_open="ceiling_exposed", plaster="drywall_white",
               floor_hall="vct_beige", floor_lobby="terrazzo_light", floor_class="vct_beige", floor_lab="vct_grey", floor_studio="concrete_polished",
               floor_dining="terrazzo_light", floor_dorm="vct_beige", floor_tunnel="vct_grey", carpet="carpet_grey", tile_floor="tile_white",
               tile_wall="tile_white", cmu="cmu_painted", wall="drywall_white", wall_hall="drywall_white", wall_lobby="drywall_white",
               wall_accent="drywall_white", wall_tunnel="cmu_painted", stair_floor="rubber_floor", stair_wall="cmu_painted",
               base="rubber_black", frame="metal_grey", accent="drywall_red", rail="bars", door="door_wood", door_class="door_wood_glass",
               door_glass="door_glass", rail_metal="metal_brushed", glass_frame="metal_black", stair_tread="rubber_floor", light=(1.0, 0.94, 0.86))

NO_BASE = {"restroom", "bath", "mech", "locker", "kitchen", "void", "tunnel", "garage"}


class Space:
    def __init__(self, poly, type, name="", num="", **kw):
        self.poly, self.type, self.name, self.num = poly, type, name, str(num)
        self.floor = self.wall = self.ceil = self.base = None    # material names; "" for none
        self.ceil_h = None           # metres above the floor, None = by type, 0 = up to the slab above
        self.group = None            # spaces with the same group are open to each other
        self.open_to = set()         # ids of spaces that this one is open to
        self.void = self.shaft = self.solid = False   # no floor / no ceiling / solid block
        self.niche = False           # leftover without a door that one can look into through a window, see Floor.niches
        self.floor_poly = self.ceil_poly = None       # part that has a floor or a ceiling, None = all
        self.top_y = None            # world y of the top of the walls, overrides the ceiling height
        self.section = None          # section name, None = that of the storey
        self.wall_t = None           # partition thickness around this space
        self.style = None            # "glass" for glazed partitions towards circulation
        self.accent = None           # (material, "all" | "long" | "outer" | yaw the wall is seen at | function of the edge) for a coloured wall
        self.light = None            # dict overriding the default lighting, or False
        self.dim = 1.0
        self.loot = None             # loot factor
        self.furnish = True          # False, True (by type) or a function(ctx)
        self.opts = {}               # free-form options for the furnisher
        self.doors = []              # filled in by the storey: (wall, op)
        for k, v in kw.items():
            if not hasattr(self, k):
                raise AttributeError(k)
            setattr(self, k, v)
        self.net = None
        self.parts = []
        self.top = None              # y of the ceiling (or of the storey above for shafts)

    def __repr__(self):
        return f"<{self.type} {self.num} {self.name}>"


class Op:
    """Opening in a wall: s0..s1 along it, y0..y1 above the floor. `vis` is the visible top when a transom sits above the door."""

    def __init__(self, s0, s1, y0, y1, kind, leaf=None, yaw=0.0, info=None):
        self.s0, self.s1, self.y0, self.y1, self.kind, self.leaf, self.yaw, self.info = s0, s1, y0, y1, kind, leaf, yaw, info
        self.vis = y1
        self.turn = False                                     # hinged on the other side, see Floor.door


def behind(ring, p, n):
    """The part of a convex ring that lies on the near side of a line (a point of it and its normal)."""
    s, out = [float((c - p) @ n) for c in ring], []
    for i, c in enumerate(ring):
        j = (i + 1) % len(ring)
        if s[i] <= 0:
            out.append(c)
        if s[i] * s[j] < 0:
            out.append(c + (ring[j] - c) * s[i] / (s[i] - s[j]))
    return out if len(out) > 2 else ring


class Wall:
    Op = Op

    def __init__(self, p, q, a, b, t, style):
        self.p, self.q, self.a, self.b, self.t, self.style = np.asarray(p, float), np.asarray(q, float), a, b, t, style
        v = self.q - self.p
        self.L = float(np.hypot(*v))
        self.d = v / self.L
        self.n = np.array([-self.d[1], self.d[0]])     # towards space a
        self.ext = [0.0, 0.0]
        self.cut = [(), ()]      # planes (point, normal) that its ends do not cross
        self.ops = []
        self.top = None          # height above the floor for free-standing walls
        self.mat = None

    def put(self, p, q, t):
        """Moves the wall; its rooms stay the same."""
        self.p, self.q, self.t = np.asarray(p, float), np.asarray(q, float), t
        v = self.q - self.p
        self.L = float(np.hypot(*v))
        self.d = v / self.L
        self.n = np.array([-self.d[1], self.d[0]])

    def at(self, s):
        return self.p + self.d * s

    def free(self, s0, s1, gap=0.14):
        return all(s1 + gap <= o.s0 or s0 - gap >= o.s1 for o in self.ops)

    def rect(self):
        a, b, h = self.p - self.d * self.ext[0], self.q + self.d * self.ext[1], self.n * self.t / 2
        c = [a - h, b - h, b + h, a + h]
        for pt, n in (*self.cut[0], *self.cut[1]):
            c = behind(c, pt, n)
        return Polygon(c)


def _straight(line, tol=0.004):
    c = shapely.get_coordinates(shapely.simplify(line, tol))
    return [(c[i], c[i + 1]) for i in range(len(c) - 1) if np.hypot(*(c[i + 1] - c[i])) > 1e-3]


def _node(a, b, tol=0.004):
    """Splits segments where the end of another one touches them; on slanted lines the snapped points miss each other by a hair."""
    pts = np.unique(np.concatenate([a, b]), axis=0)
    i, j = shapely.STRtree(shapely.points(pts)).query(shapely.linestrings(np.stack([a, b], 1)), predicate="dwithin", distance=tol)
    d = b - a
    L = np.hypot(*d.T)
    s = ((pts[j] - a[i]) * d[i]).sum(1) / L[i]
    k = (s > tol) & (s < L[i] - tol)
    cut = {}
    for n, m in zip(i[k], np.nonzero(k)[0]):
        cut.setdefault(n, []).append((s[m], j[m]))
    A, B = [], []
    for n in range(len(a)):
        p = [a[n]] + [pts[m] for _, m in sorted(cut.get(n, ()))] + [b[n]]
        for u, v in zip(p, p[1:]):
            if np.hypot(*(v - u)) > 5e-4:
                A.append(u)
                B.append(v)
    return np.array(A), np.array(B)


def crisp(p, tol=3.1e-3):
    """Corners are rounded to a millimetre. Of two that nearly coincide one goes, or a sliver of wall stands between them that shines as a
    dotted line; the same one for all rooms that share them."""
    def ring(r):
        c = shapely.get_coordinates(r)[:-1]
        while len(c) > 3:
            L = np.hypot(*(np.roll(c, -1, 0) - c).T)
            i = int(L.argmin())
            if L[i] >= tol:
                break
            j = (i + 1) % len(c)
            c = np.delete(c, i if tuple(c[i]) > tuple(c[j]) else j, 0)
        return c
    q = Polygon(ring(p.exterior), [ring(h) for h in p.interiors])
    return q if q.is_valid else p


def inside(p, tol=0.004):
    """Upright boxes (x, z, width, depth, turn) that fill a solid piece of a measured plan and do not stand out of it: a single one if it is a rectangle, else
    some along each of its sides, thinner and thinner towards the sharp corners. A rectangle around it would be an invisible wall in the room."""
    r = shapely.minimum_rotated_rectangle(p)
    if shrink(shapely.difference(r, p), 0.01).is_empty:
        c = shapely.get_coordinates(r)
        d = c[1] - c[0]
        return [(*c[:4].mean(0), float(np.hypot(*d)), float(np.hypot(*(c[2] - c[1]))), math.atan2(d[1], d[0]))]
    c, room, out = shapely.get_coordinates(shapely.normalize(p).exterior), shapely.buffer(p, tol, join_style="mitre"), []
    if not shapely.is_ccw(shapely.linearrings(c)):
        c = c[::-1]
    for a, b in zip(c, c[1:]):
        L = float(np.hypot(*(b - a)))
        if L < 0.01:
            continue
        d, rest = (b - a) / L, [(0.0, L)]
        n = np.array([-d[1], d[0]])                           # into the piece
        for t in (0.6, 0.3, 0.15, 0.08, 0.04, 0.02):
            s = sorted((float(q.min()), float(q.max())) for g in polygons(shapely.difference(Polygon([a, b, b + n * t, a + n * t]), room)) for q in [(shapely.get_coordinates(g) - a) @ d])
            free, x = [], 0.0
            for u, v in s + [(L, L)]:
                if u - x > 0.02:
                    free.append((x, u))
                x = max(x, v)
            todo, rest = rest, []
            for x0, x1 in todo:
                for u, v in free:
                    u, v = max(u, x0), min(v, x1)
                    if v - u > 0.02:
                        out.append((*(a + d * (u + v) / 2 + n * t / 2), v - u, t, math.atan2(d[1], d[0])))
                        if u - x0 > 0.01:
                            rest.append((x0, u))
                        x0 = v
                if x1 - x0 > 0.01:
                    rest.append((x0, x1))
    return out


def _single(segs, tol=0.012):
    """Slanted edges of neighbours can differ by a millimetre after snapping and then show up twice; keeps each stretch once."""
    out = []
    for p, q in sorted(segs, key=lambda s: -np.hypot(*(s[1] - s[0]))):
        todo = [(p, q)]
        for a, b in out:
            L = np.hypot(*(b - a))
            d = (b - a) / L
            n = np.array([-d[1], d[0]])
            rest = []
            for u, v in todo:
                if abs((u - a) @ n) > tol or abs((v - a) @ n) > tol:
                    rest.append((u, v))
                    continue
                s, t = float((u - a) @ d), float((v - a) @ d)
                (s, u), (t, v) = sorted(((s, u), (t, v)), key=lambda x: x[0])
                if t <= 1e-3 or s >= L - 1e-3:
                    rest.append((u, v))
                    continue
                if s < -0.01:
                    rest.append((u, a))
                if t > L + 0.01:
                    rest.append((b, v))
            todo = rest
        out += [(u, v) for u, v in todo if np.hypot(*(v - u)) > 0.01 or not out]
    return out


class Floor:
    def __init__(self, b, level, y, ceil, next_y, outline):
        self.b, self.level, self.y, self.H, self.next_y = b, level, y, ceil - y, next_y
        self.outline = multi(clean(outline))
        self.spaces = []
        self.walls = []
        self.outer = []
        self.extra = []          # free-standing walls (p, q, t, height, material)
        self.columns = []        # (polygon, material)
        self.filled = []         # the same for gaps between walls, see _slits
        self.rel = {}            # (id, id) -> "glass" | "open" | "wall"
        self.requests = []       # explicit doors
        self.hinges = {}         # and on which side they hang, by the point they are asked for at
        self.fittings = []       # callables(floor) run after the storey's shell is done
        self.sets = []           # furniture for parts of open spaces: (polygon, function(room), axis, keyword arguments)
        self.inlays = []         # (polygon or function that gives it once the walls are known, material) other floor finish within a space
        self.windows = []        # (a, b, y0, y1, kind) in local plan coordinates on the inside face
        self.no_auto = False
        self.drawn = False       # a plan drawn by hand
        self.exact = None        # a measured plan: function(space, space) that knows how thick their wall is. Rooms and doors stay exactly where they are
        self.bends = None        # with that: function(walls) that divides walls where the plan has a slight bend
        self.on_lines = None     # and: function(walls, which ends meet) that puts the faces of the walls on the lines of the plan
        self.mitre = False       # baseboards meet in corners of any angle and at the ends of walls between open spaces
        self._faces = None
        self.problems = []
        self._cores = {}

    # -- drawing the plan ---------------------------------------------------------------------------------------------
    def add(self, poly, type, name="", num="", keep=False, **kw):
        """Adds a space and cuts it out of the ones that are there already (or, with keep, cuts them out of it)."""
        g = shapely.intersection(shapely.set_precision(poly, 1e-3), self.outline, grid_size=1e-3)
        parts = [p for p in clean(g) if p.area > 0.05]
        if not parts:
            return None
        if keep:
            g = shapely.difference(multi(parts), shapely.union_all([s.poly for s in self.spaces]) if self.spaces else Polygon(), grid_size=1e-3)
            parts = [p for p in clean(g) if p.area > 0.05]
        else:
            u = multi(parts)
            left = []
            for s in self.spaces:
                if not s.poly.intersects(u):
                    left.append(s)
                    continue
                rest = [p for p in clean(shapely.difference(s.poly, u, grid_size=1e-3)) if p.area > 0.05]
                for i, p in enumerate(rest):
                    if i == 0:
                        s.poly = p
                        left.append(s)
                    else:
                        left.append(self._copy(s, p))
            self.spaces = left
        out = [Space(p, type, name, num, **kw) for p in parts]
        self.spaces += out
        return max(out, key=lambda s: s.poly.area) if out else None

    @staticmethod
    def _copy(s, poly):
        n = Space(poly, s.type, s.name, s.num)
        for k, v in s.__dict__.items():
            if k not in ("poly", "doors", "net", "parts"):
                setattr(n, k, v)
        n.open_to = set(s.open_to)
        return n

    def at(self, x, z):
        p = Point(x, z)
        for s in reversed(self.spaces):
            if s.poly.covers(p):
                return s
        return None

    def find(self, name):
        return [s for s in self.spaces if s.name == name or s.num == name]

    def fill_gaps(self, type="corridor", min_area=0.05, **kw):
        """Whatever is not covered yet becomes a space of this type."""
        rest = shapely.difference(self.outline, shapely.union_all([s.poly for s in self.spaces]) if self.spaces else Polygon(), grid_size=1e-3)
        out = [Space(p, type, **kw) for p in clean(rest) if p.area > min_area]
        self.spaces += out
        return out

    def close_gaps(self, crack=0.08):
        """Measured plans: cracks between the spaces, left by the rounding to millimetres, go to a neighbour. What else no space covers is solid."""
        rest = shapely.difference(self.outline, shapely.union_all([s.poly for s in self.spaces]) if self.spaces else Polygon(), grid_size=1e-3)
        for p in sorted(clean(rest, min_area=1e-6), key=lambda p: -p.area):
            if p.area > 0.05 and not shrink(p, crack / 2, join_style="mitre").is_empty:
                self.spaces.append(Space(p, "solid", solid=True))
                continue
            near = [(shapely.intersection(s.poly.boundary, p.boundary, grid_size=1e-3).length, i) for i, s in enumerate(self.spaces) if s.type not in ("stair", "elevator") and s.poly.intersects(p)]
            for _, i in sorted(near, reverse=True):
                u = clean(shapely.union_all([self.spaces[i].poly, p], grid_size=1e-3))
                if len(u) == 1:
                    self.spaces[i].poly = u[0]
                    break

    def merge_slivers(self, min_w=0.9, min_area=1.5):
        """Hands pieces that are too narrow to use to the neighbour with the longest common edge."""
        for _ in range(4):
            bad = [s for s in self.spaces if not s.void and not s.solid and
                   (s.poly.area < min_area or shrink(s.poly, min_w / 2, join_style="mitre").is_empty)]
            if not bad:
                return
            for s in bad:
                best, bl = None, 0.05
                for o in self.spaces:
                    if o is s or o.solid or o.void or o.type in ("stair", "elevator") or not o.poly.intersects(s.poly):
                        continue
                    ln = shapely.intersection(s.poly.boundary, o.poly.boundary, grid_size=1e-3).length
                    if ln > bl:
                        best, bl = o, ln
                u = clean(shapely.union_all([best.poly, s.poly], grid_size=1e-3)) if best is not None else []
                if len(u) == 1:
                    best.poly = u[0]
                    self.spaces.remove(s)
                else:
                    s.solid, s.type = True, "solid"

    def trim_spikes(self):
        """Thin tongues of a room, left over where slanted zones cross, go to the neighbour on their long side."""
        for s in list(self.spaces):
            if s.solid or s.void or s.type in ("stair", "elevator"):
                continue
            w = 0.3 if s.opts.get("closet") else 0.36 if s.type in CIRCULATION else 0.9      # a closet may be narrow, but not a strip along a front
            core = shapely.buffer(shrink(s.poly, w / 2, join_style="mitre", mitre_limit=8), w / 2 + 0.002, join_style="mitre", mitre_limit=8)
            for p in clean(shapely.difference(s.poly, core, grid_size=1e-3), min_area=0.003):       # even one of 2 mm: a wall would be built on both sides of it
                x0, z0, x1, z1 = p.bounds
                if p.area < 0.004 or math.hypot(x1 - x0, z1 - z0) < 0.45:
                    continue
                best, bl = None, 0.3
                for o in self.spaces:
                    if o is s or o.solid or o.void or o.type in ("stair", "elevator") or not o.poly.intersects(p):
                        continue
                    ln = shapely.intersection(o.poly.boundary, p.boundary, grid_size=1e-3).length
                    if ln > bl:
                        best, bl = o, ln
                if best is None:
                    continue
                u, rest = clean(shapely.union_all([best.poly, p], grid_size=1e-3)), clean(shapely.difference(s.poly, p, grid_size=1e-3))
                if len(u) == 1 and rest:
                    rest.sort(key=lambda g: -g.area)
                    if len(rest) == 1 or rest[1].area < 0.02:
                        best.poly, s.poly = u[0], rest[0]

    def widen(self, need=0.56, far=4.5):
        """Where a stair or a lift pinches a way (or a room) to less than a metre, the rooms beside it give up a corner."""
        self.widened = 0
        if self.drawn:                                             # by hand: the plan knows what it does
            return
        fixed = [s.poly for s in self.spaces if s.solid or s.void or s.shaft or s.type in ("stair", "elevator")]
        fixed = shapely.union_all(fixed, grid_size=1e-3) if fixed else Polygon()
        S = [s for s in self.spaces if not (s.solid or s.void or s.shaft or s.type in ("stair", "elevator"))]
        key = lambda s: s.group if s.group is not None else id(s)
        memo, tried = {}, []
        sides = [(np.array(p), np.array(q)) for s in self.spaces if s.type in ("stair", "elevator") for c in [shapely.get_coordinates(s.poly.exterior)] for p, q in zip(c, c[1:])]

        def tight(k):
            """The two closest places of a zone that a person can only reach by squeezing through."""
            ss = [s for s in S if key(s) == k]
            way, out = any(s.type in CIRCULATION for s in ss), []
            for p in polygons(shapely.union_all([s.poly for s in ss], grid_size=1e-3)):
                c = [q for q in polygons(shrink(p, need)) if q.area > (0.2 if way else 0.4)] if p.area > 3 else []
                out += [(a.distance(b), a, b, p, way) for i, a in enumerate(c) for b in c[i + 1:]]
            return sorted((o for o in out if o[0] < far or o[0] < 9 and o[3].buffer(0.4).covers(shapely.shortest_line(o[1], o[2]))), key=lambda o: o[0])
        # dead ends beside a core that are too narrow to walk in
        core = [s.poly for s in self.spaces if s.type in ("stair", "elevator")]
        core = shapely.buffer(shapely.union_all(core), 0.12) if core else Polygon()
        for s in [s for s in S if s.type in CIRCULATION and s.poly.intersects(core)]:
            wide = multi(polygons(shapely.set_precision(shapely.make_valid(shapely.buffer(shrink(s.poly, need), need + 0.06, join_style="mitre", mitre_limit=2)), 1e-3)))
            for p in clean(shapely.difference(s.poly, wide, grid_size=1e-3)):
                c = shapely.get_coordinates(shapely.minimum_rotated_rectangle(p))
                e = np.diff(c, axis=0)[:2]
                l = np.sort(np.hypot(*e.T))
                if l[1] < 2.0 or not 0.25 < p.area / l[1] < 2 * need or shapely.intersection(p.boundary, core).length < 1.2:
                    continue
                g = shapely.buffer(p, 1.22 - p.area / l[1], join_style="mitre", cap_style="flat")
                g = shapely.difference(shapely.intersection(multi(polygons(shapely.set_precision(shapely.make_valid(g), 1e-3))), self.outline, grid_size=1e-3), fixed, grid_size=1e-3)
                for o in S:
                    if o is s or o.group is not None and o.group == s.group or not o.poly.intersects(g) or shapely.intersection(o.poly, g).area < 0.02:
                        continue
                    rest = sorted(clean(shapely.difference(o.poly, g, grid_size=1e-3)), key=lambda r: -r.area)
                    t = clean(shapely.union_all([s.poly, shapely.intersection(o.poly, g, grid_size=1e-3)], grid_size=1e-3))
                    if rest and rest[0].area > 0.6 * o.poly.area and sum(r.area for r in rest[1:]) < 0.05 and len(t) == 1:
                        o.poly, s.poly = rest[0], t[0]
                        self.widened += 1
        for _ in range(40):
            best = None
            for k in dict.fromkeys(key(s) for s in S):
                if k not in memo:
                    memo[k] = tight(k)
                for o in memo[k]:
                    m = shapely.get_coordinates(shapely.shortest_line(o[1], o[2])).mean(0)
                    if sum(np.hypot(*(m - t)) < 1.6 for t in tried) < 3:
                        if best is None or o[0] < best[0][0]:
                            best = (o, k, m)
                        break
            if best is None:
                return
            (_, a, b, zone, way), k, m = best
            tried.append(m)
            p, q = shapely.get_coordinates(shapely.shortest_line(a, b))
            side = min(sides, key=lambda t: LineString(t).distance(Point(m)), default=None)      # the passage runs along the core
            if side is not None and LineString(side).distance(Point(m)) < 1.8:
                e = side[1] - side[0]
            else:
                c = shapely.get_coordinates(shapely.minimum_rotated_rectangle(max(a, b, key=lambda g: g.area)))
                e = np.diff(c, axis=0)
                e = e[int(np.argmax(np.hypot(*e.T)))]
            e = e / np.hypot(*e)
            R = np.array([e, [-e[1], e[0]]])
            u, v = R @ p, R @ q
            lo, hi = np.minimum(u, v) - need - 0.3, np.maximum(u, v) + need + 0.3
            box = Polygon([R.T @ np.array(w) for w in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))])
            box = shapely.difference(shapely.intersection(shapely.set_precision(box, 1e-3), self.outline, grid_size=1e-3), shapely.union_all([fixed, zone], grid_size=1e-3), grid_size=1e-3)
            for g in clean(box):
                if g.area < 0.01 or shapely.intersection(g.boundary, zone.boundary, grid_size=1e-3).length < 0.2:
                    continue
                own = max((s for s in S if key(s) == k), key=lambda s: shapely.intersection(s.poly.boundary, g.boundary, grid_size=1e-3).length)
                for s in S:
                    if key(s) == k or not s.poly.intersects(g) or shapely.intersection(s.poly, g).area < 1e-3:
                        continue
                    rest = sorted(clean(shapely.difference(s.poly, g, grid_size=1e-3)), key=lambda r: -r.area)
                    if not rest or rest[0].area < 0.45 * s.poly.area:            # it would eat up the room
                        g = shapely.difference(g, s.poly, grid_size=1e-3)
                        continue
                    memo.pop(key(s), None)
                    s.poly = rest[0]
                    for r in rest[1:]:
                        g = shapely.union_all([g, r], grid_size=1e-3)
                t = clean(shapely.union_all([own.poly, g], grid_size=1e-3))
                if t:
                    own.poly = max(t, key=lambda r: r.area)
                    self.widened += 1
            memo.pop(k, None)

    def door(self, a, b, near=None, w=DOOR_W, h=None, leaf=None, style="door", hinge=None):
        """Requests an opening between two spaces. style: door | open | counter. `near` is a plan point.
        A leaf hangs on the left of whoever comes in, unless the point `hinge` lies on the other side of the opening."""
        if a is not None and (b is not None or near is not None):
            if hinge is not None:
                self.hinges[tuple(np.round(near, 3))] = np.asarray(hinge, float)
            self.requests.append((a, b, near, w, h, leaf, style))

    def glass(self, a, b):
        self.rel[id(a), id(b)] = self.rel[id(b), id(a)] = "glass"

    def wall(self, a, b):
        self.rel[id(a), id(b)] = self.rel[id(b), id(a)] = "wall"

    def open(self, a, b):
        self.rel[id(a), id(b)] = self.rel[id(b), id(a)] = "open"

    # -- walls --------------------------------------------------------------------------------------------------------
    def relation(self, a, b):
        r = self.rel.get((id(a), id(b)))
        if r:
            return r
        if a.solid and b.solid:
            return "none"
        if (a.group is not None and a.group == b.group) or id(b) in a.open_to or id(a) in b.open_to:
            return "open"
        for s, o in ((a, b), (b, a)):
            if s.style == "glass" and (o.type in CIRCULATION or o.type in ("lounge", "void", "openoffice", "stacks")) and not o.solid:
                return "glass"
        return "wall"

    def thickness(self, a, b):
        if self.exact:
            return self.exact(a, b)
        t = [s.wall_t for s in (a, b) if s.wall_t]
        if t:
            return max(t)
        if "stair" in (a.type, b.type) or a.solid or b.solid:
            return 0.2
        return self.b.wall_t

    def derive(self):
        """Finds the walls between the spaces and the parts of the outline that belong to each."""
        S = self.spaces
        for s in S:
            p = clean(s.poly)
            s.poly = max(p, key=lambda g: g.area)
        polys = np.array([s.poly for s in S])
        lines = shapely.union_all(shapely.boundary(polys), grid_size=1e-3)
        c, i = shapely.get_coordinates(shapely.get_parts(lines), return_index=True)
        k = i[:-1] == i[1:]
        a, b = c[:-1][k], c[1:][k]
        L = np.hypot(*(b - a).T)
        a, b = _node(a[L > 5e-4], b[L > 5e-4])
        L = np.hypot(*(b - a).T)
        n = np.stack([-(b - a)[:, 1], (b - a)[:, 0]], 1) / L[:, None]
        m = (a + b) / 2
        tree = shapely.STRtree(polys)

        def locate(pts):
            out = np.full(len(pts), -1)
            q = tree.query(shapely.points(pts), predicate="intersects")
            out[q[0]] = q[1]
            return out
        left, rgt = locate(m + n * 0.012), locate(m - n * 0.012)
        pairs = {}
        for j in range(len(a)):
            l, r = left[j], rgt[j]
            if l == r:
                continue
            pairs.setdefault((max(l, r), min(l, r)), []).append((a[j], b[j]))
        self.walls, self.outer = [], []
        for (l, r), segs in pairs.items():
            ml = shapely.line_merge(MultiLineString([LineString(s) for s in segs]))
            for ln in (ml,):
                for p, q in _single([x for g in shapely.get_parts(ln) for x in _straight(g)]):
                    mid, d = (p + q) / 2, (q - p) / np.hypot(*(q - p))
                    if not polys[l].covers(Point(mid + np.array([-d[1], d[0]]) * 0.012)):
                        p, q = q, p
                    if r < 0:
                        self.outer.append((p, q, S[l]))
                    else:
                        rel = self.relation(S[l], S[r])
                        if rel != "none":
                            self.walls.append(Wall(p, q, S[l], S[r], self.thickness(S[l], S[r]), rel))
        if self.exact:
            self._join()
            if self.bends:
                self.walls = self.bends(self.walls)
        for p, q, t, h, mat in self.extra:
            w = Wall(p, q, None, None, t, "wall")
            w.top, w.mat = h, mat
            self.walls.append(w)
        # corners: run each wall into the ones it meets
        real = [w for w in self.walls if w.style != "open"]
        ends = {}
        key = lambda v: round(v * 200)
        for w in real:
            for pt in (w.p, w.q):
                ends.setdefault((key(pt[0]), key(pt[1])), []).append(w)
        for w in real:
            for e, pt in ((0, w.p), (1, w.q)):
                x, kx, kz = 0.0, key(pt[0]), key(pt[1])
                for ix in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        for o in ends.get((kx + ix, kz + iz), ()):
                            s = abs(w.d[0] * o.d[1] - w.d[1] * o.d[0])
                            if o is not w and s > 0.15:
                                x = max(x, o.t / 2 / max(s, 0.5))
                            elif o is not w and s > 0.002:       # the next piece of a curved wall: run on to the mitre, or a thin wedge stays open
                                x = max(x, o.t / 2 * s / (1 + math.sqrt(1 - s * s)) + 0.0004)
                w.ext[e] = x
        if real:
            pts = shapely.points(np.array([w.p for w in real] + [w.q for w in real]))
            on_edge = shapely.distance(self.outline.boundary, pts) < 4e-3
        if self.exact:
            self._mitres(real)
        if real:
            for j, w in enumerate(real):
                for e in (0, 1):
                    if on_edge[j + e * len(real)] and w.ext[e] == 0:
                        w.ext[e] = 0.03
        for s in S:
            s.doors = []

    def _mitres(self, real):
        """Measured plans: how far a wall runs on at its ends. At a bend up to where the outer faces meet, at a junction to the far side of the
        wall it runs into. Where a wall gets thicker or thinner, its middle line makes a small jog: there the two parts just overlap."""
        P = np.array([p for w in real for p in (w.p, w.q)])
        tree = shapely.STRtree(shapely.points(P))
        i, j = tree.query(shapely.points(P), predicate="dwithin", distance=0.006)
        meet = {}
        for a, b in zip(i, j):
            if a // 2 != b // 2:
                meet.setdefault(a, []).append((real[b // 2], b % 2))
        if self.on_lines:
            self.on_lines(real, meet)
        away = lambda w, e: -w.d if e else w.d                               # from its end into the wall
        cross = lambda u, v: float(u[0] * v[1] - u[1] * v[0])
        for k, w in enumerate(real):
            for e in (0, 1):
                x, run, d, end = None, None, -away(w, e), w.q if e else w.p
                M, past = meet.get(2 * k + e, ()), []
                if self.on_lines and w.style == "wall" and w.top is None:    # its end is cut along the far side of the other wall
                    F = []
                    for o, oe in M:
                        u, far = away(o, oe), o.n if o.n @ d > 0 else -o.n
                        if o.top is None and abs(cross(d, u)) > 0.3:
                            pt = (o.q if oe else o.p) + far * (o.t / 2 + 0.0002)
                            F.append((cross(pt - end, u) / cross(d, u), u, (pt, far)))
                    straight = [f for f in F if any(f[1] @ g[1] < -0.94 and abs(f[0] - g[0]) < 0.012 for g in F)]       # a wall that goes on here, without a jog
                    past = [f[1] for f in straight]
                    w.cut[e] = [f[2] for f in straight or sorted(F, key=lambda f: -f[0])[:1]]
                for o, oe in M:
                    u = away(o, oe)
                    c, s_ = float(d @ u), abs(cross(d, o.d))
                    a, b = w.t / 2, o.t / 2
                    if s_ < 0.02 and c < 0:                                  # lies on this wall itself
                        continue
                    y = 0.0
                    if s_ > 1e-4:                                            # where the outer side of this wall meets the far side of the other one
                        out, far = -w.n if w.n @ u > 0 else w.n, o.n if o.n @ d > 0 else -o.n
                        y = cross((o.q if oe else o.p) + far * b - end - out * a, u) / cross(d, u)
                    y = max(0.0, min(y, a * s_ / c)) if c > 1e-3 else max(-0.4 * w.L, min(y, 2.5 * max(a, b)))
                    if c > 0.64 and (run is None or c > run[0]):
                        run = c, y
                    if past and not any(u is v or u @ v > 0.9999 for v in past):
                        continue
                    x = y if x is None else min(x, y) if past else max(x, y)     # neither corner sticks out of its far side
                w.ext[e] = (run[1] if run else x or 0.0) + 0.0004
        for k, w in enumerate(real):
            if w.L > 0.45 or w.top is not None:
                continue
            best = None
            for A, ea in meet.get(2 * k, ()):
                for B, eb in meet.get(2 * k + 1, ()):
                    da, db = away(A, ea), away(B, eb)
                    v = (B.q if eb else B.p) - (A.q if ea else A.p)
                    if self.on_lines and w.L > 0.2 and abs(A.d @ w.d) > 0.9:   # no jog, a wall of its own
                        continue
                    if A is not B and da @ db < -0.97 and da @ w.d < 0.1 and abs(v @ A.n) < (A.t + B.t) / 2 - 0.02 and (best is None or A.L + B.L > best[0]):
                        best = A.L + B.L, A, ea, B, eb, abs(float(v @ A.d)) / 2 + 0.01
            if best:
                _, A, ea, B, eb, x = best
                A.ext[ea], B.ext[eb], A.cut[ea], B.cut[eb] = x, x, (), ()
                w.t, w.ext, w.cut = 0.01, [0.0, 0.0], [(), ()]

    def _join(self):
        """Measured plans: pieces of wall in one line are one wall, if the spaces along each side are open to each other. A door may cross from one to the next."""
        flow = lambda A, B: all(x is y or not (x.solid or y.solid) and self.relation(x, y) == "open" for x in A for y in B)
        for w in self.walls:
            w.sides = [[w.a], [w.b]]
        k = 0
        while k < len(self.walls):
            w, k = self.walls[k], k + 1
            if w.style == "open":
                continue
            for v in self.walls:
                if v is w or v.style != w.style or v.t != w.t or abs(w.d @ v.d) < 0.9998:
                    continue
                e = next((e for e in (w.p, w.q) if min(np.hypot(*(e - v.p)), np.hypot(*(e - v.q))) < 0.004), None)
                if e is None:
                    continue
                far = v.q if np.hypot(*(e - v.p)) < 0.004 else v.p
                near = w.q if e is w.p else w.p
                if (far - e) @ (near - e) > 0 or abs((far - w.p) @ w.n) > 0.006:
                    continue
                A, B = v.sides if w.n @ v.n > 0 else v.sides[::-1]
                if not (flow(w.sides[0], A) and flow(w.sides[1], B)):
                    continue
                p, q = (far, w.q) if e is w.p else (w.p, far)
                new = Wall(p, q, *(max(S, key=lambda s: s.shaft) for S in (w.sides[0] + A, w.sides[1] + B)), w.t, w.style)        # the higher one tells how far up it goes
                new.sides = [w.sides[0] + A, w.sides[1] + B]
                self.walls = [new if x is w else x for x in self.walls if x is not v]
                k = 0
                break

    # -- doors --------------------------------------------------------------------------------------------------------
    def _place(self, w, s, width, h, kind, leaf, yaw, info="single"):
        op = Op(s - width / 2, s + width / 2, 0.0, h, kind, leaf, yaw, info)
        w.ops.append(op)
        for sp in {id(s): s for S in getattr(w, "sides", ((w.a,), (w.b,))) for s in S}.values():
            if sp is not None:
                sp.doors.append((w, op))
        return op

    def _candidates(self, a, b, width, margin=0.16, void=False):
        if b is None:                # whatever lies on the other side
            return [w for w in self.walls if w.style in ("wall", "glass") and w.a is not None and a in (w.a, w.b) and w.L >= width + 2 * margin
                    and not any((s.void and not void) or s.solid or s.type == "stair" or s is not a and s.type == "bath" for s in (w.a, w.b))]
        if self.exact:
            has = lambda S, s: any(x is s for x in S)
            return [w for w in self.walls if w.style in ("wall", "glass") and w.a is not None and w.L >= width + 2 * margin
                    and (has(w.sides[0], a) and has(w.sides[1], b) or has(w.sides[0], b) and has(w.sides[1], a))]
        return [w for w in self.walls if w.style in ("wall", "glass") and w.a is not None and
                ((w.a is a and w.b is b) or (w.a is b and w.b is a)) and w.L >= width + 2 * margin]

    def _hall(self, sp):
        """A space together with the open spaces it flows into."""
        k = id(sp), "hall"
        if k not in self._cores:
            near = [o for w in self.walls if w.style == "open" and w.L > 0.9 and w.a is not None and w.b is not None and sp in (w.a, w.b)
                    for o in (w.a, w.b) if o is not sp and not o.solid and not o.void]
            self._cores[k] = shapely.union_all([sp.poly] + [o.poly for o in near], grid_size=1e-3) if near else sp.poly
        return self._cores[k]

    def roomy(self, w, s, width=DOOR_W, depth=0.9):
        """Is there free floor in front of a door on both sides, a person wide and `depth` metres long?"""
        hw = max(0.36, width / 2 - 0.25) + 0.07                    # and half of the wall that may end beside it
        a, b = w.at(s - hw), w.at(s + hw)
        for sp, sg in ((w.a, 1), (w.b, -1)):
            if sp is not None:
                k0, k1 = w.n * sg * 0.02, w.n * sg * (w.t / 2 + depth + 0.07)
                if not self._hall(sp).covers(Polygon([a + k0, b + k0, b + k1, a + k1])):
                    return False
        return True

    def _fixed(self, w, want, width):
        """Measured plans: the door stays where it is drawn, or as near as the walls beside it allow."""
        h, D = w.n * (w.t / 2 + 0.02), width / 2 + 0.02
        frame = lambda s: Polygon([w.at(s - D) - h, w.at(s + D) - h, w.at(s + D) + h, w.at(s - D) + h])
        zone = Polygon([w.p - h, w.q - h, w.q + h, w.p + h])
        near = [v.rect() for v in self.walls if v is not w and v.style != "open"]
        near = [shapely.buffer(g, -0.012, join_style="mitre") for v, g in zip([v for v in self.walls if v is not w and v.style != "open"], near)
                if g.intersects(zone) and abs(v.d @ w.d) < 0.97]                       # what runs on in the same direction is not in the way
        for k in range(0, 80):
            for s in ((want + k * 0.01, want - k * 0.01) if k else (want,)):
                if D - 0.02 <= s <= w.L - D + 0.02 and w.free(s - width / 2, s + width / 2, 0.02) and not any(g.intersects(frame(s)) for g in near):
                    return s
        return None

    def _slot(self, w, want, width, margin=0.16, strict=0):
        """Free position on the wall closest to `want`, or None. strict 2: only with free floor on both sides, 1: only where the way in is wide enough."""
        lo = max(width / 2 + margin, w.ext[0] + width / 2 + 0.08)
        hi = w.L - max(width / 2 + margin, w.ext[1] + width / 2 + 0.08)
        if hi < lo:
            return None
        zones = [z for z in (sp.opts.get("door_zone") for sp in (w.a, w.b) if sp is not None) if z is not None]

        def clear(s, r, wide=(0.0,)):
            """Room to walk through on both sides, and from there into the wide part of the room (at these distances from the middle)."""
            return all(sp is None or self._hall(sp).covers(Point(w.at(s) + w.n * k)) and all(self._wide(sp).covers(Point(w.at(s + e) + w.n * k * 0.6 / r)) for e in wide)
                       for sp, k in ((w.a, r), (w.b, -r)))
        tries = [s for s in sorted([min(max(want, lo), hi), hi] + list(np.arange(lo, hi + 1e-6, 0.1)), key=lambda s: abs(s - want))
                 if w.free(s - width / 2, s + width / 2) and all(z.covers(Point(w.at(s + e * width / 2))) for z in zones for e in (-1, 1))]
        for s in tries:
            if clear(s, 0.76) and self.roomy(w, s, width):
                return s
        if strict > 1:
            return None
        for wide in ((0.0, -0.3, 0.3), (0.0,)):                            # the whole of a person, else at least the middle
            for r in (1.0, 0.76):
                for s in tries:
                    if clear(s, r, wide):
                        return s
        if not strict:
            for s in tries:
                if clear(s, 0.76, ()):
                    return s
        return None

    def _wide(self, sp):
        """The largest part of a space and what lies open to it in which a person can walk about freely (all of it if there is none)."""
        g = self._hall(sp)
        k = id(sp), g.wkb
        if k not in self._cores:
            c = max((q for q in polygons(shrink(g, 0.42))), key=lambda q: q.area, default=None)
            self._cores[k] = g if c is None or c.area < 0.3 else shapely.buffer(c, 0.46)
        return self._cores[k]

    def make_doors(self):
        """Explicit requests first, then one door for every space that has none, then second doors for big rooms."""
        if any("lift" in s.opts for s in self.spaces):
            from interior_stairs import lift_openings
            lift_openings(self.b, self)
        named = lambda s: next(iter(self.find(s)), s) if isinstance(s, str) else s        # stairs join the plan last: they are asked for by name
        for a, b, near, width, h, leaf, style in self.requests:
            a, b = named(a), named(b)
            if a not in self.spaces or (b is not None and b not in self.spaces):
                self.problems.append(f"door between missing spaces {a} {b}")
                continue
            best = None
            for width_ in ((width, 1.0) if width > 1.0 else (width,)):
                for w in self._candidates(a, b, width_, 0.0 if self.exact else 0.08, style == "window"):
                    want = w.L / 2 if near is None else float((np.asarray(near) - w.p) @ w.d)
                    s = self._fixed(w, want, width_) if self.exact else self._slot(w, want, width_, 0.08)
                    if s is None:
                        continue
                    dist = abs(s - want) - 0.2 * w.L if near is None else float(np.hypot(*(w.at(s) - near)))
                    if best is None or dist < best[0]:
                        best = (dist, w, s, width_)
                if best:
                    break
            if best is None:
                if b is None or self.relation(a, b) != "open":
                    self.problems.append(f"no wall for a door between {a} and {b or np.round(near, 1)}")
                continue
            _, w, s, width_ = best
            if b is None:
                b = w.b if w.a is a else w.a
            into = a if b.type in CIRCULATION and a.type not in CIRCULATION else b
            if style == "counter":
                op = Op(s - width_ / 2, s + width_ / 2, 1.0, h or 2.2, "counter")
                w.ops.append(op)
                continue
            if style == "window":
                w.ops.append(Op(s - width_ / 2, s + width_ / 2, *h, "glass", info=leaf))
                continue
            leaf = self._leaf(into, w, leaf)
            h = h or (DOUBLE_H if leaf == "door_glass_double" else DOOR_H)
            op = self._place(w, s, width_, h, style, leaf, yaw_of(w.n if into is w.a else -w.n), "double" if width_ > 1.5 else "single")
            hinge = None if near is None else self.hinges.get(tuple(np.round(near, 3)))
            op.turn = hinge is not None and float((hinge - w.at(s)) @ right(op.yaw)) > 0
        if not self.no_auto:
            self._auto_doors()

    def _leaf(self, room, w, leaf=None):
        if leaf:
            return leaf
        P = self.b.palette
        if w.style == "glass":
            return P["door_glass"]
        if room.type in ("stair", "mech", "server", "gym", "kitchen"):
            return "door_metal"
        if room.type in ("classroom", "lab", "lecture", "seminar", "complab", "studio", "corridor", "lobby", "study", "lounge", "fitness", "dance",
                         "dining", "makerspace", "conference", "music"):
            return P["door_class"]
        return P["door"]

    def connected(self):
        """Ids of the spaces that hang together with the largest piece of circulation through doors and open edges."""
        adj = {}
        for w in self.walls:
            if w.a is None:
                continue
            if (w.style == "open" and w.L > 0.9 and not w.a.void and not w.b.void) or any(o.kind in ("door", "open") for o in w.ops):
                adj.setdefault(id(w.a), []).append(w.b)
                adj.setdefault(id(w.b), []).append(w.a)
        by = {id(s): s for s in self.spaces}
        pool = {id(s): s for s in self.spaces if s.type in CIRCULATION and not s.void and not s.solid}
        comp = []
        while pool:
            k, s = pool.popitem()
            grp, st = {k}, [s]
            while st:
                for o in adj.get(id(st.pop()), ()):
                    if id(o) not in grp:
                        grp.add(id(o)), st.append(o)
                        pool.pop(id(o), None)
            comp.append(grp)
        best = {}
        for g in comp:                       # one network per detached part of the storey
            area = sum(by[i].poly.area for i in g if i in by)
            p = next((by[i] for i in g if i in by)).poly.representative_point()
            k = next((j for j, o in enumerate(polygons(self.outline)) if o.buffer(0.01).covers(p)), 0)
            if k not in best or area > best[k][0]:
                best[k] = (area, g)
        return set().union(*[g for _, g in best.values()]), adj

    def _auto_doors(self):
        usable = [s for s in self.spaces if not s.solid and not s.void]
        blocked, poor, strict = set(), set(), 2                # poor: walls where a door would open into a gap that is too narrow
        for turn in range(4 * len(usable) + 8):
            done, _adj = self.connected()
            todo = [s for s in usable if id(s) not in done and not s.solid]
            if not turn:                                          # rooms less than 1.5 m wide are no rooms
                for s in todo:
                    s.solid = s.type not in NARROW and shapely.buffer(s.poly, -0.75).is_empty
                todo = [s for s in todo if not s.solid]
            if not todo:
                break
            ids, best = {id(s) for s in todo}, None
            for w in self.walls:
                if w.a is None or w.style not in ("wall", "glass") or w.L < DOOR_W + 0.3 or id(w) in blocked:
                    continue
                for s, o in ((w.a, w.b), (w.b, w.a)):
                    if id(s) not in ids or id(o) not in done or o.void or o.solid:
                        continue
                    pen = 0 if o.type in CIRCULATION else 20 if o.type in ("openoffice", "reception", "living", "lounge") else 45
                    if o.type in ("restroom", "bath", "stair", "mech", "storage", "office", "bedroom", "dorm") and s.type not in ("storage", "mech", "bath"):
                        pen = 100
                    score = pen - min(w.L, 8) + (0 if s.type in CIRCULATION else 3)
                    if best is None or score < best[0]:
                        best = (score, s, w, o)
            if best is None and strict and poor:
                small = [s for s in todo if s.poly.area < (8.0 if s.type in ("storage", "mech", "copy", "server") else 6.0 if s.type == "office" else
                                                           4.5 if s.type not in (*CIRCULATION, "bath", "restroom", "stair", "elevator") else 0)] if strict > 1 else []
                if small:                                      # a closet that nobody can step into is a duct
                    for s in small:
                        s.solid = True
                    continue
                blocked, strict = blocked - poor, strict - 1
                continue
            if best is None:
                for s in todo:
                    c = np.round(s.poly.representative_point().coords[0], 1)
                    self.problems.append(f"cannot reach {s} at {c} area {s.poly.area:.1f}")
                    s.solid = True
                break
            _, s, w, o = best
            if o.type == "restroom" and s.type not in ("storage", "mech", "bath", "restroom", "locker") and s.type not in CIRCULATION:
                s.type, s.name, s.num = "storage", "Custodial", ""           # nobody holds a meeting behind the toilets
            circ = s.type in CIRCULATION and o.type in CIRCULATION
            wide = DOUBLE_W if (s.type in ("lecture", "gym", "dining", "auditorium", "locker") or circ) and w.L > 2.7 else DOOR_W
            pos = self._door_pos(s, w, wide, strict)
            if pos is None and wide > 1:
                wide, pos = DOOR_W, self._door_pos(s, w, DOOR_W, strict)
            if pos is None:
                pos = self._slot(w, w.L / 2, DOOR_W, 0.05, strict)
            if pos is None:
                blocked.add(id(w))
                poor.add(id(w))
                continue
            strict = 2
            self._place(w, pos, wide, DOOR_H, "door", self._leaf(s, w), yaw_of(w.n if s is w.a else -w.n), "double" if wide > 1.5 else "single")
        self._second_doors()

    def _door_pos(self, s, w, width, strict=0):
        """Doors sit near a corner of the room; which one alternates so that neighbours pair up."""
        want = 0.55 + width / 2
        if s.type in ("restroom", "storage", "mech", "elevator") or w.L < 2.4 or width > 1.5:
            want = w.L / 2
        elif s.type != "stair":
            flip = s.opts.get("door_end")
            if flip is None:
                flip = (zlib.crc32(f"{round(w.p[0] + w.q[0])},{round(w.p[1] + w.q[1])}".encode()) + self.level) % 2
            want = want if flip else w.L - want
        return self._slot(w, want, width, strict=strict)

    def _second_doors(self):
        rnd = self.b.rnd
        closed = ("stair", "restroom", "bath", "dorm", "bedroom", "office", "mech", "storage", "elevator", "server", "kitchen")
        for s in self.spaces:
            if s.solid or s.void or s.type in CIRCULATION or s.type in closed or s.opts.get("one_door"):
                continue
            if len([1 for w, o in s.doors if o.kind in ("door", "open")]) >= 2:
                continue
            have, cands = [w.at((o.s0 + o.s1) / 2) for w, o in s.doors], []
            for w in self.walls:
                if w.a is None or w.style not in ("wall", "glass") or s not in (w.a, w.b) or w.L < 1.5:
                    continue
                o = w.b if w.a is s else w.a
                if o.solid or o.void or o.type in closed:
                    continue
                circ = o.type in CIRCULATION
                if not circ and not (s.opts.get("loop") or o.opts.get("loop") or s.type == o.type):
                    continue
                for want in (0.55 + DOOR_W / 2, w.L - 0.55 - DOOR_W / 2):
                    q = self._slot(w, want, DOOR_W, strict=2)
                    if q is not None:
                        d = min([np.hypot(*(w.at(q) - h)) for h in have] or [9])
                        if d > 3.0:
                            cands.append((d + (6 if circ else 0) + rnd.random(), w, q, circ))
            if not cands:
                continue
            _, w, q, circ = max(cands, key=lambda c: c[0])
            if s.poly.area > 62 or s.opts.get("loop") or (not circ and rnd.random() < 0.55):
                self._place(w, q, DOOR_W, DOOR_H, "door", self._leaf(s, w), yaw_of(w.n if s is w.a else -w.n))

    # -- geometry -----------------------------------------------------------------------------------------------------
    def niches(self):
        """Leftovers that no door leads into are solid and nothing is drawn in them. One that lies behind a window can be looked into from
        outside, so it becomes a small bare room, together with the leftovers that it has no wall towards."""
        win = [LineString([a, b]) for a, b, _, _, kind in self.windows if kind == "window" and math.dist(a, b) > 0.05]
        if not win:
            return
        win = shapely.union_all(win)
        loose = [s for s in self.spaces if s.solid and s.name != "Elevators"]
        for s in loose:
            if s not in self.spaces or shapely.intersection(shapely.buffer(s.poly, 0.03), win).length < 0.05:
                continue
            for o in [o for o in loose if o is not s and o in self.spaces and not o.niche]:
                u = clean(shapely.union_all([s.poly, o.poly], grid_size=1e-3))
                if len(u) == 1 and shapely.intersection(s.poly.boundary, o.poly.boundary, grid_size=1e-3).length > 0.05:
                    s.poly = u[0]
                    self.spaces.remove(o)
                    for w in self.walls:
                        w.a, w.b = s if w.a is o else w.a, s if w.b is o else w.b
                    self.outer = [(p, q, s if x is o else x) for p, q, x in self.outer]
            s.solid, s.niche, s.type, s.name, s.num = False, True, "storage", "", ""
            s.floor, s.wall, s.ceil, s.base = "concrete_smooth", "drywall_white", "drywall_white", ""
            s.furnish = s.light = False
            s.loot = 0.0

    def finish(self):
        """Net rooms, ceiling heights, glazing."""
        B = self.b
        win = [((np.asarray(a) + np.asarray(b)) / 2, y1) for a, b, y0, y1, kind in self.windows if kind == "window"]
        wt = shapely.points(np.array([m for m, _ in win])) if win else None
        heads = np.array([h for _, h in win])
        cols = [c for c, _ in self.columns]
        rects = [w.rect() for w in self.walls if w.style in ("wall", "glass")]
        self.solid = solid = shapely.union_all(rects + cols, grid_size=1e-3) if rects or cols else Polygon()
        if self.on_lines:
            slits = self._slits(cols)
            slits += self._corners(shapely.union_all([solid, *slits], grid_size=1e-3))
            self.solid = solid = shapely.union_all([solid, *slits], grid_size=1e-3)
            self.filled = [(p, B.palette["wall"]) for p in slits if p.area > 3e-4]
        for s in self.spaces:
            f = B.finish_of(s)
            s.floor, s.wall, s.ceil = s.floor or f[2], s.wall or f[3], s.ceil or f[1]
            if s.base is None:
                s.base = "" if s.type in NO_BASE else B.palette["base"]
            h = s.ceil_h if s.ceil_h is not None else (0 if s.ceil == "ceiling_exposed" else f[0])
            if not h or h > self.H - 0.02:
                h = self.H
            if wt is not None and h < self.H and not s.solid:
                near = shapely.distance(s.poly, wt) < 0.05
                if near.any():
                    h = min(max(h, heads[near].max() + 0.06), self.H)
            s.top = s.top_y or (self.next_y if s.shaft else self.y + h)
            net = clean(shapely.difference(s.poly, solid, grid_size=1e-3), min_area=0.03)
            s.parts = [crisp(p) for p in net if not shrink(p, 0.02, join_style="mitre").is_empty]
            if self.exact and len(s.parts) > 1:               # slivers between two walls
                way = shapely.union_all([LineString([w.p, w.q]) for w in self.walls if w.style == "open" and any(x is s for x in (w.a, w.b))])
                s.parts = [p for p in s.parts if p.area > 0.3 or not way.is_empty and p.distance(way) < 0.02]
            s.net = max(s.parts, key=lambda p: p.area) if s.parts else None
        if self.on_lines:
            self._crumbs()
        if self.exact:                                        # a needle of a few millimetres between two walls would stand in the room
            for s in self.spaces:
                if any(p.interiors for p in s.parts):
                    s.parts = [Polygon(p.exterior, [r for r in p.interiors if not shrink(Polygon(r), 0.006).is_empty]) for p in s.parts]
                    s.net = max(s.parts, key=lambda p: p.area)
        for w in self.walls:
            if w.style == "glass":
                self._glaze(w)

    def _slits(self, cols, wide=0.06):
        """Measured plans: gaps of a few centimetres that stay open where the ends of walls meet, also at the outer wall. They are part of the walls, or one
        could look through them into the next room."""
        g1, mitre = dict(grid_size=1e-3), dict(join_style="mitre")
        outside = shapely.difference(shapely.buffer(self.outline, 0.3, **mitre), self.outline, **g1)
        full = shapely.union_all([w.rect() for w in self.walls if w.style in ("wall", "glass") and w.top is None] + cols + [outside], **g1)
        shut = shapely.buffer(shapely.buffer(full, wide / 2, **mitre), -wide / 2, **mitre)
        win = shapely.union_all([LineString([a, b]) for a, b, *_ in self.windows])
        shut = multi(polygons(shapely.intersection(shut, self.outline, **g1)))
        return [p for p in polygons(shapely.difference(shut, shapely.union_all([full, self.solid], **g1), **g1))
                if not shrink(p, 0.001).is_empty and shapely.intersection(shapely.buffer(p, 0.01), win).length < 0.1]

    def _corners(self, solid, reach=0.12):
        """Measured plans: an outside corner where one or both walls end a few centimetres before the point in which their faces meet. The plan has a sharp
        corner there, so the notch between the two ends is filled."""
        out = []
        free = multi(polygons(shapely.difference(shapely.union_all([s.poly for s in self.spaces if not s.solid], grid_size=1e-3), solid, grid_size=1e-3)))
        for g in polygons(shapely.simplify(free, 0.002)):
            g = shapely.geometry.polygon.orient(g)
            for r in (g.exterior, *g.interiors):
                P = shapely.get_coordinates(r)[:-1]
                n, D = len(P), np.roll(P, -1, 0) - P
                L = np.hypot(*D.T)
                D = D / L[:, None]
                for i in np.nonzero(L > 0.15)[0]:
                    k = next((k for k in range(1, min(5, n)) if L[(i + k) % n] > 0.15), 1)
                    j = (i + k) % n
                    turn = float(D[i][0] * D[j][1] - D[i][1] * D[j][0])
                    if k == 1 or abs(turn) < 0.5:
                        continue
                    v = P[j] - P[(i + 1) % n]
                    t = float(v[0] * D[j][1] - v[1] * D[j][0]) / turn
                    u = float((P[(i + 1) % n] + D[i] * t - P[j]) @ -D[j])
                    if 0.012 < t < reach and 0.012 < u < reach:
                        out += polygons(shapely.intersection(shapely.buffer(Polygon([P[(i + 1) % n] + D[i] * t] + [P[(i + m) % n] for m in range(k, 0, -1)]), 0.0), free, grid_size=1e-3))
        return [p for p in out if p.area > 1e-4]

    def _crumbs(self):
        """Measured plans: at some corners the area of a room or a block reaches a few centimetres past the walls that were put on their lines, or a strip belongs
        to nobody. Such a bit goes to the room it lies in, or a small prism would stand there."""
        rooms = [s for s in self.spaces if s.parts and not s.solid]
        rest = shapely.difference(self.outline, shapely.union_all([s.poly for s in self.spaces], grid_size=1e-3), grid_size=1e-3)
        for s, g in [(s, s.poly) for s in self.spaces] + [(None, rest)]:
            for p in polygons(shapely.difference(g, self.solid, grid_size=1e-3)):
                if p.area > 0.05 or s is None and shrink(p, 0.0015).is_empty or s is not None and any(q.covers(p.representative_point()) for q in s.parts):
                    continue
                edge = {id(r): sum(shapely.length(shapely.intersection(p.exterior, shapely.buffer(q, 0.0012))) for q in r.parts if q.distance(p) < 0.0012) for r in rooms if r is not s}
                r = max((r for r in rooms if r is not s), key=lambda r: edge[id(r)])
                if edge[id(r)] > 0.004:
                    more = shapely.union_all([*r.parts, shapely.buffer(p, 0.001, join_style="mitre")])
                    r.parts = [crisp(q) for q in clean(shapely.difference(more, self.solid, grid_size=1e-3), min_area=0.03)]
                    r.net = max(r.parts, key=lambda q: q.area)
        for s in rooms:                                           # what another room has now does not stay with this one as well, its walls would be there twice
            if len(s.parts) > 1:
                s.parts = [p for p in s.parts if p.area > 0.05 or not any(q.covers(p.representative_point()) for r in rooms if r is not s for q in r.parts)]

    def _glaze(self, w):
        """Fills the free stretches of a glazed partition with panes and puts transoms over its doors."""
        top = min(s.top for s in (w.a, w.b) if s is not None) - self.y
        head = min(top - 0.08, max(s.opts.get("glass_top", 2.75) for s in (w.a, w.b)))
        for o in w.ops:
            if o.kind == "door" and head > o.y1 + 0.3:
                o.vis = head
        x, spans = max(w.ext[0], 0.02) + 0.05, []
        for a, b in sorted((o.s0 - 0.05, o.s1 + 0.05) for o in w.ops) + [(w.L - max(w.ext[1], 0.02) - 0.05, w.L)]:
            if a - x > 0.3:
                spans.append((x, a))
            x = max(x, b)
        w.ops += [Op(a, b, 0.12, head, "glass") for a, b in spans]

    def emit(self):
        """Writes faces, floors, ceilings, trim and collision of the storey."""
        B, y = self.b, self.y
        rings = [(s, shapely.get_coordinates(r)) for s in self.spaces if not s.solid for p in s.parts for r in (p.exterior, *p.interiors)]
        if self.exact:
            rings = self._split(rings)
        self.edges, self._faces = {}, None
        if rings:
            P, Q = np.concatenate([c[:-1] for _, c in rings]), np.concatenate([c[1:] for _, c in rings])
            D = Q - P
            L = np.hypot(*D.T)
            D = D / np.maximum(L, 1e-9)[:, None]
            N, M = np.stack([-D[:, 1], D[:, 0]], 1), (P + Q) / 2
            real = [w for w in self.walls if w.style in ("wall", "glass")]
            opened = [w for w in self.walls if w.style == "open"]

            def match(ws, off_of, tol, slack):
                if not ws:
                    return np.full(len(P), -1)
                wp, wd, wn = (np.array([getattr(w, k) for w in ws]) for k in ("p", "d", "n"))
                wl, wt = np.array([w.L for w in ws]), np.array([w.t for w in ws])
                e0, e1 = np.array([w.ext[0] for w in ws]) + slack, np.array([w.ext[1] for w in ws]) + slack
                rel = M[:, None] - wp[None]
                off = off_of(np.abs(np.einsum("ijk,jk->ij", rel, wn)), wt)
                s_ = np.einsum("ijk,jk->ij", rel, wd)
                # Corners are rounded to a millimetre, which turns short pieces noticeably.
                par = np.abs(D[:, None, 0] * wd[None, :, 1] - D[:, None, 1] * wd[None, :, 0]) < np.maximum(0.02, 0.0025 / np.maximum(L, 0.01))[:, None]
                off = np.where(par & (off < tol) & (s_ > -e0) & (s_ < wl + e1), off, 9.0)
                j = off.argmin(1)
                return np.where(off[np.arange(len(P)), j] < 9, j, -1)
            hit = match(real, lambda d, t: np.abs(d - t / 2), 0.006, 0.004)
            ohit = match(opened, lambda d, t: d, 0.004, 0.004)
            if self.exact:                                    # the end of a wall may lie in the line between two spaces that are open to each other
                ohit[shapely.intersects(self.solid, shapely.points(M - N * 0.012))] = -1
            pts = shapely.points(M)
            outer = shapely.distance(self.outline.boundary, pts) < 0.012
            colm = np.full(len(P), -1)
            for j, (c, _) in enumerate(self.columns):
                colm[shapely.distance(c.boundary, pts) < 0.005] = j
            loose = np.full(len(P), -1)                       # a hair of an edge between two spaces, too short to count as a wall
            if self.exact:
                c = np.nonzero((hit < 0) & (ohit < 0) & (colm < 0) & ~outer)[0]
                nets = [multi(s.parts) if s.parts and not s.solid else Polygon() for s in self.spaces]
                i, j = shapely.STRtree(nets).query(shapely.points((M - N * 0.012)[c]), predicate="intersects")
                loose[c[i]] = j
            win = self.windows
            WA, WB = (np.array([w[i] for w in win]) if win else np.zeros((0, 2)) for i in (0, 1))
            k = 0
            for s, c in rings:
                info = []
                for i in range(k, k + len(c) - 1):
                    e = dict(p=P[i], q=Q[i], L=float(L[i]), d=D[i], n=N[i], holes=[], kind="cap", wall=None, other=None, mat=None)
                    info.append(e)
                    if colm[i] >= 0:
                        e["kind"], e["mat"] = "column", self.columns[colm[i]][1]
                        k_ = self.columns[colm[i]][0]
                        if len(k_.exterior.coords) > 9:
                            e["round"] = shapely.get_coordinates(k_.centroid)[0]
                    elif hit[i] >= 0:
                        w = real[hit[i]]
                        e["wall"], e["kind"], e["other"] = w, "wall", w.b if N[i] @ w.n > 0 else w.a
                        sp, sgn = float((P[i] - w.p) @ w.d), 1 if D[i] @ w.d > 0 else -1
                        for o in w.ops:
                            a, b = sorted((sgn * (o.s0 - sp), sgn * (o.s1 - sp)))
                            if b > 0.01 and a < L[i] - 0.01:
                                e["holes"].append((a, b, o.y0, o.vis, o.kind))
                    elif ohit[i] >= 0:
                        w = opened[ohit[i]]
                        e["wall"], e["kind"], e["other"] = w, "open", w.b if N[i] @ w.n > 0 else w.a
                    elif loose[i] >= 0:
                        e["kind"], e["other"] = "open", self.spaces[loose[i]]
                    elif outer[i]:
                        e["kind"] = "outer"
                        if win:
                            ra, rb = WA - P[i], WB - P[i]
                            sa, sb = ra @ D[i], rb @ D[i]
                            near = (np.abs(ra @ N[i]) < 0.08) & (np.abs(rb @ N[i]) < 0.08)
                            for j in np.nonzero(near & (np.maximum(sa, sb) > 0.01) & (np.minimum(sa, sb) < L[i] - 0.01))[0]:
                                e["holes"].append((min(sa[j], sb[j]), max(sa[j], sb[j]), win[j][2], win[j][3], win[j][4]))
                k += len(c) - 1
                self.edges.setdefault(id(s), []).append(info)
            if self.exact:
                for s in self.spaces:
                    for info in self.edges.get(id(s), ()):
                        for e in [e for e in info if e["kind"] == "cap" and e["L"] < 0.13]:             # a corner that was filled (_corners) is a piece of the wall in whose line it lies: its paint goes on
                            i = next(i for i, x in enumerate(info) if x is e)
                            for x, end in ((info[i - 1], 1), (info[(i + 1) % len(info)], 0)):
                                if x["kind"] == "wall" and x["L"] > 0.15 and float(x["d"] @ e["d"]) > 0.999 and abs(float((e["q" if end else "p"] - x["p"]) @ x["n"])) < 0.0015:
                                    self._turn(x, *((x["p"], e["q"]) if end else (e["p"], x["q"])))
                                    del info[i]
                                    break
                        for i, e in enumerate(info):          # behind a step of a few millimetres lies the same room: part of the wall all the same, unless it stands in an opening
                            if e["kind"] == "open" and e["other"] is s and e["L"] < 0.012 and all(x["kind"] != "open" or x["other"] is s for x in (info[i - 1], info[(i + 1) % len(info)])):
                                e["kind"], e["other"] = "cap", None
                        self._soften(info)
                        for a, b in zip(info, info[1:] + info[:1]):             # glass on both sides of a bend: no hair of wall stays between the two openings
                            u, v = next((h for h in a["holes"] if 0 <= a["L"] - h[1] < 0.008), None), next((h for h in b["holes"] if 0 <= h[0] < 0.008), None)
                            if u and v and "wall" not in (a["kind"], b["kind"]):
                                a["holes"][a["holes"].index(u)], b["holes"][b["holes"].index(v)] = (u[0], a["L"], *u[2:]), (0.0, *v[1:])
                self._weld()
            for s in self.spaces:
                for info in self.edges.get(id(s), ()):
                    self._ring(s, B.mesh(s.section or self.level), info)
                if s.opts.get("drop"):
                    self._sunk(s)
        tall = shapely.union_all([w.rect() for w in self.walls if w.top is None and w.style in ("wall", "glass")] + [c for c, _ in self.columns])
        rooms = None
        if self.exact:                                        # and the floor in the openings of the doors, two floors at one height would flicker
            sills = [shapely.buffer(Polygon([p - h, q - h, q + h, p + h]), -0.001) for w in self.walls if w.style in ("wall", "glass") for o in w.ops if o.kind not in ("glass", "counter", "lift")
                     for p, q, h in [(w.at(o.s0), w.at(o.s1), w.n * w.t / 2)]]
            rooms = shapely.union_all([p for s in self.spaces if not s.solid for p in s.parts] + [w.rect() for w in self.walls if w.top is not None] + sills, grid_size=1e-3)

        def wide(g):
            """Measured plans: a little into the walls. Faces that lean against each other (_soften) leave the edge of the room by up to a centimetre, one would see through the slit."""
            if rooms is None:
                return g
            return multi(polygons(shapely.union_all([g, *polygons(shapely.difference(shapely.buffer(g, 0.014, join_style="mitre"), rooms, grid_size=1e-3))], grid_size=1e-3)))
        for s in self.spaces:
            if s.solid or not s.parts:
                continue
            mesh, net = B.mesh(s.section or self.level), multi(s.parts)
            if not s.void and s.floor:
                g, yf = (net if s.base else wide(net)) if s.floor_poly is None else multi(polygons(shapely.intersection(net, s.floor_poly, grid_size=1e-3))), y - s.opts.get("drop", 0.0)
                for q, mat in reversed(self.inlays):
                    q = multi(polygons(q() if callable(q) else q))                   # a rug may arrive with stray lines from its trimming
                    if q.intersects(g):
                        x = multi(polygons(shapely.intersection(g, q, grid_size=1e-3)))
                        mesh.flat(mat, x, yf, True, s.opts.get("grain"))
                        g = multi(polygons(shapely.difference(g, q, grid_size=1e-3)))
                mesh.flat(s.floor, g, yf, True, s.opts.get("grain"))
            if not s.shaft and s.ceil:
                over = [w.rect() for w in self.walls if w.top is not None and w.style in ("wall", "glass") and self.y + w.top < s.top - 0.01]
                if over:                                          # the ceiling goes on above walls that do not reach it
                    over = shapely.difference(multi(polygons(shapely.intersection(s.poly, shapely.union_all(over), grid_size=1e-3))), tall, grid_size=1e-3)
                    net = multi(polygons(shapely.union_all([net, *polygons(over)], grid_size=1e-3)))
                net = wide(net)
                mesh.flat(s.ceil, net if s.ceil_poly is None else multi(polygons(shapely.intersection(net, s.ceil_poly, grid_size=1e-3))), s.top, False)
        self._underlay()
        self._wall_parts()
        self._collide()
        for f in self.fittings:
            f(self)

    @staticmethod
    def _turn(e, p, q):
        """Puts a face between two other points."""
        k = float((e["p"] - p) @ e["d"])                            # the start may move along the wall: what is measured from it moves too
        v = q - p
        L = float(np.hypot(*v))
        d = v / L
        e.update(p=p, q=q, L=L, d=d, n=np.array([-d[1], d[0]]), holes=[(h[0] + k, h[1] + k, *h[2:]) for h in e["holes"]])

    def _weld(self, tol=0.006):
        """Measured plans: where two rooms are open to each other, the walls of both end in the same point. Corners are rounded and faces lean (_soften) in
        every room on its own, and a crack of a millimetre from the floor to the ceiling lets the light behind it through."""
        nodes = [(info, i) for s in self.spaces for info in self.edges.get(id(s), ()) for i, e in enumerate(info) if "open" in (e["kind"], info[i - 1]["kind"])]
        if not nodes:
            return
        X = np.array([info[i]["p"] for info, i in nodes])
        near = np.hypot(X[:, None, 0] - X[None, :, 0], X[:, None, 1] - X[None, :, 1])
        group = {i: [i] for i in range(len(nodes))}
        for a, b in sorted(zip(*np.nonzero(np.triu(near < tol, 1))), key=lambda k: near[k]):
            g, h = group[a], group[b]
            if g is not h and not {id(nodes[k][0]) for k in g} & {id(nodes[k][0]) for k in h}:         # two corners of one room stay two
                g += h
                for k in h:
                    group[k] = g
        for g in {id(g): g for g in group.values()}.values():
            to = X[g].mean(0)
            for info, i in (nodes[k] for k in g if len(g) > 1):
                e, a = info[i], info[i - 1]
                if min(np.hypot(*(e["q"] - to)), np.hypot(*(a["p"] - to))) > 1e-3:
                    self._turn(e, to, e["q"])
                    self._turn(a, a["p"], to)

    @staticmethod
    def _soften(info, tol=0.033):
        """Measured plans: where two walls in one line meet with a step of millimetres, its hair of a face flickers. The one that stands further back
        leans forward to the other, over as long a way as its doors and windows leave free. Only what one sees changes, not the walls themselves."""
        def plain(e):
            return e["kind"] != "open" and e.get("round") is None and (e["wall"] is None or e["wall"].top is None)

        turn = Floor._turn

        def join(i, end):
            """A short piece without openings becomes one with the wall that goes on in its line behind it. Returns where the two are now."""
            e, x = info[i], info[(i - 1 if end else i + 1) % len(info)]
            p, q = (x["p"], e["q"]) if end else (e["p"], x["q"])
            v = (q - p) / max(float(np.hypot(*(q - p))), 1e-9)
            if e["L"] > 0.4 or e["holes"] or not plain(x) or float(x["d"] @ e["d"]) < 0.9995 or abs(float(((e["p"] if end else e["q"]) - p) @ [-v[1], v[0]])) > 0.001:
                return None
            keep, gone = (e, x) if x["L"] < e["L"] and not x["holes"] else (x, e)
            turn(keep, p, q)
            info[:] = [y for y in info if y is not gone]
            return next(k for k, y in enumerate(info) if y is keep)

        def bring(i, end, to):
            """Moves the start (0) or the end (1) of a wall to a point beside it."""
            while (k := join(i, end)) is not None and len(info) > 5:
                i = k
            e = info[i]
            free = e["L"] if not e["holes"] else e["L"] - max(h[1] for h in e["holes"]) - 0.09 if end else min(h[0] for h in e["holes"]) - 0.09
            r = min(free, 3.0)
            off = abs(float((to - (e["q"] if end else e["p"])) @ e["n"]))
            x = info[(i - 1 if end else i + 1) % len(info)]
            if e["L"] < 0.4 and not e["holes"] and off > 0.05 * r and plain(x) and x["L"] > 0.1 and abs(float(x["d"] @ e["d"])) < 0.3 and all(h[0] > 0.1 and h[1] < x["L"] - 0.1 for h in x["holes"]):
                far = e["p"] if end else e["q"]                     # a short piece up to a corner: all of it moves, and the wall round the corner with it
                far = far + x["d"] * float((to - far) @ e["n"]) / float(x["d"] @ e["n"])
                turn(x, *((x["p"], far) if end else (far, x["q"])))
                turn(e, *((far, to) if end else (to, far)))
                return True
            if r <= 0.02 or off > max(0.006, 0.07 * r) or off > 0.5 * r:
                if off > 0.0105 or e["L"] < 0.5 or not e["holes"] or any(h[4] != "door" for h in e["holes"]):
                    return False
                turn(e, *((e["p"], to) if end else (to, e["q"])))   # all of it: the trim of a door stands 15 mm proud of the wall
                return True
            if r > e["L"] - 0.15:
                turn(e, *((e["p"], to) if end else (to, e["q"])))
                return True
            new = dict(e, holes=[])
            if end:
                m = e["p"] + e["d"] * (e["L"] - r)
                turn(new, m, to)
                e.update(q=m, L=e["L"] - r)
                info.insert(i + 1, new)
            else:
                m = e["p"] + e["d"] * r
                turn(new, to, m)
                turn(e, m, e["q"])
                info.insert(i, new)
            return True
        i = 0
        while i < len(info) and len(info) > 4:                      # a hair of a face that runs on like its neighbour joins it: thinner than a pixel it would glitter
            e, a, b = info[i], info[i - 1], info[(i + 1) % len(info)]
            w = next((x for x in (a, b) if plain(x) and x["d"] @ e["d"] > 0.98 and x["L"] > e["L"]), None)
            if e["L"] < 0.012 and plain(e) and not e["holes"] and w is not None:
                turn(w, *((a["p"], e["q"]) if w is a else (e["p"], b["q"])))
                del info[i]
            else:
                i += 1
        i = 0
        while i < len(info) and len(info) > 5:                      # a step in several pieces counts as one
            e, b = info[i], info[(i + 1) % len(info)]
            L = float(np.hypot(*(b["q"] - e["p"])))
            if all(plain(x) and not x["holes"] and x["L"] < tol for x in (e, b)) and 1e-4 < L < tol:
                turn(e, e["p"], b["q"])
                del info[(i + 1) % len(info)]
            else:
                i += 1
        i = 0
        while i < len(info) and len(info) > 4:
            e, a, b = info[i], info[i - 1], info[(i + 1) % len(info)]
            crack = e["kind"] == "open" and e["L"] < 0.012          # nobody passes there
            if e["L"] < tol and all(plain(x) or x is e and crack for x in (e, a, b)) and not e["holes"] and float(a["d"] @ b["d"]) > 0.98 and max(a["L"], b["L"]) > 2 * e["L"]:
                u = e["q"] - e["p"]
                out = float(u @ (a["n"] + b["n"])) / 2
                first = (i - 1) % len(info), (i + 1) % len(info)
                if abs(out) < 0.0008:                               # just a short piece in the same line
                    order = [(first[0], 1, e["q"]), (first[1], 0, e["p"])] if a["L"] > b["L"] else [(first[1], 0, e["p"]), (first[0], 1, e["q"])]
                else:                                               # out > 0: the end of the step lies further inside the room. Where that wall is too short, the other one leans back
                    order = [(first[0], 1, e["q"]), (first[1], 0, e["p"])][::1 if out > 0 else -1][:2 if abs(out) < 0.015 else 1]
                n = len(info)
                if any(bring(*o) for o in order):
                    k = next(j for j, x in enumerate(info) if x is e)
                    del info[k]
                    i = max(0, k - 1 if len(info) >= n else k)
                    continue
            elif crack and plain(a) and plain(b):                   # in a corner: the wall in whose line it lies goes on
                u = (e["q"] - e["p"]) / e["L"]
                if max(float(u @ a["d"]), float(u @ b["d"])) > 0.95:
                    turn(*((a, a["p"], e["q"]) if u @ a["d"] > u @ b["d"] else (b, e["p"], b["q"])))
                    del info[i]
                    continue
            elif plain(e) and e["L"] < 0.012 and not e["holes"] and (a["kind"] == "open") != (b["kind"] == "open"):      # where the wall goes on in the next space
                if bring(*(((i - 1) % len(info), 1, e["q"]) if b["kind"] == "open" else ((i + 1) % len(info), 0, e["p"]))):
                    k = next(j for j, x in enumerate(info) if x is e)
                    del info[k]
                    i = max(0, k - 1)
                    continue
            i += 1

    def _split(self, rings, tol=0.0025):
        """Measured plans: the corners of the walls become corners of the rooms too, wherever they lie on their edges."""
        C = shapely.get_coordinates([w.rect() for w in self.walls if w.style in ("wall", "glass")])
        if not len(C):
            return rings
        C, out = np.round(C, 3), []
        tree = shapely.STRtree(shapely.points(C))
        for s, c in rings:
            ring = []
            for a, b in zip(c[:-1], c[1:]):
                L = float(np.hypot(*(b - a)))
                ring.append(a)
                if L < 0.03:
                    continue
                k = tree.query(LineString([a, b]), predicate="dwithin", distance=tol)
                t = np.unique(np.round((C[k] - a) @ (b - a) / L, 3))
                last = 0.0
                for x in t[(t > 0.012) & (t < L - 0.012)]:
                    if x - last > 0.012:
                        ring.append(a + (b - a) * x / L)
                        last = x
            ring.append(c[-1])
            out.append((s, np.array(ring)))
        return out

    def _underlay(self):
        """Bare concrete just below the floors of the whole storey, also under the walls and a little into the outer wall. The floor of a room
        ends at the faces of its walls, and where walls of different thickness meet, beside the frame of a door or behind a column, a few
        centimetres can stay open: somebody who looks down there would see the sky. 12 mm are too far apart to flicker."""
        g1 = dict(grid_size=1e-3)
        bare, sunk = [], {}
        for s in self.spaces:
            if s.solid:
                continue
            if s.void or not s.floor:
                bare.append(s.poly)
                continue
            own = s.poly
            if s.floor_poly is not None:
                bare.append(shapely.difference(s.poly, s.floor_poly, **g1))
                own = shapely.intersection(s.poly, s.floor_poly, **g1)
            if s.opts.get("drop"):
                sunk.setdefault(s.opts["drop"], []).append(own)
        low = [p for v in sunk.values() for p in v]
        g = self.outline.buffer(0.08, join_style="mitre")
        if bare or low:
            g = shapely.difference(g, shapely.union_all(bare + low, **g1), **g1)
        mesh = self.b.mesh(self.level)
        for q, y in [(g, self.y)] + [(shapely.union_all(v, **g1), self.y - d) for d, v in sunk.items()]:
            q = [p for p in clean(q) if p.area > 1e-3]
            if q:
                mesh.flat("concrete_smooth", multi(q), y - 0.012, True)

    def _sunk(self, s):
        """Sides of a sunken floor: under its walls and towards neighbours that lie higher."""
        B, y, d = self.b, self.y, s.opts["drop"]
        mesh = B.mesh(s.section or self.level)
        for info in self.edges.get(id(s), ()):
            for e in info:
                o = e["other"] if e["kind"] == "open" else None
                up = o.opts.get("drop", 0.0) if o is not None else 0.0
                if up >= d - 1e-4:
                    continue
                mat = s.opts.get("side", "wood_oak") if o is not None else (e["mat"] or s.opts.get("sunk_wall") or s.wall)
                mesh.vrect(mat, e["p"], e["q"], y - d, y - up)
                B.col.quad((e["p"][0], y - d, e["p"][1]), (e["q"][0], y - d, e["q"][1]), (e["q"][0], y - up, e["q"][1]), (e["p"][0], y - up, e["p"][1]), tag_of(mat))

    def _accent(self, s, e):
        if e["mat"]:
            return e["mat"]
        if s.accent and callable(s.accent[1]) and e["kind"] != "column":            # asked for every piece, also for the ends of walls
            return s.accent[0] if s.accent[1](e) else s.wall
        if not s.accent or e["kind"] not in ("wall", "outer") and not (self.exact and s.accent[1] == "long"):
            return s.wall
        mat, how = s.accent[:2]
        if how == "all":
            return mat
        if how == "long":
            best = max((x for r in self.edges[id(s)] for x in r if x["kind"] == "wall" and not any(h[2] < 0.05 for h in x["holes"])),
                       key=lambda x: x["L"], default=None)
            if self.exact and best is not None:
                return mat if any(x is e for x in self._run(s, best)) else s.wall
            return mat if best is e else s.wall
        if how == "outer":
            return mat if e["kind"] == "outer" else s.wall
        return mat if e["n"] @ -fwd(how) > 0.9 else s.wall

    def _run(self, s, e):
        """Measured plans: all the pieces of a wall up to its next real corner. A step of a few centimetres belongs to it."""
        ring = next(r for r in self.edges[id(s)] if any(x is e for x in r))
        i, out = next(k for k, x in enumerate(ring) if x is e), [e]
        for way in (1, -1):
            step = []
            for k in range(1, len(ring)):
                x = ring[(i + way * k) % len(ring)]
                if x["kind"] == "open" or x.get("round") is not None:
                    break
                if x["d"] @ e["d"] > 0.99 and x["L"] > 0.06 and abs((x["p"] + x["q"] - e["p"] - e["q"]) @ e["n"]) / 2 < 0.05 + 0.04 * abs((x["p"] + x["q"] - e["p"] - e["q"]) @ e["d"]) / 2:
                    out += step + [x]
                    step = []
                elif sum(y["L"] for y in step) + x["L"] < 0.08:
                    step.append(x)
                else:
                    break
        return out

    def _ring(self, s, mesh, info):
        y, B = self.y, self.b
        if self.exact:                                        # measured walls bend by a degree here and there: tiles and blocks run on across that
            seen = []
            for e in sorted(info, key=lambda e: -e["L"]):
                e["along"] = next((d for d in seen if d @ e["d"] > 0.995), e["d"])
                if e["along"] is e["d"]:
                    seen.append(e["d"])
        for i, e in enumerate(info):
            if e["kind"] == "open":
                o = e["other"]
                if o is None:
                    continue
                if o.top is not None and s.top > o.top + 0.01 and not o.solid and not (s.shaft and o.opts.get("under")):     # "under": a flight runs on above it
                    mat = s.opts.get("fascia") or s.wall or B.palette["wall"]
                    mesh.vrect(mat, e["p"], e["q"], max(o.top, y), s.top)
                    k = e["n"] * 0.03                         # solid, or one could climb on top of the lower ceiling
                    B.col.wall(e["p"] - k, e["q"] - k, max(o.top, y), s.top, 0.06, tag_of(mat))
                if o.void and not s.void and not s.opts.get("no_rail"):
                    for a, b in self._gaps(e, o.opts.get("gates")):
                        B.railing(self, e["p"] + e["d"] * a + e["n"] * 0.05, e["p"] + e["d"] * b + e["n"] * 0.05, s.opts.get("rail") or o.opts.get("rail"), mesh)
                continue
            mat = self._accent(s, e)
            holes = [(a, b, y + c, y + d) for a, b, c, d, _ in e["holes"]]
            if e.get("round") is not None:                    # smooth round column
                c = e["round"]
                a, b = (e["p"] - c) / np.hypot(*(e["p"] - c)), (e["q"] - c) / np.hypot(*(e["q"] - c))
                nr = np.array([(a[0], 0, a[1]), (b[0], 0, b[1]), (b[0], 0, b[1]), (a[0], 0, a[1])])
                pos = np.array([(e["p"][0], y, e["p"][1]), (e["q"][0], y, e["q"][1]), (e["q"][0], s.top, e["q"][1]), (e["p"][0], s.top, e["p"][1])])
                h, r = s.top - y, np.hypot(*(e["p"] - c))
                u0 = math.atan2(a[1], a[0]) * r
                mesh.tris(mat, pos, nr, [(u0, h), (u0 + e["L"], h), (u0 + e["L"], 0), (u0, 0)], mesh._wind(pos, nr, np.array([(0, 1, 2), (0, 2, 3)])))
                if s.base and not s.void:
                    self._band(mesh, info, i, s.base, 0.0, 0.1, 0.014, holes)
                continue
            if e["wall"] is not None and e["wall"].top is not None:             # measured plans: its corner may show in a higher room, up to the ceiling there
                mesh.vrect(e["wall"].mat or mat, e["p"], e["q"], y, s.top if self.exact and not s.shaft else min(y + e["wall"].top, s.top))
            else:
                mesh.face(mat, e["p"], e["q"], y, s.top, holes, vref=y, along=e.get("along"))
            ws = s.opts.get("wainscot")
            if ws:
                self._band(mesh, info, i, ws[0], 0.0, ws[1], 0.02, holes)
            if s.base and not s.void:
                self._band(mesh, info, i, s.base, 0.0, 0.1, 0.034 if ws else 0.014, holes)

    @staticmethod
    def _gaps(e, gates):
        """Parts of an edge that need a railing: all of it except where a stair arrives."""
        if not gates:
            return [(0.0, e["L"])]
        ln = LineString([e["p"], e["q"]])
        rest = shapely.difference(ln, shapely.union_all([shapely.buffer(g, 0.06, cap_style="flat") for g in gates]))
        out = []
        for g in getattr(rest, "geoms", [rest]):
            c = shapely.get_coordinates(g)
            if len(c) > 1:
                s = (c - e["p"]) @ e["d"]
                if s.max() - s.min() > 0.12:
                    out.append((float(s.min()), float(s.max())))
        return out

    def _band(self, mesh, info, i, mat, y0, y1, t, holes):
        """Strip in front of a wall (baseboard, wainscot), mitred at the corners and cut at doors."""
        y, e = self.y, info[i]
        ends, bare, gap = [], [False, False], [0.075] * len(holes)
        for k, o in enumerate((info[i - 1], info[(i + 1) % len(info)])):
            if self.mitre:
                if o["kind"] == "open":
                    o = self._beside(e, k)
                    bare[k] = o is None
                ends.append(0.0 if o is None else t * float(np.clip(e["d"] @ o["n"] / max(1e-3, 1 + e["d"] @ o["d"]), -4, 4)))
            else:
                ends.append(0.0 if o["kind"] == "open" or o["L"] < 0.02 else t * float(e["d"] @ o["n"]))
        if self.mitre and e["kind"] == "wall":                # right up to the trim of a door
            gap = [0.0602 if h[4] == "door" else 0.075 for h in e["holes"]]
        x, spans = ends[0], []
        for c0, c1 in sorted((h[0] - g, h[1] + g) for h, g in zip(holes, gap) if h[2] < y + 0.05) + [(e["L"] + ends[1], 1e9)]:
            if c0 - x > 0.01:
                spans.append((x, c0))
            x = max(x, c1)
        o = e["n"] * t
        for c0, c1 in spans:
            i0, i1 = c0, c1
            if self.mitre:
                first, last = c0 == ends[0], c1 == e["L"] + ends[1]
                i0, i1 = 0.0 if first else c0, e["L"] if last else c1
                for x, out, free in ((c0, False, bare[0] if first else t > 0.015), (c1, True, bare[1] if last else t > 0.015)):
                    if free:                                  # nothing goes on here: the end of the strip
                        k = e["p"] + e["d"] * x
                        mesh.vrect(mat, *((k + o, k) if out else (k, k + o)), y + y0, y + y1)
            pi, qi = e["p"] + e["d"] * i0, e["p"] + e["d"] * i1
            p, q = e["p"] + e["d"] * c0 + o, e["p"] + e["d"] * c1 + o
            mesh.vrect(mat, p, q, y + y0, y + y1)
            mesh.quad(mat, (p[0], y + y1, p[1]), (q[0], y + y1, q[1]), (qi[0], y + y1, qi[1]), (pi[0], y + y1, pi[1]), (0, 1, 0),
                      ((c0, 0), (c1, 0), (i1, t), (i0, t)))

    def _beside(self, e, k):
        """The wall face that begins where this one ends (k = 1) or ends where it begins (0), in a space that is open to this one: a wall end that stands
        in the line between the two has a face in each. Only the ones that turn away, elsewhere the strips cross."""
        at = lambda p: (round(float(p[0]) / 0.004), round(float(p[1]) / 0.004))
        if self._faces is None:
            self._faces = {}
            for s in self.spaces:
                for info in self.edges.get(id(s), ()) if s.base and not s.void else ():
                    for o in info:
                        if o["kind"] != "open":
                            self._faces.setdefault((0, at(o["q"])), []).append(o)
                            self._faces.setdefault((1, at(o["p"])), []).append(o)
        p, sg = e["q"] if k else e["p"], 1 if k else -1
        i, j = at(p)
        near = [o for a in (-1, 0, 1) for b in (-1, 0, 1) for o in self._faces.get((k, (i + a, j + b)), ())
                if o is not e and np.hypot(*((o["p"] if k else o["q"]) - p)) < 0.004 and sg * float(e["d"] @ o["n"]) > 0.02]
        return max(near, key=lambda o: sg * float(e["d"] @ o["n"]), default=None)

    def _wall_parts(self):
        """Door frames, glazing, thresholds and DoorDefs."""
        B, y, P = self.b, self.y, self.b.palette
        for w in self.walls:
            if w.style == "open":
                continue
            sec = self.level
            if w.a is not None and w.a.section and w.b.section:
                sec = w.a.section
            mesh = B.mesh(sec)
            h = w.n * w.t / 2
            for o in w.ops:
                if o.kind == "lift":                      # frame and threshold: interior_stairs.lift_shells
                    continue
                a, b = w.at(o.s0), w.at(o.s1)
                if o.kind == "glass":
                    self._pane(mesh, w, o.s0, o.s1, o.y0, o.y1, P["glass_frame"], o.info or "glass_clear")
                    continue
                self._casing(mesh, P["frame"] if w.style != "glass" else P["glass_frame"], w, o)
                if o.vis > o.y1 + 0.1:
                    self._pane(mesh, w, o.s0, o.s1, o.y1 + 0.06, o.vis, P["glass_frame"], "glass_clear")
                if o.kind == "counter":
                    continue
                fl = (w.a if w.a.type in CIRCULATION else w.b).floor or w.a.floor or w.b.floor
                if fl:
                    mesh.flat(fl, Polygon([a - h, b - h, b + h, a + h]), y, True)
                if o.kind == "door":
                    yaw = math.remainder(o.yaw + math.pi, 2 * math.pi) if o.turn else o.yaw        # it opens both ways, so that only the hinge changes sides
                    B.doors.append(dict(kind=o.info or "single", position=((a + b) / 2, y), yaw=yaw, width=o.s1 - o.s0, height=o.y1,
                                        prefab=o.leaf, section=sec))
                    self._plate(mesh, w, o, w.a if fwd(o.yaw) @ w.n > 0 else w.b)

    def _casing(self, mesh, mat, w, o):
        """Lining, stop and trim of a door or a cased opening."""
        y, c, pr = self.y, 0.06, 0.015
        y0, y1 = y + o.y0, y + o.y1
        a, b = w.at(o.s0), w.at(o.s1)
        h = w.n * (w.t / 2 + pr)
        q = lambda p, yy: (p[0], yy, p[1])
        L, D = o.s1 - o.s0, w.t + 2 * pr
        mesh.vrect(mat, a + h, a - h, y0, y1)                 # both sides look into the opening
        mesh.vrect(mat, b - h, b + h, y0, y1)
        mesh.facing(mat, q(a + h, y1), q(b + h, y1), q(b - h, y1), q(a - h, y1), (0, -1, 0), ((0, 0), (L, 0), (L, D), (0, D)))
        if o.y0 > 0:
            mesh.facing(mat, q(a - h, y0), q(b - h, y0), q(b + h, y0), q(a + h, y0), (0, 1, 0), ((0, 0), (L, 0), (L, D), (0, D)))
        if o.kind == "door":
            # stop: covers the gap around the leaf, on the side the door is entered from
            n = -fwd(o.yaw)
            f0, f1, st = n * 0.026, n * 0.045, 0.028
            for e, dd in ((a, w.d), (b, -w.d)):
                i = e + dd * st
                front = (e + f1, i + f1) if (dd @ np.array([n[1], -n[0]])) > 0 else (i + f1, e + f1)
                mesh.vrect(mat, *front, y0, y1)
                back = (front[1] - f1 + f0, front[0] - f1 + f0)
                mesh.vrect(mat, *back, y0, y1)
                mesh.vrect(mat, *((i + f0, i + f1) if (f1 - f0) @ np.array([dd[1], -dd[0]]) > 0 else (i + f1, i + f0)), y0, y1)
        d = w.d * c
        for sgn in (1, -1):
            f, back = h * sgn, w.n * sgn * pr
            l, r, dl = (b, a, d) if sgn < 0 else (a, b, -d)      # left and right as seen from that side
            if sgn > 0 and (np.array([-w.n[1], w.n[0]]) @ w.d) > 0:
                pass
            lo, ro = l + dl, r - dl
            if (np.array([-(ro - lo)[1], (ro - lo)[0]]) @ (w.n * sgn)) < 0:
                l, r, lo, ro = r, l, ro, lo
            mesh.vrect(mat, lo + f, l + f, y0, y1 + c)
            mesh.vrect(mat, r + f, ro + f, y0, y1 + c)
            mesh.vrect(mat, l + f, r + f, y1, y1 + c)
            mesh.vrect(mat, lo + f - back, lo + f, y0, y1 + c)
            mesh.vrect(mat, ro + f, ro + f - back, y0, y1 + c)
            t0, t1 = lo + f, ro + f
            mesh.facing(mat, q(t0, y1 + c), q(t1, y1 + c), q(t1 - back, y1 + c), q(t0 - back, y1 + c), (0, 1, 0),
                      ((0, 0), (L, 0), (L, pr), (0, pr)))

    def _pane(self, mesh, w, s0, s1, h0, h1, mat, glass="glass_clear", bay=1.5):
        """Glazed stretch: frame, mullions, pane and the reveal behind them."""
        L, f, dp = s1 - s0, 0.045, min(w.t * 0.8, 0.1)
        n = max(1, round(L / bay))
        y0, y1, th = self.y + h0, self.y + h1, math.atan2(w.d[1], w.d[0])
        c = w.at((s0 + s1) / 2)
        mesh.box(mat, c[0], c[1], y0, y0 + f, L, dp, th, skip="blr")
        mesh.box(mat, c[0], c[1], y1 - f, y1, L, dp, th, skip="tlr")
        for i in range(n + 1):
            p = w.at(s0 + f / 2 + (L - f) * i / n)
            mesh.box(mat, p[0], p[1], y0 + f, y1 - f, f, dp, th, skip="tb")
        a, b, h = w.at(s0), w.at(s1), w.n * w.t / 2
        g = w.n * 0.006
        mesh.vrect(glass, a + g, b + g, y0 + f, y1 - f)
        mesh.vrect(glass, b - g, a - g, y0 + f, y1 - f)
        q = lambda p, yy: (p[0], yy, p[1])
        mesh.vrect(mat, a + h, a - h, y0, y1)                 # both sides look into the opening
        mesh.vrect(mat, b - h, b + h, y0, y1)
        uv = ((0, 0), (L, 0), (L, w.t), (0, w.t))
        mesh.facing(mat, q(a + h, y1), q(b + h, y1), q(b - h, y1), q(a - h, y1), (0, -1, 0), uv)
        mesh.facing(mat, q(a - h, y0), q(b - h, y0), q(b + h, y0), q(a + h, y0), (0, 1, 0), uv)

    def _plate(self, mesh, w, o, room):
        """Room number (or name) beside the door on the corridor side."""
        text, front = room.opts.get("plate") or room.num, w.b if room is w.a else w.a
        if not text or w.style == "glass" or front is not None and front.type in ("bath", "bedroom"):
            return
        out = -fwd(o.yaw)
        r = np.array([out[1], -out[0]])                       # to the right as seen from outside
        side = o.s1 if r @ w.d > 0 else o.s0
        c = w.at(side) + r * 0.24
        if 0.35 < (c - w.p) @ w.d < w.L - 0.3:
            self.b.sign(mesh, text, c + out * (w.t / 2 + 0.004), r, self.y + 1.52, 0.055, plate=True)

    def _underground(self, t=0.25):
        """The walls of the shell end one metre below the ground. Deeper storeys stop people themselves: boxes behind every
        stretch of the outer wall, up to where the shell begins, with openings only where there is a door or a window.
        Not higher: where a storey reaches out under a square, they would stand in the open air above it. Only a stairwell that
        lies further in than the wall above has no shell round it at all; there they go up to its ceiling."""
        C, y, P = self.b.col, self.y, self.b.plan
        low = min(self.y + self.H + 0.05, P.ground - 0.95)
        if low < y + 0.3:
            return
        inside = P.footprint.buffer(-0.45)
        for s in self.spaces:
            for ring in self.edges.get(id(s), ()):
                for i, e in enumerate(ring):
                    if e["kind"] != "outer":
                        continue
                    n, d, top = e["n"], e["d"], low
                    if s.top and s.top > low and inside.contains(Point(self.b.frame.world(tuple((e["p"] + e["q"]) / 2)))):
                        top = s.top + 0.02
                    tag = tag_of(e["mat"] or s.wall or "drywall_white")
                    e0 = t if -ring[i - 1]["d"] @ n > 0.01 else 0.0                     # round the corner where the room is convex there
                    e1 = t if ring[(i + 1) % len(ring)]["d"] @ n > 0.01 else 0.0
                    at = lambda x: e["p"] + d * x - n * (t / 2)
                    x = -e0
                    for a, b, y0, y1, _ in sorted(e["holes"], key=lambda h: h[0]) + [(e["L"] + e1, None, 0, 0, None)]:
                        if a - x > 0.01:
                            C.wall(at(x), at(a), y - 0.05, top, t, tag)
                        if b is None:
                            break
                        a = max(a, x)
                        if b - a > 0.01:
                            if y0 > 0.02:
                                C.wall(at(a), at(b), y - 0.05, y + y0, t, tag)
                            if y + y1 < top - 0.02:
                                C.wall(at(a), at(b), y + y1, top, t, tag)
                            x = b

    def _collide(self):
        B, y, C = self.b, self.y, self.b.col
        top = self.y + self.H
        for w in self.walls:
            if w.style == "open":
                continue
            tops = [s.top for s in (w.a, w.b) if s is not None and s.top]
            t1 = y + w.top if w.top is not None else max(tops) if tops else top
            mat = w.mat or next((s.wall for s in (w.a, w.b) if s is not None and s.wall), "drywall_white")
            tag, x = tag_of(mat), -w.ext[0]
            for o in sorted(w.ops, key=lambda o: o.s0) + [None]:
                e = o.s0 if o else w.L + w.ext[1]
                if e - x > 0.005:
                    C.wall(w.at(x), w.at(e), y, t1, w.t, tag)
                if o:
                    p, q = w.at(o.s0), w.at(o.s1)
                    C.wall(p, q, y + o.y1, t1, w.t, tag)
                    if o.kind == "glass":
                        if o.y0 > 0.2:
                            C.wall(p, q, y, y + o.y0, w.t, tag)
                        C.wall(p, q, y + (o.y0 if o.y0 > 0.2 else 0), y + o.y1, 0.05, TAG["glass"])
                    elif o.y0 > 0.01:
                        C.wall(p, q, y, y + o.y0, w.t, tag)
                    x = o.s1
        if self.level <= 0 or y < B.plan.ground - 0.5:
            self._underground()
        sunk = [(s.poly, s.opts["drop"]) for s in self.spaces if s.opts.get("drop")]
        for c, m in self.columns + self.filled:
            y = self.y - max((d for g, d in sunk if g.intersects(c)), default=0.0)
            if self.exact and (len(c.exterior.coords) < 10 or not 0.7 < c.area / shapely.minimum_bounding_circle(c).area):
                for x, z, w, d, a in inside(c):
                    C.box(x, z, y, top, w, d, a, tag_of(m))
                continue
            if len(c.exterior.coords) > 7:                           # round: the box around it, a little smaller
                b = c.bounds
                C.box((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, y, top, (b[2] - b[0]) * 0.93, (b[3] - b[1]) * 0.93, 0.0, tag_of(m))
                continue
            k = shapely.get_coordinates(shapely.minimum_rotated_rectangle(c))[:4]
            d, cc = k[1] - k[0], k.mean(0)
            C.box(cc[0], cc[1], y, top, np.hypot(*d), np.hypot(*(k[2] - k[1])), math.atan2(d[1], d[0]), tag_of(m))
        y, floors, ceils = self.y, {}, {}
        for s in self.spaces:
            if not s.void:
                g = s.poly if s.floor_poly is None else shapely.intersection(s.poly, s.floor_poly, grid_size=1e-3)
                if not g.is_empty:
                    tag = TAG[s.opts["tag"]] if "tag" in s.opts else tag_of(s.floor) if s.floor else 0      # "tag": what is felt and heard underfoot
                    floors.setdefault((tag, s.opts.get("drop", 0.0)), []).append(g)
            if not s.shaft and not s.solid and s.ceil:
                g = s.poly if s.ceil_poly is None else shapely.intersection(s.poly, s.ceil_poly, grid_size=1e-3)
                ceils.setdefault((round(s.top, 3), tag_of(s.ceil)), []).append(g)
        for (t, d), g in floors.items():
            C.flat(shapely.union_all(g, grid_size=1e-3), y - d, t)
        for (h, t), g in ceils.items():
            C.flat(shapely.union_all(g, grid_size=1e-3), h, t)
