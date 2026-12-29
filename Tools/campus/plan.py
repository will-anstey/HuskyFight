"""Building plans for the campus generator (docs/ARCHITECTURE.md, section 8).

    import plan
    plans = plan.plan_all()            # {"ell_hall": BuildingPlan, ...}, about 5 s
    p = plans["ell_hall"]

    Tools/.venv/bin/python Tools/campus/plan.py [--debug DIR] [id ...]     prints a table, draws PNGs

Conventions (all lengths in metres, world XZ with x east and z south, y = 0 is the terrain of the quads):

* `plan.footprint` is the cleaned outline at ground level. Its exterior ring runs counter-clockwise seen from above
  with north up; walking a -> b along an edge the building is on the left, and somebody outside who looks at the wall
  sees x running from left to right.
* `plan.edges` is a list of (ax, az, bx, bz). `Opening.edge` indexes it. The first n entries are the exterior ring of
  the footprint. Courtyard rings and the walls of storeys with another outline (towers, setbacks) follow.
  `plan.edge_info[i]` says which storeys the edge belongs to.
* `Floor.level` is the human storey number: 1 is the ground floor. `Floor.y` is the finished floor, `Floor.ceiling` the
  world y of the structural underside above it. `Floor.outline` is the interior face of the outer wall and can be a
  MultiPolygon when a storey consists of separate towers. Storeys with `enterable = False` are closed (opaque glass).
* `Opening.sill` and `Opening.head` are metres above that storey's `Floor.y`. Kinds: "window", "door" (leaf in the outer
  wall, listed in `plan.doors`), "link" (open passage into the neighbouring building, present in both plans).
  `stair` marks a facade window behind a flush stair shaft.
* `Core.rect` = (cx, cz, width, depth) is the clear inside of the shaft: width across, depth along `yaw`, the direction
  you face when you walk in. The door side is the near one. `floors` lists every storey served; when `roof` is True the
  last entry is the first level that is outdoors above the shaft, at `plan.deck_y(core)`.
* `plan.ground` is the terrain height next to the walls. `plan.aprons` are polygons outside the walls that the shell
  covers (steps, landings, ramps, area wells): keep trees and kerbs out of them.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import pickle
import re
import sys
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import split, unary_union
from shapely.strtree import STRtree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import garages  # noqa: E402
import geo  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SLAB = 0.40           # structural thickness between a ceiling and the floor above
STAIR_W, STAIR_D = 3.0, 6.0
LIFT_W, LIFT_D = 2.1, 2.2
SHAFT = 0.2           # shaft wall thickness kept free around cores
COURSE = 0.067        # height of a brick course (Tools/textures); joints lie at multiples of it from y = 0


# ---------------------------------------------------------------- data model

@dataclass
class Opening:
    floor: int
    edge: int
    x0: float
    x1: float
    sill: float
    head: float
    kind: str                      # "window" | "door" | "link"
    stair: bool = False
    group: str = ""                # facade pattern it belongs to: strip, punched, ribbon, curtain, arch, transom, store
    transom: float = 0.0           # doors: height of the glass above the leaves when it does not fill the storey


@dataclass
class Core:
    kind: str                      # "stair" | "elevator"
    rect: tuple                    # (cx, cz, width, depth)
    yaw: float
    floors: list
    roof: bool = False

    def polygon(self, grow=0.0):
        cx, cz, w, d = self.rect
        w, d = w / 2 + grow, d / 2 + grow
        r = (math.cos(self.yaw), math.sin(self.yaw))      # right
        f = (math.sin(self.yaw), -math.cos(self.yaw))     # forward
        return Polygon([(cx + r[0] * a + f[0] * b, cz + r[1] * a + f[1] * b) for a, b in ((-w, -d), (w, -d), (w, d), (-w, d))])

    def front(self, depth=1.8, grow=0.0):
        """Free zone in front of the door side."""
        cx, cz, w, d = self.rect
        r = (math.cos(self.yaw), math.sin(self.yaw))
        f = (math.sin(self.yaw), -math.cos(self.yaw))
        w = w / 2 + grow
        a0, a1 = -d / 2 - SHAFT - depth, -d / 2 - SHAFT
        return Polygon([(cx + r[0] * a + f[0] * b, cz + r[1] * a + f[1] * b) for a, b in ((-w, a0), (w, a0), (w, a1), (-w, a1))])


@dataclass
class Floor:
    level: int
    y: float
    ceiling: float
    outline: object                # shapely Polygon or MultiPolygon, interior face of the outer wall
    enterable: bool = True
    band: int = 0


@dataclass
class Door:
    floor: int
    edge: int
    x: float                       # centre along the edge
    width: float
    height: float
    kind: str                      # DoorDef kind: "single" | "double" | "sliding"
    prefab: str
    position: tuple                # world xyz, centre of the opening at floor level, middle of the wall
    yaw: float                     # direction you face when you walk in
    main: bool = False
    entrance: int = 0              # doors with the same number share a landing


@dataclass
class Band:
    """Consecutive storeys that share one outer outline."""
    l0: int
    l1: int
    polygon: object                # outer face
    y0: float                      # finished floor of l0
    y1: float                      # roof deck or floor of the storey above l1
    edges: range = None
    masses: tuple = ()


@dataclass
class EdgeInfo:
    band: int
    ring: int                      # 0 exterior ring of its polygon, > 0 courtyard
    length: float
    normal: tuple                  # outward
    azimuth: float                 # compass direction of the outward normal in degrees
    curved: bool = False
    party: float = 0.0             # the wall is covered by a neighbour up to this y


@dataclass
class Deck:
    """A flat walkable roof."""
    polygon: object
    y: float
    parapet: float
    level: int                     # storey number that would start here
    mass: int = 0


@dataclass
class BuildingPlan:
    id: str
    name: str
    footprint: object
    floors: list
    openings: list
    cores: list
    wall: float
    height: float                  # highest roof deck above the terrain
    style: dict
    research: dict
    enterable: bool
    tier: int
    ground: float = 0.0
    edges: list = field(default_factory=list)
    edge_info: list = field(default_factory=list)
    bands: list = field(default_factory=list)
    decks: list = field(default_factory=list)
    doors: list = field(default_factory=list)
    entrances: list = field(default_factory=list)
    aprons: list = field(default_factory=list)
    spines: list = field(default_factory=list)
    osm: list = field(default_factory=list)
    spec: dict = field(default_factory=dict)
    wells: list = field(default_factory=list)          # holes in the roof for a ramp: (polygon, storey number of the deck)
    drives: list = field(default_factory=list)         # driveways: (paving in front of the gate, middle of its outer side, direction outwards, width)
    climbs: list = field(default_factory=list)         # stairs outside that lead up to the roof: dict(top, out, w, n, run, apron), see garages.py
    gaps: list = field(default_factory=list)           # where the parapet is open for them: (edge, from, to)

    def floor(self, level):
        for f in self.floors:
            if f.level == level:
                return f
        return None

    def edge_frame(self, i):
        """(a, unit direction, outward normal, length) of an edge."""
        ax, az, bx, bz = self.edges[i]
        n = math.hypot(bx - ax, bz - az)
        d = ((bx - ax) / n, (bz - az) / n)
        return (ax, az), d, (-d[1], d[0]), n

    def opening_points(self, o):
        """(left, right, inward normal) of an opening on the outer face of its wall."""
        a, d, n, _ = self.edge_frame(o.edge)
        return ((a[0] + d[0] * o.x0, a[1] + d[1] * o.x0), (a[0] + d[0] * o.x1, a[1] + d[1] * o.x1), (-n[0], -n[1]))

    def deck_y(self, core):
        """World y of the roof deck that a stair with `roof` climbs to."""
        c = Point(core.rect[0], core.rect[1])
        for d in self.decks:
            if d.polygon.buffer(0.01).contains(c):
                return d.y
        return self.bands[-1].y1

    def outline(self, level):
        f = self.floor(level)
        return None if f is None else f.outline


# ---------------------------------------------------------------- OSM

_osm = None


def osm_buildings():
    """{"w123": (tags, polygon in world XZ)} for every building and building part."""
    global _osm
    if _osm is not None:
        return _osm
    _osm = {}
    for e in json.load(open(os.path.join(ROOT, "Data/osm/campus_raw.json")))["elements"]:
        t = e.get("tags") or {}
        if "building" not in t and "building:part" not in t and e["id"] not in _EXTRA_WAYS:
            continue
        if e["type"] == "way":
            pts = [geo.world(p["lat"], p["lon"]) for p in e["geometry"]]
            if len(pts) < 4:
                continue
            g = Polygon(pts)
        elif e["type"] == "relation":
            def rings(role):
                ls = [LineString([geo.world(p["lat"], p["lon"]) for p in m["geometry"]]) for m in e["members"]
                      if m.get("role") == role and len(m.get("geometry") or []) > 1]
                return unary_union(list(shapely.polygonize(ls).geoms)) if ls else Polygon()
            g = rings("outer").difference(rings("inner"))
        else:
            continue
        if g.is_empty:
            continue
        if not g.is_valid:
            g = shapely.make_valid(g).buffer(0)
        _osm[e["type"][0] + str(e["id"])] = (t, g)
    return _osm


_EXTRA_WAYS = {181006717, 1468550718}     # construction sites on campus


def largest(g):
    return max(g.geoms, key=lambda p: p.area) if g.geom_type != "Polygon" else g


def polygons(g):
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for p in g.geoms if p.geom_type == "Polygon" and p.area > 0.5]


def clean_ring(pts, tol=0.18, chord=3.2, corner=26.0):
    """Drops vertices that carry no shape, keeps true corners, and resamples curved runs to even chords.

    Returns (points, curved flag per edge)."""
    p = np.array(pts, float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    keep = np.hypot(*(p - np.roll(p, 1, 0)).T) > 0.04
    p = p[keep]
    # Turning angle at every vertex, measured over at least 0.6 m on both sides so that digitising noise does not count.
    n = len(p)
    if n <= 4:
        return p, [False] * n
    seg = np.hypot(*(np.roll(p, -1, 0) - p).T)

    def ahead(i, s, d):
        q, k, left = p[i], i, s
        while left > 0:
            j = (k + d) % n
            step = seg[k] if d > 0 else seg[j]
            if step >= left:
                return q + (p[j] - q) * left / step
            left -= step
            q, k = p[j], j
            if j == i:
                break
        return q
    turn = np.zeros(n)
    for i in range(n):
        a, b = p[i] - ahead(i, 0.9, -1), ahead(i, 0.9, 1) - p[i]
        turn[i] = abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)))
    corners = [i for i in range(n) if turn[i] > corner]
    if len(corners) < 2:
        corners = sorted({0, n // 4, n // 2, 3 * n // 4})
    out, curved = [], []
    for c, i in enumerate(corners):
        j = corners[(c + 1) % len(corners)]
        run = [p[k % n] for k in range(i, (j if j > i else j + n) + 1)]
        line = LineString(run)
        a, b = np.array(run[0]), np.array(run[-1])
        dev = max(LineString([a, b]).distance(Point(q)) for q in run) if len(run) > 2 and not np.allclose(a, b) else 0
        smooth = dev > 0.35 and len(run) >= 5
        if smooth:
            for part, bent in _arcs(np.array(line.simplify(0.04).coords), 2.2 * chord):
                sub = LineString(part)
                m = max(1, round(sub.length / chord)) if bent else 1
                out += [np.array(sub.interpolate(k / m, normalized=True).coords[0]) for k in range(m)]
                curved += [bent] * m
        else:
            s = np.array(line.simplify(tol).coords)
            out += list(s[:-1])
            curved += [False] * (len(s) - 1)
    q = np.array(out)
    # Remove edges that are too short to mean anything.
    changed = True
    while changed and len(q) > 4:
        changed = False
        ln = np.hypot(*(np.roll(q, -1, 0) - q).T)
        k = int(ln.argmin())
        if ln[k] < 0.45:
            j = (k + 1) % len(q)
            q[k] = (q[k] + q[j]) / 2
            q = np.delete(q, j, 0)
            curved.pop(j)
            changed = True
            continue
        a, b = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q
        cr = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / (np.hypot(*a.T) * np.hypot(*b.T))
        k = int(cr.argmin())
        if cr[k] < math.sin(math.radians(1.2)) and not curved[k]:
            q = np.delete(q, k, 0)
            curved.pop(k)
            changed = True
    return q, curved


def _arcs(c, straight):
    """Splits a smooth run into straight walls (single long segments) and arcs: [(points, is it an arc)]."""
    out, cur = [], [c[0]]
    for a, b in zip(c, c[1:]):
        if math.hypot(*(b - a)) >= straight:
            if len(cur) > 1:
                out.append((np.array(cur), True))
            out.append((np.array([a, b]), False))
            cur = [b]
        else:
            cur.append(b)
    if len(cur) > 1:
        out.append((np.array(cur), True))
    return out


def clean(poly, tol=0.18, chord=3.2, corner=26.0, holes=12.0):
    """Cleaned polygon, exterior counter-clockwise seen from above (clockwise in x, z)."""
    ext, cv = clean_ring(poly.exterior.coords, tol, chord, corner)
    inner = [clean_ring(r.coords, tol, chord, corner)[0] for r in poly.interiors if Polygon(r).area > holes]
    g = Polygon(ext, inner)
    if not g.is_valid:
        g = largest(shapely.make_valid(g))
    return orient(g, -1.0)


# ---------------------------------------------------------------- facade patterns

def strip(w, pitch, corner=1.0, sill=0.35, head=0.12, **k):
    """Tall window strips between piers, one opening per storey, spandrel panels at the slabs."""
    return dict(kind="strip", w=w, pitch=pitch, corner=corner, sill=sill, head=head, **k)


def punched(w, h, sill, pitch, corner=1.0, n=1, gap=0.12, **k):
    return dict(kind="punched", w=w, h=h, sill=sill, pitch=pitch, corner=corner, n=n, gap=gap, **k)


def ribbon(h, sill, unit=1.5, corner=1.4, **k):
    return dict(kind="ribbon", w=unit, h=h, sill=sill, pitch=unit, corner=corner, **k)


def curtain(unit=1.6, corner=0.35, sill=0.12, head=0.05, **k):
    return dict(kind="curtain", w=unit, pitch=unit, corner=corner, sill=sill, head=head, **k)


def blank():
    return dict(kind="blank")


MULLION = 0.07


def layout(p, length):
    """Window intervals along a wall of the given length for a pattern; "span": (from, to) or several of them keep them to parts of the wall."""
    if p.get("span"):
        out = []
        for a, b in p["span"] if isinstance(p["span"][0], (tuple, list)) else [p["span"]]:
            out += [(a + u, a + v) for u, v in layout(dict(p, span=None), min(b, length) - a)]
        return out
    k = p["kind"]
    if k == "blank":
        return []
    c = p["corner"]
    if k in ("ribbon", "curtain"):
        use = length - 2 * c
        if use < 0.9:
            c = 0.3
            use = length - 2 * c
        if use < 0.8:
            return []
        n = max(1, round(use / p["pitch"]))
        s = use / n
        return [(c + i * s + MULLION / 2, c + (i + 1) * s - MULLION / 2) for i in range(n)]
    n, g = p.get("n", 1), p.get("gap", 0.12)
    w = p["w"] * n + g * (n - 1)
    use = length - 2 * c
    if use < w + 0.5:
        if length < w + 0.9:
            if n > 1:
                return layout(dict(p, n=1), length)
            return []
        use, c = length, 0
    m = max(1, round(use / p["pitch"]))
    while m > 1 and use / m < w + 0.35:
        m -= 1
    s = use / m
    out = []
    for i in range(m):
        x = c + (i + 0.5) * s - w / 2
        for j in range(n):
            out.append((x + j * (p["w"] + g), x + j * (p["w"] + g) + p["w"]))
    return out


def vertical(p, height, over=None):
    """(sill, head) above the floor for a storey with this clear height. over: height of the wall's top edge above the
    floor when this is the top storey; a pattern with a frieze keeps that much wall free below it."""
    if p["kind"] in ("strip", "curtain"):
        head = height - p["head"]
        if over is not None and p.get("frieze"):
            head = min(head, over - p["frieze"])
        return p["sill"], max(p["sill"] + 0.6, head)
    s = p["sill"]
    h = min(s + p["h"], height - 0.08)
    return min(s, h - 0.4), h


# ---------------------------------------------------------------- the generator

def _collinear(e, f):
    """Offset of edge e along edge f when both lie on one line and overlap, otherwise None."""
    (ax, az, bx, bz), (cx, cz, dx, dz) = e, f
    lf = math.hypot(dx - cx, dz - cz)
    d = ((dx - cx) / lf, (dz - cz) / lf)
    for x, z in ((ax, az), (bx, bz)):
        if abs((x - cx) * -d[1] + (z - cz) * d[0]) > 0.22:
            return None
    s0 = (ax - cx) * d[0] + (az - cz) * d[1]
    s1 = (bx - cx) * d[0] + (bz - cz) * d[1]
    if s1 <= s0 or min(s1, lf) - max(s0, 0) < 0.5 * (s1 - s0):
        return None
    return s0


def select(rules, info, mid, level, top):
    """First pattern whose rule matches this wall. A rule is (conditions, pattern)."""
    for cond, pat in rules:
        ok = True
        for k, v in cond.items():
            if k == "az":
                a = (info.azimuth - v[0]) % 360
                ok = a <= (v[1] - v[0]) % 360
            elif k == "level":
                ok = level in v if isinstance(v, (tuple, list, range, set)) else level == v
            elif k == "near":
                ok = math.hypot(mid[0] - v[0], mid[1] - v[1]) < v[2]
            elif k == "short":
                ok = info.length < v
            elif k == "long":
                ok = info.length >= v
            elif k == "curved":
                ok = info.curved == v
            elif k == "ring":
                ok = info.ring == v
            elif k == "band":
                ok = info.band == v
            elif k == "top":
                ok = (level == top) == v
            if not ok:
                break
        if ok:
            return pat
    return blank()


def make_plan(s, footprint=None, neighbours=()):
    """BuildingPlan from one table entry (see campus_table)."""
    src = osm_buildings()
    ids = s["osm"] if isinstance(s["osm"], (list, tuple)) else [s["osm"]]
    if footprint is None:
        raw = unary_union([src[i][1].buffer(0.05, join_style="mitre") for i in ids]).buffer(-0.05, join_style="mitre")
        footprint = clean(largest(raw), s.get("tol", 0.18), s.get("chord", 3.2), s.get("corner_angle", 26.0), s.get("holes", 12.0))
    if "shape" in s:
        footprint = orient(s["shape"](footprint), -1.0)

    # Masses: pieces of the footprint with their own number of storeys.
    masses = []            # (polygon, top level, roof y or None)
    rest = footprint
    for m in s.get("masses", []):
        g = m["poly"](rest if m.get("rest", True) else footprint) if callable(m.get("poly")) else rest
        g = shapely.make_valid(g)
        if m.get("multi"):                                      # a storey cut in two by a passage
            g = unary_union([p for p in polygons(g) if p.area > 12])
        elif not g.is_empty:
            g = largest(g)
        masses.append((g, m["top"], m.get("roof"), m.get("bottom", 1)))
        if m.get("rest", True):
            rest = rest.difference(g.buffer(0.02, join_style="mitre")).buffer(0)
    if not masses:
        masses = [(footprint, s["levels"], None, 1)]
    top = max(m[1] for m in masses)

    # Storey heights.
    g0, heights = s["g"], []
    f1 = s.get("f1")
    typ = s.get("ftf")
    if typ is None:
        typ = (s["roof"] - g0 - (f1 or 0)) / (top - (1 if f1 else 0))
    for l in range(1, top + 1):
        heights.append(s.get("storeys", {}).get(l, f1 if l == 1 and f1 else typ))
    if s.get("ftf") and top not in s.get("storeys", {}):
        heights[-1] = max(heights[-1], s["roof"] - g0 - sum(heights[:-1]))      # the top storey takes what is left below the roof
    ys = [g0]
    for h in heights:
        ys.append(ys[-1] + h)
    y_of = {l + 1: ys[l] for l in range(top + 1)}

    # Bands of storeys with one outline.
    bands, wall = [], s.get("wall", 0.35)
    for l in range(1, top + 1):
        parts = [m[0] for m in masses if m[3] <= l <= m[1]]
        u = unary_union([p.buffer(0.03, join_style="mitre") for p in parts]).buffer(-0.03, join_style="mitre") if len(parts) > 1 else parts[0]
        key = tuple(i for i, m in enumerate(masses) if m[3] <= l <= m[1])
        if bands and bands[-1].masses == key:
            bands[-1].l1 = l
            continue
        u = u.simplify(s.get("simplify", 0.05))
        ps = [orient(p, -1.0) for p in polygons(u)]
        bands.append(Band(l, l, ps[0] if len(ps) == 1 else MultiPolygon(ps), 0, 0, masses=key))
    if len(masses) == 1:
        bands[0].polygon = footprint
    elif bands[0].polygon.symmetric_difference(footprint).area < 2.0:
        bands[0].polygon = footprint
    if not s.get("passages") and not s.get("keep"):             # with a passage or an arcade the outline above it counts
        footprint = largest(bands[0].polygon) if bands[0].polygon.geom_type != "Polygon" else bands[0].polygon
    roofs = {}
    for g, t, r, _ in masses:
        roofs[t] = max(roofs.get(t, 0), r if r else y_of[t + 1])
    for b in bands:
        b.y0, b.y1 = y_of[b.l0], y_of[b.l1 + 1]
    bands[-1].y1 = max(bands[-1].y1, roofs.get(top, 0)) if any(m[2] for m in masses if m[1] == top) else bands[-1].y1

    plan = BuildingPlan(s["id"], s["name"], footprint, [], [], [], wall, bands[-1].y1, dict(s.get("style", {})), s.get("research", {}),
                        s["tier"] <= 2, s["tier"], s.get("ground", 0.0), bands=bands, osm=list(ids), spec=s)

    curved_pts = [Point(q) for q in _curved_points(src, ids, s)] if s.get("curves") else []
    for bi, b in enumerate(bands):
        first = len(plan.edges)
        for poly in polygons(b.polygon):
            for ri, ring in enumerate([poly.exterior, *poly.interiors]):
                c = list(ring.coords)[:-1]
                for i in range(len(c)):
                    (ax, az), (bx, bz) = c[i], c[(i + 1) % len(c)]
                    ln = math.hypot(bx - ax, bz - az)
                    n = (-(bz - az) / ln, (bx - ax) / ln)
                    info = EdgeInfo(bi, ri, ln, n, math.degrees(math.atan2(n[0], -n[1])) % 360)
                    plan.edges.append((ax, az, bx, bz))
                    plan.edge_info.append(info)
        b.edges = range(first, len(plan.edges))
    _mark_curves(plan)
    _mark_party(plan, neighbours)

    # Storeys.
    closed = s.get("closed", ())
    for l in range(1, top + 1):
        bi = next(i for i, b in enumerate(bands) if b.l0 <= l <= b.l1)
        inner = bands[bi].polygon.buffer(-wall, join_style="mitre", mitre_limit=4)
        ceil = (ys[l] if l < top else max(ys[l], plan.height)) - s.get("slab", SLAB)
        plan.floors.append(Floor(l, round(ys[l - 1], 4), round(ceil, 4), inner, l not in closed and plan.enterable, bi))

    # Flat roofs: whatever a band covers and the next one does not.
    for i, b in enumerate(bands):
        par = s.get("parapets", {}).get(b.l1 + 1, s.get("parapet", 0.9))
        above = bands[i + 1].polygon if i + 1 < len(bands) else Polygon()
        g = b.polygon.difference(above.buffer(0.02, join_style="mitre")) if not above.is_empty else b.polygon
        for p in polygons(g):
            if p.area > 4 and not p.buffer(-0.35).is_empty:
                y, q = b.y1, par
                for mi, m in enumerate(masses):
                    if m[1] == b.l1 and m[2] and m[0].contains(p.representative_point()):
                        q = max(0.2, m[2] - y)              # lower wings: the measured height is the top of their edge
                plan.decks.append(Deck(orient(p, -1.0), y, q, b.l1 + 1))

    _entrances(plan, s)
    if plan.id in garages.SPEC:
        garages.openings(plan, Opening)
        plan.wells = garages.wells(plan)
    if s.get("drawn"):                                          # a module that knows the floor plans of the building
        importlib.import_module(s["drawn"]).openings(plan, Opening, Door)
    _windows(plan, s)
    _cores(plan, s)
    try:
        import interior_cores
        interior_cores.apply(plan)
    except ImportError:
        pass
    if plan.enterable:
        _roof_exits(plan, s)
        _trim_cores(plan)
    if plan.id in garages.SPEC:
        garages.piers(plan, Opening)
    _resolve(plan, s)
    _aprons(plan, s)
    plan.spines = [LineString(q) for q in s.get("spines", [])] or _spines(plan)
    return plan


def _curved_points(src, ids, s):
    return []


def _mark_curves(plan):
    """Edges that belong to a smooth curve: both neighbours turn gently and are short."""
    for b in plan.bands:
        r = list(b.edges)
        if not r:
            continue
        # rings are consecutive runs whose end meets the start
        start = r[0]
        for i in r:
            j = i + 1
            if j not in b.edges or plan.edges[i][2:] != plan.edges[j][:2]:
                ring = list(range(start, i + 1))
                n = len(ring)
                for k in range(n):
                    e = ring[k]
                    if plan.edge_info[e].length > 6.5:
                        continue
                    t = []
                    for o in (ring[(k - 1) % n], ring[(k + 1) % n]):
                        d = (plan.edge_info[e].azimuth - plan.edge_info[o].azimuth + 180) % 360 - 180
                        t.append(abs(d))
                    if min(t) < 24 and max(t) > 0.8 and n > 6 and plan.edge_info[e].length < 5 and (max(t) < 24 or min(t) > 1.0):
                        plan.edge_info[e].curved = True
                start = i + 1


def _mark_party(plan, neighbours):
    """Walls that stand against a neighbouring building carry no windows below its roof."""
    for i, e in enumerate(plan.edges):
        info = plan.edge_info[i]
        a, b = e[:2], e[2:]
        probes = [(a[0] + (b[0] - a[0]) * t + info.normal[0] * 0.55, a[1] + (b[1] - a[1]) * t + info.normal[1] * 0.55) for t in (0.2, 0.5, 0.8)]
        for g, h, _ in neighbours:
            hits = sum(g.contains(Point(q)) for q in probes)
            if hits >= 2:
                info.party = max(info.party, h)


def _entrances(plan, s):
    """Doors in the ground floor walls. Table entry: (x, z, count, kind, options)."""
    ents = s.get("ents", [])
    if s["tier"] == 3 and not ents and "ents" in s and s.get("front", True):
        ents = _street_door(plan)
    for n, e in enumerate(ents):
        x, z, count, kind = e[:4]
        opt = e[4] if len(e) > 4 else {}
        lvl = opt.get("level", 1)
        best = None
        for i in plan.bands[next(k for k, b in enumerate(plan.bands) if b.l0 <= lvl <= b.l1)].edges:
            info = plan.edge_info[i]
            w = 2.0 if kind == "double" else 1.1
            if info.length < w + 0.5 or info.party > plan.floor(lvl).y + 2:
                continue
            a, d, nn, ln = plan.edge_frame(i)
            t = min(max((x - a[0]) * d[0] + (z - a[1]) * d[1], 0), ln)
            dist = math.hypot(a[0] + d[0] * t - x, a[1] + d[1] * t - z)
            if "az" in opt:
                dd = abs((info.azimuth - opt["az"] + 180) % 360 - 180)
                dist += dd * 0.08
            if best is None or dist < best[0]:
                best = (dist, i, t)
        if best is None:
            continue
        dist, i, t = best
        info = plan.edge_info[i]
        w = opt.get("w", 2.0 if kind == "double" else 1.1)
        h = opt.get("h", 2.3)
        pat = select(s["win"], info, _mid(plan.edges[i]), lvl, plan.bands[-1].l1)
        bays = layout(pat, info.length)
        centres = []
        step = w + opt.get("gap", 0.3)
        if pat["kind"] in ("strip", "punched") and not opt.get("free"):
            c = sorted({round((x0 + x1) / 2, 4) for x0, x1 in _merge(bays, 0.4)})
            if len(c) >= count:
                k = min(range(len(c) - count + 1), key=lambda k: abs(sum(c[k:k + count]) / count - t))
                centres = c[k:k + count]
                if count > 1 and min(np.diff(centres)) < w + 0.2:
                    centres = []
        if not centres:
            count = max(1, min(count, int((info.length - 0.5 - w) / step + 1.0001)))         # only as many as stand side by side
            half = ((count - 1) * step + w) / 2 + 0.25
            t = min(max(t, half), info.length - half)
            centres = [t + (k - (count - 1) / 2) * step for k in range(count)]
        a, d, nn, _ = plan.edge_frame(i)
        fl = plan.floor(lvl)
        h = down(fl.y + h) - fl.y
        for c in centres:
            c = min(max(c, w / 2 + 0.2), info.length - w / 2 - 0.2)
            plan.openings.append(Opening(lvl, i, c - w / 2, c + w / 2, 0.0, h, "door", group=opt.get("group", "door"), transom=opt.get("transom", 0.0)))
            m = plan.wall / 2
            pos = (a[0] + d[0] * c - nn[0] * m, fl.y, a[1] + d[1] * c - nn[1] * m)
            pre = opt.get("prefab", ("door_glass_double" if kind == "double" else "door_glass"))
            plan.doors.append(Door(lvl, i, c, w, h, "double" if kind == "double" else "single", pre, pos, math.atan2(-nn[0], nn[1]), n == 0, n))
        lo, hi = min(centres) - w / 2, max(centres) + w / 2
        plan.entrances.append(dict(edge=i, x0=lo, x1=hi, level=lvl, y=fl.y, main=n == 0, opt=opt, count=count))


def _street_door(plan):
    """Front door of a closed building: in the middle of the widest wall along the nearest street."""
    global _streets
    if _streets is None:
        import neighbours
        _streets = neighbours.streets()
    tree, ls, names, half = _streets
    best = None
    for i in plan.bands[0].edges:
        info = plan.edge_info[i]
        if info.length < 3.0 or info.party > 3.0 or info.ring:
            continue
        m, q = _mid(plan.edges[i]), None
        for j in tree.query(Point(m).buffer(30)):
            g = ls[j].interpolate(ls[j].project(Point(m)))
            v = (g.x - m[0], g.y - m[1])
            dist = math.hypot(*v)
            if dist < 30 and v[0] * info.normal[0] + v[1] * info.normal[1] > 0.75 * dist:
                s = dist - half[j] + (0 if names[j] else 6)
                q = s if q is None else min(q, s)
        if q is not None and (best is None or q - info.length * 0.4 < best[0]):
            best = (q - info.length * 0.4, m, info.azimuth)
    return [(*best[1], 1, "double" if plan.footprint.area > 260 else "single", {"az": best[2]})] if best else []


_streets = None


def _mid(e):
    return ((e[0] + e[2]) / 2, (e[1] + e[3]) / 2)


def _merge(iv, gap):
    out = []
    for a, b in sorted(iv):
        if out and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def up(y):
    """Next horizontal joint of the brickwork at or above y."""
    return math.ceil(y / COURSE - 1e-6) * COURSE


def down(y):
    return math.floor(y / COURSE + 1e-6) * COURSE


def _windows(plan, s):
    top = plan.bands[-1].l1
    base = [i for i in plan.bands[0].edges]
    doors = {}
    for o in plan.openings:
        doors.setdefault((o.floor, o.edge), []).append(o)
    for bi, b in enumerate(plan.bands):
        for i in b.edges:
            info = plan.edge_info[i]
            ref, off = i, 0.0
            if bi:
                for j in base:
                    q = _collinear(plan.edges[i], plan.edges[j])
                    if q is not None:
                        ref, off = j, q
                        break
            for l in range(b.l0, b.l1 + 1):
                fl = plan.floor(l)
                if info.party > fl.y + 1.0:
                    continue
                pat = select(s["win"], info, _mid(plan.edges[i]), l, top)
                if pat["kind"] == "blank":
                    continue
                over = plan.height + s.get("parapet", 0.9) - fl.y if l == top else None
                sill, head = vertical(pat, fl.ceiling - fl.y, over)
                iv = layout(pat, plan.edge_info[ref].length)
                if ref != i:
                    m = 0.02 if pat["kind"] == "curtain" else 0.25
                    iv = [(x0 - off, x1 - off) for x0, x1 in iv if x0 - off > m and x1 - off < info.length - m]
                    if not iv:
                        iv = layout(pat, info.length)
                ds = doors.get((l, i), [])
                sill, head = up(fl.y + sill) - fl.y, down(fl.y + head) - fl.y
                lost = []
                for x0, x1 in iv:
                    if any(d.x0 < x1 + 0.12 and d.x1 > x0 - 0.12 for d in ds):
                        lost.append((x0, x1))
                        continue
                    plan.openings.append(Opening(l, i, round(x0, 4), round(x1, 4), sill, head, "window", group=pat["kind"]))
                if pat["kind"] in ("curtain", "ribbon"):            # glass beside the doors instead of a gap
                    for x0, x1 in _merge(lost, 0.2):
                        free = [x0] + [v for d in sorted(ds, key=lambda d: d.x0) if d.x1 > x0 and d.x0 < x1 for v in (d.x0 - MULLION, d.x1 + MULLION)] + [x1]
                        for u, v in zip(free[::2], free[1::2]):
                            if v - u > 0.22:
                                plan.openings.append(Opening(l, i, round(u, 4), round(v, 4), sill, head, "window", group=pat["kind"]))
                for d in ds:
                    if (pat["kind"] in ("strip", "curtain") and head - d.head > 0.5) or (d.transom and pat["kind"] == "punched"):
                        h = d.head + 0.12 + d.transom if d.transom else head
                        h = min(h, head) if pat["kind"] != "punched" else h
                        plan.openings.append(Opening(l, i, d.x0, d.x1, d.head + 0.12, h, "window", group="transom"))


# -------- cores

def _need(area, tower):
    if tower:
        return 2 if area > 420 else 1
    return 1 if area < 330 else 2 if area < 3000 else 3 if area < 5200 else 4


def _stair_depth(ftf):
    return STAIR_D + max(0.0, math.ceil((ftf - 4.25) / 0.6)) * 0.5


def _edge_candidates(area, w, d, step=0.5):
    """Rects of w x d with their back on a wall of `area` (Polygon), entered from inside."""
    for poly in polygons(area):
        for ring in [poly.exterior, *poly.interiors]:
            c = list(ring.coords)
            for (ax, az), (bx, bz) in zip(c, c[1:]):
                ln = math.hypot(bx - ax, bz - az)
                if ln < w + 0.05:
                    continue
                dx, dz = (bx - ax) / ln, (bz - az) / ln
                n = (-dz, dx)                                   # outward because rings are clockwise in x, z
                ts = np.arange(w / 2, ln - w / 2 + 1e-6, step)
                ts = np.append(ts, ln - w / 2)
                for t in ts:
                    cx, cz = ax + dx * t - n[0] * d / 2, az + dz * t - n[1] * d / 2
                    yield cx, cz, math.atan2(n[0], -n[1]), (t - w / 2, ln - t - w / 2)


def _grid_candidates(area, w, d, theta, step=2.0):
    x0, z0, x1, z1 = area.bounds
    c, s = math.cos(theta), math.sin(theta)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    r = math.hypot(x1 - x0, z1 - z0) / 2
    for u in np.arange(-r, r, step):
        for v in np.arange(-r, r, step):
            for k in range(4):
                yield cx + u * c - v * s, cz + u * s + v * c, theta + k * math.pi / 2, None


def _main_angle(poly):
    """Dominant wall direction."""
    best = {}
    for p in polygons(poly):
        c = list(p.exterior.coords)
        for (ax, az), (bx, bz) in zip(c, c[1:]):
            ln = math.hypot(bx - ax, bz - az)
            a = round(math.degrees(math.atan2(bz - az, bx - ax)) % 90 / 2) * 2 % 90
            best[a] = best.get(a, 0) + ln
    a = max(best, key=best.get)
    s = t = 0.0
    for p in polygons(poly):
        c = list(p.exterior.coords)
        for (ax, az), (bx, bz) in zip(c, c[1:]):
            ln = math.hypot(bx - ax, bz - az)
            q = math.degrees(math.atan2(bz - az, bx - ax)) % 90
            q = (q - a + 45) % 90 - 45
            if abs(q) < 3:
                s, t = s + q * ln, t + ln
    return math.radians(a + (s / t if t else 0))


def _cores(plan, s):
    if not plan.enterable:
        return
    fixed = s.get("cores")
    top = plan.bands[-1].l1
    keep = []                                                   # zones that stay free: door swings and lobbies
    for e in plan.entrances:
        a, d, n, _ = plan.edge_frame(e["edge"])
        x0, x1, q = e["x0"] - 0.6, e["x1"] + 0.6, plan.wall + (5.0 if e["main"] else 3.5)
        keep.append(Polygon([(a[0] + d[0] * x - n[0] * y, a[1] + d[1] * x - n[1] * y) for x, y in ((x0, 0), (x1, 0), (x1, q), (x0, q))]))
    for l in s.get("links", []):
        keep.append(Point(l[0], l[1]).buffer(3.2))
    keep = unary_union(keep) if keep else Polygon()
    if fixed:
        for c in fixed:
            lv = list(range(c.get("from", 1), c.get("to", top) + 1))
            plan.cores.append(Core(c["kind"], tuple(c["rect"]), c["yaw"], lv))
    elif s.get("auto_cores", True):
        _auto_cores(plan, s, keep)


def _roof_exits(plan, s):
    """Lets one or two stairs per roof climb out, away from the main front, and adds doors from storeys on to lower roofs."""
    front, pins, only = None, s.get("terrace", ()), s.get("roof_exits")       # terrace: places of doors to roof terraces; roof_exits: storey numbers of the roofs that get a way out here
    if plan.entrances:
        a, d, n, _ = plan.edge_frame(plan.entrances[0]["edge"])
        front = (a, n)
    for d in plan.decks:
        if only is not None and d.level not in only:
            continue
        g = d.polygon.buffer(-0.05)
        have = sum(c.roof and c.floors[-1] == d.level and g.contains(Point(c.rect[:2])) for c in plan.cores)
        cs = [c for c in plan.cores if c.kind == "stair" and not c.roof and c.floors[-1] == d.level - 1 and g.contains(c.polygon(0.1))]
        if front:
            cs.sort(key=lambda c: (c.rect[0] - front[0][0]) * front[1][0] + (c.rect[1] - front[0][1]) * front[1][1])
        for c in cs[:max(0, (2 if d.polygon.area > 2500 else 1) - have)]:
            c.floors.append(d.level)
            c.roof = True
        if cs or have or d.polygon.area < 30:
            continue
        # No stair ends here: look for a wall of the storey at this height that faces the roof.
        fl = plan.floor(d.level)
        if fl is None or not fl.enterable or abs(fl.y - d.y) > 0.4:
            continue
        best = None
        for i in plan.bands[fl.band].edges:
            info = plan.edge_info[i]
            a, dd, n, ln = plan.edge_frame(i)
            if ln < 2.4:
                continue
            for t in np.arange(1.2, ln - 1.19, 0.6):
                q = (a[0] + dd[0] * t, a[1] + dd[1] * t)
                pad = Polygon([(q[0] + dd[0] * u + n[0] * v, q[1] + dd[1] * u + n[1] * v) for u, v in ((-0.9, 0.3), (0.9, 0.3), (0.9, 1.9), (-0.9, 1.9))])
                if not d.polygon.contains(pad):
                    continue
                inside = Polygon([(q[0] + dd[0] * u - n[0] * v, q[1] + dd[1] * u - n[1] * v) for u, v in ((-0.9, 0.4), (0.9, 0.4), (0.9, 2.2), (-0.9, 2.2))])
                if any(d.level in c.floors and c.polygon(SHAFT).intersects(inside) for c in plan.cores):
                    continue
                k = min((math.hypot(q[0] - x, q[1] - z) for x, z in pins), default=9.0)
                if k > 1.0:
                    k = 10 + abs(t - ln / 2) / ln
                if best is None or k < best[0]:
                    best = (k, i, t)
        if best is None:
            continue
        k, i, t = best
        # Take the place of the closest window so that the rhythm stays.
        ws = [] if k < 1.0 else [o for o in plan.openings if o.edge == i and o.floor == d.level and o.kind == "window"]
        if ws:
            o = min(ws, key=lambda o: abs((o.x0 + o.x1) / 2 - t))
            t = min(max((o.x0 + o.x1) / 2, 0.8), plan.edge_info[i].length - 0.8)
        plan.openings = [o for o in plan.openings if not (o.edge == i and o.floor == d.level and o.x0 < t + 0.7 and o.x1 > t - 0.7)]
        plan.openings.append(Opening(d.level, i, t - 0.55, t + 0.55, 0.0, 2.25, "door", group="roof"))
        a, dd, n, _ = plan.edge_frame(i)
        m = plan.wall / 2
        plan.doors.append(Door(d.level, i, t, 1.1, 2.25, "single", "door_metal", (a[0] + dd[0] * t - n[0] * m, fl.y, a[1] + dd[1] * t - n[1] * m),
                               math.atan2(-n[0], n[1]), False, -1))


def _trim_cores(plan):
    """Stairs and lifts that do not lead on to a roof end at the last storey that is open."""
    for c in plan.cores:
        while not c.roof and len(c.floors) > 1 and not plan.floor(c.floors[-1]).enterable:
            c.floors.pop()


def _auto_cores(plan, s, keep):
    theta = _main_angle(plan.footprint)
    top = plan.bands[-1].l1
    walls = {}                                                  # window intervals per edge
    for o in plan.openings:
        if o.kind != "link":
            walls.setdefault(o.edge, []).append((o.x0, o.x1, o.kind, o.floor))
    ftf = max((b.y - a.y for a, b in zip(plan.floors, plan.floors[1:])), default=4.0)
    depth = _stair_depth(ftf)
    done = []

    def clear(rect_poly, front, lv, others):
        if rect_poly.intersects(keep):
            return False
        return not any(rect_poly.intersects(o.polygon(SHAFT * 2 + 0.05)) or front.intersects(o.polygon(SHAFT)) or rect_poly.intersects(o.front(1.6)) for o in others)

    def window_cost(core, lv):
        """Number of window columns behind the shaft, or None when a side wall would land on glass."""
        cx, cz, w, d = core.rect
        f = (math.sin(core.yaw), -math.cos(core.yaw))
        back = (cx + f[0] * (d / 2 + plan.wall), cz + f[1] * (d / 2 + plan.wall))
        n = 0
        for i, e in enumerate(plan.edges):
            b = plan.bands[plan.edge_info[i].band]
            if b.l1 < lv[0] or b.l0 > lv[-1] or i not in walls:
                continue
            a, dd, nn, ln = plan.edge_frame(i)
            if nn[0] * f[0] + nn[1] * f[1] < 0.97:
                # A side wall of the shaft runs along this wall: any window there is lost.
                if abs(nn[0] * f[0] + nn[1] * f[1]) < 0.2:
                    r = (math.cos(core.yaw), math.sin(core.yaw))
                    sg = 1 if nn[0] * r[0] + nn[1] * r[1] > 0 else -1
                    q = (cx + r[0] * sg * (w / 2 + plan.wall), cz + r[1] * sg * (w / 2 + plan.wall))
                    if abs((q[0] - a[0]) * nn[0] + (q[1] - a[1]) * nn[1]) < 0.12:
                        t = (q[0] - a[0]) * dd[0] + (q[1] - a[1]) * dd[1]
                        if any(x0 < t + d / 2 + 0.1 and x1 > t - d / 2 - 0.1 for x0, x1, _, _ in walls[i]):
                            n += 1.5
                continue
            if abs((back[0] - a[0]) * nn[0] + (back[1] - a[1]) * nn[1]) > 0.12:
                continue
            t = (back[0] - a[0]) * dd[0] + (back[1] - a[1]) * dd[1]
            lo, hi = t - w / 2, t + w / 2
            if hi < 0 or lo > ln:
                continue
            for x0, x1, kind, fl in walls[i]:
                if x0 < hi + SHAFT and x1 > lo - SHAFT:
                    if kind == "door":
                        return None
                    if x0 < lo + 0.05 or x1 > hi - 0.05:
                        return None
                    n += 1.0 / max(1, len(lv))
        return n

    def place(comp, lv, want, near=None):
        area = comp.buffer(-plan.wall, join_style="mitre", mitre_limit=4)
        for l in lv:
            area = area.intersection(plan.floor(l).outline.buffer(0.001))
        area = area.simplify(0.02)
        area = unary_union([orient(p, -1.0) for p in polygons(area)])
        if area.is_empty:
            return
        others = [c for c in plan.cores if set(c.floors) & set(lv)]
        have = [c for c in others if c.kind == "stair" and comp.contains(Point(c.rect[:2]))]
        prep = shapely.prepared.prep(area.buffer(0.02))
        while len(have) < want:
            best = None
            pool = []
            for w in (3.0, 3.2, 3.4, 3.6, 3.8, 4.0):
                for cx, cz, yaw, gaps in _edge_candidates(area, w, depth):
                    pool.append((cx, cz, yaw, gaps, w))
            deep = area.buffer(-9.5)
            if not deep.is_empty:
                pool += [(*q, 3.0) for q in _grid_candidates(area, 3.0, depth, theta)]
            for cx, cz, yaw, gaps, w in pool:
                c = Core("stair", (cx, cz, w, depth), yaw, list(lv))
                p = c.polygon()
                if not prep.contains(p):
                    continue
                fr = c.front(1.9)
                if not prep.contains(fr) or not clear(p.buffer(SHAFT, join_style="mitre"), fr, lv, others):
                    continue
                score = -(w - 3.0) * 0.8
                if gaps is None:
                    dist = area.boundary.distance(p)
                    if dist < 2.6:
                        continue
                    score -= 3.0
                else:
                    wc = window_cost(c, lv)
                    if wc is None:
                        continue
                    score -= wc * 1.6
                    for q in gaps:                              # flush with the end wall or room for a real room
                        if 0.35 < q < 2.6:
                            score -= 2.5
                        if q < 0.35:
                            score += 0.8
                dists = [math.hypot(cx - o.rect[0], cz - o.rect[1]) for o in have]
                if dists:
                    m = min(dists)
                    if m < 9:
                        continue
                    score += min(m, 45) * 0.22
                elif near is not None:
                    q = math.hypot(cx - near[0], cz - near[1])
                    score -= abs(q - 11) * 0.12
                if best is None or score > best[0]:
                    best = (score, c)
            if best is None:
                break
            c = best[1]
            plan.cores.append(c)
            others.append(c)
            have.append(c)

    main = plan.entrances[0] if plan.entrances else None
    at = None
    if main:
        a, d, n, _ = plan.edge_frame(main["edge"])
        t = (main["x0"] + main["x1"]) / 2
        at = (a[0] + d[0] * t, a[1] + d[1] * t)
    for b in reversed(plan.bands):
        for comp in polygons(b.polygon):
            lv = list(range(1, b.l1 + 1))
            tower = b.l1 >= 9
            want = s.get("stairs") or _need(comp.area, tower)
            if comp.area > 90:
                place(comp, lv, want, at)
    # Elevators: beside the stair closest to the main door, fronts in line.
    if top >= 3 or s.get("lifts"):
        stairs = [c for c in plan.cores if c.kind == "stair"]
        full = [c for c in stairs if max(c.floors) >= top] or stairs
        n = s.get("lifts", 4 if top >= 14 else 3 if top >= 9 else 2 if plan.footprint.area > 900 else 1)
        lifted = []
        towers = polygons(plan.bands[-1].polygon) if len(plan.bands) > 1 else [plan.footprint]
        groups = [[c for c in full if t.contains(Point(c.rect[:2]))] for t in towers]
        for g in groups:
            g = sorted(g, key=lambda c: math.hypot(c.rect[0] - at[0], c.rect[1] - at[1]) if at else 0)
            placed = 0
            for st in g:
                for side in (1, -1):
                    if placed:
                        break
                    cx, cz, w, d = st.rect
                    r = (math.cos(st.yaw), math.sin(st.yaw))
                    f = (math.sin(st.yaw), -math.cos(st.yaw))
                    k = 0
                    row = []
                    for k in range(n):
                        u = side * (w / 2 + SHAFT + LIFT_W / 2 + k * (LIFT_W + SHAFT))
                        v = -d / 2 + LIFT_D / 2
                        c = Core("elevator", (cx + r[0] * u + f[0] * v, cz + r[1] * u + f[1] * v, LIFT_W, LIFT_D), st.yaw, [l for l in st.floors if l <= top])
                        ok = all(plan.floor(l).outline.contains(c.polygon(SHAFT)) and plan.floor(l).outline.contains(c.front(1.8)) for l in c.floors)
                        if not ok or c.polygon(SHAFT).intersects(keep) or any(c.polygon(0.1).intersects(o.polygon(SHAFT * 0.4)) or c.polygon().intersects(o.front(1.5)) or c.front(1.5).intersects(o.polygon()) for o in plan.cores):
                            break
                        row.append(c)
                    if len(row) >= max(1, n - 1) or (row and n <= 2):
                        plan.cores += row
                        placed = len(row)
            lifted.append(placed)


def _resolve(plan, s):
    """Last word on conflicts between shafts and windows."""
    out = []
    for o in plan.openings:
        if o.kind != "window":
            out.append(o)
            continue
        l, r, n = plan.opening_points(o)
        w = plan.wall
        a = LineString([(l[0] + n[0] * (w + 0.12), l[1] + n[1] * (w + 0.12)), (r[0] + n[0] * (w + 0.12), r[1] + n[1] * (w + 0.12))])
        drop = False
        for c in plan.cores:
            if o.floor not in c.floors:
                continue
            if c.polygon(SHAFT).intersects(a):
                if c.kind == "stair" and c.polygon().buffer(0.02).contains(a):
                    o.stair = True
                else:
                    drop = True
                break
        if not drop:
            out.append(o)
    plan.openings = sorted(out, key=lambda o: (o.floor, o.edge, o.x0))


STEP_H, STEP_D = 0.16, 0.32


def _aprons(plan, s):
    plan.aprons += [orient(a, -1.0) for a in s.get("aprons", [])]
    _door_aprons(plan, s)


def _door_aprons(plan, s):
    """Ground covered by landings and steps outside the doors."""
    for e in plan.entrances:
        opt = e["opt"]
        a, d, n, ln = plan.edge_frame(e["edge"])
        rise = e["y"] - plan.ground
        side = opt.get("side", 0.8 if rise > 0.35 else 0.5)
        x0, x1 = e["x0"] - side, e["x1"] + side
        landing = opt.get("landing", 2.0 if rise > 0.35 else 1.2)
        steps = 0 if rise <= 0.22 else max(1, round(rise / STEP_H))
        run = (steps - 1) * STEP_D if steps > 1 else 0
        e.update(sx0=x0, sx1=x1, landing=landing, steps=steps, run=run, rise=rise)
        q = landing + run + 0.4
        plan.aprons.append(Polygon([(a[0] + d[0] * x + n[0] * y, a[1] + d[1] * x + n[1] * y) for x, y in ((x0 - 0.4, 0), (x1 + 0.4, 0), (x1 + 0.4, q), (x0 - 0.4, q))]))


def _spines(plan):
    """Suggested corridor centre lines: the long axis of every wing of the ground floor."""
    if not plan.enterable:
        return []
    th = _main_angle(plan.footprint)
    c = plan.footprint.centroid
    g = affinity.rotate(plan.floors[0].outline, -math.degrees(th), origin=(c.x, c.y))
    out = []
    rest = g
    for _ in range(4):
        r = _max_rect(rest)
        if r is None:
            break
        x0, z0, x1, z1 = r
        w, h = x1 - x0, z1 - z0
        if w * h < 60 or min(w, h) < 5:
            break
        ln = LineString([(x0 + 1, (z0 + z1) / 2), (x1 - 1, (z0 + z1) / 2)]) if w >= h else LineString([((x0 + x1) / 2, z0 + 1), ((x0 + x1) / 2, z1 - 1)])
        out.append(affinity.rotate(ln, math.degrees(th), origin=(c.x, c.y)))
        rest = rest.difference(box(x0 - 0.3, z0 - 0.3, x1 + 0.3, z1 + 0.3))
        if rest.area < 60:
            break
    return out


def _max_rect(g, cell=1.0):
    """Largest axis-aligned rectangle inside a polygon, on a grid."""
    if g.is_empty:
        return None
    x0, z0, x1, z1 = g.bounds
    xs, zs = np.arange(x0 + cell / 2, x1, cell), np.arange(z0 + cell / 2, z1, cell)
    if len(xs) < 2 or len(zs) < 2:
        return None
    X, Z = np.meshgrid(xs, zs)
    m = shapely.contains_xy(g, X, Z)
    h = np.zeros(len(xs), int)
    best = (0, None)
    for r in range(len(zs)):
        h = np.where(m[r], h + 1, 0)
        st = []
        for i in range(len(xs) + 1):
            v = h[i] if i < len(xs) else 0
            j = i
            while st and st[-1][1] >= v:
                j, q = st.pop()
                a = q * (i - j)
                if a > best[0]:
                    best = (a, (xs[j] - cell / 2, zs[r] + cell / 2 - q * cell, xs[i - 1] + cell / 2, zs[r] + cell / 2))
            st.append((j, v))
    return best[1]


# ---------------------------------------------------------------- shape helpers for the table

def part(ref):
    """Mass whose outline is an OSM building part."""
    def f(rest):
        g = osm_buildings()[ref][1]
        return rest.intersection(clean(largest(g)).buffer(0.15, join_style="mitre"))
    return f


def cut(x0, z0, x1, z1, at):
    """Piece of the outline on the side of `at` when it is cut by the line through two points."""
    def f(rest):
        d = np.array([x1 - x0, z1 - z0], float)
        d /= np.linalg.norm(d)
        a, b = np.array([x0, z0]) - d * 400, np.array([x0, z0]) + d * 400
        ps = [p for p in split(largest(rest), LineString([a, b])).geoms]
        p = min(ps, key=lambda p: p.distance(Point(at)))
        side = (at[0] - x0) * -d[1] + (at[1] - z0) * d[0]
        same = [q for q in ps if ((q.representative_point().x - x0) * -d[1] + (q.representative_point().y - z0) * d[0]) * side > 0]
        return unary_union(same) if same else p
    return f


def within(*pts):
    """Piece of the outline inside a hand-drawn polygon."""
    def f(rest):
        return rest.intersection(Polygon(pts))
    return f


def without(*polys):
    """The outline without some hand-drawn polygons."""
    def f(rest):
        for q in polys:
            rest = rest.difference(q if hasattr(q, "area") else Polygon(q))
        return rest
    return f


def lane(p0, p1, w):
    """Strip of width w along a line: a passage through a building."""
    return LineString([p0, p1]).buffer(w / 2, cap_style="flat")


class Local:
    """Rectangular frame on the ground: s runs along a front, t into the building. az: compass direction that the front faces."""

    def __init__(self, x, z, az):
        a = math.radians(az)
        self.o, self.t = (x, z), (-math.sin(a), math.cos(a))        # into the building
        self.s = (-self.t[1], self.t[0])                            # to the right for somebody outside who faces the front

    def __call__(self, s, t):
        return (self.o[0] + self.s[0] * s + self.t[0] * t, self.o[1] + self.s[1] * s + self.t[1] * t)

    def poly(self, pts):
        return orient(Polygon([self(*p) for p in pts]), -1.0)

    def rect(self, s0, t0, s1, t1):
        return self.poly([(s0, t0), (s1, t0), (s1, t1), (s0, t1)])

    def inv(self, x, z):
        dx, dz = x - self.o[0], z - self.o[1]
        return dx * self.s[0] + dz * self.s[1], dx * self.t[0] + dz * self.t[1]


def inset(d, keep=None):
    """The outline moved inwards, for set-back upper storeys."""
    def f(rest):
        return rest.buffer(-d, join_style="mitre")
    return f


def others():
    return lambda rest: rest


def facing(poly, az):
    """The parts of an outline whose walls look between two compass directions, as lines (clockwise seen from above)."""
    c = list(orient(largest(poly), -1.0).exterior.coords)
    runs = []
    for (ax, az_), (bx, bz) in zip(c, c[1:]):
        a = (math.degrees(math.atan2(-(bz - az_), -(bx - ax))) - az[0]) % 360
        if a > (az[1] - az[0]) % 360:
            continue
        if runs and runs[-1][-1] == (ax, az_):
            runs[-1].append((bx, bz))
        else:
            runs.append([(ax, az_), (bx, bz)])
    if len(runs) > 1 and runs[0][0] == runs[-1][-1]:
        runs[0] = runs.pop()[:-1] + runs[0]
    return [LineString(r) for r in runs]


# ---------------------------------------------------------------- public entry points

_cache = None
_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "__pycache__", "plans.pkl")


def load_research():
    """{id: entry} from docs/research/buildings_*.json as far as they exist."""
    out = {}
    for n in ("north", "south"):
        p = os.path.join(ROOT, f"docs/research/buildings_{n}.json")
        if not os.path.exists(p):
            continue
        try:
            d = json.load(open(p))
        except ValueError:
            continue
        items = d if isinstance(d, list) else d.get("buildings", d)
        if isinstance(items, dict):
            items = [dict(v, id=k) if isinstance(v, dict) and "id" not in v else v for k, v in items.items()]
        for b in items:
            if isinstance(b, dict):
                key = b.get("id") or snake(b.get("name", ""))
                out[key] = b
    return out


def snake(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def plan_all(only=None):
    """Plans of every campus building, keyed by id."""
    global _cache
    if _cache is not None and only is None:
        return _cache
    key = _fingerprint()
    if only is None and os.path.exists(_CACHE):
        try:
            k, plans = pickle.load(open(_CACHE, "rb"))
            if k == key:
                _cache = plans
                return plans
        except Exception:
            pass
    import campus_table
    table = campus_table.table()
    res = load_research()
    outlines = {}
    src = osm_buildings()
    for s in table:
        ids = s["osm"] if isinstance(s["osm"], (list, tuple)) else [s["osm"]]
        raw = unary_union([src[i][1].buffer(0.05, join_style="mitre") for i in ids]).buffer(-0.05, join_style="mitre")
        outlines[s["id"]] = (s["shape"](largest(raw)) if "shape" in s else largest(raw), s["roof"], s["id"])
    plans = {}
    for s in table:
        if only and s["id"] not in only:
            continue
        r = campus_table.match_research(s, res)
        if r:
            s = campus_table.merge_research(s, r)
        me = outlines[s["id"]][0]
        nb = [o for k, o in outlines.items() if k != s["id"] and o[0].distance(me) < 1.0]
        plans[s["id"]] = make_plan(s, neighbours=nb)
    link_neighbours(plans)
    if not only or "matthews_arena" in only:
        import matthews_plan
        plans["matthews_arena"] = matthews_plan.plan()                  # outline, doors and aprons only; matthews.py models all of it
    if only is None:
        _cache = plans
        for p in plans.values():
            p.spec = {k: v for k, v in p.spec.items() if k not in ("masses", "shape")}      # functions cannot be pickled
        os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
        tmp = f"{_CACHE}.{os.getpid()}"
        with open(tmp, "wb") as f:
            pickle.dump((key, plans), f, protocol=5)
        os.replace(tmp, _CACHE)
    return plans


def _fingerprint():
    """Changes when anything that plans depend on changes."""
    h = hashlib.sha1()
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ("plan.py", "campus_table.py", "matthews_plan.py", "interior_cores.py", "garages.py", "wvf_plan.py", "geo.py", "../../Data/plans/west_village_f.json", "../../Data/osm/campus_raw.json", "../../Data/gis/heights.json",
              "../../docs/research/buildings_north.json", "../../docs/research/buildings_south.json"):
        p = os.path.join(here, f)
        if os.path.exists(p):
            st = os.stat(p)
            h.update(f"{f} {st.st_size} {st.st_mtime_ns};".encode())
    return h.hexdigest()


def link_neighbours(plans):
    """Opens passages between enterable buildings that share a wall and have matching storeys."""
    items = [p for p in plans.values() if p.enterable and p.id not in garages.SPEC]
    for i, p in enumerate(items):
        for q in items[i + 1:]:
            if p.footprint.distance(q.footprint) > 0.8:
                continue
            if q.id in p.spec.get("nolink", ()) or p.id in q.spec.get("nolink", ()):
                continue
            _link(p, q)


def _link(p, q):
    best = None
    for i in p.bands[0].edges:
        a, d, n, ln = p.edge_frame(i)
        for j in q.bands[0].edges:
            c, e, m, lm = q.edge_frame(j)
            if d[0] * e[0] + d[1] * e[1] > -0.985:
                continue
            gap = (c[0] - a[0]) * n[0] + (c[1] - a[1]) * n[1]
            if not -0.7 < gap < 0.9:
                continue
            # overlap measured along edge i
            t0 = (c[0] - a[0]) * d[0] + (c[1] - a[1]) * d[1]
            t1 = t0 + (e[0] * d[0] + e[1] * d[1]) * lm
            lo, hi = max(0, min(t0, t1)), min(ln, max(t0, t1))
            if hi - lo > 4.2 and (best is None or hi - lo > best[0]):
                best = (hi - lo, i, j, lo, hi, t0)
    if best is None:
        return
    _, i, j, lo, hi, t0 = best
    w = 2.4
    # Try positions from the middle outwards until no shaft is in the way on either side.
    a, d, n, _ = p.edge_frame(i)
    c, e, m, _ = q.edge_frame(j)
    for l in range(1, min(p.floors[-1].level, q.floors[-1].level) + 1):
        fp, fq = p.floor(l), q.floor(l)
        if abs(fp.y - fq.y) > 0.25 or not (fp.enterable and fq.enterable):
            if l == 1:
                continue
            break
        mid = (lo + hi) / 2
        ok = None
        for off in sorted(np.arange(-(hi - lo) / 2 + 1.7, (hi - lo) / 2 - 1.69, 0.5), key=abs):
            t = mid + off
            x, z = a[0] + d[0] * t, a[1] + d[1] * t
            zone = Point(x, z).buffer(2.6)
            if any(l in k.floors and k.polygon(SHAFT).intersects(zone) for k in p.cores + q.cores):
                continue
            ok = (t, x, z)
            break
        if ok is None:
            continue
        t, x, z = ok
        u = (x - c[0]) * e[0] + (z - c[1]) * e[1]
        h = min(2.6, fp.ceiling - fp.y - 0.2, fq.ceiling - fq.y - 0.2)
        for pl, ed, t_ in ((p, i, t), (q, j, u)):
            pl.openings = [o for o in pl.openings if not (o.floor == l and o.edge == ed and o.x0 < t_ + w / 2 + 0.2 and o.x1 > t_ - w / 2 - 0.2)]
            pl.openings.append(Opening(l, ed, t_ - w / 2, t_ + w / 2, 0.0, h, "link", group=(q.id if pl is p else p.id)))


# ---------------------------------------------------------------- debug drawing

def draw(plan, path, scale=None):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    x0, z0, x1, z1 = plan.footprint.buffer(6).bounds
    s = scale or min(14, 760 / max(x1 - x0, z1 - z0))
    w, h = int((x1 - x0) * s), int((z1 - z0) * s) + 20
    show = []
    for b in plan.bands:
        show.append(b.l0)
        if b.l1 > b.l0:
            show.append(b.l0 + 1)
    show = show[:8]
    cols = min(3, len(show))
    rows = -(-len(show) // cols)
    im = Image.new("RGB", (cols * w, rows * h + 22), "white")
    dr = ImageDraw.Draw(im)
    dr.text((4, 3), f"{plan.id}  {plan.name}  tier {plan.tier}  storeys {plan.floors[-1].level}  roof {plan.height:.1f} m  {plan.footprint.area:.0f} m2  "
                    f"windows {sum(o.kind == 'window' for o in plan.openings)}  doors {len(plan.doors)}", fill="black", font=font)
    for k, lv in enumerate(show):
        ox, oy = (k % cols) * w, (k // cols) * h + 40

        def P(x, z):
            return (ox + (x - x0) * s, oy + (z - z0) * s)

        def poly(g, **kw):
            for q in polygons(g):
                dr.polygon([P(*c) for c in q.exterior.coords], **kw)
                for r in q.interiors:
                    dr.polygon([P(*c) for c in r.coords], fill="white", outline=kw.get("outline"))
        f = plan.floor(lv)
        dr.text((ox + 4, oy - 17), f"level {lv}  y {f.y:.2f}  ceiling {f.ceiling:.2f}" + ("" if f.enterable else "  closed"), fill="black", font=font)
        poly(plan.footprint, fill="#f2f2f2", outline="#d0d0d0")
        poly(plan.bands[f.band].polygon, fill="#707070")
        poly(f.outline, fill="#fff8e8")
        for ap in plan.aprons if lv == 1 else []:
            poly(ap, fill="#d8e0c8")
        for sp in plan.spines if lv <= 2 else []:
            dr.line([P(*c) for c in sp.coords], fill="#e0c080", width=2)
        for c in plan.cores:
            if lv in c.floors:
                poly(c.polygon(), fill="#90c890" if c.kind == "stair" else "#e8d060", outline="black")
                cx, cz, cw, cd = c.rect
                fx, fz = math.sin(c.yaw), -math.cos(c.yaw)
                dr.line([P(cx - fx * cd / 2, cz - fz * cd / 2), P(cx, cz)], fill="black", width=2)
        for o in sorted(plan.openings, key=lambda o: o.kind != "window"):
            if o.floor != lv:
                continue
            l, r, n = plan.opening_points(o)
            col = {"window": "#2090ff", "door": "#ff2020", "link": "#d000d0"}[o.kind]
            if o.stair:
                col = "#00b0a0"
            wl = plan.wall
            dr.polygon([P(*l), P(*r), P(r[0] + n[0] * wl, r[1] + n[1] * wl), P(l[0] + n[0] * wl, l[1] + n[1] * wl)], fill=col)
        if k == 0:
            for i in plan.bands[0].edges:
                m = _mid(plan.edges[i])
                if plan.edge_info[i].length > 4:
                    nn = plan.edge_info[i].normal
                    dr.text(P(m[0] + nn[0] * 2.2, m[1] + nn[1] * 2.2), f"{i}", fill="#905020", font=font, anchor="mm")
    im.save(path)


def main():
    a = sys.argv[1:]
    out = None
    if "--debug" in a:
        k = a.index("--debug")
        out = a[k + 1]
        del a[k:k + 2]
    plans = plan_all()
    for p in plans.values():
        if a and p.id not in a:
            continue
        st = sum(c.kind == "stair" for c in p.cores)
        print(f"{p.id:32s} t{p.tier} {'E' if p.enterable else '-'} L{p.floors[-1].level:<2d} g{p.floors[0].y:4.2f} roof {p.height:5.1f} "
              f"area {p.footprint.area:6.0f} edges {len(p.edges):4d} win {sum(o.kind == 'window' for o in p.openings):5d} doors {len(p.doors):2d} "
              f"links {sum(o.kind == 'link' for o in p.openings):2d} stairs {st} lifts {len(p.cores) - st} roofexit {sum(c.roof for c in p.cores)} ftf "
              + " ".join(f"{b.y - q.y:.2f}" for q, b in list(zip(p.floors, p.floors[1:]))[:3]))
        if out:
            os.makedirs(out, exist_ok=True)
            draw(p, os.path.join(out, p.id + ".png"))


if __name__ == "__main__":
    import plan                    # the pickled cache must refer to plan.BuildingPlan, not to __main__.BuildingPlan
    plan.main()
