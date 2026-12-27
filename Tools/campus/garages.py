"""The four parking garages: where cars drive in, how the ramp runs, where stairs and lifts stand and how the stalls are laid out.

Coordinates are the building's plan axes in metres, as in all interiors (interior_cores.frame_of). plan.py takes the driveways, the openings
between the piers and the hole in the roof from here, interior_garage.py builds the decks, shell.py the outside and the parking on the roof.

Known: outlines and heights, the driveways that end at Renaissance Park Garage, Columbus Garage and West Village Garage, the public way from
Columbus Avenue through Columbus Garage to the footbridge over the railway, the bicycle rooms (all OpenStreetMap), and ten levels in
Renaissance Park. How ramps, stairs and stalls are arranged inside is our own.
"""
import math
from types import SimpleNamespace

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

STALL = 2.6                                     # width of a stall
LINE = 0.10
BAY = 3                                         # stalls between two columns
SLAB = 0.30
COLUMN = 0.55
RAMP_WALL = 0.2
GOING = 0.31                                    # tread of the stairs outside

# gates: driveways on level 1. ways: other openings without a door. ramp: x0, z0, x1, z1 with its walls and the direction in which it climbs.
# rows: (axis along which the stalls follow each other, line at their back, side to which they open or 0 for both, from, to, depth).
# aisles: (from, to) in the direction of travel. grid: where the stall lines of an axis start. beams: (axis of the rows, x0, z0, x1, z1).
# bikes, islands: areas of level 1 without stalls. plaza: nobody parks on the roof. climbs: stairs outside that lead up to it.
SPEC = {
    "columbus_garage": dict(
        gates=[dict(at=(38.5, 49.7), w=7.0, h=2.75)],
        ways=[dict(at=(0.0, 27.4), w=2.3, h=2.15, level=2)],
        ramp=(17.6, 13.0, 24.4, 37.0, "n"),
        cores=[("stair", (0.5, 29.25, 3.9, 35.25), "n", None), ("stair", (79.9, 55.9, 82.9, 61.9), "s", None),
               ("elevator", (83.9, 55.9, 86.0, 58.1), "s", None), ("elevator", (86.2, 55.9, 88.3, 58.1), "s", None),
               ("stair", (4.9, 81.3, 7.9, 87.3), "n", None)],
        grid=dict(z=0.5, x=35.0),
        rows=[("z", 3.75, 1, 1.0, 20.0, 5.2), ("z", 4.55, 1, 36.5, 78.8, 5.2), ("z", 21.0, 0, 6.5, 80.5, 5.2), ("z", 37.95, -1, 6.5, 53.5, 5.2),
              ("x", 55.95, 1, 40.0, 78.5, 5.0), ("x", 71.65, 0, 36.0, 82.0, 5.0), ("x", 87.45, -1, 35.0, 86.5, 5.0)],
        aisles=[((12.4, 82.0), (12.4, 4.5)), ((29.5, 4.0), (29.5, 84.0)), ((34.0, 79.4), (86.0, 79.4)), ((86.0, 63.8), (34.0, 63.8))],
        beams=[("z", 3.0, 0.0, 38.4, 55.5), ("z", 3.0, 55.5, 32.6, 88.0), ("x", 34.4, 55.0, 90.0, 88.0)],
        bikes=(32.9, 34.5, 38.0, 44.7)),
    "renaissance_garage": dict(
        gates=[dict(at=(37.3, 39.6), w=4.3, h=2.35, way="in"), dict(at=(37.3, 48.1), w=4.3, h=2.35, way="out")],
        ramp=(15.6, 13.0, 22.4, 33.0, "n"),
        cores=[("stair", (15.9, 44.0, 18.9, 50.0), "n", None), ("elevator", (19.3, 44.0, 21.4, 46.2), "n", None), ("elevator", (21.6, 44.0, 23.7, 46.2), "n", None),
               ("stair", (26.5, 84.5, 29.5, 90.5), "n", None)],
        grid=dict(z=0.9, x=0.0),
        rows=[("z", 1.05, 1, 8.0, 77.0, 5.2), ("z", 19.0, 0, 6.5, 74.0, 5.2), ("z", 36.75, -1, 1.0, 77.5, 5.2)],
        aisles=[((10.0, 78.0), (10.0, 4.5)), ((27.9, 4.0), (27.9, 80.0))],
        beams=[("z", 0.0, 0.0, 37.6, 80.0)],
        bikes=(31.5, 26.0, 36.8, 35.0), islands=(30.0, 41.0, 37.2, 46.8)),
    "gainsborough_garage": dict(
        gates=[dict(at=(62.0, 0.2), w=7.0, h=3.2)],
        ramp=(28.0, 28.8, 57.0, 35.6, "w"),
        cores=[("stair", (36.0, 13.5, 39.0, 19.5), "n", None), ("stair", (64.5, 27.7, 67.5, 33.7), "s", None), ("stair", (36.4, 73.2, 39.4, 79.2), "n", None)],
        grid=dict(z=0.0, x=14.6),
        rows=[("x", 0.75, 1, 15.0, 81.0, 5.0), ("x", 16.44, 0, 21.5, 74.5, 5.0), ("x", 32.18, 0, 21.0, 70.0, 5.0), ("x", 47.92, 0, 15.5, 61.0, 5.0),
              ("x", 63.66, 0, 9.5, 51.5, 5.0), ("x", 79.2, -1, 7.0, 40.0, 5.0)],
        aisles=[((78.0, 8.6), (17.0, 8.6)), ((17.0, 24.3), (76.0, 24.3)), ((70.0, 40.05), (14.0, 40.05)), ((8.0, 55.8), (60.0, 55.8)), ((52.0, 71.55), (4.0, 71.55))],
        beams=[("x", 0.0, 0.0, 82.2, 80.0)]),
    "west_village_garage": dict(
        gates=[dict(at=(79.1, 12.2), w=6.2, h=2.6)], plaza=True,                      # its roof is the paved court between the halls, see outdoor_court.py
        climbs=[dict(at=(6.1, 1.1), w=2.8), dict(at=(77.2, 1.5), w=1.9)],
        cores=[("stair", (25.0, 22.2, 28.0, 28.2), "n", None)],
        grid=dict(z=0.0, x=1.0),
        rows=[("x", 2.15, 1, 3.0, 72.0, 5.0), ("x", 20.0, -1, 3.0, 72.0, 5.0)],
        aisles=[((76.0, 11.1), (3.0, 11.1))],
        beams=[("x", 0.0, 0.0, 79.4, 20.1)],
        rooms=[((0.0, 20.2, 14.0, 30.0), "mech", "Mechanical", "e.3"), ((14.0, 20.2, 24.3, 30.0), "storage", "Storage", "n.7"),
               ((28.7, 20.2, 41.0, 30.0), "storage", "Bicycle Room", "n.3"), ((41.0, 20.2, 52.0, 30.0), "office", "Parking Office", "n.5"),
               ((52.0, 20.2, 62.0, 30.0), "mech", "Electrical", "n.5"), ((62.0, 20.2, 71.6, 30.0), "storage", "Grounds Storage", "n.5")]),
}


def frame(plan):
    from interior_cores import frame_of
    return frame_of(plan)


# ---------------------------------------------------------------- for plan.py

def _wall(plan, p, level):
    """(edge, distance along it) of the outer wall closest to a world point."""
    best = None
    for i in next(b for b in plan.bands if b.l0 <= level <= b.l1).edges:
        a, d, n, ln = plan.edge_frame(i)
        t = min(max((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1], 0.0), ln)
        k = math.hypot(a[0] + d[0] * t - p[0], a[1] + d[1] * t - p[1])
        if best is None or k < best[0]:
            best = (k, i, t)
    return best[1:]


def openings(plan, Opening):
    """Driveways and open ways in the outer wall, with the paving in front of them. The windows, which come later, make room for them."""
    s, f = SPEC[plan.id], frame(plan)
    for g in s.get("gates", []) + s.get("ways", []):
        lv = g.get("level", 1)
        i, t = _wall(plan, f.world(g["at"]), lv)
        a, d, n, ln = plan.edge_frame(i)
        t = min(max(t, g["w"] / 2 + 0.4), ln - g["w"] / 2 - 0.4)
        x0, x1 = t - g["w"] / 2, t + g["w"] / 2
        plan.openings.append(Opening(lv, i, round(x0, 4), round(x1, 4), 0.0, g["h"], "link", group="gate" if lv == 1 else "way"))
        if lv == 1:
            at = lambda x, y: (a[0] + d[0] * x + n[0] * y, a[1] + d[1] * x + n[1] * y)
            plan.aprons.append(Polygon([at(x0 - 0.2, 0), at(x1 + 0.2, 0), at(x1 + 0.2, 1.3), at(x0 - 0.2, 1.3)]))
            plan.drives.append((plan.aprons[-1], np.array(at(t, 1.3)), np.array(n), g["w"]))
    for g in s.get("climbs", []):                                   # stairs outside, up to the court on the roof
        i, t = _wall(plan, f.world(g["at"]), plan.floors[-1].level)
        a, d, n, ln = plan.edge_frame(i)
        t = min(max(t, g["w"] / 2 + 0.3), ln - g["w"] / 2 - 0.3)
        at = lambda x, y: (a[0] + d[0] * x + n[0] * y, a[1] + d[1] * x + n[1] * y)
        k = math.ceil((plan.height - plan.ground) / 0.175)
        run, h = (k - 1) * GOING, g["w"] / 2
        plan.gaps.append((i, t - h, t + h))
        plan.aprons.append(Polygon([at(t - h - 0.2, run), at(t + h + 0.2, run), at(t + h + 0.2, run + 1.7), at(t - h - 0.2, run + 1.7)]))
        plan.climbs.append(dict(top=np.array(at(t, 0)), out=np.array(n), w=g["w"], n=k, run=run, apron=plan.aprons[-1]))


def piers(plan, Opening, bay=BAY * STALL, pier=0.55):
    """The openings of a deck run from pier to pier instead of from mullion to mullion, and stop beside stairs and lifts."""
    rows, out = {}, []
    for o in plan.openings:
        if o.kind == "window":
            rows.setdefault((o.floor, o.edge, o.sill, o.head), []).append((o.x0, o.x1))
        else:
            out.append(o)
    for (lv, e, sill, head), iv in rows.items():
        a, d, n, ln = plan.edge_frame(e)
        k = max(1, round((ln - 1.0) / bay))
        cut = [(0.5 + (ln - 1.0) * j / k - pier / 2, 0.5 + (ln - 1.0) * j / k + pier / 2) for j in range(1, k)]
        face = LineString([(a[0] + d[0] * x - n[0] * (plan.wall + 0.15), a[1] + d[1] * x - n[1] * (plan.wall + 0.15)) for x in (0.0, ln)])
        for c in plan.cores:
            if lv in c.floors:
                q = shapely.get_coordinates(face.intersection(c.polygon(0.45)))
                if len(q):
                    x = (q[:, 0] - a[0]) * d[0] + (q[:, 1] - a[1]) * d[1]
                    cut.append((float(x.min()), float(x.max())))
        rest = []
        for x0, x1 in sorted(iv):
            if rest and x0 - rest[-1][1] < 0.2:
                rest[-1][1] = max(rest[-1][1], x1)
            else:
                rest.append([x0, x1])
        for c0, c1 in cut:
            rest = [q for x0, x1 in rest for q in ([x0, min(x1, c0)], [max(x0, c1), x1]) if q[1] - q[0] > 0.8]
        out += [Opening(lv, e, round(x0, 4), round(x1, 4), sill, head, "window", group="deck") for x0, x1 in rest]
    plan.openings = out


def wells(plan):
    """Holes in the roof for the last run of the ramp: [(polygon in the world, storey number of the deck)]."""
    s = SPEC[plan.id]
    if not s.get("ramp"):
        return []
    x0, z0, x1, z1, _ = s["ramp"]
    h = RAMP_WALL / 2
    return [(frame(plan).world_geom(box(x0 + h, z0 + h, x1 - h, z1 - h)), plan.floors[-1].level + 1)]


# ---------------------------------------------------------------- the layout of a deck

def climb(ramp):
    """(foot, direction of climbing, length between the walls, half the clear width) of a run of the ramp."""
    x0, z0, x1, z1, way = ramp
    h, cx, cz = RAMP_WALL / 2, (x0 + x1) / 2, (z0 + z1) / 2
    foot = dict(n=(cx, z1 - h), s=(cx, z0 + h), w=(x1 - h, cz), e=(x0 + h, cz))[way]
    u = dict(n=(0.0, -1.0), s=(0.0, 1.0), w=(-1.0, 0.0), e=(1.0, 0.0))[way]
    L, W = (z1 - z0, x1 - x0) if way in "ns" else (x1 - x0, z1 - z0)
    return np.array(foot), np.array(u), L - 2 * h, W / 2 - h


def ramp_ends(ramp, deep=6.3):
    """What stays free at the lower and at the upper end of the ramp."""
    x0, z0, x1, z1, way = ramp
    n, s = box(x0, z0 - deep, x1, z0), box(x0, z1, x1, z1 + deep)
    w, e = box(x0 - deep, z0, x0, z1), box(x1, z0, x1 + deep, z1)
    return dict(n=(s, n), s=(n, s), w=(e, w), e=(w, e))[way]


def gates(plan):
    """Driveways: [(middle of the opening on the inside of the wall, direction inwards, width, height, "in", "out" or None)] in plan axes."""
    f, out = frame(plan), []
    for o in plan.openings:
        if o.group == "gate":
            l, r, n = plan.opening_points(o)
            m, n = (np.array(l) + np.array(r)) / 2, np.array(n)
            c = f.local(m + n * plan.wall)
            u = f.local(m + n * (plan.wall + 1.0)) - c
            g = min(SPEC[plan.id]["gates"], key=lambda g: math.dist(g["at"], c))
            out.append((c, u / np.hypot(*u), o.x1 - o.x0, o.head, g.get("way")))
    return out


def _front(core, deep, wide=0.0):
    (x0, z0, x1, z1), side = core[1], core[2]
    return dict(n=box(x0 - wide, z0 - deep, x1 + wide, z0), s=box(x0 - wide, z1, x1 + wide, z1 + deep), w=box(x0 - deep, z0 - wide, x0, z1 + wide),
                e=box(x1, z0 - wide, x1 + deep, z1 + wide))[side]


def _inside(plan, f, e, x0, x1, deep):
    """Area behind an opening of the outer wall."""
    a, d, n, _ = plan.edge_frame(e)
    return f.local_geom(Polygon([(a[0] + d[0] * x - n[0] * y, a[1] + d[1] * x - n[1] * y) for x, y in ((x0, 0), (x1, 0), (x1, deep), (x0, deep))]))


def _stripes(g, step=0.75, w=0.13):
    """A field with a border and diagonal stripes."""
    x0, z0, x1, z1 = g.bounds
    L = (x1 - x0) + (z1 - z0)
    bars = [LineString([(x0 + s, z0), (x0 + s - L, z0 + L)]).buffer(w / 2, cap_style="flat") for s in np.arange(step / 2, L, step)]
    return unary_union([g.difference(g.buffer(-LINE, join_style="mitre"))] + bars).intersection(g)


def _arrow(p, u, L=2.6):
    """Arrow on the ground at p, pointing along u."""
    u, p = np.array(u, float), np.array(p, float)
    r = np.array([-u[1], u[0]])
    q = lambda a, b: tuple(p + u * a + r * b)
    return Polygon([q(-L / 2, -0.09), q(L * 0.08, -0.09), q(L * 0.08, -0.34), q(L / 2, 0), q(L * 0.08, 0.34), q(L * 0.08, 0.09), q(-L / 2, 0.09)])


def layout(plan, level):
    """Everything that is painted or stands on a deck. level: a storey, or None for the parking on the roof."""
    s, f, top = SPEC[plan.id], frame(plan), plan.floors[-1].level
    roof = level is None
    if roof:
        d = max(plan.decks, key=lambda d: d.polygon.area)
        area = f.local_geom(d.polygon).buffer(-0.42, join_style="mitre")
    else:
        area = f.local_geom(plan.floor(level).outline)
    rooms = [box(*r[0]) for r in s.get("rooms", [])]
    ramp = box(*s["ramp"][:4]) if s.get("ramp") else Polygon()
    foot, head = ramp_ends(s["ramp"]) if s.get("ramp") else (Polygon(), Polygon())
    shafts = unary_union([box(*c[1]).buffer(0.2, join_style="mitre") for c in s["cores"]])
    fronts = [_front(c, 1.9, 0.25) for c in s["cores"]]
    ways = []                                                       # behind driveways and doors: (area, storey, driveway?)
    for o in plan.openings:
        if o.kind in ("link", "door"):
            gate = o.kind == "link" and o.group == "gate"
            ways.append((_inside(plan, f, o.edge, o.x0 - 0.4, o.x1 + 0.4, 7.5 if gate else 2.6), o.floor, gate))
    never = unary_union([ramp, foot, head, shafts, *fronts, *rooms, *[g for g, _, _ in ways]])        # no column stands here on any deck, so that they carry each other
    here = [ramp.buffer(0.35 if roof else 0.1, join_style="mitre"), shafts, *fronts]
    if roof:
        here = [ramp.buffer(0.35, join_style="mitre"), head] + [box(*c[1]).buffer(0.5, join_style="mitre") for c in s["cores"] if c[0] == "stair"] + fronts
    else:
        here += [foot, *rooms] + ([head] if level > 1 else []) + [g for g, lv, _ in ways if lv == level]
        if level == 1:
            here += [box(*s[k]) for k in ("bikes", "islands") if k in s]
    here = unary_union(here)
    floor = area.difference(unary_union([ramp, shafts, *rooms]))
    ok = shapely.prepared.prep(area.buffer(-0.03))
    out = SimpleNamespace(stalls=[], columns=[], beams=[], lamps=[], stops=[], poles=[], area=area, floor=floor, ways=ways, foot=foot, head=head, fronts=fronts)
    lines, seen = [], set()
    for axis, back, side, a, b, deep in s["rows"]:
        o = s["grid"][axis]
        k0, k1 = math.ceil((a - o) / STALL - 1e-6), math.floor((b - o) / STALL + 1e-6)
        put = (lambda u, v: (v, u)) if axis == "z" else (lambda u, v: (u, v))               # u along the row, v across it
        for k in range(k0, k1):
            for sg in (side,) if side else (-1, 1):
                p, q = put(o + k * STALL, back), put(o + (k + 1) * STALL, back + sg * deep)
                g = box(min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]))
                if not ok.contains(g) or g.buffer(-0.05).intersects(here):
                    continue
                n = put(0.0, float(sg))
                c = put(o + (k + 0.5) * STALL, back + sg * (deep / 2 + 0.12))
                out.stalls.append((c[0], c[1], math.atan2(n[0], -n[1])))
                if side and not roof:
                    w = put(o + (k + 0.5) * STALL, back + sg * 0.55)
                    out.stops.append((w[0], w[1], 0.0 if axis == "x" else math.pi / 2))
                for j in (k, k + 1):
                    p, q = put(o + j * STALL - LINE / 2, back), put(o + j * STALL + LINE / 2, back + sg * deep)
                    lines.append(box(min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1])))
        for k in range(k0, k1 + 1):
            if k % BAY == 0 and not roof:
                c = put(o + k * STALL, back + (0 if not side else side * (deep - 0.8)))
                q = box(c[0] - COLUMN / 2, c[1] - COLUMN / 2, c[0] + COLUMN / 2, c[1] + COLUMN / 2)
                if ok.contains(q) and not q.buffer(0.1).intersects(never) and (round(c[0]), round(c[1])) not in seen:
                    seen.add((round(c[0]), round(c[1])))
                    out.columns.append((*c, axis))
            elif k % (2 * BAY) == BAY and roof and not side:
                c = put(o + k * STALL, back)
                if area.buffer(-1.0).contains(Point(c)) and not Point(c).buffer(0.4).intersects(here):
                    out.poles.append(c)
    keep = unary_union([ramp, shafts, *rooms]).buffer(0.02)
    if not roof:
        for axis, x0, z0, x1, z1 in s.get("beams", []):
            o, (lo, hi) = s["grid"][axis], (z0, z1) if axis == "z" else (x0, x1)
            for k in range(math.ceil((lo + 0.8 - o) / STALL), math.floor((hi - 0.8 - o) / STALL) + 1):
                if k % BAY == 0:
                    v = o + k * STALL
                    ln = LineString([(x0, v), (x1, v)] if axis == "z" else [(v, z0), (v, z1)]).intersection(area.buffer(-0.01)).difference(keep)
                    for g in getattr(ln, "geoms", [ln]):
                        if g.geom_type == "LineString" and g.length > 1.5:
                            c = shapely.get_coordinates(g)
                            out.beams.append((tuple(c[0]), tuple(c[-1])))
    arrows = []
    for p, q in s["aisles"]:
        p, q = np.array(p), np.array(q)
        u = (q - p) / np.hypot(*(q - p))
        i = 1 if abs(u[1]) > 0.5 else 0
        o, lo, hi = s["grid"]["xz"[i]], min(p[i], q[i]), max(p[i], q[i])
        for k in range(math.ceil((lo - o) / STALL - 1.5), math.floor((hi - o) / STALL - 1.5) + 1):
            c = p.copy()
            c[i] = o + (k + 1.5) * STALL
            if k % BAY == 0 and floor.buffer(-0.9).contains(Point(c)):
                out.lamps.append((c[0], c[1], math.atan2(u[1], u[0])))
            if k % (2 * BAY) == 2 and floor.buffer(-1.5).contains(Point(c)):
                arrows.append(_arrow(c, u))
    if s.get("ramp"):
        c, u, L, hw = climb(s["ramp"])
        for g, at in ((foot, c - u * 3.0), (head, c + u * (L + 3.0))):
            if not (roof and g is foot) and not (level == 1 and g is head):
                arrows.append(_arrow(at + np.array([-u[1], u[0]]) * hw / 2, u))                                # up on the right
    hatch = [_stripes(g.intersection(floor)) for g in fronts if not g.intersection(floor).is_empty]
    out.white = unary_union(lines + arrows).intersection(floor)
    out.yellow = unary_union(hatch).intersection(floor) if hatch else Polygon()
    out.white = out.white.difference(out.yellow.buffer(0.02))
    return out
