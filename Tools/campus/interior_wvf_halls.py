"""The shared part of West Village F (interior_wvf.py): corridors, lift lobbies, lounges, bridges and the open stair.

The floor plan shows these rooms empty. Every storey has a colour of its own: in the carpet, on the walls behind the lifts and across the corridor,
in the lounge. A line of light follows the bend of the corridor, lettering on the walls tells the way to the flats.
"""
import copy
import heapq
import math
import random
from types import SimpleNamespace as Bag

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import substring

import interior_furnish as F
import interior_kit as K
import interior_props as props
from interior_geom import multi, polygons
from interior_room import Edge, obb
from matthews_base import lettering, vpoly, vsolid

G1 = dict(grid_size=1e-3)
MITRE = dict(join_style="mitre", mitre_limit=6)
WARM, WHITE = F.WARM, F.WHITE

# colour of a storey: walls, carpet, sofas, armchairs
STYLE = {3: Bag(wall="int_wall_teal", carpet="int_carpet_teal", sofa="teal", arm="grey"),
         4: Bag(wall="int_wall_orange", carpet="int_carpet_orange", sofa="orange", arm="navy"),
         5: Bag(wall="int_wall_mustard", carpet="int_carpet_mustard", sofa="yellow", arm="grey"),
         6: Bag(wall="int_wall_navy", carpet="int_carpet_sky", sofa="navy", arm="orange"),
         7: Bag(wall="int_wall_plum", carpet="int_carpet_plum", sofa="black", arm="teal")}
CARPET = ("corr", "pass", "bridge", "sc", "lobby")                              # rooms with the bordered carpet; the galleries of 4 and 6 too

# in front of the lifts, in campus metres: four straight sides although the walls have steps, down to the middle of the corridor (storeys 3 to 6) or to the window (7)
LOBBY = (((-260.65, 158.19), (-255.5, 156.64), (-253.92, 162.3), (-259.73, 162.3)), ((-260.35, 158.1), (-255.5, 156.64), (-254.27, 160.74), (-259.15, 160.72)))

# painted walls, in campus metres: every stretch of wall whose middle lies on one of these lines
LIFTS, SEATS = ((-260.75, 158.4), (-260.05, 161.0)), ((-227.35, 153.1), (-225.05, 151.85))
PAINT = {3: [LIFTS, SEATS, ((-257.75, 162.93), (-249.8, 162.85)), ((-263.2, 180.7), (-272.7, 179.55))],
         4: [LIFTS, SEATS, ((-256.8, 163.1), (-264.2, 162.75)), ((-259.5, 181.05), (-267.65, 180.2))],
         5: [LIFTS, SEATS, ((-262.2, 162.85), (-249.8, 162.85))],
         6: [LIFTS, SEATS, ((-257.9, 163.1), (-249.85, 162.85)), ((-259.5, 181.05), (-267.65, 180.2))],
         7: [((-255.55, 156.6), (-254.95, 158.7)), ((-254.1, 160.23), (-245.5, 159.63))]}
STAIR = ((-234.26, 159.54), (-226.13, 157.66))                                  # the corridor's side of the wall round the open stair
PAINT[3].append(STAIR)
PAINT[5].append(STAIR)
MIDDLE = (-222.85, 154.7)                                                       # of the opening between the lounges
NUMBER = {3: ("lobby", (-260.5, 159.6)), 4: ("lobby", (-260.5, 159.6)), 5: ("lobby", (-260.5, 159.6)), 6: ("lobby", (-260.5, 159.6)), 7: ("corr", (-255.25, 157.7))}
# (room, place, lines): the way to the flats, seen from the lift and from the bridge
WAYS = {3: [("corr", (-255.2, 162.8), ("\u2190  304 - 318", "\u2190  Lounge, Laundry", "320  \u2192", "324 - 328  \u2192")), ("sc", (-265.4, 181.0), ("\u2190  324", "328  \u2192"))],
        4: [("corr", (-259.0, 163.2), ("\u2190  404 - 418", "\u2190  422 - 428", "\u2190  Study Lounge", "420  \u2192")), ("sc", (-261.6, 181.3), ("\u2190  422 - 424", "426 - 428  \u2192"))],
        5: [("corr", (-256.6, 162.9), ("\u2190  504 - 518", "\u2190  Lounge, Laundry", "520  \u2192"))],
        6: [("corr", (-255.0, 162.8), ("\u2190  604 - 618", "\u2190  Study Lounge", "620  \u2192", "622 - 628  \u2192")), ("sc", (-261.6, 181.3), ("\u2190  622 - 624", "626 - 628  \u2192"))],
        7: [("corr", (-255.25, 157.7), ("704 - 712  \u2192",))]}

# what stands in the corridors, by storey (0: 3 to 6) and room: (prop, x, z, heading in degrees or None for the wall beside it), in campus metres
THINGS = {(0, "corr"): [("planter_tall_a", -266.2, 161.1, None), ("armchair_grey", -266.0, 162.05, 87)],
          (5, "corr"): [("planter_tall_a", -266.2, 161.1, None)], (3, "sc"): [("planter_tall_b", -266.75, 178.95, None)], (4, "sc"): [("planter_tall_b", -261.2, 179.45, None)], (6, "sc"): [("planter_tall_b", -261.2, 179.45, None)],
          (7, "corr"): [("armchair_teal", -258.35, 160.2, 0), ("table_side_a", -257.55, 160.35, 0), ("armchair_teal", -256.75, 160.2, 0), ("planter_tall_a", -254.7, 160.5, None),
                        ("sofa_black", -242.7, 159.4, None), ("planter_tall_b", -239.6, 158.3, None)]}

# what hangs on the walls, by storey and room: (a place on that stretch of wall in campus metres, the row from left to right). A stretch ends at doors, corners and
# lettering; its row is spread over it in even steps. E: extinguisher, B: notice board, F: framed prints, P: posters, each with how many of them side by side
HANG = {3: dict(corr=(((-251.5, 161.0), "P3"), ((-243.0, 159.9), "F3 F3"), ((-264.5, 161.0), "F2"), ((-231.0, 160.3), "E B P2"), ((-243.0, 162.2), "P2 E P2"), ((-251.5, 162.85), "F3"), ((-262.0, 162.8), "P2")),
                **{"pass": (((-259.5, 168.0), "F3 F3"), ((-257.85, 168.0), "P2 E P2"))}, sc=(((-261.2, 181.04), "P1"), ((-262.5, 180.8), "E"), ((-269.5, 179.95), "F3")),
                lounge=(((-221.7, 158.0), "F2"), ((-225.0, 158.9), "P1"), ((-226.7, 149.0), "F1"), ((-223.2, 150.8), "F1"))),
        4: dict(corr=(((-251.5, 161.0), "P3"), ((-243.0, 159.8), "F3 F3"), ((-236.0, 157.4), "B"), ((-264.5, 161.0), "F2"), ((-231.0, 160.3), "E F3"), ((-243.0, 162.2), "P2 E P2"), ((-252.4, 162.9), "P2"), ((-262.5, 162.8), "F2")),
                **{"pass": (((-256.65, 169.0), "F3 E"), ((-255.1, 165.0), "P2"), ((-255.0, 170.8), "P2"))}, sc=(((-256.9, 181.2), "P1"), ((-265.0, 180.5), "F3"), ((-270.5, 179.85), "B E")),
                lounge=(((-221.5, 158.0), "P2"), ((-225.0, 158.9), "F1"), ((-226.7, 149.0), "F1"), ((-226.2, 152.5), "F2"))),
        5: dict(corr=(((-251.5, 161.0), "P3"), ((-243.0, 159.8), "F3 F3"), ((-264.5, 161.0), "F2"), ((-231.0, 160.3), "E P3"), ((-243.0, 162.2), "P2 E P2"), ((-252.5, 162.85), "F3"), ((-260.0, 162.9), "F2"), ((-263.5, 162.8), "P1")),
                lounge=(((-221.7, 158.0), "B"), ((-225.0, 158.9), "P1"), ((-226.7, 149.0), "F1"), ((-223.2, 150.8), "F1"))),
        6: dict(corr=(((-251.5, 161.0), "P3"), ((-243.0, 159.8), "F3 F3"), ((-236.0, 157.4), "B"), ((-264.5, 161.0), "F2"), ((-231.0, 160.3), "E F3"), ((-243.0, 162.2), "P2 E P2"), ((-251.8, 162.85), "F3"), ((-262.0, 162.8), "P2")),
                **{"pass": (((-259.53, 167.0), "F3 F3"), ((-257.87, 170.0), "P2 E"))}, sc=(((-256.9, 181.2), "P1"), ((-264.9, 180.45), "F2"), ((-270.5, 179.8), "B E")),
                lounge=(((-221.5, 158.0), "P2"), ((-225.0, 158.9), "F1"), ((-226.7, 149.0), "F1"), ((-226.2, 152.5), "F2"))),
        7: dict(corr=(((-249.0, 158.3), "P3"), ((-239.5, 156.3), "F3 E F3"), ((-229.6, 151.6), "P2 E"), ((-235.8, 156.3), "B P2")), vest=(((-262.87, 159.75), "E"), ((-261.0, 160.3), "P1")))}
for _k in (3, 4, 5, 6):
    HANG[_k].update(lobby=(((-255.1, 158.0), "B F2"),), vest=(((-262.87, 159.9), "E"), ((-261.05, 159.75), "P1")))
WIDE, GAP = dict(E=0.2, B=1.8, F=0.82, P=0.61), 0.2                              # how wide each of them is, and how far apart in a row
# the numbers of the posters on the three notice boards
PINNED = dict(notice_board=(6, 7, 9, 11, 14, 20, 21, 23, 27, 30), notice_board_b=(3, 5, 10, 11, 13, 19, 22, 25, 28, 29), notice_board_c=(3, 4, 8, 10, 13, 17, 20, 26, 30, 32))
WORD = {3: ((-230.2, 158.5), "WEST VILLAGE F"), 5: ((-230.2, 158.5), "GO HUSKIES"), 7: ((-249.8, 159.95), "WEST VILLAGE F")}      # in large letters along the corridor


def longest(E):
    """The longest of all shortest ways through a net of lines, as an array of points."""
    N = {}
    for a, b in E:
        d = math.dist(a, b)
        N.setdefault(a, []).append((b, d))
        N.setdefault(b, []).append((a, d))

    def far(s):
        best, prev, q, end = {s: 0.0}, {}, [(0.0, s)], (0.0, s)
        while q:
            d, p = heapq.heappop(q)
            if d > best[p]:
                continue
            end = max(end, (d, p))
            for o, w in N[p]:
                if d + w < best.get(o, 1e9):
                    best[o], prev[o] = d + w, p
                    heapq.heappush(q, (d + w, o))
        return end, prev, best
    todo, top = set(N), None
    while todo:                                                                 # the net may lie in several pieces
        s = min(todo)
        (_, a), _, seen = far(s)
        todo -= set(seen)
        (d, b), prev, _ = far(a)
        if top is None or d > top[0]:
            p = [b]
            while p[-1] in prev:
                p.append(prev[p[-1]])
            top = d, p
    return np.array(top[1]) if top else np.zeros((0, 2))


def skeleton(g, r=0.42, step=0.12):
    """The longest way through the middle of a corridor, as one finds it: it bends into every recess."""
    g = shapely.simplify(g, 0.02)
    V = shapely.voronoi_polygons(MultiPoint(shapely.get_coordinates(shapely.segmentize(g.boundary, step))), only_edges=True)
    S = [(tuple(np.round(a, 4)), tuple(np.round(b, 4))) for l in shapely.get_parts(V) for c in [shapely.get_coordinates(l)] for a, b in zip(c, c[1:])]
    P = np.array(S)
    ok = np.ones(len(S), bool)
    for i in (0, 1):
        q = shapely.points(P[:, i])
        ok &= shapely.contains(g, q) & (shapely.distance(g.boundary, q) > r)
    return longest([s for s, k in zip(S, ok) if k and s[0] != s[1]])


STEP = 0.2                                                                      # from point to point of a middle line


def even(p):
    """The same line with its points in even steps."""
    l = LineString(p)
    return shapely.get_coordinates(shapely.line_interpolate_point(l, np.linspace(0, l.length, max(3, round(l.length / STEP)) + 1)))


def soft(v, s):
    """Rows of numbers along a line, smoothed over s metres. The ends run straight on."""
    k = min(len(v) - 1, round(3 * s / STEP))
    w = np.exp(-0.5 * (np.arange(-k, k + 1) * STEP / s) ** 2)
    e = np.concatenate([2 * v[0] - v[k:0:-1], v, 2 * v[-1] - v[-2:-k - 2:-1]])
    return np.stack([np.convolve(c, w / w.sum(), "valid") for c in e.T], 1)


def slide(v, r, f):
    """The smallest or largest (f) of these numbers within r metres."""
    k = min(round(r / STEP), len(v) - 1)
    return f(np.lib.stride_tricks.sliding_window_view(np.pad(v, ((k, k), (0, 0)), mode="edge"), 2 * k + 1, axis=0), axis=-1)


def across(p):
    """Unit vectors to one side of the line, at each of its points."""
    t = np.gradient(p, axis=0)
    return np.stack([-t[:, 1], t[:, 0]], 1) / np.hypot(*t.T)[:, None]


def reach(g, p, d, far=6.0):
    """How far it is from the points p in the directions d to the edge of g."""
    x = shapely.distance(shapely.points(p), shapely.intersection(shapely.linestrings(np.stack([p, p + d * far], 1)), g.boundary))
    return np.where(np.isnan(x), far, x)


def along(p, s):
    """Points at the distances s from the start of a line. It runs straight on beyond its ends."""
    k = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    q = np.stack([np.interp(s, k, c) for c in p.T], 1)
    for i, j, o in ((0, 1, np.maximum(-s, 0)), (-1, -2, np.maximum(s - k[-1], 0))):
        q += np.outer(o, (p[i] - p[j]) / np.hypot(*(p[i] - p[j])))
    return q


def sides(g, p):
    """How far the walls are away on both sides of a line."""
    n = across(p)
    return np.stack([reach(g, p, n), reach(g, p, -n)], 1)


def pierless(w):
    """The distances of `sides` without piers: what juts out for less than 1.6 m does not count."""
    return slide(slide(w, 0.8, np.max), 0.8, np.min)


def straight(g):
    """Both ends of the middle line of a straight corridor. Piers and openings do not move it."""
    c = shapely.get_coordinates(shapely.simplify(g, 0.06).exterior)
    d = np.diff(c, axis=0)
    L = np.hypot(*d.T)
    d, m = d[L.argmax()] / L.max(), np.array(g.centroid.coords[0])
    t = (c - m) @ d
    w = np.median(sides(g, m + np.outer(np.arange(t.min() * 0.7, t.max() * 0.7, STEP), d)), 0)
    m = m + np.array([-d[1], d[0]]) * (w[0] - w[1]) / 2
    return np.array([m + d * t.min(), m + d * t.max()])


def bent(g):
    """Middle line of the long corridor: a curve without waves, parallel to the wall that has no recesses."""
    p = soft(even(skeleton(g)), 0.6)
    turn = lambda u, v: u @ v / np.hypot(*u) / np.hypot(*v)
    for _ in (0, 1):                                                            # it ends where the way turns a corner
        while len(p) > 26 and turn(p[4] - p[0], p[22] - p[10]) < 0.96:
            p = p[1:]
        p = p[::-1]
    p = even(soft(p, 1.5))
    w = pierless(sides(g, p))
    half, best = np.percentile(w.sum(1), 4) / 2, (0.0, p)
    u = (p[-1] - p[0]) / np.hypot(*(p[-1] - p[0]))
    v = np.array([-u[1], u[0]])
    for i, sg in ((0, 1), (1, -1)):
        q = p + across(p) * sg * w[:, i:i + 1] - p[0]                           # points on the wall
        s, h, ok = q @ u, q @ v, np.ones(len(p), bool)
        for lim in (0.8, 0.5, 0.3, 0.2, 0.12, 0.08, 0.06):                      # recesses drop out one after the other
            c = np.polyfit(s[ok], h[ok], 3)
            ok = np.abs(h - np.polyval(c, s)) < lim
            for k in np.split(np.arange(len(p)), np.flatnonzero(np.diff(ok)) + 1):
                if len(k) * STEP < 3:
                    ok[k] = False
        if ok.mean() > best[0]:
            t = np.linspace(s.min(), s.max(), 200)
            x = np.clip(t, s[ok].min(), s[ok].max())                            # straight on where that wall ends
            k = np.polyval(np.polyder(c), x)
            n = np.stack([k, -np.ones(200)], 1) / np.hypot(k, 1)[:, None] * sg * half
            best = ok.mean(), p[0] + np.outer(t + n[:, 0], u) + np.outer(np.polyval(c, x) + k * (t - x) + n[:, 1], v)
    return even(best[1])


def knee(a, x, b, t=1.3):
    """The way from a over x to b with a round corner."""
    u, v = (a - x) / np.hypot(*(a - x)), (b - x) / np.hypot(*(b - x))
    h = math.acos(np.clip(-(u @ v), -1, 1)) / 2
    r = t / math.tan(h)
    c = x + (u + v) / np.hypot(*(u + v)) * math.hypot(r, t)
    e = [math.atan2(*(x + k * t - c)[::-1]) for k in (u, v)]
    w = e[0] + math.remainder(e[1] - e[0], 2 * math.pi) * np.linspace(0, 1, 12)
    return np.concatenate([[a], c + r * np.stack([np.cos(w), np.sin(w)], 1), [b]])


class Run:
    """A wall with all its pieces: they bend against each other by a degree here and there, but one sees one wall. s runs along it from left to right."""

    def __init__(self, E):
        self.E, self.k = E, np.concatenate([[0.0], np.cumsum([e.L for e in E])])
        self.L = float(self.k[-1])
        self.all = Edge(dict(p=E[0].p, q=E[-1].q, L=self.L, d=E[0].d, n=E[0].n, kind="wall", other=None, wall=None, holes=[(h[0] + k, h[1] + k, *h[2:]) for e, k in zip(E, self.k) for h in e.holes]))

    def at(self, s):
        i = int(np.clip(np.searchsorted(self.k, s, "right") - 1, 0, len(self.E) - 1))
        return self.E[i].at(s - self.k[i])

    def near(self, p):
        """(distance of a point from the wall, where along it)."""
        t = [float(np.clip((p - e.p) @ e.d, 0, e.L)) for e in self.E]
        return min((float(np.hypot(*(e.at(s) - p))), float(k) + s) for e, k, s in zip(self.E, self.k, t))

    def free(self, h0=0.9, h1=2.1):
        """Its stretches between doors and windows."""
        return self.all.free(h0, h1)

    def piece(self, s, w):
        """A straight piece of the length w around s. No joint of the wall stands out in front of it."""
        a, b = self.at(s - w / 2), self.at(s + w / 2)
        L = float(np.hypot(*(b - a)))
        d = (b - a) / L
        n = np.array([-d[1], d[0]])
        a = a + n * max([0.0] + [float((e.p - a) @ n) for e, k in zip(self.E, self.k) if s - w / 2 < k < s + w / 2])
        return Edge(dict(p=a, q=a + d * L, L=L, d=d, n=n, kind="wall", other=None, wall=None,
                         holes=[(h[0] - s + w / 2, h[1] - s + w / 2, *h[2:]) for h in self.all.holes if h[1] > s - w / 2 and h[0] < s + w / 2]))


# sky, sun or moon, and the layers below it, for the prints of a storey
PRINT = {3: ("int_wall_cream", "int_wall_coral", "int_wall_ice", "int_wall_sky", "int_wall_teal", "int_wall_petrol"), 4: ("int_wall_cream", "int_wall_mustard", "int_wall_coral", "int_wall_orange", "int_wall_plum"),
         5: ("int_wall_ice", "int_wall_cream", "int_wall_mint", "int_wall_lime", "int_wall_mustard", "int_wall_green"), 6: ("int_wall_navy", "int_wall_cream", "int_wall_petrol", "int_wall_slate", "int_wall_charcoal"),
         7: ("int_wall_lilac", "int_wall_pink", "int_wall_ice", "int_wall_purple", "int_wall_plum", "int_wall_charcoal")}


def scene(lv, w, h, sun, seed):
    """A print of our own, w wide and h high: [(shape, paint)] from back to front. The sea, dunes, hills, a town at night, mountains; sun: where along it the sun or moon stands."""
    r, x = np.random.default_rng(seed), np.linspace(0, w, int(w * 26))
    sky, disc, *hues = PRINT[lv]
    c, size = (sun, h * 0.68), h * {3: 0.2, 4: 0.24, 5: 0.17, 6: 0.14, 7: 0.17}[lv]
    out = [(box(0, 0, w, h), sky), (Point(c).buffer(size, 9), disc)]
    if lv == 6:
        out += [(Point(p).buffer(0.011, 1), disc) for p in r.uniform((0, h * 0.5), (w, h), (int(w * 9), 2)) if math.dist(p, c) > size * 1.4]
    for i, mat in enumerate(hues):
        y, f = h * (0.5 - 0.4 * i / (len(hues) - 1)), r.uniform(0, 1)
        if lv == 3:
            line = y + h * 0.075 * (1 - 2 * np.abs(np.sin(math.pi * (x / (h * 0.36) + f))))
        elif lv in (4, 5):
            line = y + h * 0.10 * np.sin(2 * math.pi * (x / (h * (1.9 - 0.2 * i)) + f)) + h * 0.03 * np.sin(2 * math.pi * (x / (h * 0.83) + f * 3))
        elif lv == 6:                                                           # roofs of many heights
            line = y + h * r.uniform(-0.02, 0.2, len(x))[np.searchsorted(np.cumsum(r.uniform(0.1, 0.22, len(x)) * h), x)]
        else:
            k = np.arange(-1, int(w / (h * 0.3)) + 3)
            line = y + h * 0.13 * np.interp(x, (k * 0.3 + r.uniform(-0.08, 0.08, len(k))) * h, np.where(k % 2, 1, -0.6) * r.uniform(0.5, 1.2, len(k)))
        edge = np.stack([np.repeat(x, 2)[1:-1], np.repeat(line[:-1], 2)], 1) if lv == 6 else np.stack([x, line], 1)
        out.append((shapely.simplify(Polygon([(0, -h), *edge, (w, -h)]), 0.0015), mat))
        if lv == 5 and i:                                                       # firs along the ridge
            for t, k in zip(np.cumsum(r.uniform(0.05, 0.3, 40)) * h, r.uniform(0.09, 0.17, 40) * h):
                out += [(Polygon([(t - k * 0.25, y - k * 0.2), (t + k * 0.25, y - k * 0.2), (t, y + k)]), mat) for y in [np.interp(t, x, line)] if t < w]
        if lv == 6 and i:                                                       # some windows are lit
            out += [(box(a, b, a + 0.02, b + 0.028), "int_wall_mustard") for a in np.arange(0.03, w - 0.03, 0.05) for b in np.arange(0.09, h * 0.7, 0.06)
                    if b + 0.05 < min(np.interp((a, a + 0.02), x, line)) and r.random() < 0.3]
    return out


class Halls:
    def __init__(self, S):
        self.S, self.B, self.fl, self.lv = S, S.B, S.fl, S.lv
        self.style = STYLE[S.lv]
        self.paint = shapely.union_all([shapely.buffer(LineString([S.pt(a), S.pt(b)]), 0.3, cap_style="flat") for a, b in PAINT[S.lv]])
        self._carpet = self._courses = self._lines = self.stood = None
        self.boards = [list(PINNED)[(S.lv + i) % 3] for i in (0, 1)]                      # in the lobby, elsewhere
        deck = random.Random(S.lv).sample(range(2, 33), 31)
        near, far = (set(PINNED[n]) for n in self.boards)
        self.deck = [k for k in deck if k not in near | far] + [k for k in deck if k in near - far]       # nothing that also hangs on a board nearby
        self.hung, self.scenes = set(), 0

    def kind(self, k, t):
        """How a room of the plan is finished and who furnishes it."""
        A = self.style
        kw = dict(accent=(A.wall, self.painted), light=self.lamps, ceil_h=0)              # one ceiling from the lifts over the bridge to the last flat
        if k == "bridge":
            return dict(kw, floor=A.carpet, furnish=False)
        if k == "lounge":
            return dict(kw, floor="carpet_grey" if self.lv in (4, 6) else "wood_floor_oak", furnish=self.lounge, opts=dict(no_rail=True))
        if k == "lobby":
            return dict(kw, floor="carpet_grey", furnish=self.lobby, light=self.lobby_lamps)
        return dict(kw, floor="carpet_grey", furnish=self.corridor)

    def painted(self, e):
        """Does this stretch of wall have the colour of the storey? e: of the model, or an Edge."""
        p, q = (e["p"], e["q"]) if isinstance(e, dict) else (e.p, e.q)
        return self.paint.contains(Point((p + q) / 2))

    # -- floor --------------------------------------------------------------------------------------------------------------
    def floors(self):
        """Carpet with a dark border, a line in the colour of the storey and a mat in front of every flat. Drawn when the walls are known."""
        A, I = self.style, self.fl.inlays
        for k, mat in (("dark", "int_carpet_charcoal"), ("line", A.carpet), ("ring", A.carpet), ("rug", A.carpet), ("mats", A.carpet)):
            I.append((lambda k=k: self.carpet()[k], mat))

    def courses(self):
        """[(corridor, its middle line from wall to wall, half the width of the carpet's field on both sides of each point)]. Lamps and carpet follow the same lines."""
        if self._courses is None:
            def shape(*keys):
                P = [p for s in self.S.parts(*keys) if s.type == "corridor" and not s.void for p in s.parts]
                return max(polygons(shapely.buffer(shapely.buffer(shapely.union_all(P, **G1), 0.02, **MITRE), -0.02, **MITRE)), key=lambda p: p.area) if P else None
            L = [(shape("corr"), bent(shape("corr")))]
            if self.S.parts("bridge"):
                (a, b), (c, d) = straight(shape("pass")), straight(shape("bridge"))
                x = a + (b - a) * np.linalg.solve(np.stack([b - a, c - d], 1), c - a)[0]
                far = lambda *p: max(p, key=lambda q: np.hypot(*(q - x)))
                L += [(shape("pass", "bridge"), knee(far(a, b), x, far(c, d))), (shape("sc"), straight(shape("sc")))]
            rail = [s.poly for s in self.S.parts("stair34") if s.void]
            self._courses = []
            for g, p in L:
                p = even(p)
                for _ in (0, 1):                                                # right up to the walls at both ends
                    t = (p[0] - p[4]) / np.hypot(*(p[0] - p[4]))
                    p = np.concatenate([[p[4] + t * reach(g, p[4:5], t[None])[0]], p[4:]])[::-1]
                p = even(p)
                w = sides(g, p)[8:-8]
                half = np.minimum(np.percentile(pierless(w), 25, axis=0).min() - 0.25, w.min(0) - 0.08) + np.zeros((len(p), 1))
                if rail and g.distance(rail[0]) < 0.1:                          # the glass beside the open stair stands in the corridor
                    r = sides(shapely.difference(g, shapely.buffer(rail[0], 0.375, **MITRE)), p)
                    half = np.minimum(half, soft(slide(r[np.clip(np.arange(len(p)), 4, len(p) - 5)], 1.2, np.min), 0.8) - 0.1)
                self._courses.append((g, p, half))
        return self._courses

    def carpet(self):
        if self._carpet is None:
            fl = self.fl
            keys = CARPET + (("lounge",) if self.lv in (4, 6) else ())
            mine = [s for s in fl.spaces if s.opts.get("plan") in keys and s.parts and not s.void and not s.solid]
            Z = shapely.union_all([p for s in mine for p in s.parts], **G1)
            Z = shapely.buffer(shapely.buffer(Z, 0.02, **MITRE), -0.02, **MITRE)
            nets, field, rims = [multi(s.parts) for s in fl.spaces if s.parts and not s.void and not s.solid], [], []
            for g, p, half in self.courses():                                   # a runner with straight edges, whatever the walls do beside it
                k, end = np.hypot(*np.diff(p, axis=0).T).cumsum(), []
                for i, j in ((0, 1), (-1, -2)):                                 # not up to a wall, but through an opening to the middle of the next corridor
                    d = (p[i] - p[j]) / np.hypot(*(p[i] - p[j]))
                    on = [Point(p[i]).distance(x) for _, o, _ in self.courses() if o is not p for x in [LineString([p[i], p[i] + d * 3]).intersection(LineString(o))] if not x.is_empty]
                    end.append(min(on, default=1.1) if any(n.contains(Point(p[i] + d * 0.06)) for n in nets) else -0.25)
                t = np.append(np.arange(-end[0], k[-1] + end[1] - 0.05, STEP), k[-1] + end[1])
                q = along(p, t)
                n, h = across(q), np.stack([np.interp(t, np.append(0, k), c) for c in half.T], 1)
                rims.append(q + n * h[:, :1])
                field.append(shapely.simplify(Polygon(np.concatenate([rims[-1], (q - n * h[:, 1:])[::-1]])), 0.004))
            for s in mine:
                if s.type == "lounge":                                          # the gallery and the end of the corridor, up to the glass beside the open stair
                    g = shapely.union_all([*s.parts, *(p for o in self.S.parts("corr") if not o.void for p in o.parts)], **G1)
                    g = shapely.difference(shapely.buffer(shapely.buffer(g, 0.02, **MITRE), -0.02, **MITRE), shapely.buffer(shapely.union_all([o.poly for o in self.S.parts("stair34") if o.void]), 0.2, **MITRE), **G1)
                    g = shapely.simplify(shapely.buffer(shapely.buffer(shapely.buffer(g, -0.55, **MITRE), 0.55, **MITRE), -0.27, **MITRE), 0.13)
                    g = shapely.snap(g, MultiPoint(rims[0][[-1, -1 - round(2.0 / STEP)]]), 0.2)        # its line goes on where that of the runner ends
                    field.append(shapely.intersection(g, shapely.buffer(s.poly, 0.6, **MITRE), **G1))
            field.append(shapely.buffer(Polygon(self.S.pt(LOBBY[self.lv == 7])), -0.27, **MITRE))
            for r in (0.06, -0.15):                                             # no hair of a gap between them, no thorns
                field = multi(polygons(shapely.union_all([shapely.buffer(p, r, **MITRE) for p in polygons(shapely.union_all(field, **G1))], **G1)))
                field = [shapely.buffer(p, -r, **MITRE) for p in polygons(field)]
            field = shapely.union_all(field, **G1)
            inner = shapely.buffer(field, -0.055, **MITRE)
            bridge = shapely.union_all([s.poly for s in mine if s.opts["plan"] == "bridge"], **G1)                # all of it has the colour of the line
            mats = []
            for w in fl.walls:
                for o in w.ops:
                    if o.kind != "door" or w.a is None or w.b is None:
                        continue
                    a, b = (w.b, w.a) if w.a.type == "living" else (w.a, w.b)
                    if a not in mine and a.type != "lounge" or b.type != "living":
                        continue
                    n = w.n if a is w.b else -w.n
                    if not a.poly.buffer(0.02).contains(Point((w.at(o.s0) + w.at(o.s1)) / 2 + n * (w.t / 2 + 0.1))):
                        n = -n
                    p, q = w.at(o.s0 - 0.12) + n * w.t / 2, w.at(o.s1 + 0.12) + n * w.t / 2
                    mats.append(Polygon([p, q, q + n * 0.78, p + n * 0.78]))
            ring = Polygon()
            for s in mine:
                if s.type == "lobby":
                    c = self.middle(s)
                    ring = K.ring(*c, 0.98, 1.2, 0, 360, 40)
            flat = lambda g: multi(polygons(g))
            self._carpet = dict(dark=flat(shapely.difference(Z, field, **G1)), line=flat(shapely.intersection(shapely.difference(field, shapely.union(inner, bridge, **G1), **G1), Z, **G1)),
                                ring=ring, rug=self.rug(), mats=shapely.union_all(mats, **G1) if mats else Polygon())
        return self._carpet

    def middle(self, s):
        """In front of the lifts, between them and the corridor."""
        return np.array(shapely.maximum_inscribed_circle(s.net, tolerance=0.02).coords[0])

    def rug(self):
        """Below the seats of the lounge."""
        return {3: lambda: K.disc(*self.S.pt((-222.95, 151.95)), 1.6, 36), 5: lambda: K.disc(*self.S.pt(MIDDLE), 2.3, 44)}.get(self.lv, Polygon)()

    # -- light ----------------------------------------------------------------------------------------------------------------
    def lines(self):
        """[(middle, direction, strip, length)] of the lamps along the middle of the corridors."""
        if self._lines is None:
            self._lines = []
            for _, p, _ in self.courses():
                l = LineString(p)
                L = l.length - 0.9
                n = max(1, round(L / 3.0))
                for i in range(n):
                    a, b = 0.45 + L * i / n + 0.26, 0.45 + L * (i + 1) / n - 0.26
                    q = shapely.simplify(substring(l, a, b), 0.002)
                    c = shapely.get_coordinates(q)
                    self._lines.append((np.array(l.interpolate((a + b) / 2).coords[0]), (c[-1] - c[0]) / np.hypot(*(c[-1] - c[0])), q, b - a))
        return self._lines

    def lamps(self, R):
        """The line of light, and panels where it does not reach."""
        if R.s.shaft:
            return self.rings(R)
        pts, top = [], R.s.top
        for p, d, q, L in self.lines():
            if not shapely.buffer(R.net, 0.01).contains(Point(p)):
                continue
            K.prism(self.B, R.key, shapely.buffer(q, 0.055, cap_style="flat", **MITRE), top - 0.05, top - 0.002, "metal_white", "", "light_panel", collide=False)
            self.B.light(p[0], top - 0.07, p[1], R.key, 4.7, 10.0, WHITE, (L * 0.96, 0.11), yaw=math.atan2(d[1], d[0]))
            pts.append(p)
        near = [q for q in ([l[0] for l in self.lines()]) if R.net.distance(Point(q)) < 1.0]
        self.S.F.spread(R, near or pts, "panel", 3.3, 4.4, WHITE)

    def lobby_lamps(self, R):
        c = self.middle(R.s)
        K.ring_lamp(R, c, 1.02, R.s.top - 0.42, 3.0, 0.13, WHITE, 36, wire=0.007, rose=0.15)
        self.B.light(c[0], R.s.top - 0.6, c[1], R.key, 1.5, 6.0, WHITE, (0.3, 0.3), kind=0)              # what the floor throws back at the ceiling

    def over(self):
        """Height of the ceiling over the openings to the storey above."""
        up = self.B.floors[self.lv + 1]
        return max((s.top for s in up.spaces if s.void and s.opts.get("plan") == "void" and s.top), default=up.y + 2.85) - 0.002

    def rings(self, R):
        """Three rings of light hang through the opening in the ceiling of the lounge."""
        y, top = R.y, self.over()
        c = self.S.pt(MIDDLE)
        r = Bag(mesh=R.mesh, key=R.key, B=self.B, s=Bag(top=top))
        for (dx, dz), rad, h, k in (((0.0, 0.0), 1.15, 4.75, 3.4), ((0.35, -0.3), 0.78, 4.1, 2.6), ((-0.25, 0.2), 0.46, 3.5, 2.0)):
            K.ring_lamp(r, c + (dx, dz), rad, y + h, k, 0.12, WARM if rad < 1 else WHITE, 40 if rad > 1 else 30, wire=0.007, rose=0.13)

    def stair_lamps(self, R):
        """Small lamps on long cords above the open stair."""
        f, y1 = self.S.steps["34"], self.B.floors[self.lv + 1].y
        top, h = self.over(), (y1 - R.y) / f.n
        for i, t in enumerate((0.16, 0.5, 0.84)):
            p = f.at(f.length * t)
            y = max(R.y + h * f.n * t + 2.55, R.y + 2.7)
            if y < top - 0.5:
                K.hang(self.B, R.key, p[0], p[1], top, y, 0.13, 0.2, 3.2, 7.0, ("metal_black", "int_metal_orange", "int_metal_teal")[(i + self.lv) % 3], WARM, 12)

    # -- walls ------------------------------------------------------------------------------------------------------------------
    def runs(self, R):
        """The walls of a room. Pieces in one line and of one colour are one wall."""
        on = lambda a, b: np.hypot(*(a.q - b.p)) < 0.05 and a.d @ b.d > 0.996 and self.painted(a) == self.painted(b)
        out = []
        for e in R.E:
            if e.kind in ("wall", "outer"):
                if out and on(out[-1][-1], e):
                    out[-1].append(e)
                else:
                    out.append([e])
        for g in list(out):                                                     # across the start of a ring
            h = next((h for h in out if h is not g and on(h[-1], g[0])), None)
            if h is not None:
                h += g
                out = [o for o in out if o is not g]
        return [Run(g) for g in out]

    def wall(self, R, p, need=0.5, reach=2.2):
        """(wall, distance along it) next to the place p of the plan, with at least `need` of wall around it."""
        p, best = self.S.pt(p), (reach, None, 0.0)
        for w in self.runs(R):
            if w.L >= need:
                s = float(np.clip(w.near(p)[1], need / 2, w.L - need / 2))
                best = min(best, (float(np.hypot(*(w.at(s) - p))), w, s), key=lambda t: t[0])
        return best[1:]

    def blank(self, R, p, y0=0.9, y1=2.1):
        """(wall, from, to) of the blank stretch next to the place p of the plan: between doors, corners, lettering and tall things."""
        p = self.S.pt(p)
        d, w = min(((w.near(p)[0], w) for w in self.runs(R)), key=lambda t: t[0], default=(9.0, None))
        if d > 0.6:
            return None, 0.0, 0.0
        s, part = w.near(p)[1], w.free(y0, y1)
        for o, y in [(o, R.y) for o in self.B.words] + [(o, 0.0) for o in R.occ]:
            if o[6] < y + y1 and o[7] > y + y0 + 0.25:
                d, m = w.near(np.array(o[:2]))
                if d < o[3] + 0.2:
                    part = [t for a, b in part for t in ((a, min(b, m - o[2])), (max(a, m + o[2]), b)) if t[1] - t[0] > 0.2]
        return (w, *min(part, key=lambda t: max(t[0] - s, s - t[1]), default=(0.0, 0.0)))

    def words(self, R, w, s, y, lines, h=0.105, gap=1.75, dark=False):
        """Lines one below the other, the middle of the first at the height y; those with an arrow at their end stand to the right."""
        b = max(self.B.wide(t, h) for t in lines)
        e = w.piece(float(np.clip(s, b / 2 + 0.12, w.L - b / 2 - 0.12)) if w.L > b + 0.24 else w.L / 2, b + 0.1)
        for i, t in enumerate(lines):
            o = (b - self.B.wide(t, h)) / 2 * (1 if t[-1] in "\u2190\u2192\u2191\u2193" else -1)
            self.B.sign(R.mesh, t, e.at(e.L / 2 + o, 0.004), e.d, R.y + y - i * h * gap, h, "int_text_dark" if dark else "int_text_white")

    def large(self, R, w, s, y, h, text):
        """The number of the storey or a word, in white letters taller than a hand. Each letter follows the bend of the wall."""
        G = [(c, *lettering(c, h)) for c in text]
        b = sum(t[2] for t in G)
        s = (float(np.clip(s, b / 2 + 0.2, w.L - b / 2 - 0.2)) if w.L > b + 0.4 else w.L / 2) - b / 2
        for c, g, t in G:
            if c != " ":
                e = w.piece(s + t / 2, t)
                vsolid(R.mesh, "plastic_white", shapely.transform(g, lambda c: c + (-t / 2, R.y + y)), e.at(e.L / 2), e.n, 0.0, 0.03)
                self.B.words.append(obb(*e.at(e.L / 2), t / 2 + 0.05, 0.12, e.yaw, R.y + y - 0.05, R.y + y + h + 0.05))
            s += t

    def flats(self, R):
        """The number of every flat in large figures beside its door."""
        W = self.runs(R)
        for p, n, b, e in R.doors:
            o = e.other
            if o is None or o.type != "living" or not o.num:
                continue
            w = min(W, key=lambda w: w.near(p)[0])
            s = w.near(p)[1]
            g, t = lettering(o.num, 0.17)
            for sg in (1, -1):
                a = s + sg * (b / 2 + 0.14 + t / 2)
                if a - t / 2 < 0.05 or a + t / 2 > w.L - 0.05 or any(h[0] - 0.08 < a + t / 2 and h[1] + 0.08 > a - t / 2 for h in w.all.holes if h[2] < 2.0):
                    continue
                e, base = w.piece(a, t + 0.06), R.y + 1.72
                vpoly(R.mesh, "plastic_white" if self.painted(e) else "int_wall_charcoal", shapely.transform(g, lambda c: c + (-t / 2, base)), e.at(e.L / 2), e.n, 0.004)
                self.B.words.append(obb(*e.at(e.L / 2), t / 2 + 0.03, 0.1, e.yaw, base - 0.03, base + 0.2))
                break

    # -- what hangs there ---------------------------------------------------------------------------------------------------------
    def hang(self, R):
        """All rows of a room (HANG)."""
        k = R.s.opts.get("plan")
        for i, (p, row) in enumerate(HANG[self.lv].get(k, ())):
            w, a, b = self.blank(R, p)
            if w is None:                                                       # on a wall of another part of this room
                continue
            G = [(t[0], int(t[1:] or 1)) for t in row.split()]
            L = [n * WIDE[c] + (n - 1) * GAP for c, n in G]
            gap = (b - a - sum(L)) / (len(G) + 1)
            if gap < (0.4 if "E" in row else 0.1):
                self.B.notes.append(f"{self.lv} {k}: no room for {row} at {p}: {b - a:.2f} m")
                continue
            s = a + gap
            for (c, n), l in zip(G, L):
                dict(E=self.extinguisher, B=self.board, F=self.prints, P=self.posters)[c](R, w, s, n)
                s += l + gap
            self.hung.add((k, i))

    def fix(self, R, w, s, name, side=0.0, front=0.05):
        """Hangs a prop on a wall. Nothing comes beside or in front of it later; it does not count as furniture that may block a way."""
        b = props.size(name)[0]
        e = w.piece(s, b + 0.04)
        if R.stand(e, name, e.L / 2, solid=False, doors=False):
            self.B.words.append(obb(*e.at(e.L / 2, front / 2), b / 2 + side, front / 2, e.yaw, R.y + 0.9 - (0.85 if side else 0.0), R.y + 2.05))
            return True
        self.B.notes.append(f"{self.lv} {R.s.opts.get('plan')}: no room for {name} at {self.B.frame.world(w.at(s))}")
        return False

    def extinguisher(self, R, w, s, n):
        """With plain wall on both sides, and nothing in front."""
        self.fix(R, w, s + WIDE["E"] / 2, "extinguisher", 0.4, 0.5)

    def board(self, R, w, s, n):
        self.fix(R, w, s + WIDE["B"] / 2, self.boards[R.s.type != "lobby"])

    def posters(self, R, w, s, n):
        for i in range(n):
            if self.fix(R, w, s + WIDE["P"] / 2 + i * (WIDE["P"] + GAP), f"poster_{self.deck[0]:02d}"):
                self.S.F.hung.append(self.deck.pop(0))

    def prints(self, R, w, s, n):
        """Square frames side by side, one scene runs through all of them. Above a low shelf they hang higher."""
        a, m = WIDE["F"], R.mesh
        L = n * a + (n - 1) * GAP
        low = [o[7] for o in R.occ if 0.9 < o[7] < 1.3 and (lambda d, t: d < o[3] + 0.2 and s - o[2] < t < s + L + o[2])(*w.near(np.array(o[:2])))]
        y = max([1.14] + [h + 0.2 for h in low])
        self.scenes += 1
        art = scene(self.lv, L, a, L * (0.18, 0.5, 0.82, 0.34, 0.66)[self.scenes * 2 % 5], self.lv * 100 + self.scenes)[::-1]
        for i in range(n):
            x = i * (a + GAP)
            e = w.piece(s + x + a / 2, a)
            put = lambda g, mat, d: vpoly(m, mat, shapely.transform(g, lambda c: c + (-x, R.y + y)), e.p, e.n, d)
            sheet, inner = box(x, 0, x + a, a), box(x + 0.075, 0.075, x + a - 0.075, a - 0.075)
            vsolid(m, "metal_black", shapely.transform(shapely.difference(sheet, shapely.buffer(sheet, -0.022, **MITRE)), lambda c: c + (-x, R.y + y)), e.p, e.n, 0.0, 0.026)
            put(shapely.difference(shapely.buffer(sheet, -0.022, **MITRE), inner), "paper_white", 0.012)
            for g, mat in art:                                                  # from front to back, each layer without what stands in front of it: all in one plane
                v = multi(polygons(shapely.intersection(inner, g, **G1)))
                if not v.is_empty:
                    put(v, mat, 0.012)
                    inner = multi(polygons(shapely.difference(inner, g, **G1)))
            self.B.words.append(obb(*e.at(a / 2), a / 2 + 0.02, 0.1, e.yaw, R.y + y, R.y + y + a))

    # -- rooms ------------------------------------------------------------------------------------------------------------------
    def corridor(self, R):
        k, B = R.s.opts["plan"], self.B
        if R.area < 3:                                                          # a strip beside the open stair
            return
        key, at = NUMBER[self.lv]
        if key == k:
            w, s = self.wall(R, at, 1.0)
            if w is not None:
                self.large(R, w, s, 0.95, 1.25, str(self.lv))
        for room, at, lines in WAYS[self.lv]:
            if room == k:
                w, s = self.wall(R, at, 1.2)
                if w is None:
                    B.notes.append(f"{self.lv}: no wall for {lines}")
                    continue
                self.words(R, w, s, 0.68 if key == k else 1.92, lines, 0.105 if k == "corr" else 0.15, dark=not self.painted(w.all))
        if k == "corr" and self.lv in WORD:
            w, a, b = self.blank(R, WORD[self.lv][0])
            if w is not None:
                self.large(R, w, (a + b) / 2, 1.3, 0.5, WORD[self.lv][1])
        self.flats(R)
        for name, x, z, a in THINGS.get((self.lv, k), THINGS.get((0 if self.lv < 7 else 7, k), ())):
            self.set(R, name, x, z, a)
        self.hang(R)

    def set(self, R, name, x, z, a=None):
        """Puts a prop at a place on the plan (heading a in degrees), or with its back to the wall next to it."""
        if a is None:
            b = props.size(name)[0]
            w, s = self.wall(R, (x, z), b, 1.6)
            ok = w is not None and R.stand(w.piece(s, b), name, b / 2)
        else:
            ok = R.put(name, self.S.pt((x, z)), math.radians(a) - self.B.frame.theta)
        if not ok:
            self.B.notes.append(f"{self.lv}: no room for {name} at {x}, {z}")

    def lobby(self, R):
        """The number of the storey on the coloured wall, two armchairs across from it."""
        A = self.style
        key, at = NUMBER[self.lv]
        w, s = self.wall(R, at, 1.0)
        if w is not None:
            self.large(R, w, s, 0.95, 1.5, str(self.lv))
        w, s = self.wall(R, (-254.7, 159.2), 1.5)
        if w is not None:                                                       # close to the corridor, so that the lift stays free
            for s in (w.L - 1.7, w.L - 0.86):
                if not R.stand(w.piece(s, 0.8), f"armchair_{A.sofa}", 0.4, 0.05):
                    self.B.notes.append(f"{self.lv}: no room for a chair in the lobby")
        self.set(R, "planter_tall_a", -260.2, 160.75)
        self.hang(R)
        F.bins(R)

    def lounge(self, R):
        """Seats round the glass in the floor (3), a circle of sofas (5), a place to read on the gallery (4 and 6)."""
        self.set_up(R)
        for b in self.stood:
            c = Polygon([(b[0] + b[4] * i * b[2] - b[5] * j * b[3], b[1] + b[5] * i * b[2] + b[4] * j * b[3]) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            if c.intersects(R.net):
                R.take(b)
        self.flats(R)
        if R.s.shaft:
            return
        if self.lv in (3, 5):
            w, _ = self.wall(R, (-226.2, 152.5), 1.5)
            self.fix(R, w, w.L / 2, "screen_tv")
        else:
            self.rail(R)
        self.hang(R)

    def rail(self, R):
        """Glass round the opening in the floor of the gallery, from corner to corner. Where two sides meet they share a round post."""
        B, y = self.B, R.y
        for o in self.S.parts("void"):
            c = shapely.get_coordinates(shapely.buffer(o.poly, 0.05, **MITRE).exterior)
            for a, b in zip(c, c[1:]):
                q = shapely.get_coordinates(shapely.intersection(LineString([a, b]), shapely.buffer(R.s.poly, 0.02, **MITRE)))
                if len(q) > 1:
                    B.railing(self.fl, q[0], q[-1], "glass")
            for p in c[:-1]:
                if R.net.distance(Point(p)) < 0.02:
                    m = B.palette["rail_metal"]
                    R.mesh.cylinder(m, *p, y, y + 1.07, 0.036, 14)
                    R.mesh.disc(m, p[0], y + 1.07, p[1], 0.036, 14)

    def set_up(self, R):
        """Places the furniture of the lounge once, over both parts of it: below the ceiling and below the opening."""
        if self.stood is not None:
            return
        S, A = self.S, self.style
        parts = [s for s in S.parts("lounge") if s.net is not None]
        q = copy.copy(R)
        q.net = shapely.buffer(shapely.buffer(shapely.union_all([p for s in parts for p in s.parts], **G1), 0.02, **MITRE), -0.02, **MITRE)
        shapely.prepare(q.net)
        q.plain, q.occ, q.ids, q.keep, q.E, q.doors = False, [], [], [], [], []
        for s in parts:
            r = R if s is R.s else type(R)(self.fl, s)
            q.E += r.E
            q.keep += r.keep
            q.doors += r.doors
        th = math.degrees(self.B.frame.theta)
        yaw = lambda a: math.radians(a - th)
        lost = []

        def put(name, x, z, a, **kw):
            if not q.put(name, S.pt((x, z)), yaw(a), **kw):
                lost.append(name)

        def stand(name, x, z, need=0.5):
            w, s = self.wall(q, (x, z), need, 1.5)
            b = props.size(name)[0]
            if w is None or not q.stand(w.piece(s, b), name, b / 2):
                lost.append(name)
        if self.lv == 3:
            g = Polygon(S.pt([(-221.274, 153.371), (-220.433, 154.958), (-222.667, 156.205), (-223.523, 154.627)]))
            q.take_poly(shapely.buffer(g, 0.22, **MITRE), 0.4, 0.4)
            stand(f"sofa_{A.sofa}", -221.9, 151.0, 1.9)
            put("table_low_a", -223.02, 151.94, 51)
            put(f"armchair_{A.arm}", -223.9, 152.6, 48)
            put(f"armchair_{A.sofa}", -220.12, 156.5, 262)
            stand("shelf_low", -221.4, 157.95, 1.0)
        elif self.lv == 5:
            c, u, v = np.array(MIDDLE), np.array((0.986, -0.168)), np.array((0.168, 0.986))
            for n, o, a in ((f"sofa_{A.sofa}", u * 1.42, 260), (f"sofa_{A.arm}", -u * 1.42, 80), (f"armchair_{A.sofa}", v * 1.86, 350), ("table_low_b", u * 0, 80)):
                put(n, *(c + o), a)
            stand("table_high", -222.3, 150.5, 0.9)
            put("stool_bar", -221.45, 151.95, 325)
            put("stool_bar", -222.95, 151.75, 45)
        else:
            stand("planter_tall_b", -223.2, 150.5)
        if self.lv in (3, 5):
            stand("planter_tall_a", -219.8, 157.3)
        self.stood = list(q.occ)
        if lost:
            self.B.notes.append(f"{self.lv}: no room in the lounge for {', '.join(lost)}")

    def vestibule(self, R):
        """Between the corridor and a stair, or the roof."""
        self.hang(R)
