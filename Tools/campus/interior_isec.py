"""ISEC: an atrium six storeys high between a curved office pod and a straight laboratory bar, and in it a white winding stair that stands free.

Plan axes: x from the pod in the south-west to the lab bar in the north-east, z from the north-west door to the south-east door. The room plan is
the architects' own (levels 1, 2 and 4 are published), fitted to the outline of the game: the lab bar matches to 20 cm, the pod is a little
narrower here. Two sets of axes help: `pod(s, k)` runs s metres along the balcony of the pod and k metres away from the atrium, `wing(u, v)` follows
the north-west wing of the bar, which is turned by 15 degrees.
Sources and what is our own: docs/research/interiors.md.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import interior_furnish as F
import interior_kit as K
import interior_props as props
import interior_sets as S
import steps
from interior_builder import Builder
from interior_geom import TAG, fwd, polygons, rect, right, yaw_of
from interior_hero import Draw
from interior_room import is_wall, obb

WHITE, CHAR, LIME, TEAL = "drywall_white", "int_wall_charcoal", "int_wall_lime", "int_wall_teal"
STONE, CARPET, WALNUT, OAK, BOARD = "terrazzo_light", "int_carpet_charcoal", "wood_panel_walnut", "wood_oak", "concrete_board"
STEEL, INOX, SKY, BAND = "metal_white", "bld_frame_silver", "int_skylight", "bld_panel_slate"
RED, WINE, PINK, PLUM = "fabric_red", "int_fabric_burgundy", "int_fabric_pink", "int_fabric_plum"
PALETTE = dict(floor_lobby=STONE, floor_hall=CARPET, floor_class="carpet_grey", carpet="carpet_grey", floor_lab="resin_floor", ceil_lobby=WHITE, ceil_open="ceiling_exposed",
               rail="glass", rail_metal=INOX, frame="metal_black", door="door_wood", door_class="door_wood_glass", light=(1.0, 0.95, 0.88), lockers=False)
WARM, DAY = (1.0, 0.86, 0.66), (0.93, 0.97, 1.0)
UP = (2, 3, 4, 5, 6)


# ---------------------------------------------------------------- lines of the plan

def unit(x, z):
    return np.array((x, z), float) / math.hypot(x, z)


E0, D1, D2 = np.array((16.4, 43.0)), unit(5.0, 10.1), unit(8.2, 14.6)       # bend in the balcony, its direction before and after it
N1, N2 = np.array((D1[1], -D1[0])), np.array((D2[1], -D2[0]))                # towards the atrium
WO, WU, WV = np.array((21.83, 6.94)), np.array((0.9658, -0.2593)), np.array((0.2593, 0.9658))


def pod(s, k):
    return tuple(E0 + D2 * s - N2 * k)


def wing(u, v):
    return tuple(WO + WU * u + WV * v)


def wings(u0, v0, u1, v1):
    return [wing(u0, v0), wing(u1, v0), wing(u1, v1), wing(u0, v1)]


IG = [(31.4, 16.48), (33.9, 25.5), (36.0, 34.8), (37.1, 46.0), (37.1, 59.3)]                               # glass between desks and laboratories
LS = [(41.9, 21.5), (44.3, 34.4), (45.7, 48.5), (45.9, 59.3)]                                               # wall between laboratories and their side rooms
F1 = [(34.0, 23.4), (36.7, 32.9), (37.8, 42.6), (38.1, 52.6), (37.9, 62.3)]                                # fronts of the classrooms
W1 = [(8.4, 0.0), (7.6, 10.4), (6.3, 22.0), (6.0, 33.9)]                                                    # offices of the pod, north-west half


def at(line, z):
    """x of a line at z."""
    return float(np.interp(z, [p[1] for p in line], [p[0] for p in line]))


def part(line, z0, z1):
    """The line between two values of z, from z0 to z1."""
    lo, hi = min(z0, z1), max(z0, z1)
    p = [(at(line, lo), lo)] + [q for q in line if lo + 0.05 < q[1] < hi - 0.05] + [(at(line, hi), hi)]
    return p if z0 < z1 else p[::-1]


def spline(pts, step=0.9):
    """Smooth curve through the points (Catmull-Rom)."""
    P = np.array(pts, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for a, b, c, d in zip(P, P[1:], P[2:], P[3:]):
        n = max(1, round(np.hypot(*(c - b)) / step))
        for t in np.arange(n) / n:
            out.append(tuple(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)))
    return out + [tuple(P[-2])]


CW = spline([(22.70, 10.86), (26.81, 23.67), (29.32, 35.89), (30.35, 45.0), (30.62, 54.0), (30.62, 62.66)], 3.1)      # curtain wall of the lab bar


def bend(a, c, b, n=6):
    """Curve from a to b that is drawn towards the corner c."""
    a, b, c = (np.array(q, float) for q in (a, b, c))
    return [tuple((1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b) for t in np.linspace(0, 1, n + 1)]


ROOM = spline([(18.0, 21.9), (18.15, 24.0), (17.8, 26.4), (16.9, 28.8), (15.4, 30.8), (13.5, 32.2), (11.4, 32.9)], 1.15)       # round glass room of the pod
DRUM = spline([(18.04, 12.19), (19.3, 15.5), (20.4, 19.6), (21.0, 24.0), (20.7, 28.2), (19.1, 31.6), (16.4, 33.9), (13.2, 35.1), (9.5, 35.55), (5.5, 35.3), (1.69, 34.21)], 0.95)
K0 = E0 + D2 * ((59.3 - E0[1]) / D2[1])                                      # corner of the balcony in the south-east
CORNER = bend(K0 - D2 * 1.9, K0, K0 + (1.7, 0.0))
EDGE = [(11.4, 32.9), tuple(E0)] + CORNER + [(at(CW, 59.3), 59.3)]           # edge of the pod's balconies
VOID = Polygon(part(CW, 18.6, 59.3) + EDGE[::-1][1:] + ROOM[::-1][1:] + [(18.0, 20.3)])
HEAD, TOE = 19.2, 29.0                                                        # wide stair between levels 1 and 2: its top and its foot
WIDE = (21.4, 24.9)                                                           # and its x range
_low = [p for p in DRUM if TOE + 0.2 < p[1] and p[0] > 13.0 and p[1] < 35.2]
PARAPET = [(WIDE[0], HEAD), (WIDE[0], TOE), (20.45, TOE)] + _low + [(12.7, 35.27)]
VOID2 = Polygon(part(CW, HEAD, 59.3) + EDGE[::-1][1:-1] + PARAPET[::-1])
BLOCK = Polygon([(at([(19.3, 15.5), (20.4, 19.6)], HEAD), HEAD)] + [p for p in DRUM if HEAD < p[1] < TOE and p[0] > 13] + [(20.45, TOE), (WIDE[0] - 0.105, TOE), (WIDE[0] - 0.105, HEAD)])     # between the drum and that stair
KL = 3.494                                                                    # the lifts open towards the atrium on this line of the pod
# facade of the pod's south-east half, one office between each pair of points
RIM = [(0.37, 34.62), (0.35, 37.62), (0.55, 40.85), (1.08, 44.05), (1.87, 47.19), (2.88, 50.26), (4.19, 53.23), (5.76, 56.06), (7.52, 58.75), (9.77, 61.06), (12.18, 63.23), (14.71, 65.14),
       (17.76, 66.15), (20.83, 67.05), (23.89, 66.98), (25.61, 65.34)]


def inset(i, d):
    """Point d metres inside the corner i of RIM."""
    a, b, c = (np.array(RIM[j]) for j in (i - 1, i, i + 1))
    n = [np.array((v[1], -v[0])) / np.hypot(*v) for v in (b - a, c - b)]
    return tuple(b + (n[0] + n[1]) / (1 + n[0] @ n[1]) * d)


# the winding stair -------------------------------------------------------------------------------------------------------
AXIS = np.array((18.75, 39.4))                                                # its middle
R0, R1 = 1.55, 3.35                                                           # treads reach from here to there
LAND = math.atan2(-N1[1], -N1[0])                                             # direction of the landings, towards the lifts
HALF, REST, RISERS = math.radians(20.0), math.radians(24.0), 27
TREAD = (2 * math.pi - 2 * HALF - REST) / (RISERS - 2)
GATE = AXIS - N1 * ((AXIS - E0) @ N1)                                         # middle of the landing's edge on the balcony
WAY = 1.02                                                                    # half the width of the way from the balcony to the stair


def lights(step=3.0, k=5.0, kind="panel", **kw):
    return dict(kind=kind, step=step, k=k, **kw)


# ---------------------------------------------------------------- storeys

def draw(plan):
    B = Builder(plan, PALETTE)
    B.default_draw = 70.0
    for lv in B.floors:
        B.section(lv, draw=90.0)
    B.section("stair", "winding stair", 1, 130.0)
    B.section("atrium", "atrium", 1, 130.0)
    for fl in B.floors.values():
        close_bends(fl)
    ground(Draw(B, 1))
    for lv in UP:
        upper(Draw(B, lv))
    B.later.append(lambda: winding(B))
    B.later.append(lambda: wide_stair(B))
    B.later.append(lambda: atrium(B))
    B.later.append(lambda: off_glass(B))
    return B


def close_bends(fl):
    """Pieces of a curved wall that meet at a small angle leave a thin open wedge on the outside of the bend. Here every piece runs on to the mitre,
    and corners of a room that lie less than 4 mm apart become one: such slivers catch the light and show as bright hairlines."""
    plain, plain_finish = fl.derive, fl.finish

    def tidy(ring):
        c = [ring.coords[0]]
        for q in ring.coords[1:-1]:
            if math.dist(q, c[-1]) > 0.004:
                c.append(q)
        while len(c) > 3 and math.dist(c[0], c[-1]) <= 0.004:
            c.pop()
        return c

    def finish():
        plain_finish()
        for s in fl.spaces:
            for i, g in enumerate(s.parts):
                q = Polygon(tidy(g.exterior), [tidy(r) for r in g.interiors])
                if q.is_valid and abs(q.area - g.area) < 0.05:
                    s.parts[i] = q
            s.net = max(s.parts, key=lambda g: g.area) if s.parts else None

    def derive():
        plain()
        real = [w for w in fl.walls if w.style != "open"]
        ends = [(w, e) for w in real for e in (0, 1)]
        if not ends:
            return
        pts = shapely.points(np.array([(w.p, w.q)[e] for w, e in ends]))
        for i, j in zip(*shapely.STRtree(pts).query(pts, predicate="dwithin", distance=0.006)):
            (w, e), (o, _) = ends[i], ends[j]
            s = abs(w.d[0] * o.d[1] - w.d[1] * o.d[0])
            if o is not w and 0.002 < s <= 0.15:
                w.ext[e] = max(w.ext[e], o.t / 2 * s / (1 + math.sqrt(1 - s * s)) + 0.0004)
    fl.derive, fl.finish = derive, finish


def off_glass(B):
    """Takes screens and posters down again that the shared furniture code has hung in front of a window (it takes them for low furniture)."""
    panes = {lv: [(np.asarray(w[0], float), np.asarray(w[1], float), w[2], w[3]) for w in fl.windows] +
             [(w.at(o.s0), w.at(o.s1), o.y0, o.y1) for w in fl.walls for o in w.ops if o.kind == "glass"] for lv, fl in B.floors.items()}

    def hidden(i):
        m = props.meta(i[0]) if is_wall(i[0]) else None
        if not m:
            return False
        lo, hi, p, r = m["bounds"]["min"], m["bounds"]["max"], np.array((i[1], i[3])), right(i[4])
        for a, b, y0, y1 in panes.get(i[8], ()):
            L = max(math.dist(a, b), 1e-6)
            d = (b - a) / L
            s = (p - a) @ d
            if abs(d @ r) > 0.97 and abs((p - a) @ np.array((-d[1], d[0]))) < 0.3 and min(s + hi[0], L) - max(s + lo[0], 0) > 0.03 and min(hi[1], y1) - max(lo[1], y0) > 0.03:
                return True
        return False
    B.inst[:] = [i for i in B.inst if not hidden(i)]


def across(D, line, z, x1=57.0, tilt=0.0):
    """Wall across the lab bar from a line at z to the north-east front, moved so that it meets the front beside the windows."""
    a = np.array((at(line, z), z))
    b = np.array((x1, z + tilt * (x1 - a[0])))
    s = D._shift(a, b, np.array((0.0, 1.0)))
    return (at(line, z + s), z + s), (x1, float(b[1]) + s)


def lean(z):
    """How much the cross walls of the bar are turned: 14 degrees at the north-west end, none in the south-east."""
    return -0.25 * float(np.clip(1 - (z - 20.0) / 32.0, 0, 1))


def west(D, z):
    """Cross wall of an office on the west side of the pod."""
    s = D._shift(np.array((-0.5, z)), np.array((at(W1, z), z)), np.array((0.0, 1.0)))
    return z + s


def upper(D):
    """Levels 2 to 6: offices and meeting rooms in the pod, laboratories in the bar, the atrium between them."""
    lv, fl, B = D.lv, D.fl, D.B
    n = lambda k: f"{lv}{k:02d}"
    D.open_floor("balcony", "Atrium Gallery", floor=CARPET, ceil=WALNUT, ceil_h=3.35, light=discs(A1, 2.4), furnish=lambda R: gallery_seats(R, lv), loot=0.8)
    for g in ([(17.5, 12.6), (17.9, 11.9), (22.9, 10.5), (23.2, 11.6), (18.3, 13.1)], [(25.0, 61.7), (31.0, 61.7), (31.0, 63.5), (25.0, 63.5)]):
        D.area(g, "balcony", "Atrium Gallery", floor=CARPET, ceil=WHITE, ceil_h=0, light=False, furnish=False, loot=0)
    pod_north(D, n)
    pod_south(D, n)
    bar(D, n)
    # the void comes last: nothing may reach into it
    sky = dict(shaft=True) if lv < 6 else dict(shaft=False, ceil=WALNUT, ceil_h=0)
    if lv == 6:
        sky["ceil_poly"] = shapely.difference(VOID, shapely.union_all([o for _, _, o in ovals()]))
    gate = [GATE - D1 * (WAY + 0.03), GATE + D1 * (WAY + 0.03)]
    gates = [[tuple(gate[0]), tuple(gate[1])]]
    if lv == 2:
        gates += [[(WIDE[0], HEAD), (WIDE[1], HEAD)], PARAPET]
    D.void(VOID2 if lv == 2 else VOID, gates=[LineString(g) for g in gates], wall=WHITE, accent=(BAND, math.pi / 2), opts=dict(fascia=WHITE), **sky)
    fl.fittings.append(edges)


def pod_north(D, n):
    lv, fl = D.lv, D.fl
    w2 = lambda z: at(W1, z) + 2.0
    # offices along the west front
    cut = [west(D, z) for z in (10.4, 13.65, 16.9, 20.1, 24.7, 29.1, 33.75)]      # where the front has piers
    for i, (a, b) in enumerate(zip(cut, cut[1:])):
        big = i == 5
        D.room([(-1, a), (at(W1, a), a), (at(W1, b), b), (-1, b)], "conference" if big else "office", "Meeting Room" if big else "Faculty Office", n(12 + 2 * i), door=(at(W1, (a + b) / 2 + 0.9), (a + b) / 2 + (0.9 if not big else 0)),
               glass=big, accent=(PLUM_WALL[lv % 3], "long") if big else None)
    z0, z1 = cut[0], cut[-1]
    D.area([(at(W1, z0), z0), (at(W1, 22.0), 22.0), (at(W1, z1), z1), (w2(z1), z1), (w2(22.0), 22.0), (w2(z0), z0)], "corridor", "Faculty Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.75)
    # the round end: two rooms, and the corridor turns before them
    D.room([(-1, -1), (9.4, -1), (9.4, 8.4), (at(W1, 8.4), 8.4), (at(W1, z0), z0), (-1, z0)], "openoffice", "Graduate Office", n(8), door=(8.6, 8.4), glass=True)
    D.room([(9.4, -1), (19, -1), (19, 8.4), (9.4, 8.4)], "conference", "Wellness Room" if lv == 4 else "Conference Room", n(10), door=(14.4, 8.4), glass=True)
    D.area(Polygon([(at(W1, 8.4), 8.4), (12.4, 8.4), (12.4, z0), (at(W1, z0), z0)]), "corridor", "Faculty Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.75)
    name = {2: ("reception", "ISEC Administration"), 3: ("openoffice", "Research Staff"), 4: ("openoffice", "Postdoctoral Offices"), 5: ("openoffice", "Research Staff"), 6: ("openoffice", "Institute Offices")}[lv]
    D.room([(12.4, 8.4), (19, 8.4), (18.04, 12.19), (18.0, 19.8), (12.4, 19.8)], "openoffice", name[1], n(1), door=[(12.4, 9.4), (18.0, 16.4), (14.2, 19.8)], glass=True, ceil="ceiling_exposed", ceil_h=0,
           light=lights(3.1, 5.0, "strip"))
    # core: restrooms, then the cross passage to the gallery
    D.room([(w2(z0), z0), (12.4, z0), (12.4, 15.1), (w2(15.1), 15.1)], "restroom", "Women's Restroom", n(2), door=(w2(13.6), 13.6))
    D.room([(w2(15.1), 15.1), (12.4, 15.1), (12.4, 19.8), (w2(19.8), 19.8)], "restroom", "Men's Restroom", n(6), door=(w2(16.6), 16.6))
    D.area([(w2(19.8), 19.8), (18.0, 19.8), (18.0, 21.9), (w2(21.9), 21.9)], "corridor", "Faculty Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.75)
    D.room([(w2(21.9), 21.9), (12.4, 21.9), (12.4, 25.0), (w2(25.0), 25.0)], "restroom", "All-Gender Restroom", n(4), door=(w2(23.4), 23.4))
    D.room([(w2(25.0), 25.0), (12.4, 25.0), (12.4, 27.4), (w2(27.4), 27.4)], "copy", "Copy and Print", n(3), door=(w2(26.2), 26.2))
    D.room([(12.4, 21.9)] + ROOM + [(w2(32.9), 32.9), (w2(27.4), 27.4), (12.4, 27.4)], "conference", "Glass Conference Room", n(5), door=[(13.6, 21.9), (9.2, 32.9)], glass=True, floor="carpet_grey",
           ceil=WHITE, ceil_h=3.3, light=lights(2.7, 4.6), furnish=round_room, opts=dict(glass_top=3.2))


PLUM_WALL = (TEAL, LIME, "int_wall_slate")


def pod_south(D, n):
    lv, fl = D.lv, D.fl
    m = len(RIM)
    # one office between each pair of facade joints
    for i in range(1, 11):
        g = [inset(i, -0.6), inset(i + 1, -0.6), inset(i + 1, 4.4), inset(i, 4.4)]
        a, b = np.array(inset(i, 4.4)), np.array(inset(i + 1, 4.4))
        D.room(g, "office", "Faculty Office", n(35 + 2 * i), door=tuple(a + (b - a) * (0.3 if i % 2 else 0.7)), opts=dict(axis=axes(b - a)))
    inner = [(16.78, 61.19), (18.95, 61.41), (21.1, 61.63), (23.2, 61.85)]
    for i, (a, b) in enumerate(zip(inner, inner[1:])):
        o = [np.array(RIM[11 + i]), np.array(RIM[12 + i])]
        D.room([tuple(o[0] + (o[0] - a) * 0.12), tuple(o[1] + (o[1] - b) * 0.12), b, a], "office", "Faculty Office", n(57 + 2 * i), door=((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), opts=dict(axis=axes(np.subtract(b, a))))
    D.area([(23.2, 61.85), (24.0, 69), (27, 67), (25.84, 61.85)], "balcony", "Window Nook", floor=CARPET, ceil=WALNUT, ceil_h=3.35, light=discs(A2), furnish=lambda R: gallery_seats(R, lv))
    out, inn = [inset(i, 4.4) for i in range(1, 12)], [inset(i, 6.4) for i in range(1, 12)]
    D.area(out + [(23.2, 61.85), (23.2, 59.75)] + inn[::-1], "corridor", "Pod Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.75)
    # between the corridor and the balcony: lifts, small rooms, the long conference room
    core = Polygon(inn[1:] + [(22.0, 59.75), pod(15.6, 2.3), pod(8.5, 2.3), pod(8.5, KL), pod(-3.55, KL)])
    cut = lambda a, b: max(polygons(core.intersection(Polygon([pod(a, -9), pod(b, -9), pod(b, 30), pod(a, 30)]))), key=lambda p: p.area)
    ax = axes(D2)
    q = lambda s: LineString([pod(s, 4), pod(s, 30)]).intersection(LineString(inn))
    door = lambda s: (q(s).x, q(s).y)
    D.room(cut(-3.55, 3.0).union(Polygon([inn[1], pod(-3.55, KL), pod(-3.4, 9)]).intersection(core)), "copy", "Copy and Print", n(30), door=door(1.6), opts=dict(axis=ax))
    D.room(cut(3.0, 5.75), "conference", "Huddle Room", n(31), door=[pod(3.8, KL)], glass=True, opts=dict(axis=ax), accent=(LIME, "long"))
    D.room(cut(5.75, 8.5), "study", "Project Room", n(33), door=[pod(6.6, KL), door(7.2)], glass=True, opts=dict(axis=ax))
    D.room(cut(8.5, 15.6), "conference", "Conference Room", n(32), door=[pod(9.4, 2.3), door(10.6)], glass=True, floor="carpet_grey", accent=("wood_panel_walnut", "long"), furnish=long_table, opts=dict(axis=ax, glass_top=2.9))
    D.area(Polygon([pod(-3.55, KL), pod(8.5, KL), pod(8.5, 2.3), pod(8.5, 1.2), pod(-3.55, 1.2)]), "lobby", "Elevator Lobby", floor=CARPET, wall=CHAR, ceil=WALNUT, ceil_h=3.35, light=discs(A2), furnish=False)
    # the place between the two halves
    D.area([(-1, 33.75), (8.02, 33.75), (8.03, 32.9), (11.4, 32.9), tuple(E0 - D1 * 3.5), pod(-3.55, 1.2), pod(-3.55, KL), inn[1], inn[0], out[0], (-1, 37.62)], "commons", "Break Area", floor=CARPET, wall=WHITE,
           accent=(CHAR, "all"), ceil=WALNUT, ceil_h=3.35, light=discs(A1), furnish=lambda R: break_area(R, lv))


def axes(d):
    d = np.asarray(d, float) / np.hypot(*d)
    return (tuple(d), (-d[1], d[0]))


LABS = {2: ("Bioengineering Laboratory", "Tissue Engineering Laboratory", "Biomaterials Laboratory"), 3: ("Chemistry Laboratory", "Chemical Biology Laboratory", "Spectroscopy Laboratory"),
        4: ("Neuroscience Laboratory", "Molecular Biology Laboratory", "Imaging Laboratory"), 5: ("Environmental Engineering Laboratory", "Water Quality Laboratory", "Sensors Laboratory"),
        6: ("Autonomous Systems Laboratory", "Human-Robot Laboratory", "Computation Laboratory")}
SIDE = ("Cell Culture", "Microscopy", "Cold Room", "Instrument Room", "Chemical Storage", "Tissue Culture", "Glass Wash", "Dark Room")
DESK = (("office", "Research Office"), ("conference", "Meeting Room"), ("office", "Research Office"), ("study", "Quiet Room"))            # the same on storey 6, which has no wet laboratories
DRY = {2: "Computation Teaching Lab", 3: "Dry Laboratory", 4: "Data Laboratory", 5: "Dry Laboratory", 6: "Robotics Studio"}


def bar(D, n):
    lv = D.lv
    wet, lab_floor = lv < 6, "resin_floor" if lv < 6 else "carpet_grey"
    side = lambda i, name=None: ("lab", name or SIDE[i % 8]) if wet else DESK[i % 4]
    work = benches if wet else suite
    # desks behind the curtain wall, laboratories behind them
    desks = D.room(Polygon(part(CW, 17.0, 59.3) + part(IG, 59.3, 16.48) + [(30.0, 15.0)]), "openoffice", "Write-Up Area", n(70), glass=True, floor="carpet_grey", ceil=WHITE, ceil_h=3.35, light=lights(3.0, 5.0),
                   furnish=writeup, opts=dict(glass_top=3.2, axis=((0, 1), (-1, 0))))
    m = 38.2
    body = Polygon(IG + LS[::-1] + [(43.82, 20.98), wing(17.4, 11.7)])
    a, b = Draw.pt(D, (at(IG, m), m)), (at(LS, m), m + lean(m) * 8.6)
    for g, k, t in ((shapely.intersection(body, Polygon([(20, 0), (60, 0), (60, m - 1.0), b, tuple(a), (20, m)])), 72, 0), (shapely.intersection(body, Polygon([(20, m), tuple(a), b, (60, m - 1.0), (60, 90), (20, 90)])), 74, 1)):
        zs = ((22.6, 33.0) if t == 0 else (41.6, 50.0, 57.2))
        D.room(g, "lab", LABS[lv][t], n(k), door=[(at(IG, z), z) for z in zs] + ([wing(12.5, 11.7), ((at(IG, m) + at(LS, m)) / 2 - 2.6, m)] if t == 0 else [(40.0, 59.3)]), glass=True, floor=lab_floor,
               ceil="ceiling_exposed", ceil_h=0, accent=(LIME, math.pi / 2), light=False, furnish=work, opts=dict(glass_top=3.2, axis=((0, 1), (-1, 0))))
    # side rooms along the north-east front
    cuts = [((41.9, 21.5), (57.0, 17.42))] + [across(D, LS, z, tilt=lean(z)) for z in (27.6, 34.0, 40.6, 47.0, 53.2)] + [((at(LS, 59.3), 59.3), (57.0, 59.3))]
    for i, ((a, b), (c, d)) in enumerate(zip(cuts, cuts[1:])):
        D.room([a, b, d, c] if i else [a, (46.86, 20.158), d, c], *side(i + lv), n(80 + 2 * i), door=(at(LS, (a[1] + c[1]) / 2), (a[1] + c[1]) / 2), opts=dict(small=True, axis=((0, 1), (-1, 0))))
    # north-west wing
    D.area(wings(-0.6, 8.9, 27.0, 11.7), "corridor", "Laboratory Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.9)
    D.area(wings(-0.2, 6.9, 6.4, 8.95), "corridor", "Laboratory Corridor", floor="carpet_grey", wall=LIME, ceil=WHITE, ceil_h=2.9, opts=dict(quiet=True))
    D.area(wings(6.4, -1.0, 8.6, 8.95), "corridor", "Laboratory Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.9, opts=dict(quiet=True))
    D.room(wings(-2.0, -1.0, 6.4, 3.72), "conference", "Group Room", n(71), door=wing(6.4, 1.9), glass=True, opts=dict(axis=axes(WU)))
    D.room(wings(8.6, -1.0, 20.6, 8.9), "makerspace" if lv == 6 else "complab", DRY[lv], n(73), door=[wing(8.6, 6.6), wing(18.8, 8.9)], glass=True, ceil="ceiling_exposed", ceil_h=0, opts=dict(axis=axes(WU)),
           light=lights(3.1, 5.0, "strip"))
    D.room(wings(20.6, -1.0, 28.0, 4.4), *side(0, "Microscopy Suite"), n(75), door=wing(20.6, 2.4), opts=dict(small=True, axis=axes(WU)))
    D.room(wings(20.6, 4.4, 28.0, 8.9), *(("lab", "Instrument Room") if wet else ("server", "Server Room")), n(77), door=wing(22.6, 8.9), opts=dict(small=True, axis=axes(WU)))
    D.shaft(wings(18.3, 11.7, 22.35, 15.4), "Freight Elevator")
    D.room(Polygon(wings(17.4, 11.7, 18.3, 15.4)).union(Polygon(wings(17.4, 15.3, 22.35, 19.24))).union(Polygon(wings(22.3, 18.4, 28.0, 19.24))), *(("lab", "Autoclave Room") if wet else ("storage", "Equipment Store")), n(79), door=wing(17.4, 17.2), opts=dict(small=True, axis=axes(WU)))
    # south-east core
    X = 30.0
    D.area([(X, 59.3), (57, 59.3), (57, 62.3), (33.8, 62.3), (33.8, 62.65), (X, 62.65)], "corridor", "South Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.9)
    D.area([(X, 59.3), (33.8, 59.3), (33.8, 62.65), (X, 62.65)], "lobby", "South Stair Lobby", floor=CARPET, wall=LIME, ceil=WHITE, ceil_h=2.9, light=lights(2.8, 4.6), furnish=False)
    D.area((33.8, 62.3, 36.0, 69.4), "corridor", "South Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.9)
    D.room((36.0, 62.3, 39.6, 69.4), "restroom", "Women's Restroom", n(50), door="n.7")
    D.room((39.6, 62.3, 43.2, 69.4), "restroom", "Men's Restroom", n(52), door="n.3")
    D.area((43.2, 62.3, 45.4, 69.4), "corridor", "South Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.9)
    a, b, c, e = [(45.4, 62.3), (57, 62.3)], across(D, [(45.4, 0), (45.4, 99)], 65.8), across(D, [(45.4, 0), (45.4, 99)], 69.4), across(D, [(45.4, 0), (45.4, 99)], 75.8)
    D.room([*a, *b[::-1]], *side(3, "Cold Room"), n(56), door="w", opts=dict(small=True))
    D.room([*b, *c[::-1]], *side(2, "Instrument Core"), n(58), door="w", opts=dict(small=True))
    D.room([(X, 69.4), (45.4, 69.4), (45.4, 84), (X, 84)], "lab", LABS[lv][2], n(62), door=[(35.0, 69.4), (44.3, 69.4)], glass=True, floor=lab_floor, ceil="ceiling_exposed", ceil_h=0,
           accent=(LIME, math.pi / 2), light=False, furnish=work, opts=dict(glass_top=3.2, axis=((0, 1), (-1, 0))))
    D.room([*c, *e[::-1]], *side(lv + 3), n(64), door="w.6", opts=dict(small=True))
    D.room([*e, (57, 84), (45.4, 84)], *side(lv + 5), n(66), door="w.4", opts=dict(small=True))
    D.door(desks, (25.4, 18.1), w=2.0, leaf="door_glass_double")
    D.door(desks, (34.6, 59.3), w=2.0, leaf="door_glass_double")
    D.columns([(31.6, 25.4), (33.6, 34.6), (34.9, 43.8), (35.4, 53.0), (35.3, 73.2)], 0.55, CHAR)


def ovals():
    """The three skylights: (middle, half axes, outline), under the drums on the roof."""
    out = []
    for c, a, b, t in (((21.87, 31.48), 4.6, 3.1, 80.7), ((23.07, 40.96), 3.9, 2.7, 84.7), ((23.66, 50.7), 3.4, 2.4, 87.7)):
        w = np.linspace(0, 2 * math.pi, 41)[:-1]
        d, e = np.array((math.cos(math.radians(t)), math.sin(math.radians(t)))), np.array((-math.sin(math.radians(t)), math.cos(math.radians(t))))
        out.append((np.array(c), (a, b), Polygon([tuple(np.array(c) + d * a * 0.9 * math.cos(x) + e * b * 0.9 * math.sin(x)) for x in w])))
    return out


# ---------------------------------------------------------------- level 1

DROP = 1.56                                                                   # the stage lies so far below the entrance
FOCUS, RAKE, PITCH, TIERS = (11.2, -15.4), 28.1, 1.03, 13                       # rows of seats: circles around a point far behind the stage
HALL = Polygon([(5.35, 9.0), (14.4, 9.0), (16.3, 12.6), (17.75, 16.6), (20.5, 16.6)] + [p for p in DRUM if 16.8 < p[1] < 27.8 and p[0] > 15] + [(20.78, 28.0), (3.6, 28.0), (3.95, 21.8)])


def ground(D):
    lv, fl, B = 1, D.fl, D.B
    D.open_floor("lobby", "ISEC Atrium", floor=STONE, ceil=WHITE, ceil_h=3.6, light=discs(90.0, 2.9, 6.0, False), furnish=under_bar, loot=0.9, opts=dict(entry=True))
    # under the pod: cafe, west door, lifts
    m = LineString(DRUM).intersection(LineString([(11.4, 32.9), tuple(E0)]))                                 # the edge of the pod meets the drum
    D.area([(-1, 34.0)] + [p for p in DRUM[::-1] if p[0] < m.x - 0.02] + [(m.x, m.y), tuple(E0)] + CORNER + [(27.3, 63.5), (27.3, 70), (-1, 70)], "cafe", "Catalyst Coffee", floor=STONE, wall=BOARD, ceil=WALNUT, ceil_h=3.45, light=discs(A2, 2.7, 5.6),
           furnish=cafe, loot=0.9)
    D.area(VOID2, "atrium", "ISEC Atrium", floor=STONE, wall=BOARD, shaft=True, light=False, furnish=hall, loot=0.8, opts=dict(fascia=WHITE, entry=True))
    inn = [inset(i, 6.9) for i in range(1, 12)]
    core = Polygon(inn[1:8] + [pod(8.5, KL), pod(-3.55, KL)])
    cut = lambda a, b: max(polygons(core.intersection(Polygon([pod(a, -9), pod(b, -9), pod(b, 30), pod(a, 30)]))), key=lambda p: p.area)
    q = lambda s: LineString([pod(s, 4), pod(s, 30)]).intersection(LineString(inn))
    ax = axes(D2)
    D.room(cut(-3.55, 2.6).union(Polygon([inn[1], pod(-3.55, KL), pod(-3.4, 9)]).intersection(core)), "copy", "Building Services", 103, door=(q(1.8).x, q(1.8).y), opts=dict(axis=ax))
    D.room(cut(2.6, 8.5), "kitchen", "Coffee Kitchen", 105, door=[(q(4.0).x, q(4.0).y), pod(8.5, 6.4)], opts=dict(axis=ax))
    D.area(Polygon([pod(-3.55, KL), pod(8.5, KL), pod(8.5, 1.2), pod(-3.55, 1.2)]), "lobby", "Elevator Lobby", floor=STONE, wall=CHAR, ceil=WALNUT, ceil_h=3.45, light=discs(A2), furnish=False)
    D.shaft(BLOCK)
    auditorium(D)
    # north-west entrance and the service wing
    D.area([(18.04, 12.19), (22.75, 10.8), wing(-0.1, 6.9), wing(-0.1, 11.7), wing(2.9, 11.7), (27.75, HEAD), (WIDE[0] - 0.105, HEAD), (20.3, HEAD)] + [p for p in DRUM[::-1] if p[1] < HEAD], "lobby", "North-West Entrance", floor=STONE, wall=BOARD,
           accent=(LIME, math.pi / 2), ceil=WALNUT, ceil_h=3.45, light=discs(75.0), furnish=entrance, opts=dict(entry=True))
    D.area(wings(-0.2, 6.9, 6.4, 8.95), "corridor", "Service Corridor", floor=STONE, wall=LIME, ceil=WHITE, ceil_h=2.9, opts=dict(quiet=True))
    D.area(wings(2.9, 8.9, 27.0, 11.7), "corridor", "Service Corridor", floor="concrete_polished", ceil=WHITE, ceil_h=2.9)
    D.area(wings(6.4, -1.0, 8.6, 8.95), "corridor", "Service Corridor", floor="concrete_polished", ceil=WHITE, ceil_h=2.9, opts=dict(quiet=True))
    D.room(wings(-2.0, -1.0, 6.4, 3.72), "office", "Building Management", 170, door=wing(6.4, 1.9), glass=True, opts=dict(axis=axes(WU)))
    D.room(wings(8.6, -1.0, 20.6, 8.9), "makerspace", "Loading Dock", 172, door=[wing(8.6, 5.2), wing(14.6, 8.9)], w=2.0, floor="concrete_polished", ceil="ceiling_exposed", ceil_h=0, wall="cmu_painted", furnish=dock, opts=dict(axis=axes(WU)))
    D.room(wings(20.6, -1.0, 28.0, 4.4), "office", "Receiving Office", 174, door=wing(20.6, 2.4), glass=True, opts=dict(axis=axes(WU)))
    D.room(wings(20.6, 4.4, 28.0, 8.9), "restroom", "Staff Restroom", 176, door=wing(22.6, 8.9), opts=dict(axis=axes(WU)))
    D.shaft(wings(18.3, 11.7, 22.35, 15.4), "Freight Elevator")
    D.room(Polygon(wings(17.4, 11.7, 18.3, 15.4)).union(Polygon(wings(17.4, 15.3, 22.35, 19.24))).union(Polygon(wings(22.3, 18.4, 28.0, 19.24))), "storage", "Laboratory Recycling", 178, door=wing(17.9, 11.7), opts=dict(axis=axes(WU)))
    D.room(wings(2.9, 11.7, 8.2, 16.3), "mech", "Electrical Room", 122, door=wing(5.4, 11.7), furnish=switchroom, opts=dict(axis=axes(WU)))
    D.room([wing(2.9, 16.3), wing(8.2, 16.3), (34.05, 21.0), (34.0, 23.4), wing(2.9, 19.9)], "restroom", "All-Gender Restroom", 120, door=[(33.4, 23.1)], opts=dict(axis=axes(WU)))
    D.room([wing(8.2, 11.7), wing(12.9, 11.7), wing(12.9, 19.6), (34.0, 23.4), (34.05, 21.0), wing(8.2, 16.3)], "server", "Network Room", 124, door=wing(10.4, 11.7), opts=dict(axis=axes(WU)))
    D.room([wing(12.9, 11.7), wing(17.4, 11.7), wing(17.4, 19.6), wing(12.9, 19.6)], "kitchen", "Catering Kitchen", 126, door=wing(15.0, 11.7), opts=dict(axis=axes(WU)))
    # classrooms behind glass and oak, seen from the hall
    cuts = [((34.0, 23.4), (46.86, 20.158))] + [across(D, F1, z, tilt=t) for z, t in ((32.9, -0.17), (42.6, -0.075), (52.6, 0.0))] + [across(D, F1, 62.3)]
    for i, ((a, b), (c, d)) in enumerate(zip(cuts, cuts[1:])):
        g = [a, b, d, c] if i else [a, b, (57, 26.0), d, c]
        z = [a[1] + (c[1] - a[1]) * t for t in (0.16, 0.84)]
        D.room(g, "classroom", "Classroom", 136 + 2 * i, door=[(at(F1, k), k) for k in z], glass=True, floor="carpet_grey", ceil=WHITE, ceil_h=3.2, light=lights(3.0, 5.4), furnish=active if i < 2 else rows,
               opts=dict(glass_top=2.9, axis=((0, 1), (-1, 0))))
    # south-east end: bicycles, showers, teaching laboratory
    e = across(D, [(37.9, 0), (37.9, 99)], 65.2)
    f = across(D, [(37.9, 0), (37.9, 99)], 67.7)
    g = across(D, [(37.9, 0), (37.9, 99)], 74.4)
    D.area([(33.7, 62.3), (37.9, 62.3), (37.9, 76), (33.7, 76)], "corridor", "South Corridor", floor=STONE, ceil=WHITE, ceil_h=2.9)
    D.area([*e, *f[::-1]], "corridor", "Columbus Entrance", floor=STONE, ceil=WHITE, ceil_h=2.9)
    top = cuts[-1]
    D.room([top[0], (43.0, top[0][1]), (43.0, e[0][1]), e[0]], "restroom", "Women's Restroom", 150, door=(41.6, e[0][1]))
    D.room([(43.0, top[0][1]), (48.0, top[0][1]), (48.0, e[0][1]), (43.0, e[0][1])], "restroom", "Men's Restroom", 152, door=(44.4, e[0][1]))
    D.room([(48.0, top[0][1]), top[1], e[1], (48.0, e[0][1])], "restroom", "Showers and Changing", 154, door=(49.0, e[0][1]), furnish=lambda R: F.locker(R))
    D.room([f[0], f[1], g[1], g[0]], "storage", "Bike Room", 156, door=[(39.4, f[0][1]), (48.6, f[0][1])], glass=True, floor="concrete_polished", ceil="ceiling_exposed", ceil_h=0, wall=WHITE, accent=(LIME, "long"), furnish=bikes)
    D.room([(30, 69.35), (33.7, 69.35), (33.7, g[0][1]), (30, g[0][1])], "lab", "Biosafety Laboratory", 148, door=(33.7, 72.4), opts=dict(small=True))
    D.room([(30, g[0][1]), (57, g[0][1]), (57, 84), (30, 84)], "lab", "Biomaterials Teaching Lab", 144, door=[(35.0, g[0][1])], glass=True, floor="resin_floor", ceil="ceiling_exposed", ceil_h=0,
           light=False, furnish=teaching_lab, accent=(LIME, 0.0), opts=dict(axis=((1, 0), (0, 1)), glass_top=3.0))
    D.columns([(33.4, 33.2), (34.9, 43.4), (35.2, 52.9), (2.0, 40.4), (3.6, 48.7), (6.9, 55.6), (11.6, 60.9), (17.6, 63.9), (23.0, 64.9)], 0.62, WHITE, True)
    D.entries(depth=0)
    for a, b, c in (((24.9, 20.5), (22.6, 40.0), (27.6, 60.5)), ((27.4, 24.5), (25.6, 41.0), (29.4, 59.0)), ((16.0, 37.0), (24.0, 47.0), (27.0, 61.5))):
        D.inlay(K.path(spline([a, b, c], 1.2), 0.42), "concrete_polished")
    fl.fittings.append(lambda f: storey_number(B, 1, f.y))


def auditorium(D):
    """The concrete drum: foyer at the back, 275 raked seats, stage at the north-west end, a passage behind the glass all round."""
    fl = D.fl
    back = [p for p in DRUM if p[1] > 27.8]
    wings_ = D.room([(-1, -1), (14, -1), (16.62, 8.94), (18.04, 12.19)] + [p for p in DRUM[1:] if p[1] < 16.4] + [(19.55, 16.6), (17.75, 16.6), (16.3, 12.6), (14.4, 9.0), (5.35, 9.0), (3.95, 21.8), (3.6, 28.0), (-1, 28.0)], "corridor", "Stage Passage",
           group="stage", floor="carpet_grey", wall=OAK_WALL, ceil=CHAR, ceil_h=3.0, light=lights(3.4, 3.6), door=[(18.7, 14.0)], w=1.0, furnish=backstage)
    seats = D.room(HALL, "lecture", "Auditorium", 102, floor=CARPET, wall=OAK_WALL, ceil=CHAR, ceil_h=0, wall_t=0.24, light=False, furnish=raked, loot=0.0, base="", opts=dict(drop=DROP, side=CHAR, sunk_wall=CHAR, axis=((1, 0), (0, 1)), quiet=True))
    foyer = D.area([(-1, 28.0), (20.78, 28.0)] + back + [(-1, 34.5)], "lobby", "Auditorium Foyer", group="foyer", floor=STONE, wall=WHITE, ceil=WALNUT, ceil_h=3.2, light=discs(0.0), furnish=foyer_seats)
    booth = [(6.4, 28.0), (15.0, 28.0)] + [(10.7 + 4.3 * math.cos(a), 30.2 + 2.8 * math.sin(a)) for a in np.linspace(0, math.pi, 35)]      # bends of less than 8 degrees
    D.room(booth, "server", "Projection and Sound", "102A", door=(6.4, 29.3), wall=WHITE, furnish=control)
    fl.door(foyer, seats, D.pt((4.9, 28.0)), w=2.0, leaf="door_wood")
    fl.door(foyer, seats, D.pt((18.4, 28.0)), w=2.0, leaf="door_wood")
    fl.door(foyer, None, D.pt((2.6, 28.0)), w=1.0, leaf="door_wood")
    fl.door(seats, wings_, D.pt((5.25, 9.9)), w=1.0, leaf="door_wood")
    for q in ((4.0, 35.05), (18.9, 31.8)):
        fl.door(foyer, None, D.pt(q), w=1.9, h=2.6, style="open")


OAK_WALL = "wood_panel_oak"


# ---------------------------------------------------------------- the winding stair

def frame_at(s):
    """Point, outward normal and direction on the walking line, s metres from the lowest riser: first a wide arc, then the circle around AXIS."""
    if s < RUN1:
        c, r, a = FAR, 22.0, LAND - HALF - (RUN1 - s) / 22.0
    else:
        c, r, a = AXIS, MID, LAND - HALF + (s - RUN1) / MID
    n = np.array((math.cos(a), math.sin(a)))
    return c + n * r, n, np.array((-n[1], n[0]))


MID = (R0 + R1) / 2
FAR = AXIS - np.array((math.cos(LAND - HALF), math.sin(LAND - HALF))) * (22.0 - MID)
GO1, WIDTH = 0.325, (R1 - R0) / 2
RUN1 = GO1 * (RISERS - 1)


def climb(Y):
    """All level parts of the stair from the bottom up as (s0, s1, height, landing?), and the walking line as (s, height)."""
    h, flat, line = (Y[1] - Y[0]) / RISERS, [], [(-GO1 / 2, Y[0])]
    for i in range(RISERS):
        line.append((i * GO1, Y[0] + (i + 0.5) * h))
        if i < RISERS - 1:
            flat.append((i * GO1, (i + 1) * GO1, Y[0] + (i + 1) * h, False))
    s, go = RUN1, TREAD * MID
    line.append((s + go / 2, Y[1]))
    for k in range(1, len(Y)):
        flat.append((s, s + 2 * HALF * MID, Y[k], True))
        s += 2 * HALF * MID
        if k == len(Y) - 1:
            break
        h, y = (Y[k + 1] - Y[k]) / RISERS, Y[k]
        for n, end in ((14, REST * MID), (RISERS - 14, None)):
            line.append((s - go / 2, y))
            for i in range(n):
                line.append((s, y + (i + 0.5) * h))
                if i < n - 1:
                    flat.append((s, s + go, y + (i + 1) * h, False))
                    s += go
            y += n * h
            line.append((s + go / 2, y))
            if end:
                flat.append((s, s + end, y, True))
                s += end
    return flat, np.array(line)


def strip3(m, mat, A, B_, nA, nB, u, flip=None):
    """Band between two rows of points (3D) with smooth normals."""
    n = len(A)
    pos, nr = np.concatenate([A, B_]), np.concatenate([nA, nB])
    uv = np.concatenate([np.stack([u, np.zeros(n)], 1), np.stack([u, np.linalg.norm(np.asarray(B_) - A, axis=1)], 1)])
    i = np.arange(n - 1)
    idx = np.concatenate([np.stack([i, i + 1, i + n + 1], 1), np.stack([i, i + n + 1, i + n], 1)])
    m.tris(mat, pos, nr, uv, m._wind(pos, nr, idx))


def rim(B, key, P, N, W, floor=None, joints=None, caps=(True, True), lo=0.30, up=0.14, post=2):
    """White string board with a glass guard and a steel rail on top, along the points P. N points away from the walking side, W: height of the
    walking line. joints: indices of the points where one pane ends."""
    m, C = B.mesh(key), B.col
    P, N, W = np.asarray(P, float), np.asarray(N, float), np.asarray(W, float)
    k = len(P)
    low = W - lo if floor is None else np.maximum(W - lo, floor)
    u = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    at3 = lambda o, y: np.stack([P[:, 0] + N[:, 0] * o, y, P[:, 1] + N[:, 1] * o], 1)
    N3 = np.stack([N[:, 0], np.zeros(k), N[:, 1]], 1)
    T = 0.05
    upn = np.tile((0.0, 1.0, 0.0), (k, 1))
    strip3(m, STEEL, at3(T, low), at3(T, W + up), N3, N3, u)
    strip3(m, STEEL, at3(0, low), at3(0, W + up), -N3, -N3, u)
    strip3(m, STEEL, at3(0, W + up), at3(T, W + up), upn, upn, u)
    strip3(m, STEEL, at3(0, low), at3(T, low), -upn, -upn, u)
    for on, i, j in ((caps[0], 0, 1), (caps[1], k - 1, k - 2)):
        if on:
            d = P[i] - P[j]
            d /= np.hypot(*d)
            q = [(*P[i][:1], low[i], *P[i][1:]), (P[i][0] + N[i][0] * T, low[i], P[i][1] + N[i][1] * T), (P[i][0] + N[i][0] * T, W[i] + up, P[i][1] + N[i][1] * T), (*P[i][:1], W[i] + up, *P[i][1:])]
            m.facing(STEEL, *q, (d[0], 0, d[1]), ((0, 0), (T, 0), (T, 0.4), (0, 0.4)))
    joints = joints or [0, k - 1]
    mid = T / 2
    for a, b in zip(joints, joints[1:]):
        d = P[b] - P[a]
        L = np.hypot(*d)
        if L < 0.12:
            continue
        g = 0.008 / L
        pa, pb = P[a] + N[a] * mid + d * g, P[b] + N[b] * mid - d * g
        nn = np.array((-d[1], d[0])) / L
        nn = nn if nn @ (N[a] + N[b]) > 0 else -nn
        ya, yb = W[a] + (W[b] - W[a]) * g, W[b] - (W[b] - W[a]) * g
        for sg in (1, -1):
            o = nn * 0.006 * sg
            q = np.array([(pa[0] + o[0], ya + up - 0.01, pa[1] + o[1]), (pb[0] + o[0], yb + up - 0.01, pb[1] + o[1]), (pb[0] + o[0], yb + 0.985, pb[1] + o[1]), (pa[0] + o[0], ya + 0.985, pa[1] + o[1])])
            nr = np.array([(*(N[i] * sg)[:1], 0, *(N[i] * sg)[1:]) for i in (a, b, b, a)], float)
            m.tris("glass_clear", q, nr, [(u[a], 1), (u[b], 1), (u[b], 0), (u[a], 0)], m._wind(q, nr, np.array([(0, 1, 2), (0, 2, 3)])))
        A = lambda p, y: (p[0], y, p[1])
        C.quad(A(pa, W[a] + up), A(pb, W[b] + up), A(pb, W[b] + 0.98), A(pa, W[a] + 0.98), TAG["glass"])
        C.quad(A(pa, W[a] + 0.98), A(pb, W[b] + 0.98), A(pb, W[b] + 1.06), A(pa, W[a] + 1.06), TAG["metal"])
        C.quad(A(pa, low[a]), A(pb, low[b]), A(pb, W[b] + up), A(pa, W[a] + up), TAG["metal"])
    ends = joints[::post] + ([joints[-1]] if (len(joints) - 1) % post else [])
    for i in ends:
        c = P[i] + N[i] * mid
        m.box(INOX, c[0], c[1], W[i] + up, W[i] + 1.0, 0.036, 0.014, yaw_of(N[i]), "tb")
    r = at3(mid, W + 1.015)
    for a, b in zip(r[:-1:2], r[2::2]):
        m.tube(INOX, a, b, 0.023, 7)
    if k % 2 == 0:
        m.tube(INOX, r[-2], r[-1], 0.023, 7)
    for i, j in ((0, 1), (k - 1, k - 2)):
        m.tube(INOX, r[i], r[i] + (r[i] - r[j]) * 0.02 / max(np.linalg.norm(r[i] - r[j]), 1e-6), 0.023, 7, True)


def winding(B):
    """The stair that everybody comes for. One ribbon from the hall to level 6: the first storey is a wide arc, then one full turn for each storey."""
    key, m, C = "stair", B.mesh("stair"), B.col
    Y = [B.floors[l].y for l in (1, *UP)]
    flat, line = climb(Y)
    end = flat[-1][1]
    h = (Y[1] - Y[0]) / RISERS
    w = lambda s: np.interp(s, line[:, 0], line[:, 1])
    fine = np.arange(-1.0, end + 1.0, 0.02)
    soft = np.convolve(np.pad(w(fine), 13, mode="edge"), np.ones(27) / 27, "valid")
    ws = lambda s: np.interp(s, fine, soft)
    X = WIDTH + 0.02
    at2 = lambda s, o: (lambda p, n, d: p + n * o)(*frame_at(s))
    sector = lambda s0, s1, o0, o1, k: Polygon([at2(s, o1) for s in np.linspace(s0, s1, k + 1)] + [at2(s, o0) for s in np.linspace(s1, s0, k + 1)])
    # treads and risers of terrazzo, three dark lines along every edge
    for s0, s1, y, land in flat:
        g = sector(s0, s1, -X, X, 8 if land else 2)
        p, n, d = frame_at(s0)
        bands = [Polygon([p - n * 1.2 + d * a, p + n * 1.2 + d * a, p + n * 1.2 + d * b, p - n * 1.2 + d * b]) for a, b in ((0.018, 0.032), (0.046, 0.06), (0.074, 0.088))]
        bands = shapely.intersection(shapely.union_all(bands), g)
        m.flat(STONE, shapely.difference(g, bands), y, True)
        m.flat("rubber_black", bands, y, True)
        m.vrect(STONE, p + n * X, p - n * X, y - h, y - 0.022)
        m.vrect("rubber_black", p + n * X, p - n * X, y - 0.022, y)
        C.flights.append(steps.record((p[0], y - h, p[1]), d, WIDTH, h, 0.33 if s0 < RUN1 - 0.1 else 0.7, 2))
    # the slope under the feet
    for (s0, y0), (s1, y1) in zip(line, line[1:]):
        k = max(1, math.ceil((s1 - s0) / (0.5 if s0 > RUN1 - 0.2 else 1.0)))
        for i in range(k):
            a, b = s0 + (s1 - s0) * i / k, s0 + (s1 - s0) * (i + 1) / k
            if b - a > 1e-4:
                ya, yb = y0 + (y1 - y0) * i / k, y0 + (y1 - y0) * (i + 1) / k
                q = [(*at2(s, o)[:1], v, *at2(s, o)[1:]) for s, o, v in ((a, X, ya), (a, -X, ya), (b, -X, yb), (b, X, yb))]
                C.quad(*q, TAG["tile"])
    a = np.linspace(line[-1][0], end, 5)
    for u, v in zip(a, a[1:]):
        C.quad(*[(*at2(s, o)[:1], Y[-1], *at2(s, o)[1:]) for s, o in ((u, X), (u, -X), (v, -X), (v, X))], TAG["tile"])
    # stations along the line, a landing's way out in each storey
    phi = math.asin(WAY / R1)
    doors = [(RUN1 + MID * (HALF - phi + 2 * math.pi * i), RUN1 + MID * (HALF + phi + 2 * math.pi * i)) for i in range(len(Y) - 1)]
    st = np.unique(np.round(np.concatenate([np.arange(-0.1, RUN1, 0.35), np.arange(RUN1, end + 1e-6, MID * math.radians(5.0)), [end], *doors]), 5))
    st = st[np.concatenate([[True], np.diff(st) > 0.02])]
    for d0 in np.concatenate([np.ravel(doors), [end]]):
        st[np.abs(st - d0).argmin()] = d0
    F_ = [frame_at(s) for s in st]
    P, N, W = np.array([f[0] for f in F_]), np.array([f[1] for f in F_]), ws(st)
    # smooth white soffit
    lift = W - 0.28
    use = lift > Y[0] - 0.02
    i0 = int(np.argmax(use))
    sl = np.gradient(W, st)
    down = np.stack([np.array([f[2][0] for f in F_]) * sl, -np.ones(len(st)), np.array([f[2][1] for f in F_]) * sl], 1)
    down /= np.linalg.norm(down, axis=1)[:, None]
    lo = lambda o: np.stack([P[:, 0] + N[:, 0] * o, np.maximum(lift, Y[0]), P[:, 1] + N[:, 1] * o], 1)[max(0, i0 - 1):]
    strip3(m, STEEL, lo(-WIDTH - 0.01), lo(WIDTH + 0.01), down[max(0, i0 - 1):], down[max(0, i0 - 1):], st[max(0, i0 - 1):])
    qa, qb = lo(-WIDTH), lo(WIDTH)
    for a, b, c, d in zip(qa, qb, qb[1:], qa[1:]):
        C.quad(a, b, c, d, TAG["metal"])
    # string boards, glass and rails on both sides; the outer side is open at the landings
    def side(sg, i, j, caps):
        s = st[i:j + 1]
        cut, last = [0], s[0]
        for k in range(1, len(s) - 1):
            step_ = 1.35 if s[k] < RUN1 else (MID * math.radians(12.0) if sg > 0 else MID * math.radians(24.0))
            if s[k] - last >= step_ - 0.02 and s[-1] - s[k] > step_ * 0.4:
                cut.append(k)
                last = s[k]
        cut.append(len(s) - 1)
        rim(B, key, P[i:j + 1] + N[i:j + 1] * WIDTH * sg, N[i:j + 1] * sg, W[i:j + 1], Y[0], cut, caps, post=2 if sg > 0 else 1)
    side(-1, 0, len(st) - 1, (True, True))
    at_ = lambda s: int(np.abs(st - s).argmin())
    edge = [0] + [at_(s) for d in doors for s in d] + [len(st) - 1]
    for i, j in zip(edge[::2], edge[1::2]):
        if j - i >= 1:
            side(1, i, j, (True, True))
    # the end of the top landing
    p, n, d = frame_at(end)
    a, b = p - n * (WIDTH + 0.05), p + n * (WIDTH + 0.05)
    q = np.linspace(a, b, 5)
    rim(B, key, q, np.tile(d, (5, 1)), np.full(5, Y[-1]), None, [0, 2, 4], post=2)
    # bridges from the landings to the balconies
    out = AXIS - N1 * math.sqrt(R1 ** 2 - WAY ** 2)
    for (s0, s1, y, land) in [f for f in flat if f[3] and min(abs(f[2] - v) for v in Y) < 1e-6]:
        way = Polygon([GATE - D1 * WAY, GATE + D1 * WAY, AXIS + D1 * WAY, AXIS - D1 * WAY])
        near = lambda g: min(polygons(g), key=lambda q: q.distance(Point(*GATE)))
        g = near(way.difference(sector(s0, s1, -X, X, 8)))
        m.flat(STONE, g, y, True)
        m.flat(STEEL, near(way.difference(K.disc(*AXIS, R1, 144))), y - 0.282, False)
        C.flat(g.buffer(0.03), y, TAG["tile"])
        C.flat(g, y - 0.28, TAG["metal"])
        for sg in (-1, 1):
            a, b = GATE + D1 * WAY * sg, out + D1 * WAY * sg
            q = np.linspace(a, b, 3)
            rim(B, key, q, np.tile(D1 * sg, (3, 1)), np.full(3, y), None, [0, 2], (False, False), post=1)
    # small lamps in the soffit light the steps below
    for i in range(len(Y) - 2):
        for t in (0.12, 0.37, 0.62, 0.87):
            s = RUN1 + 2 * HALF * MID + MID * 2 * math.pi * (i + t)
            if s < end - 0.3:
                p, n, d = frame_at(s)
                y = float(ws(s)) - 0.285
                m.disc("light_panel", p[0], y, p[1], 0.09, 12, False)
                B.light(p[0], y - 0.05, p[1], key, 3.4, 7.0, (1.0, 0.93, 0.82), (0.25, 0.25))


def wide_stair(B):
    """Broad stair between the hall and the bridge level, closed below, with a landing half way."""
    y0, y1 = B.floors[1].y, B.floors[2].y
    x, w, h = (WIDE[0] + WIDE[1]) / 2, WIDE[1] - WIDE[0] - 0.09, (y1 - y0) / RISERS
    t, n = 0.33, 14
    za = TOE - 0.25 - (n - 1) * t                               # head of the lower flight
    zb = HEAD + (RISERS - n - 1) * t                            # foot of the upper one
    ym = y0 + n * h
    kw = dict(tread=STONE, side=WALNUT, closed=True, lip=0.05, nose=0.03, rails="r")
    K.flight(B, 1, (x, TOE - 0.25), (x, za), w, y0, ym, rise=h + 1e-6, **kw)
    K.flight(B, 1, (x, zb), (x, HEAD), w, ym, y1, rise=h + 1e-6, **kw)
    K.prism(B, 1, rect(WIDE[0], HEAD, WIDE[1], za), y0, ym, WALNUT, "")
    B.mesh(1).flat(STONE, rect(WIDE[0], zb, WIDE[1], za), ym, True)
    r = x + w / 2 + 0.02
    B.railing(None, (r, za), (r, zb), "glass", B.mesh(1), y=ym)
    for a, b, u, v in (((TOE - 0.25), za, y0 + h, ym), (za, zb, ym, ym), (zb, HEAD, ym, y1)):      # hand rail along the wall
        B.mesh(1).tube(INOX, (WIDE[0] + 0.13, u + 0.92, a), (WIDE[0] + 0.13, v + 0.92, b), 0.022, 7)


# ---------------------------------------------------------------- ceilings, seats, small things

A1, A2 = math.degrees(math.atan2(D1[1], D1[0])), math.degrees(math.atan2(D2[1], D2[0]))


def discs(axis=0.0, step=2.5, k=5.2, slats=True, rng=10.0, color=(1.0, 0.94, 0.84)):
    """Lighting of the public rooms: round white lamps in a ceiling of walnut slats."""
    def fn(R):
        m, y = R.mesh, R.s.top
        if slats:
            K.baffles(R, shapely.buffer(R.net, -0.03), y - 0.09, 0.09, 0.21, axis, WALNUT, 0.05)
        inner, a = shapely.buffer(R.net, -0.42), math.radians(axis)
        d, n = np.array((math.cos(a), math.sin(a))), np.array((-math.sin(a), math.cos(a)))
        c = shapely.get_coordinates(R.net)
        u, v = c @ d, c @ n
        nu, nv = max(1, round((u.max() - u.min()) / step)), max(1, round((v.max() - v.min()) / step))
        got = 0
        for i in range(nu):
            for j in range(nv):
                p = d * (u.min() + (u.max() - u.min()) * (i + 0.5) / nu) + n * (v.min() + (v.max() - v.min()) * (j + 0.5) / nv)
                if inner.contains(Point(p)):
                    lamp(R.B, R.key, p, y - (0.1 if slats else 0.0), k, rng, color)
                    got += 1
        if not got:
            lamp(R.B, R.key, np.array(shapely.maximum_inscribed_circle(R.net, tolerance=0.1).coords[0]), y - (0.1 if slats else 0.0), k, rng, color)
    return fn


def lamp(B, key, p, y, k=5.2, rng=10.0, color=(1.0, 0.94, 0.84), r=0.21):
    """Round white lamp; y is the ceiling it hangs under."""
    m = B.mesh(key)
    m.cylinder(STEEL, p[0], p[1], y - 0.05, y, r + 0.025, 16)
    m.disc(STEEL, p[0], y - 0.05, p[1], r + 0.025, 16, False, r)
    m.disc("light_panel", p[0], y - 0.045, p[1], r, 16, False)
    B.light(p[0], y - 0.08, p[1], key, k, rng, color, (r * 1.7, r * 1.7))


def tub(R, p, yaw, mat=RED, high=0.78, r=0.4):
    """Round lounge chair: drum, cushion and a back that runs round three quarters. yaw: where the person looks."""
    p = np.asarray(p, float)
    if not R.put_box(p, 1.75 * r, 1.75 * r, yaw, high, 0.03):
        return False
    B, y = R.B, R.y
    K.prism(B, R.key, K.disc(*p, r * 0.62, 12), y, y + 0.06, "metal_black", "", collide=False)
    K.prism(B, R.key, K.disc(*p, r, 18), y + 0.06, y + 0.42, mat, mat, "plastic_black", collide=False)
    a = math.degrees(math.atan2(-fwd(yaw)[1], -fwd(yaw)[0]))
    K.prism(B, R.key, K.ring(*p, r * 0.72, r, a - 118, a + 118, 14), y + 0.42, y + high - 0.12, mat, mat, collide=False)
    if high > 0.7:
        K.prism(B, R.key, K.ring(*p, r * 0.74, r * 0.985, a - 78, a + 78, 10), y + high - 0.12, y + high, mat, mat, collide=False)
    B.col.box(*p, y, y + 0.42, r * 1.8, r * 1.8, yaw, TAG["fabric"])
    q = p - fwd(yaw) * r * 0.8
    B.col.box(*q, y + 0.42, y + high, r * 1.6, r * 0.35, yaw, TAG["fabric"])
    return True


def circle(R, c, n, r, mats, a0=0.0, table=True, high=0.78, sweep=360.0):
    """Lounge chairs around a low table."""
    c = np.asarray(c, float)
    if table:
        low(R, c)
    for i in range(n):
        a = math.radians(a0 + sweep * i / n)
        q = c + np.array((math.cos(a), math.sin(a))) * r
        tub(R, q, yaw_of(c - q), mats[i % len(mats)], high)


def low(R, p, r=0.36, h=0.4, top="int_wood_white"):
    """Low round table."""
    p = np.asarray(p, float)
    if not R.put_box(p, r * 1.5, r * 1.5, 0.0, h):
        return False
    K.prism(R.B, R.key, K.disc(*p, r, 18), R.y + h - 0.03, R.y + h, top, top, "plastic_black", collide=False)
    R.mesh.cylinder("metal_black", p[0], p[1], R.y + 0.015, R.y + h - 0.03, 0.03, 8)
    K.prism(R.B, R.key, K.disc(*p, r * 0.6, 14), R.y, R.y + 0.015, "metal_black", "metal_black", collide=False)
    R.B.col.box(*p, R.y, R.y + h, r * 1.7, r * 1.7, 0.0, TAG["wood"])
    return True


def number(B, key, text, c, n, y, h, mat="int_text_white"):
    """Lettering on a wall whose face looks along n."""
    n = np.asarray(n, float) / np.hypot(*n)
    B.sign(B.mesh(key), text, np.asarray(c, float) + n * 0.014, np.array((n[1], -n[0])), y, h, mat)


# ---------------------------------------------------------------- furniture of the upper storeys

def desks_at(R, c, d, ends=1, screen=True, chair=("chair_task", "chair_task_orange", "chair_task", "chair_task_red")):
    """Four desks in a block, two and two back to back; d runs along the fronts."""
    c, d = np.asarray(c, float), np.asarray(d, float)
    n, a = np.array((-d[1], d[0])), math.atan2(d[1], d[0])
    got = 0
    for sg in (-1, 1):
        for i in (-0.5, 0.5):
            q = c + d * i * 1.44 + n * sg * 0.39
            yaw = a + (math.pi if sg < 0 else 0) + math.pi
            if R.put("desk_computer", q, yaw):
                got += 1
                R.put(chair[int(abs(q[0] * 7 + q[1] * 3)) % len(chair)], q + n * sg * 0.72, a + (0 if sg > 0 else math.pi) + R.rnd.uniform(-0.5, 0.5), pad=-0.05)
    if got and screen:
        R.mesh.box("int_fabric_charcoal", c[0], c[1], R.y + 0.3, R.y + 1.18, 2.86, 0.03, a, "")
    return got


def writeup(R):
    """Desks of the researchers between the atrium and the laboratories."""
    z = R.u0 + 4.2
    while z < R.u1 - 1.6:
        desks_at(R, ((at(CW, z) + at(IG, z)) / 2 - 0.35, z), unit(1.0, lean(z) * 0.9))
        z += 3.35
    for e in sorted(R.walls(1.0), key=lambda e: -e.L)[:2]:
        for a, b in e.free(0, 1.4, 0.1):
            R.line(e, "cabinet_file", a, b, 0.5, limit=4)
    F.bins(R)


def suite(R):
    benches(R, True)


def benches(R, desks=False):
    """Laboratory benches across the bar, fume hoods and shelves along the inner wall, lamps and white boards under the open ceiling."""
    z = R.u0 + 2.4
    y = R.y + 3.05
    while z < R.u1 - 1.5:
        south = z > 66
        x0, x1 = (at(IG, z) + 1.35, at(LS, z) - 1.75) if not south else (32.1, 42.5)
        d = unit(1.0, lean(z))
        n = max(1, int((x1 - x0) / 3.0))
        c = np.array(((x0 + x1) / 2, z))
        yaw = math.atan2(d[1], d[0])
        for i in range(n):
            p = c + d * ((i - (n - 1) / 2) * 3.02 + (0 if not south else -0.65 if i < 2 else 0.65))
            if desks:
                desks_at(R, p, d)
            elif R.put("lab_bench", p, yaw):
                for sg in (-1, 1):
                    for o in (-0.8, 0.7):
                        if R.rnd.random() < 0.72:
                            q = p + d * o + np.array((-d[1], d[0])) * sg * 1.0
                            R.put("stool_lab", q, R.rnd.uniform(0, 6), pad=-0.02)
            if R.net.contains(Point(p)):
                R.fixture(p, "strip", yaw, 6.4, (0.96, 0.98, 1.0), y)
        g = shapely.intersection(R.net, Polygon([c + d * a + np.array((-d[1], d[0])) * b for a, b in ((-n * 1.5, 0.95), (n * 1.5, 0.95), (n * 1.5, 2.25), (-n * 1.5, 2.25))]))
        if g.area > 2 and z < R.u1 - 3.0:
            K.cloud(R, max(polygons(g), key=lambda q: q.area), y + 0.12)
        z += 3.3
    east = [e for e in R.walls(0.9) if e.n[0] < -0.8]
    if desks:
        for k, m in (("whiteboard_wall_notes", 3), ("screen_tv", 2), ("whiteboard_wall", 2), ("plant_pot", 3)):
            R.on_wall(k, east, m)
    else:
        R.on_wall("fume_hood", east, 3)
        R.on_wall("shelf_lab", east, 4)
        R.on_wall("shelf_lab", None, 2)
    R.on_wall("extinguisher", None, 1)
    F.bins(R)


def round_room(R):
    """Meeting table in the round glass room."""
    table_for(R, (14.95, 26.1), unit(0.3, 1.0), 4)
    circle(R, (9.7, 30.6), 3, 1.05, (WINE, RED), 200, sweep=200)
    R.on_wall("whiteboard_wall_notes", None, 1)
    R.on_wall("screen_tv", None, 1)
    R.on_wall("plant_pot", None, 2)


def table_for(R, c, d, n, chair=("chair_task", "chair_task_red")):
    """Long table of n parts with chairs all round."""
    c, d = np.asarray(c, float), np.asarray(d, float)
    q, a = np.array((-d[1], d[0])), math.atan2(d[1], d[0])
    if not R.put_box(c, 1.25 * n, 1.25, a, 0.74):
        return False
    m, y = R.mesh, R.y
    g = shapely.affinity.rotate(shapely.affinity.scale(K.disc(0, 0, 1, 40), 1.25 * n / 2, 0.68), math.degrees(a), origin=(0, 0))
    g = shapely.affinity.translate(g, *c)
    K.prism(R.B, R.key, g, y + 0.7, y + 0.74, "wood_panel_walnut", "wood_panel_walnut", "plastic_black", collide=False)
    for o in np.linspace(-1, 1, max(2, n // 2)) * 1.25 * n * 0.27:
        p = c + d * o
        m.box("metal_black", p[0], p[1], y, y + 0.7, 0.5, 0.34, a, "tb")
    R.B.col.box(*c, y, y + 0.74, 1.2 * n, 1.15, a, TAG["wood"])
    k = int(1.25 * n / 0.72)
    for i in range(k):
        o = (i - (k - 1) / 2) * 0.72
        w = 0.68 * math.sqrt(max(0.05, 1 - (o / (1.25 * n / 2)) ** 2))
        for sg in (-1, 1):
            R.put(chair[(i + (sg > 0)) % 2], c + d * o + q * sg * (w + 0.42), a + (0 if sg > 0 else math.pi), pad=-0.05)
    return True


def long_table(R):
    c = np.array(shapely.maximum_inscribed_circle(R.net, tolerance=0.1).coords[0])
    table_for(R, c, D2, 4)
    R.on_wall("screen_projector_on", None, 1)
    R.on_wall("whiteboard_wall_notes", None, 1)
    R.on_wall("plant_pot", None, 1)


def break_area(R, lv):
    """Kitchen with a white curved counter, high chairs, and burgundy lounge chairs at the balustrade."""
    B, y = R.B, R.y
    spots = sorted(R.spots(3.0, 0.0, 1.9, 0.04, [e for e in R.walls(3.0) if e.n[1] < -0.8]), key=lambda q: q[1] - q[2])
    if spots:
        kitchen_wall(R, *spots[0], lv)
    line = bend((1.75, 35.5), (4.75, 35.5), (4.75, 36.35), 7)
    R.take_poly(K.counter(B, R.key, line, y, 0.6, 1.06, STEEL, "int_wood_white"), 1.1)
    for x in (2.1, 2.85, 3.6):
        R.put("stool_bar", (x, 34.94), 0.1 * x, pad=-0.03)
    mats = (WINE, RED, PINK) if lv % 2 else (RED, WINE, PLUM)
    circle(R, (10.4, 34.9), 4, 1.12, mats, 20)
    circle(R, (13.0, 38.4), 3, 1.08, mats[::-1], 100)
    circle(R, (9.6, 38.6), 3, 1.08, mats, 10)
    R.on_wall("plant_pot", None, 2)
    F.bins(R, np.array((7.6, 36.0)))


def kitchen_wall(R, e, a, b, lv):
    """Counter with sink, cupboards above and the bright wall behind them that every storey has in a colour of its own."""
    B, m, y = R.B, R.mesh, R.y
    b = min(b, a + 5.4)
    P = lambda s, o: e.at(s, o)
    col = (LIME, TEAL, PINK_WALL, LIME, TEAL)[lv - 2]
    m.vrect(col, P(a, 0.012), P(b, 0.012), y + 0.94, y + 2.9)
    c, w = P((a + b) / 2, 0.33), b - a
    m.box("plastic_black", *P((a + b) / 2, 0.29), y, y + 0.1, w, 0.52, e.yaw, "b")
    m.box("int_wood_white", *c, y + 0.1, y + 0.9, w, 0.6, e.yaw, "b")
    m.box("metal_white", *P((a + b) / 2, 0.335), y + 0.9, y + 0.94, w + 0.02, 0.66, e.yaw)
    u, v = a + 0.7, b - 1.85                                         # the cupboard above ends where the tall coffee machine stands
    m.box(WALNUT, *P((u + v) / 2, 0.2), y + 1.5, y + 2.25, v - u, 0.36, e.yaw)
    for i in range(1, int(w / 0.6)):
        q = P(a + 0.6 * i, 0.634)
        m.box("metal_black", *q, y + 0.12, y + 0.88, 0.008, 0.006, e.yaw, "tb")
    q = P(a + 1.1, 0.33)
    m.box(INOX, *q, y + 0.935, y + 0.945, 0.6, 0.42, e.yaw, "b")
    m.box("metal_black", *q, y + 0.9455, y + 0.9465, 0.5, 0.32, e.yaw, "b")
    m.tube(INOX, (*P(a + 1.1, 0.12)[:1], y + 0.94, *P(a + 1.1, 0.12)[1:]), (*P(a + 1.1, 0.12)[:1], y + 1.2, *P(a + 1.1, 0.12)[1:]), 0.014, 6)
    m.tube(INOX, (*P(a + 1.1, 0.12)[:1], y + 1.2, *P(a + 1.1, 0.12)[1:]), (*P(a + 1.1, 0.3)[:1], y + 1.2, *P(a + 1.1, 0.3)[1:]), 0.014, 6)
    B.col.box(*c, y, y + 0.94, w, 0.64, e.yaw, TAG["wood"])
    B.col.box(*P((u + v) / 2, 0.2), y + 1.5, y + 2.25, v - u, 0.36, e.yaw, TAG["wood"])
    R.reserve(c, w, 0.66, e.yaw, 1.4)
    for k, s in (("microwave", b - a - 0.5), ("coffee_machine_big", b - a - 1.4)):
        k = S.have(k)
        if k:
            R.put(k, P(a + s, 0.34), e.yaw, y=0.94, check=False)


PINK_WALL = "int_wall_pink"


def gallery_seats(R, lv):
    """Red lounge chairs in the wide ends of the galleries (what lies outside of this part of the gallery is left out)."""
    mats = (RED, WINE, PLUM) if lv % 2 else (WINE, RED, PINK)
    for i, (s, k, yaw) in enumerate([(11.5, 1.82, yaw_of(N2)), (12.7, 1.82, yaw_of(N2)), (13.9, 1.82, yaw_of(N2))]):
        tub(R, pod(s, k), yaw, mats[i])
    for i, x in enumerate((26.3, 27.5, 28.7)):
        tub(R, (x, 61.15), 0.0, mats[-i])
    for c, n, r, a in (((20.6, 15.1), 4, 1.15, 40), ((22.7, 17.4) if lv > 2 else (20.0, 26.0), 3, 1.1, 0), ((24.7, 64.4), 3, 1.0, 80), ((13.8, 33.9) if lv == 2 else (0, 0), 3, 1.0, 10)):
        if R.net.contains(Point(c)):
            circle(R, c, n, r, mats if c[1] < 30 else mats[::-1], a)
    R.on_wall("plant_pot", None, 1)


def entrance(R):
    c, y = np.array(((WIDE[0] + WIDE[1]) / 2, HEAD)), R.y                        # the back of the wide stair says where one is
    for s, h, v in (("ISEC", 0.62, 2.75), ("INTERDISCIPLINARY SCIENCE AND ENGINEERING", 0.095, 2.2), ("AUDITORIUM 102", 0.085, 1.72), ("CLASSROOMS 136 - 142", 0.085, 1.54), ("ELEVATORS  CAFE  ATRIUM", 0.085, 1.36)):
        number(R.B, R.key, s, c, (0.0, -1.0), y + v, h)
    planter(R, (24.6, 13.2), 0.42)
    R.on_wall("kiosk_info", None, 1)
    R.on_wall("notice_board", None, 1)
    R.on_wall("plant_pot", None, 1)


def foyer_seats(R):
    B, y = R.B, R.y
    drum = LineString(DRUM)
    for e in R.E:                                                                # upright laths on the drum, one on every bend
        if e.kind == "wall" and drum.distance(Point(e.at(e.L / 2))) < 0.3:
            n = max(1, round(e.L / 0.46))
            for a, b in e.free(0.1, 2.6, 0.0):
                for i in range(n + 1):
                    if a - 0.01 <= e.L * i / n <= b + 0.01 and (i < n or b < e.L - 0.05):
                        R.mesh.box(WALNUT, *e.at(e.L * i / n, 0.02), y + 0.1, R.s.top - 0.1, 0.05, 0.05, e.yaw, "tb")
    for i in range(1, 60):                                                       # walnut slats round the booth
        a = math.pi * i / 60
        q = np.array((10.7 + 4.41 * math.cos(a), 30.2 + 2.91 * math.sin(a)))
        n = np.array((math.cos(a) / 4.3, math.sin(a) / 2.8))
        R.mesh.box(WALNUT, *q, y + 0.1, R.s.top - 0.1, 0.07, 0.07, yaw_of(n), "tb")
    for x in (4.9, 18.4):
        number(B, R.key, "102", (x - 1.45 if x > 10 else x + 0.95, 28.12), (0.0, 1.0), y + 1.62, 0.3, "int_text_dark")
        number(B, R.key, "AUDITORIUM", (x, 28.12), (0.0, 1.0), y + 2.5, 0.16, "int_text_dark")
    circle(R, (17.6, 30.2), 3, 1.0, (WINE, RED), 200)
    R.on_wall("plant_pot", None, 2)
    F.bins(R)


def edges(fl):
    """What belongs to the building rather than to a room: parapet of the terrace, numbers on the walls."""
    B, lv = fl.b, fl.level
    y = fl.y
    if lv == 2:
        g = shapely.union_all([LineString(PARAPET[a:b]).buffer(0.17, cap_style="flat", join_style="mitre", single_sided=True) for a, b in ((0, 3), (2, len(PARAPET)))])
        for q in polygons(g):
            K.prism(B, lv, q, y, y + 1.05, BOARD, BOARD)
            K.prism(B, lv, shapely.buffer(q, 0.02, join_style="mitre"), y + 1.05, y + 1.09, "concrete_smooth", "concrete_smooth", "concrete_smooth", collide=False)
    storey_number(B, lv, y)


def storey_number(B, lv, y):
    """Big number on the charcoal wall beside the lifts."""
    p = np.array(pod(1.9, KL - 0.1))
    number(B, lv, str(lv), p, N2, y + 1.75, 1.05)
    number(B, lv, "ELEVATORS", p, N2, y + 2.55, 0.1)
    number(B, lv, f"{lv}01 - {lv}68  OFFICES    {lv}70 - {lv}90  LABS" if lv > 1 else "AUDITORIUM 102   CLASSROOMS 136 - 142", p, N2, y + 1.02, 0.075)


# ---------------------------------------------------------------- furniture of the ground floor

def active(R):
    """Classroom with group tables for six, white boards on all walls."""
    names = ("chair_shell_orange", "chair_shell_white", "chair_shell_black")
    for p, i, j in S.cells(R, 3.7, 3.1, 0.9):
        a = math.atan2(R.d[1], R.d[0]) + math.pi / 2
        r, f, c = right(a), fwd(a), names[(i + j) % 3]
        if R.put("table_seminar", p + f * 0.451, a, pad=0.02) and R.put("table_seminar", p - f * 0.451, a, check=False):
            for sg in (-1, 1):
                for o in (-0.55, 0.55):
                    R.put(c, p + f * sg * 1.28 + r * o, a + (math.pi if sg > 0 else 0) + R.rnd.uniform(-0.15, 0.15), pad=-0.04)
                R.put(c, p + r * sg * 1.27, a + (-math.pi / 2 if sg > 0 else math.pi / 2), pad=-0.04)
    R.on_wall("screen_projector_on", None, 2)
    R.on_wall("whiteboard_wall_notes", None, 2)
    R.on_wall("whiteboard_wall", None, 3)
    R.on_wall("podium", None, 1)
    F.bins(R)


def rows(R):
    """Classroom for fifty: slim tables for two in five rows, all towards the screen on the north-west wall."""
    x0, x1 = at(F1, (R.u0 + R.u1) / 2) + 0.95, R.net.bounds[2] - 0.75
    chairs, m, y = ("chair_shell_orange", "chair_shell_white") if R.s.num == "140" else ("chair_shell_black", "chair_shell_white"), R.mesh, R.y
    front = [e for e in R.walls(3.0) if e.n[1] > 0.8]
    for e in front[:1]:
        for s, k in ((0.5, "screen_projector_on"), (0.5 - 2.9 / e.L, "whiteboard_wall_notes"), (0.5 + 2.9 / e.L, "whiteboard_wall")):
            R.stand(e, k, e.L * s)
        R.put("podium", e.at(e.L * 0.5 - 2.9, 1.1), e.yaw)
    for j in range(5):
        for i in range(5):
            x, z = x0 + (x1 - x0) * (i + 0.5) / 5, R.u1 - 1.45 - 1.56 * (4 - j)
            if not R.put_box((x, z), 1.6, 0.56, 0.0, 0.74):
                continue
            m.box("plastic_white", x, z, y + 0.705, y + 0.735, 1.6, 0.56)
            for o in (-0.66, 0.66):
                m.box("metal_black", x + o, z, y + 0.03, y + 0.705, 0.05, 0.07, 0.0, "tb")
                m.box("metal_black", x + o, z, y, y + 0.03, 0.05, 0.5, 0.0, "b")
            R.B.col.box(x, z, y, y + 0.735, 1.6, 0.56, 0.0, TAG["wood"])
            for o in (-0.4, 0.4):
                R.put(chairs[(i + j) % 2], (x + o, z + 0.6), R.rnd.uniform(-0.12, 0.12), pad=-0.06)
    R.on_wall("whiteboard_wall", None, 2)
    R.on_wall("notice_board", None, 1)
    F.bins(R)


def switchroom(R):
    """Switchgear in one row on the wall across from the door, a cable tray above it."""
    p = np.array(R.door_point())
    e = max(R.walls(2.4), key=lambda e: abs((p - e.p) @ e.n))
    n = int((e.L - 0.3) / 0.82)
    for i in range(n):
        q = e.at(e.L / 2 + (i - (n - 1) / 2) * 0.82, 0.34)
        if not R.free(obb(q[0], q[1], 0.4, 0.3, e.yaw, 0, 2.1)):
            continue
        R.solid_box("metal_grey", q, 0.1, 2.1, 0.8, 0.6, e.yaw)
        R.solid_box("metal_black", q, 0.0, 0.1, 0.76, 0.54, e.yaw, collide=False, mark=False)
        f = e.at(e.L / 2 + (i - (n - 1) / 2) * 0.82, 0.655)
        R.mesh.box("metal_black", f[0], f[1], R.y + 1.55, R.y + 1.8, 0.4, 0.03, e.yaw)
        R.mesh.box("int_wall_mustard", f[0], f[1], R.y + 1.2, R.y + 1.32, 0.12, 0.02, e.yaw)
    q = e.at(e.L / 2, 0.34)
    R.mesh.box("metal_galvanized", q[0], q[1], R.y + 2.55, R.y + 2.65, e.L - 0.1, 0.4, e.yaw)
    R.on_wall("extinguisher", near=p)
    R.on_wall("workbench", n=1, low=True, far=p)
    R.on_wall("shelf_lab", n=1, far=p)


def backstage(R):
    """Room behind the stage: a mirror, a sofa for those who wait, cases and chairs."""
    if R.area < 20:
        return
    for c, yaw in (((9.2, 5.3), math.pi), ((6.6, 6.6), 2.6)):
        r, f = right(yaw), fwd(yaw)
        c = np.array(c)
        if R.put("sofa_grey", c - f * 0.9, yaw):
            low(R, c + f * 0.15, 0.4)
            for sg in (-1, 1):
                tub(R, c + f * 1.0 + r * sg * 0.62, yaw + math.pi, (WINE, RED)[sg > 0])
    for p, a in (((12.6, 7.2), 0.2), ((13.4, 7.0), -0.1), ((12.2, 8.0), 0.0)):
        R.put("carton_stack_a" if a else "chair_task", p, a)
    R.on_wall("mirror_wall", None, 2)
    R.on_wall("locker_closed", None, 3)
    R.on_wall("plant_pot", None, 2)
    R.on_wall("extinguisher", None, 1)


def bikes(R):
    """Racks for bicycles in rows, a workbench for repairs and lockers."""
    names = ("bike", "bike_red", "bike_silver", "bike_green", "bike_yellow")
    for z in (R.v0 + 1.35, R.v1 - 1.35):
        x = R.u0 + 1.4
        while x < R.u1 - 1.2:
            if R.put("bike_rack", (x, z), 0.0, pad=-0.02):
                for o in (-0.45, 0.45):
                    if R.rnd.random() < 0.7:
                        R.put(names[R.rnd.randrange(5)], (x + o, z), math.pi if R.rnd.random() < 0.5 else 0.0, check=False, solid=False)
                        R.B.col.box(x + o, z, R.y, R.y + 0.95, 0.12, 1.6, 0.0, TAG["metal"])
                        R.reserve((x + o, z), 0.62, 1.8, 0, 1.1)
            x += 2.0
    R.on_wall("workbench", None, 1)
    R.on_wall("extinguisher", None, 1)
    S.lockers(R, 1, 9)


def teaching_lab(R):
    y = R.y + 3.05
    for x in np.arange(R.u0 + 2.6, R.u1 - 1.6, 3.4):
        for z in (R.v0 + 2.3, R.v0 + 5.32):
            if z + 1.5 < R.v1 and R.put("lab_bench", (x, z), math.pi / 2):
                R.fixture((x, z), "strip", math.pi / 2, 6.4, (0.96, 0.98, 1.0), y)
                for sg in (-1, 1):
                    for o in (-0.8, 0.8):
                        R.put("stool_lab", (x + sg * 1.0, z + o), R.rnd.uniform(0, 6), pad=-0.02)
    R.on_wall("whiteboard_wall_notes", None, 2)
    R.on_wall("screen_projector_on", None, 1)
    R.on_wall("fume_hood", None, 3)
    R.on_wall("shelf_lab", None, 3)
    F.bins(R)


def dock(R):
    """Goods on pallets, roller doors on the street side."""
    e = max((e for e in R.E if e.kind == "outer"), key=lambda e: e.L)
    m, y = R.mesh, R.y
    for s in ((e.L / 2 - 2.6, e.L / 2 + 2.6) if e.L > 9 else (e.L / 2,)):
        m.vrect("metal_galvanized", e.at(s - 1.9, 0.05), e.at(s + 1.9, 0.05), y + 0.02, y + 3.3)
        for k in range(1, 13):
            m.box("metal_grey", *e.at(s, 0.06), y + 0.02 + k * 0.25, y + 0.035 + k * 0.25, 3.8, 0.02, e.yaw, "")
        for o in (-1.96, 1.96):
            m.box("int_metal_yellow", *e.at(s + o, 0.06), y, y + 3.4, 0.12, 0.12, e.yaw, "b")
        m.box("metal_grey", *e.at(s, 0.1), y + 3.3, y + 3.75, 4.05, 0.2, e.yaw, "")
        R.B.col.box(*e.at(s, 0.04), y, y + 3.4, 3.9, 0.1, e.yaw, TAG["metal"])
        R.reserve(e.at(s, 0.1), 4.0, 0.3, e.yaw, 3.4)
    for n in ("carton_stack_a", "carton_stack_b", "carton_stack_a", "workbench", "dumpster", "carton_stack_b"):
        R.on_wall(n, None, 1)
    F.cartons(R, 6)
    R.on_wall("extinguisher", None, 1)


def wings_chair(R, p, yaw, mat=PINK):
    """High lounge chair with wings, which hides a sitting person: magenta, as in the hall of the real building."""
    p = np.asarray(p, float)
    if not R.put_box(p, 0.82, 0.8, yaw, 1.32, 0.03):
        return False
    m, y, r, f = R.mesh, R.y, right(yaw), fwd(yaw)
    for a in (-1, 1):
        for b in (-1, 1):
            m.box("metal_black", *(p + r * a * 0.28 + f * b * 0.26), y, y + 0.2, 0.03, 0.03, yaw, "tb")
    m.box(mat, *(p + f * 0.03), y + 0.2, y + 0.46, 0.6, 0.66, yaw)
    m.box(mat, *(p - f * 0.33), y + 0.2, y + 1.32, 0.78, 0.13, yaw)
    for a in (-1, 1):
        q = p + r * a * 0.345
        m.box(mat, *(q + f * 0.03), y + 0.2, y + 0.66, 0.09, 0.59, yaw)
        m.box(mat, *(q - f * 0.15), y + 0.66, y + 1.32, 0.09, 0.23, yaw, "b")
    R.B.col.box(*p, y, y + 0.46, 0.76, 0.76, yaw, TAG["fabric"])
    R.B.col.box(*(p - f * 0.33), y + 0.46, y + 1.32, 0.78, 0.13, yaw, TAG["fabric"])
    return True


def planter(R, p, r=0.5, h=0.62):
    """Round white planter."""
    p = np.asarray(p, float)
    if R.put_box(p, 1.8 * r, 1.8 * r, 0, 2.0, 0.05):
        K.prism(R.B, R.key, K.disc(*p, r, 22), R.y, R.y + h, STEEL, "", collide=False)
        R.mesh.flat("plastic_black", K.disc(*p, r - 0.05, 22), R.y + h - 0.05, True)
        K.prism(R.B, R.key, K.ring(*p, r - 0.05, r, n=22), R.y + h - 0.06, R.y + h, STEEL, STEEL, collide=False)
        R.B.col.box(*p, R.y, R.y + h, 1.75 * r, 1.75 * r, 0, TAG["plastic"])
        R.B.prop("plant_pot", p[0], p[1], 0.7, R.y + h - 0.36, R.key, 1.25, 1.25, 1.25)


def hall(R):
    """The floor of the atrium: high magenta chairs beside the stair, a green snake of a sofa."""
    for i, (x, z) in enumerate(((23.6, 36.3), (25.9, 35.4), (24.6, 39.6), (26.9, 39.0), (23.9, 42.0), (26.5, 42.6))):
        c = np.array((x, z))
        low(R, c, 0.3)
        for a in ((20, 170) if i % 2 else (100, 250)):
            q = c + np.array((math.cos(math.radians(a)), math.sin(math.radians(a)))) * 1.0
            wings_chair(R, q, yaw_of(c - q))
    green = ("int_fabric_green", "int_fabric_green")
    K.curved_sofa(R, (24.4, 52.6), 2.0, 150, 285, green, 0.8, True)
    K.curved_sofa(R, (27.2, 49.6), 2.0, -30, 100, green, 0.8, True)
    circle(R, (24.6, 52.9), 2, 0.9, (WINE, RED), 40)
    low(R, (27.0, 49.4), 0.42)
    for p in ((21.6, 34.4), (28.6, 47.0), (28.9, 40.2)):
        planter(R, p, 0.55)
    R.put("kiosk_info", (29.6, 58.4), math.radians(-60))
    for v in np.arange(0.0, RUN1 + 1.0, 0.8):                                    # nothing lies under the lower part of the stair
        q, n, _ = frame_at(v)
        R.clear(q, 2 * WIDTH + 0.5, 0.9, math.atan2(n[1], n[0]))


def under_bar(R):
    """Oak tables with high chairs along the classrooms, lounge chairs along the hall."""
    for z in (37.6, 47.6, 57.4):
        d = unit(at(F1, z + 1) - at(F1, z), 1.0)
        for sg in (-1.0, 1.0):
            q = np.array((at(F1, z) - 2.55, z)) + d * sg * 1.2
            if R.put("table_high", q, math.atan2(d[1], d[0])):
                for o in (-0.45, 0.45):
                    for k in (-1, 1):
                        R.put("stool_bar_red" if (o > 0) == (k > 0) else "stool_bar", q + d * o + np.array((-d[1], d[0])) * k * 0.62, R.rnd.uniform(0, 6), pad=-0.03)
    for z in (28.4, 38.4, 48.4):
        circle(R, (at(CW, z) + 1.7, z), 3, 1.08, (RED, WINE), z * 10)


def cafe(R):
    """Curved counter in front of the core, rings of light above it, tables along the round glass front."""
    B, y = R.B, R.y
    c = np.array(pod(12.6, 6.0))
    arc = lambda a, r: c + np.array((math.cos(math.radians(a)), math.sin(math.radians(a)))) * r
    line = [tuple(arc(a, 3.3)) for a in np.linspace(-58, 62, 13)]
    R.take_poly(K.counter(B, R.key, line, y, 0.66, 1.08, "int_wood_white", "terrazzo_dark"), 1.12)
    for i, k in ((2, "register_top"), (10, "coffee_machine_big")):
        if S.have(k):
            B.prop(k, *line[i], yaw_of(arc(-58 + 10 * i, 1) - c), y + 1.08, R.key)
    # painted wall behind the counter
    e = max((e for e in R.E if e.kind == "wall" and e.n @ D2 > 0.95), key=lambda e: e.L, default=None)
    if e is not None:
        for u, v in e.free(0.0, 3.3, 0.02):
            wave(B, R.key, e.at(u, 0.012), e.at(v, 0.012), y + 0.1, y + 3.3)
        number(B, R.key, "CATALYST COFFEE", e.at(e.L / 2), e.n, y + 3.66, 0.3)
    for e in R.E:                                                                # slats of walnut round the core
        if e.kind == "wall" and e.L > 1.0 and e.n[0] < -0.3 and e.p[1] > 38:
            for u, v in e.free(0.0, 3.4, 0.03):
                if v - u > 0.3:
                    K.slats(B, R.key, e.at(u), e.at(v), y + 0.1, y + 3.9, 0.15, 0.06, 0.05, WALNUT)
    for a, r, h in ((-25, 0.62, 2.55), (12, 0.8, 2.75), (45, 0.55, 2.5)):
        K.ring_lamp(R, tuple(arc(a, 3.5)), r, y + h, 2.2, 0.1)
    for i in range(3, 12):                                                       # small tables at the windows
        a, b = np.array(inset(i, 1.45)), np.array(inset(i + 1, 1.45))
        for t in (0.25, 0.75):
            F.round_table(R, a + (b - a) * t, "table_cafe" if i % 2 else "table_cafe_wood", ("chair_shell_white", "chair_shell_orange", "chair_shell_black")[i % 3], 2 + i % 2)
    for s, k in ((11.5, 1.2), (14.0, 1.0)):
        planter(R, pod(s, k), 0.42)
    R.on_wall("plant_pot", None, 2)
    F.bins(R)


def wave(B, key, a, b, y0, y1, n=40, mats=(TEAL, "int_wall_lime", "int_wall_pink", "int_wall_navy", "int_wood_white", "int_wall_orange", TEAL)):
    """Mural of our own: bands that swing across a wall seen with a on the left."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.hypot(*(b - a)))
    d = (b - a) / L
    nn = np.array((-d[1], d[0]))
    k, H, s = len(mats), y1 - y0, np.linspace(0, 1, n + 1)
    cut = [np.zeros(n + 1)] + [np.clip((j + 0.5) / k - 0.02 + 0.09 * np.sin(s * 4.2 + j * 0.9) + 0.045 * np.sin(s * 9.3 + 2.1 * j), 0.02 * j, 1 - 0.02 * (k - j)) for j in range(1, k)] + [np.ones(n + 1)]
    for j in range(1, k):
        cut[j] = np.maximum(cut[j], cut[j - 1] + 0.012)
    P = a + d * (s * L)[:, None]
    N = np.tile((nn[0], 0, nn[1]), (n + 1, 1))
    for j, mat in enumerate(mats):
        lo, hi = (np.stack([P[:, 0], y0 + H * np.minimum(c, 1), P[:, 1]], 1) for c in (cut[j], cut[j + 1]))
        strip3(B.mesh(key), mat, lo, hi, N, N, s * L)


# the auditorium ------------------------------------------------------------------------------------------------------------

STEP = DROP / TIERS


def raked(R):
    """Thirteen curved rows on steps, a middle and two side aisles, the stage with a wall of screens, stairs up to the passage behind it."""
    B, m, key, y = R.B, R.mesh, R.key, R.y
    c, net = np.array(FOCUS), R.net
    ring = lambda a, b: shapely.intersection(net, K.ring(*c, a, b, 55, 125, 110), grid_size=1e-3)
    r = lambda i: RAKE + PITCH * i
    for i in range(1, TIERS + 1):
        g, top = ring(r(i), r(i + 1) if i < TIERS else 60.0), y + STEP * i
        K.prism(B, key, g, y, top, CHAR, "")
        edge = ring(r(i), r(i) + 0.05)
        m.flat("metal_brushed", edge, top, True)
        m.flat(CARPET, shapely.difference(g, edge, grid_size=1e-3), top, True)
    ledge = [ring(r(TIERS), 60.0).buffer(0.2, join_style="mitre").intersection(R.s.poly), rect(3.0, 9.0, 6.55, 10.75).intersection(R.s.poly)]
    for g in ledge:                                                      # the floor goes on through the doorways
        B.col.flat(g, y + DROP, TAG["carpet"])
    near = shapely.buffer(net, -1.12)
    for i in range(TIERS):
        rr, top = r(i) + 0.52, STEP * i
        arc = [math.pi / 2 + (k + 0.5) * 0.6 / rr for k in range(-40, 41)]
        arc = np.array([a for a in arc if abs(math.cos(a) * rr) > 0.88 and near.contains(Point(c + np.array((math.cos(a), math.sin(a))) * rr))])
        for a in arc:
            p = c + np.array((math.cos(a), math.sin(a))) * rr
            B.prop("chair_lecture", p[0], p[1], yaw_of(c - p), y + top, key)
        for b in np.split(arc, np.nonzero(np.diff(arc) > 0.7 / rr)[0] + 1):                               # solid where seats stand, and nowhere else
            if len(b):
                g = K.ring(*c, rr - 0.26, rr + 0.26, math.degrees(b[0] - 0.3 / rr), math.degrees(b[-1] + 0.3 / rr), 24)
                K.prism_col(B, g, y + top, y + top + 0.44, TAG["fabric"])
                R.take_poly(g, top + 0.5, 0.8)
    # stage and its wall of screens
    st = shapely.intersection(Polygon([(8.95, 9.0), (14.4, 9.0), (15.35, 11.1), (15.0, 11.45), (8.95, 11.45)]), net, grid_size=1e-3)
    K.prism(B, key, st, y, y + 0.3, CHAR, "wood_floor_oak")
    x0, x1, z = 9.15, 14.05, 9.12
    m.box("metal_black", (x0 + x1) / 2, z + 0.06, y + 1.1, y + 4.0, x1 - x0, 0.1, 0.0, "")
    a, b, q = x0 + 0.06, x1 - 0.06, z + 0.114
    m.quad("screen_on", (a, y + 1.16, q), (b, y + 1.16, q), (b, y + 3.94, q), (a, y + 3.94, q), (0, 0, 1), ((0, 1), (1, 1), (1, 0), (0, 0)))
    for e in R.E:
        if e.kind == "wall" and e.L > 1.0 and abs(e.n[0]) > 0.5:
            for u, v in e.free(DROP, 5.0, 0.0):
                if v - u > 1.0:
                    K.slats(B, key, e.at(u), e.at(v), y + DROP, R.s.top - 0.02, 0.17, 0.07, 0.05, OAK)
    B.light((x0 + x1) / 2, y + 2.5, z + 0.5, key, 4.0, 9.0, (0.8, 0.9, 1.0), (3.0, 2.0), 0)
    B.prop("podium", 14.2, 10.7, math.pi, y + 0.3, key)
    B.col.box(14.2, 10.7, y + 0.3, y + 1.4, 0.65, 0.5, math.pi, TAG["wood"])
    B.prop("table_seminar", 11.4, 10.5, 0.0, y + 0.3, key)
    B.col.box(11.4, 10.5, y + 0.3, y + 1.04, 1.8, 0.9, 0.0, TAG["wood"])
    for x in (10.9, 11.9):
        B.prop("chair_task", x, 9.75, math.pi, y + 0.3, key)
    R.take_poly(st, 0.35, 0.8)
    # from the door behind the stage down to the front: a landing and nine steps along the stage wall
    n, x = 10, 6.55
    K.prism(B, key, shapely.intersection(rect(3.0, 9.0, x, 10.75), net, grid_size=1e-3), y, y + DROP, CHAR, CARPET)
    K.steps(B, key, (x, 9.09), (x, 10.75), (1.0, 0.0), y + DROP, n, DROP / n, 0.265, CARPET, CHAR, "metal_brushed", 0.04)
    B.railing(None, (x, 10.79), (x + 0.265 * (n - 1), 10.79), "glass", m, y=y + DROP, y1=y + DROP / n)
    B.railing(None, (5.35, 10.79), (x, 10.79), "glass", m, y=y + DROP)
    R.take_poly(rect(5.0, 9.0, 9.0, 10.85), 1.6, 0.8)
    for x, i in ((9.9, 0), (13.3, 0), (c[0] + 0.1, 5), (c[0] - 0.15, 10), (6.4, TIERS), (16.8, TIERS)):       # by hand: the floor has fourteen heights
        rr = r(i) + (0.5 * PITCH if 0 < i < TIERS else 0.75 if i else -0.8)
        B.drop(x, c[1] + math.sqrt(rr * rr - (x - c[0]) ** 2), y + STEP * i, 0, R.rnd.uniform(-3, 3), key)
    for p, _, _ in S.cells(R, 2.7, 2.7, 0.8):
        if shapely.buffer(net, -0.5).contains(Point(p)):
            lamp(B, key, p, R.s.top, 5.0, 11.0, WARM, 0.12)
    for x in (9.6, 11.6, 13.4):
        m.cylinder("metal_black", x, 12.6, R.s.top - 0.45, R.s.top - 0.1, 0.11, 12)
        B.light(x, R.s.top - 0.5, 12.6, key, 6.0, 9.0, (1.0, 0.92, 0.8), (0.2, 0.2))


def control(R):
    F.server(R)


# the space between ------------------------------------------------------------------------------------------------------------

def atrium(B):
    """Skylights and lamps for the hall."""
    m, top, y1 = B.mesh("atrium"), B.floors[6].y + B.floors[6].H, B.floors[1].y
    for c, (a, b), g in ovals():
        r = shapely.get_coordinates(shapely.orient_polygons(g).exterior)[:-1]
        for u, v in zip(r, np.roll(r, -1, 0)):                        # white well, seen from inside
            m.vrect(STEEL, v, u, top, top + 0.34)
        K.prism(B, "atrium", shapely.difference(shapely.buffer(g, 0.14), g), top - 0.05, top + 0.001, STEEL, "", STEEL, collide=False)
        m.flat(SKY, g, top + 0.33, False)
        for t in np.arange(-0.6, 0.61, 0.4):                          # bars of the skylight
            e = shapely.get_coordinates(shapely.intersection(g, LineString([(c[0] - 6, c[1] + t * a), (c[0] + 6, c[1] + t * a)])))
            if len(e) > 1:
                m.beam(STEEL, (e[0][0], top + 0.28, e[0][1]), (e[-1][0], top + 0.28, e[-1][1]), 0.05, 0.09)
        for t in (-0.45, 0.45):
            q = c + np.array((0.0, 1.0)) * a * t
            B.light(q[0], top - 0.1, q[1], "atrium", 190.0, 38.0, DAY, (2.4, 2.4))
    for z in np.arange(HEAD + 1.4, 58.6, 1.9):                         # air nozzles in the white band over the hall
        x = at(CW, z)
        d = unit(at(CW, z + 0.5) - at(CW, z - 0.5), 1.0)
        n = np.array((-d[1], d[0]))
        q = lambda o: (x + n[0] * o, y1 + 4.08, z + n[1] * o)
        m.tube("metal_black", q(-0.01), q(0.07), 0.15, 16, True)
        m.tube(STEEL, q(0.0), q(0.045), 0.19, 16, True)
    for lv in UP:                                                     # lamps on brackets along the lab bar, one row for each storey
        y = B.floors[lv].y - 0.42
        for z in (24.5, 31.0, 37.5, 44.0, 50.5, 57.0):
            x = at(CW, z) - 0.32
            B.light(x, y, z, "atrium", 7.5 if lv > 2 else 11.0, 13.0, (1.0, 0.95, 0.88), (0.3, 0.3))
            m.cylinder(STEEL, x, z, y + 0.02, y + 0.16, 0.12, 12)
            m.disc("light_panel", x, y + 0.02, z, 0.12, 12, False)
            m.box(STEEL, x + 0.18, z, y + 0.05, y + 0.12, 0.3, 0.05, 0.0, "")
