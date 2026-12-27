"""Badger and Rosen SquashBusters Center: eight squash courts in one row behind the blank wall to the park, a viewing gallery and a balcony
behind their glass backs, a triangular atrium between them and the garage, the fitness centre on top with its ribbon of windows.

Plan axes: x and z as in interior_builder. The park side is a line of five straight pieces, `V`. Most of the plan follows it: t = metres along
it from the north-west end, a = metres into the building. Sources and what is our own: docs/research/interiors.md.
"""
import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon

import interior_furnish as F
import interior_kit as K
import interior_props as props
import interior_sets as S
from interior_builder import Builder
from interior_geom import TAG, fwd, polygons, rect, right, triangulate, yaw_of
from interior_hero import Draw
from interior_text import write

SLATE, WHITE, YELLOW, ORANGE, CARPET = "int_slate_tile", "drywall_white", "drywall_yellow", "int_wall_orange", "int_carpet_charcoal"
FLAGS = ("fabric_red", "int_fabric_orange", "fabric_navy", "drywall_yellow", "int_fabric_green", "fabric_grey")
PALETTE = dict(floor_lobby=SLATE, floor_hall=SLATE, carpet=CARPET, floor_class="carpet_grey", ceil_lobby=WHITE, ceil_open="ceiling_exposed", rail="glass", rail_metal="metal_white",
               frame="metal_black", door_class="door_wood_glass", stair_floor="rubber_floor", light=(1.0, 0.96, 0.9), lockers=False)

V = np.array([(10.70, -0.59), (15.21, 5.28), (21.18, 11.49), (28.37, 18.38), (43.49, 29.69), (49.90, 33.56)])
LEN = np.hypot(*np.diff(V, axis=0).T)
DIR = np.diff(V, axis=0) / LEN[:, None]
NRM = np.stack([-DIR[:, 1], DIR[:, 0]], 1)                   # into the building
S0 = np.concatenate([[0], np.cumsum(LEN)])

N, W, T, DEEP = 8, 6.10, 0.12, 9.75                          # courts: number, width, wall between two of them at the front, depth
LINE = 0.22                                                  # face of the front walls behind the outer wall
GLASS = LINE + DEEP                                          # glass backs
EDGE = 12.5                                                  # edge of the balcony over the gallery
INNER = 15.2                                                 # edge of the atrium
WEST, SOUTH = 7.4, 36.4                                      # inner walls of the rooms on the two straight sides
STAIR = (9.6, 31.0, 14.6, 34.2)                              # open stair in the right angle of the atrium
TIN, SERVE, OUT, OUTB = 0.48, 1.78, 4.57, 2.13               # lines on the walls
TOPF, TOPB = 5.35, 2.55                                      # top edge of the walls between the courts, front and back
FRONT = np.array([(49.90, 33.56), (43.44, 45.85)])           # the glazed front above the entrance
FD = (FRONT[1] - FRONT[0]) / np.hypot(*(FRONT[1] - FRONT[0]))
FN = np.array([-FD[1], FD[0]])                               # into the building


# ---------------------------------------------------------------- the curved side

def off(a, ext=4.0):
    """The park side moved a metres into the building, longer by ext at both ends."""
    P = V.copy()
    P[0], P[-1] = P[0] - DIR[0] * ext, P[-1] + DIR[-1] * ext
    out = [P[0] + NRM[0] * a] + [P[k] + a * (NRM[k - 1] + NRM[k]) / (1 + NRM[k - 1] @ NRM[k]) for k in range(1, len(P) - 1)] + [P[-1] + NRM[-1] * a]
    return [tuple(p) for p in out]


def band(a, b):
    return Polygon(off(a) + off(b)[::-1])


def deep(a):
    """Everything more than a metres behind the park side."""
    o = off(a)
    return Polygon(o + [(o[-1][0], 70.0), (-12.0, 70.0), (-12.0, o[0][1])])


def seg(t):
    return min(max(int(np.searchsorted(S0, t, side="right")) - 1, 0), len(LEN) - 1)


def at(t, a=0.0):
    k = seg(t)
    return V[k] + DIR[k] * (t - S0[k]) + NRM[k] * a


def sector(t0, t1, a0=-6.0, a1=40.0):
    return Polygon([at(t0, a0), at(t0, a1), at(t1, a1), at(t1, a0)])


def part(t0, t1, a0, a1):
    return shapely.intersection(sector(t0, t1), band(a0, a1))


def row(a, t0, t1, pitch, n=99):
    """Places along the park side at the depth a: (point, direction along, direction into the building)."""
    s = LineString(off(a, 0.0))
    u0, u1 = s.project(Point(at(t0, a))), s.project(Point(at(t1, a)))
    k = min(int((u1 - u0) / pitch), n)
    for i in range(k):
        u = (u0 + u1) / 2 + (i - (k - 1) / 2) * pitch
        p, q = np.array(s.interpolate(u - 0.05).coords[0]), np.array(s.interpolate(u + 0.05).coords[0])
        d = (q - p) / np.hypot(*(q - p))
        yield np.array(s.interpolate(u).coords[0]), d, np.array([-d[1], d[0]])


def front(a, b=-3.0, s0=-4.0, s1=20.0):
    """Strip behind the glazed front, from b to a metres into the building."""
    q = lambda s, d: tuple(FRONT[0] + FD * s + FN * d)
    return Polygon([q(s0, b), q(s1, b), q(s1, a), q(s0, a)])


def court_frames():
    out = []
    for i in range(N):
        t = 0.03 + i * (W + T)
        a, b = at(t), at(t + W)
        w = float(np.hypot(*(b - a)))
        d = (b - a) / w
        n = np.array([-d[1], d[0]])
        out.append(dict(i=i, o=a + n * LINE, d=d, n=n, w=w))
    return out


COURTS = court_frames()
ATRIUM = shapely.intersection(deep(INNER), rect(9.6, 0, 60, 34.2))


def P(c, u, v):
    """Point in a court: u from its left wall, v from the front wall."""
    return c["o"] + c["d"] * u + c["n"] * v


def zone(i):
    """Share of court i in the plan of the storey: from the outer wall to the glass, up to the middle of the walls beside it."""
    c = COURTS[i]
    lo, hi = COURTS[i - 1] if i else None, COURTS[i + 1] if i < N - 1 else None
    m = lambda v: (P(lo, lo["w"], v) + P(c, 0, v)) / 2 if lo else P(c, -0.6, v)
    q = lambda v: (P(c, c["w"], v) + P(hi, 0, v)) / 2 if hi else P(c, c["w"] + 0.07, v)
    return Polygon([m(-1.0), m(DEEP), P(c, 0, DEEP), P(c, c["w"], DEEP), q(DEEP), q(-1.0)])


def join(*g):
    a = g[0]
    for b in g[1:]:
        a = a.union(b.buffer(0.004, join_style="mitre"))
    return a.buffer(0)


EAST = COURTS[-1]                                            # everything beyond its right wall is the glazed hall
HALL = Polygon([P(EAST, EAST["w"] + 0.07, v) for v in (-3.0, DEEP)] + [P(EAST, EAST["w"] + 9, v) for v in (DEEP, -3.0)])
FRONT2 = join(HALL, front(5.0).intersection(band(GLASS, EDGE)), front(5.03).intersection(deep(EDGE)))     # the small step keeps its edges towards HIGH and the gallery apart
HIGH = join(band(-1, EDGE), shapely.intersection(deep(EDGE - 0.1), rect(-3, 2, 5.6, 12.52)))      # two storeys high; north of the stair the balcony would be a dead corner
NOOK = Polygon([(19.35, 38.97), (21.75, 38.97), (21.75, 40.35), (27.55, 40.35), (27.55, 45), (19.35, 45)])      # behind the lift and stair B
EMPTY = Polygon()
DESK_WALL = ((32.9, 37.9), (35.6, 32.8))                     # yellow wall between the check-in desk and the lockers


def draw(plan):
    B = Builder(plan, PALETTE)
    B.default_draw = 80.0
    for lv in (1, 2, 3, 4):
        B.section(lv)
    B.section("courts", "squash courts", 2, 110.0)
    stair = K.OpenStair(B, STAIR, "w", [1, 2, 3, 4], tread="wood_oak", riser=WHITE, lip=0.05, nose=0.035, side=WHITE, floor="wood_oak", style="glass")
    B.later.append(lambda: foot_plates(B, stair))
    ground(Draw(B, 1), stair)
    second(Draw(B, 2), stair)
    third(Draw(B, 3), stair)
    fourth(Draw(B, 4), stair)
    B.later += [lambda: courts(B), lambda: front_hall(B), lambda: atrium_parts(B), lambda: directory(B)]
    return B


# ---------------------------------------------------------------- floor 1

def foot_plates(B, stair):
    """Closes the first steps of the open stair from below. K.flight has no underside there, because it expects the foot of a flight on a floor."""
    gap, land = stair.gap / 2, stair.d - stair.land
    fw = stair.w / 2 - gap
    a, e, Y = gap + fw / 2, fw / 2 + 0.045, [B.floors[k].y for k in stair.levels]
    for i, (y0, y1) in enumerate(zip(Y, Y[1:])):
        for side, b, way, y in ((-a, 0.0, 1, y0), (a, land, -1, (y0 + y1) / 2)):
            if i or way < 0:                                 # the lowest flight does stand on the floor
                n = max(2, math.ceil((y1 - y0) / 2 / 0.172 - 1e-6))
                c = b + way * min(0.22 / ((y1 - y0) / 2 / n) * land / (n - 1), land * 0.4)
                B.mesh(stair.levels[i]).flat(WHITE, stair.poly(side - e, side + e, min(b, c), max(b, c)), y, False)


def ground(D, stair):
    fl = D.fl
    lamp = dict(kind="strip", step=3.3, k=5.2)
    D.open_floor("lobby", "Atrium Hall", ceil=WHITE, ceil_h=3.35, light=lamp, furnish=False)
    D.area(ATRIUM, "atrium", "Atrium", shaft=True, light=False, furnish=False)
    # along the park: team room, door to the playground, the open office
    team = D.room(part(-3, 12.2, 0, 9.5), "conference", "Team Room", 102, door=[tuple(at(4.0, 9.5)), tuple(at(10.6, 9.5))], glass=True, floor="carpet_grey", wall=WHITE,
                  ceil="ceiling_exposed", ceil_h=0, accent=("drywall_red", yaw_of(DIR[1])), opts=dict(axis=axis(4), glass_top=3.0), furnish=team_room,
                  light=dict(kind="strip", step=3.0, k=5.4))
    park = D.area(part(12.2, 17.4, 0, 9.5), "lobby", "Park Entrance", ceil_h=3.35, light=lamp, furnish=False, opts=dict(entry=True))
    office = D.room(part(17.4, 39.5, 0, 9.5), "openoffice", "SquashBusters Offices", 104, door=[tuple(at(20.0, 9.5)), tuple(at(37.6, 9.5))], glass=True, floor="carpet_grey",
                    ceil="ceiling_exposed", ceil_h=0, opts=dict(axis=axis(30), glass_top=3.0), furnish=offices, light=dict(kind="strip", step=3.2, k=5.2))
    fl.wall(team, park), fl.wall(office, park)
    office.accent = (ORANGE, yaw_of(-DIR[2]))
    D.area(sector(39.5, 60), "lobby", "SquashBusters Lobby", ceil=WHITE, accent=(YELLOW, math.pi), ceil_h=3.35, light=lobby_lamps, furnish=False, opts=dict(entry=True))
    # straight sides: club sports, restrooms, staff
    D.room(rect(-1, 18.3, WEST, 28.6), "office", "Club Sports Office", 110, door="e.3 e.8", glass=True, floor="carpet_grey", ceil_h=2.9, accent=("drywall_red", "outer"), furnish=club_office)
    D.room(rect(-1, 28.6, WEST, 32.5), "restroom", "All-Gender Restroom", 106, door="e")
    D.room(rect(-1, 32.5, WEST, SOUTH), "restroom", "All-Gender Restroom", 108, door="e")
    D.area(rect(WEST, SOUTH, 9.4, 44), "corridor", "Staff Corridor", ceil_h=2.8, light=dict(kind="panel", step=3.0, k=4.6))
    D.room(rect(-1, SOUTH, WEST, 44), "mech", "Mechanical Room", door="e")
    x = [9.4] + [v + D._shift(np.array([v, 38.0]), np.array([v, 42.0]), np.array([1.0, 0.0])) for v in (12.7, 16.0)]
    for i, a in enumerate(x[:2]):
        D.room(rect(a, SOUTH, x[i + 1], 44), "office", "Campus Recreation", 112 + 2 * i, door="n.75")
    D.room(Polygon([(x[2], SOUTH), (19.35, SOUTH), (19.35, 39.0), (21.75, 39.0), (21.75, 44), (x[2], 44)]), "office", "Campus Recreation", 116, door=(18.3, SOUTH))
    D.shaft(rect(21.75, 40.35, 27.55, 44))
    D.shaft(rect(32.0, 43.45, 43.0, 45))                     # yellow wall behind the lockers
    stair.draw(D)
    D.entries(depth=0)
    D.columns([tuple(at(17.11, 9.5))] + [tuple(at(t, 12.4)) for t in (8.0, 24.0, 32.0)] + [tuple(at(47.2, 9.5)), (28.6, 40.2), (32.6, 40.3)], 0.5, "concrete_smooth", True)
    D.wall(*DESK_WALL, t=0.16, h=3.7, mat=YELLOW)             # higher than the ceiling, which the window heads push up to 3.46
    D.set(Polygon([at(39.6, 1), at(39.6, 18), (32.3, 46), (50, 46), at(54, 1)]), lobby)
    D.set(ATRIUM, atrium_floor)
    D.set(part(12.3, 17.3, 0.2, 9.4), park_hall)
    D.set(part(-3, 39.5, 9.6, INNER), hall_floor)
    D.set(rect(27.7, 36.5, 32.0, 41), snack)
    fl.fittings += [lambda f: blinds(f, rect(21.6, 40.4, 27.7, 44)), lambda f: blinds(f, rect(32.5, 43.5, 42.6, 45))]


def axis(k):
    """Room axis along the park side at t."""
    j = seg(k)
    return (tuple(DIR[j]), tuple(NRM[j]))


def blinds(fl, g):
    """Closed blinds behind the windows inside g: no look at the back of a shaft from outside."""
    m = fl.b.mesh(fl.level)
    for a, b, y0, y1, k in fl.windows:
        c = (np.asarray(a) + np.asarray(b)) / 2
        if k == "window" and g.buffer(0.3).contains(Point(c)):
            d = (np.asarray(b) - np.asarray(a)) / np.hypot(*(np.asarray(b) - np.asarray(a)))
            n = np.array([-d[1], d[0]])
            n = n if fl.outline.contains(Point(c + n * 0.2)) else -n
            p, q = np.asarray(a) + n * 0.05, np.asarray(b) + n * 0.05
            p, q = (p, q) if (q - p) @ np.array([-n[1], n[0]]) > 0 else (q, p)
            for k, sg in ((0.0, -1), (0.012, 1)):            # and from the room, where the shaft covers only half of the window
                u, v = p + n * k, q + n * k
                m.facing("int_blind", (u[0], fl.y + y0 - 0.05, u[1]), (v[0], fl.y + y0 - 0.05, v[1]), (v[0], fl.y + y1 + 0.05, v[1]), (u[0], fl.y + y1 + 0.05, u[1]), (sg * n[0], 0, sg * n[1]),
                         ((0, y1 - y0), (1.7, y1 - y0), (1.7, 0), (0, 0)))


# ---------------------------------------------------------------- floor 2: the courts

def second(D, stair):
    fl = D.fl
    lamp = dict(kind="strip", step=3.3, k=5.0)
    D.open_floor("commons", "Court Gallery", floor=CARPET, ceil=WHITE, ceil_h=3.3, light=lamp, furnish=trim)
    D.area(HIGH, "commons", "Court Gallery", floor=CARPET, ceil=WHITE, shaft=True, light=False, furnish=False)
    D.area(FRONT2, "commons", "Front Hall", floor=CARPET, ceil=WHITE, wall=WHITE, accent=(YELLOW, math.pi), shaft=True, light=False, furnish=False)
    for i in range(N):
        D.room(zone(i), "gym", f"Squash Court {i + 1}", group="circ", shaft=True, section="courts", floor_poly=EMPTY, floor="wood_floor_maple", wall=WHITE, ceil=WHITE,
               base="", light=False, furnish=False, loot=0.5)
    D.void(ATRIUM, shaft=True, wall=WHITE)
    rooms = D.rooms(-1, WEST, 18.3, SOUTH, 3, "classroom", "Tutoring Classroom", (201, 203, 205), door="e", along="z", glass=True, floor="carpet_grey", ceil_h=2.9, opts=dict(known=True))
    for i, r in enumerate(rooms):
        r.accent = ((ORANGE, "int_wall_blue", "int_wall_lime")[i], "outer")
    changing(D, -1, 9.9, "Men's Locker Room", "int_wall_navy", 8.7)
    changing(D, 9.9, 19.35, "Women's Locker Room", "drywall_red", 17.9)
    D.room(NOOK, "storage", "Stringing Room", 207, door=(27.55, 41.5), furnish=stringing, floor="vct_grey", wall=WHITE)
    stair.draw(D)
    D.set(part(-3, 60, GLASS, EDGE - 0.02), waiting)
    D.set(shapely.difference(join(part(-3, 60, EDGE + 0.02, INNER), rect(27.6, 36, 48, 47)), FRONT2.buffer(0.02)), gallery)
    D.set(FRONT2, front_seats)
    for i in range(1, N):                                    # orange stripes across the gallery, one from every pier
        a, b = COURTS[i - 1], COURTS[i]
        p, q = P(a, a["w"] - 0.1, DEEP + 0.36), P(b, 0.1, DEEP + 0.36)
        n = (a["n"] + b["n"]) / 2
        fl.inlays.append((Polygon([p, q, q + n * 4.85, p + n * 4.85]), "int_carpet_orange"))


def third(D, stair):
    D.open_floor("commons", "Viewing Balcony", floor=CARPET, ceil=WHITE, ceil_h=3.2, light=dict(kind="strip", step=3.3, k=4.8), furnish=trim)
    D.void(join(HIGH, *[zone(i) for i in range(N)]), shaft=False, ceil=WHITE, ceil_h=0, wall=WHITE, section="courts", light=False)
    D.void(FRONT2, shaft=False, ceil=WHITE, ceil_h=0, wall=WHITE, accent=(YELLOW, math.pi), section="courts", light=False)
    D.void(ATRIUM, shaft=True, wall=WHITE)
    D.room(rect(-1, 18.3, WEST, 30.4), "dance", "Yoga Studio", 301, door="e.2 e.85", glass=True, ceil=WHITE, ceil_h=3.2, accent=("int_wall_plum", "outer"), furnish=yoga)
    D.room(rect(-1, 30.4, WEST, SOUTH), "office", "Coaches", 303, door="e", glass=True, accent=(ORANGE, "outer"))
    D.room(rect(-1, SOUTH, 9.9, 45), "conference", "Board Room", 305, door=(8.7, SOUTH), glass=True, accent=("int_wall_blue", "outer"))
    D.room(rect(9.9, SOUTH, 19.35, 45), "lounge", "Alumni Lounge", 307, door="n.3 n.8", glass=True, accent=(YELLOW, "outer"))
    D.room(NOOK, "laundry", "Laundry", 309, door=(27.55, 41.5))
    stair.draw(D)
    D.set(join(part(-3, 60, EDGE, INNER), rect(27.6, 36, 48, 47)), balcony)


# ---------------------------------------------------------------- floor 4: fitness

def fourth(D, stair):
    fl = D.fl
    D.open_floor("commons", "Fitness Center", floor="rubber_floor", ceil="ceiling_exposed", ceil_h=0, light=dict(kind="strip", step=3.3, k=6.0), furnish=paint, opts=dict(no_ducts=True))
    D.void(ATRIUM, shaft=False, ceil="int_skylight", ceil_h=0, wall=WHITE, light=False)
    D.room(rect(-1, 18.3, WEST, 24.2), "office", "Fitness Staff", 401, door="e", glass=True)
    D.room(rect(-1, 24.2, WEST, 28.3), "restroom", "Women's Restroom", 403, door="e")
    D.room(rect(-1, 28.3, WEST, 32.4), "restroom", "Men's Restroom", 405, door="e")
    D.room(rect(-1, 32.4, WEST, SOUTH), "mech", "Air Handling", 407, door="e")
    D.room(rect(-1, SOUTH, 19.35, 45), "dance", "Multipurpose Room", 409, door=[(8.6, SOUTH), (18.0, SOUTH)], glass=True, ceil=WHITE, ceil_h=3.2, furnish=multi_room)
    D.room(NOOK, "storage", "Equipment Storage", 411, door=(27.55, 41.5))
    stair.draw(D)
    fl.inlays += [(part(5.0, 45.0, 12.35, 13.75), "track_rubber")] + [(part(5.0, 45.0, a, a + 0.05), "plastic_white") for a in (12.3, 13.75)]
    D.columns([tuple((P(COURTS[i - 1], W, DEEP) + P(COURTS[i], 0, DEEP)) / 2) for i in (2, 4, 6)], 0.42, WHITE, True)
    D.set(join(part(-3, 60, 0, INNER), rect(27.6, 34, 50, 47)), fitness)
    fl.fittings.append(air)


def air(fl):
    """Ducts and pipes under the open ceiling follow the bend of the park side."""
    m, top = fl.b.mesh(4), fl.y + fl.H
    for a, t0, t1, w, h, mat in ((6.6, 1.0, 50.5, 0.6, 0.4, "metal_galvanized"), (10.3, 2.0, 47.0, 0.0, 0.05, "metal_red"), (10.6, 2.0, 47.0, 0.0, 0.035, "metal_white")):
        k = [t for t in S0[1:-1] if t0 < t < t1]
        o = off(a)
        q = [at(t0, a)] + [np.array(o[int(np.argmin(np.abs(S0 - t)))]) for t in k] + [at(t1, a)]
        for u, v in zip(q, q[1:]):
            if w:
                m.beam(mat, (u[0], top - h / 2 - 0.1, u[1]), (v[0], top - h / 2 - 0.1, v[1]), w, h)
            else:
                m.tube(mat, (u[0], top - 0.18, u[1]), (v[0], top - 0.18, v[1]), h, 6)


# ---------------------------------------------------------------- the courts

def slope(m, C, mat, p, q, y, yp, yq, n, tag=0):
    """Upright face over p-q whose top runs from yp to yq; n points to the viewer."""
    a, b, c, d = (p[0], y, p[1]), (q[0], y, q[1]), (q[0], yq, q[1]), (p[0], yp, p[1])
    L = float(np.hypot(*(np.asarray(q) - np.asarray(p))))
    m.facing(mat, a, b, c, d, (n[0], 0, n[1]), ((0, 0), (L, 0), (L, y - yq), (0, y - yp)))
    if C is not None:
        C.quad(a, b, c, d, tag)


def turned_floor(m, mat, g, y, c):
    """Floor of a court: the boards run from the glass to the front wall."""
    t = triangulate(g).reshape(-1, 2)
    if len(t):
        pos = np.stack([t[:, 0], np.full(len(t), y), t[:, 1]], 1)
        nr = np.tile((0, 1.0, 0), (len(t), 1))
        m.tris(mat, pos, nr, np.stack([(t - c["o"]) @ c["d"], (t - c["o"]) @ c["n"]], 1), m._wind(pos, nr, np.arange(len(t)).reshape(-1, 3)))


def courts(B):
    m, C = B.mesh("courts"), B.col
    y, top = B.floors[2].y, B.floors[3].y + B.floors[3].H
    red, lw = "plastic_red", 0.05
    for c in COURTS:
        w, n = c["w"], c["n"]
        # floor and its lines
        Q = lambda u0, v0, u1, v1: Polygon([P(c, u0, v0), P(c, u1, v0), P(c, u1, v1), P(c, u0, v1)])
        lines = [Q(0, 5.44, w, 5.49), Q(w / 2 - lw / 2, 5.49, w / 2 + lw / 2, DEEP)]
        for u in (0.0, w - 1.6 - lw):
            lines += [Q(u + (1.6 if u == 0 else 0), 5.49, u + (1.6 if u == 0 else 0) + lw, 5.49 + 1.6 + lw), Q(u if u == 0 else u, 5.49 + 1.6, u + 1.6 + lw, 5.49 + 1.6 + lw)]
        g = shapely.union_all(lines, grid_size=1e-3)
        whole = Q(0, 0, w, DEEP)
        turned_floor(m, "wood_floor_maple", shapely.difference(whole, g, grid_size=1e-3), y, c)
        turned_floor(m, red, shapely.intersection(whole, g, grid_size=1e-3), y, c)
        C.flat(Q(-0.3, -0.1, w + 0.3, DEEP + 0.02), y, TAG["wood"])
        # front wall with tin, service line and out line
        a, b = P(c, 0, 0), P(c, w, 0)
        for y0, y1, mat in ((TIN, SERVE, WHITE), (SERVE, SERVE + lw, red), (SERVE + lw, OUT, WHITE), (OUT, OUT + lw, red), (OUT + lw, top - y, WHITE)):
            m.vrect(mat, a, b, y + y0, y + y1)
        k = n * 0.03
        m.vrect("metal_white", a + k, b + k, y, y + TIN - lw)
        m.vrect(red, a + k, b + k, y + TIN - lw, y + TIN)
        m.facing(red, (a[0], y + TIN, a[1]), (b[0], y + TIN, b[1]), (b[0] + k[0], y + TIN, b[1] + k[1]), (a[0] + k[0], y + TIN, a[1] + k[1]), (0, 1, 0), ((0, 0), (1, 0), (1, 1), (0, 1)))
        C.wall(a - n * 0.06, b - n * 0.06, y, top, 0.12, TAG.get("plaster", 0), 0.1, 0.1)
        glass_back(B, m, c, y)
    walls(B, m, y, top)
    lamps_over(B, top)


def walls(B, m, y, top):
    """Walls beside the courts. Their top edge falls from the front to the glass, so that one sees all courts from the balcony."""
    C, red = B.col, "plastic_red"
    out = DEEP + 0.36                                         # they end as piers in front of the glass
    for i in range(N + 1):
        l, r = COURTS[i - 1] if i else None, COURTS[i] if i < N else None
        if i == N:
            side_glass(B, m, l, y, top)
            continue
        full = i == 0
        F0, B0 = (P(l, l["w"], 0), P(l, l["w"], out)) if l else (P(r, -0.6, 0), P(r, -0.6, out))
        F1, B1 = (P(r, 0, 0), P(r, 0, out)) if r else (P(l, l["w"] + 0.14, 0), P(l, l["w"] + 0.14, out))
        hf, hb = (top - y, top - y) if full else (TOPF, TOPB)
        for a, b, c, sg in ((F0, B0, l, -1), (F1, B1, r, 1)):
            nn = (c or l or r)["d"] * sg
            if c is None and i == 0:
                continue
            slope(m, C, WHITE if c else YELLOW, a, b, y, y + hf, y + hb, nn)
            if c is not None:                                 # out line
                k, e = nn * 0.004, (a + (b - a) * DEEP / out)
                m.facing(red, (a[0] + k[0], y + OUT, a[1] + k[1]), (e[0] + k[0], y + OUTB, e[1] + k[1]), (e[0] + k[0], y + OUTB + 0.05, e[1] + k[1]), (a[0] + k[0], y + OUT + 0.05, a[1] + k[1]),
                         (nn[0], 0, nn[1]), ((0, 0), (9, 0), (9, 0.05), (0, 0.05)))
        if l and r:                                           # the gap between two front walls, the top
            m.vrect(WHITE, F0, F1, y, top)
            nt = np.array([0, 1.0, 0])
            t = [(F0[0], y + hf, F0[1]), (F1[0], y + hf, F1[1]), (B1[0], y + hb, B1[1]), (B0[0], y + hb, B0[1])]
            m.facing("metal_white", *t, nt, ((0, 0), (0.2, 0), (0.5, 10), (0, 10)))
            C.quad(*t, 0)
        if i == 0:
            B0 = P(r, -0.35, out)
        m.vrect(WHITE, B0, B1, y, y + hb)
        C.quad((B0[0], y, B0[1]), (B1[0], y, B1[1]), (B1[0], y + hb, B1[1]), (B0[0], y + hb, B0[1]))
        pier(B, m, i, B0, B1, y, y + min(hb, TOPB), top)


def side_glass(B, m, c, y, top):
    """Side wall of court 8 towards the hall behind the front: two rows of glass on steel posts, seen from the street."""
    C, w, th = B.col, c["w"], math.atan2(c["d"][1], c["d"][0])
    d, n, u, H = c["d"], c["n"], w + 0.03, 4.9
    v = np.linspace(0.12, DEEP - 0.08, 6)
    for y0, y1, v0, v1, wd in ((y, top, -0.45, 0.06, 0.26), (y, y + TOPB, DEEP - 0.02, DEEP + 0.36, 0.26)):      # end of the front wall, pier at the back
        p = P(c, w + 0.13, (v0 + v1) / 2)
        m.box(WHITE, p[0], p[1], y0, y1, wd, v1 - v0, th, "b")
        C.box(p[0], p[1], y0, y1, wd, v1 - v0, th, 0)
    for j in range(3):
        p = P(c, w + 0.05 + 0.08 * j, DEEP + 0.376)
        m.box("metal_panel_silver", p[0], p[1], y + 0.02, y + TOPB - 0.02, 0.045, 0.03, th, "f")
    for k in v:
        p = P(c, u + 0.13, k)
        m.box("metal_grey", p[0], p[1], y, top, 0.1, 0.1, th, "tb")
        C.box(p[0], p[1], y, top, 0.1, 0.1, th, TAG["metal"])
    for h in (H + 0.08, 6.7):
        a, b = P(c, u + 0.13, v[0]), P(c, u + 0.13, v[-1])
        m.tube("metal_grey", (a[0], y + h, a[1]), (b[0], y + h, b[1]), 0.045, 6)
    for a, b in zip(v, v[1:]):
        p, q = P(c, u, a + 0.006), P(c, u, b - 0.006)
        for y0, y1 in ((0.02, 2.13), (2.142, H)):
            m.vrect("glass_clear", p + d * 0.006, q + d * 0.006, y + y0, y + y1)
            m.vrect("glass_clear", q - d * 0.006, p - d * 0.006, y + y0, y + y1)
            C.wall(p, q, y + y0, y + y1, 0.05, TAG["glass"])
        e = (p + q) / 2
        m.box("metal_brushed", e[0], e[1], y, y + 0.035, 0.045, b - a, th, "b")
        for t in (0.5,):
            g = P(c, u + 0.0, a + (b - a) * t)
            m.box("metal_white", g[0], g[1], y + 2.05, y + 2.22, 0.03, 0.09, th)
    for k in v:
        for h in (0.35, 2.05, 3.4, 4.6):
            for e in (-0.09, 0.09):
                g = P(c, u, min(max(k + e, 0.1), DEEP - 0.1))
                m.box("metal_white", g[0], g[1], y + h, y + h + 0.13, 0.03, 0.08, th)
            g = P(c, u + 0.05, k)
            m.box("metal_grey", g[0], g[1], y + h + 0.04, y + h + 0.09, 0.1, 0.05, th)
    for sg in (-1, 1):                                        # out line on the glass, seen from both sides
        a, b, k, nn = P(c, u, 0.0), P(c, u, DEEP), d * sg * 0.009, d * sg
        m.facing("plastic_red", (a[0] + k[0], y + OUT, a[1] + k[1]), (b[0] + k[0], y + OUTB, b[1] + k[1]), (b[0] + k[0], y + OUTB + 0.05, b[1] + k[1]), (a[0] + k[0], y + OUT + 0.05, a[1] + k[1]),
                 (nn[0], 0, nn[1]), ((0, 0), (9, 0), (9, 0.05), (0, 0.05)))


def pier(B, m, i, a, b, y, y1, top):
    """End of a wall: ribbed metal, the number of the court to its right, a steel column up to the fitness floor."""
    d = (b - a) / np.hypot(*(b - a))
    n = np.array([-d[1], d[0]])
    L = float(np.hypot(*(b - a)))
    th = math.atan2(d[1], d[0])
    k = max(2, round(L / 0.075))
    for j in range(k):
        p = a + d * L * (j + 0.5) / k + n * 0.016
        m.box("metal_panel_silver", p[0], p[1], y + 0.02, y1 - 0.02, L / k * 0.55, 0.03, th, "f")
    if 0 < i < N:
        c = (a + b) / 2 - n * 0.2
        m.cylinder("metal_white", c[0], c[1], y1, top, 0.085, 12)
        B.col.box(c[0], c[1], y1, top, 0.15, 0.15, 0, TAG["metal"])


def glass_back(B, m, c, y):
    """Glass wall 2.13 m high without a frame, steel clamps, a glass door in the middle, the number plate beside it."""
    w, d, n = c["w"], c["d"], c["n"]
    dw, h, th = 1.0, 2.13, math.atan2(c["d"][1], c["d"][0])
    s0, s1 = (w - dw) / 2, (w + dw) / 2
    cuts = [0.015, s0 / 2, s0, None, s1, (s1 + w) / 2, w - 0.015]
    for a, b in zip(cuts, cuts[1:]):
        if a is None or b is None:
            continue
        p, q = P(c, a + 0.006, DEEP), P(c, b - 0.006, DEEP)
        m.vrect("glass_clear", p + n * 0.006, q + n * 0.006, y + 0.02, y + h)
        m.vrect("glass_clear", q - n * 0.006, p - n * 0.006, y + 0.02, y + h)
        B.col.wall(p, q, y, y + h, 0.05, TAG["glass"])
        e = (p + q) / 2
        m.box("metal_brushed", e[0], e[1], y, y + 0.035, b - a, 0.045, th, "b")
    for u in (s0 / 2, s0 - 0.03, s1 + 0.03, (s1 + w) / 2, 0.05, w - 0.05):
        for v in (0.16, 1.1, 1.98):
            p = P(c, u, DEEP)
            m.box("chrome", p[0], p[1], y + v, y + v + 0.09, 0.11, 0.05, th)
    p = P(c, w / 2, DEEP)
    B.doors.append(dict(kind="single", position=((float(p[0]), float(p[1])), y), yaw=yaw_of(-n), width=dw, height=2.12, prefab="door_glass", section="courts"))
    q = P(c, s1 + 0.5, DEEP + 0.022)
    m.box("plastic_black", q[0], q[1], y + 1.42, y + 1.78, 0.44, 0.012, th)
    q = P(c, s1 + 0.5, DEEP + 0.03)
    B.sign(m, "COURT", q, d, y + 1.715, 0.055, "int_text_white")
    B.sign(m, str(c["i"] + 1), q, d, y + 1.595, 0.12, "int_text_white")
    B.sign(m, "NO DARK SOLED SHOES", q, d, y + 1.485, 0.022, "int_text_white")
    B.sign(m, "PROTECTIVE GOGGLES REQUIRED", q, d, y + 1.45, 0.018, "int_text_white")


def lamps_over(B, top):
    """Two strong lamps over every court, a row of weaker ones over the gallery."""
    for c in COURTS:
        for v in (2.6, 7.2):
            for u in (0.28, 0.72):
                p = P(c, c["w"] * u, v)
                B.prop("light_panel", p[0], p[1], math.atan2(c["d"][1], c["d"][0]) + math.pi / 2, top - 0.002, "courts", 1.6, 1.0, 1.6)
            p = P(c, c["w"] / 2, v)
            B.light(p[0], top - 0.1, p[1], "courts", 30.0, 13.0, (0.93, 0.97, 1.0), (3.2, 1.6), yaw=math.atan2(c["d"][1], c["d"][0]))
    for p, d, n in row((GLASS + EDGE) / 2 + 0.2, 1.5, 49.0, 5.2):
        B.prop("light_panel", p[0], p[1], math.atan2(d[1], d[0]) + math.pi / 2, top - 0.002, "courts", 1.2, 1.0, 1.2)
        B.light(p[0], top - 0.1, p[1], "courts", 13.0, 11.0, None, (1.3, 0.7), yaw=math.atan2(d[1], d[0]))


# ---------------------------------------------------------------- the hall behind the glazed front

def front_hall(B):
    """Two storeys behind the glass over the entrance: white steel as in the photo, pennants on the yellow wall."""
    m, C = B.mesh(2), B.col
    y2, y3 = B.floors[2].y, B.floors[3].y
    top = y3 + B.floors[3].H
    H = top - y2
    Q = lambda s, h, a=0.45: (FRONT[0][0] + FD[0] * s + FN[0] * a, y2 + h, FRONT[0][1] + FD[1] * s + FN[1] * a)
    for a, b, wd in ((Q(10.2, 0.0), Q(10.2, H), 0.42), (Q(10.2, 3.2), Q(1.7, 6.95), 0.5), (Q(10.0, 0.0), Q(5.0, 5.4), 0.34), (Q(5.2, 5.3), Q(0.9, 0.0), 0.34), (Q(10.2, 3.5), Q(8.0, H), 0.34),
                     (Q(0.5, 0.0), Q(0.5, H), 0.3)):
        m.beam("metal_white", a, b, wd, 0.3 if wd < 0.5 else 0.34)
        solid_beam(C, a, b, 0.3)
    z = 45.83 - 0.016
    B.sign(m, "SQUASHBUSTERS", (39.9, z), (-1, 0), y2 + 6.35, 0.6, "int_text_accent")
    cols = ("fabric_red", "rubber_black", "int_fabric_orange", "drywall_red", "fabric_navy", "fabric_red", "fabric_grey")
    for j, h in enumerate((5.45, 4.35, 3.25)):                # three rows of long pennants
        m.tube("metal_grey", (36.2, y2 + h + 0.01, z), (43.3, y2 + h + 0.01, z), 0.012, 4)
        for i in range(20):
            x = 43.15 - i * 0.35 - 0.1 * (j % 2)
            pos = np.array([(x, y2 + h, z), (x - 0.27, y2 + h, z), (x - 0.135, y2 + h - 0.78 - 0.08 * (i * 7 % 3), z)])
            nr = np.tile((0, 0, -1.0), (3, 1))
            m.tris(cols[(i * 3 + j * 2) % 7], pos, nr, np.zeros((3, 2)), m._wind(pos, nr, np.array([(0, 1, 2)])))
    for s in (2.6, 6.8, 11.0):
        p = FRONT[0] + FD * s + FN * 2.1
        B.prop("light_panel", p[0], p[1], math.atan2(FD[1], FD[0]) + math.pi / 2, top - 0.002, "courts", 1.3, 1.0, 1.3)
        B.light(p[0], top - 0.1, p[1], "courts", 30.0, 13.0, (1.0, 0.95, 0.85), (1.4, 0.8), yaw=math.atan2(FD[1], FD[0]))
    for x in (37.6, 41.6):                                    # spots on the yellow wall
        m.cylinder("plastic_black", x, 43.9, top - 0.32, top - 0.02, 0.07, 10)
        m.disc("int_glow_white", x, top - 0.321, 43.9, 0.055, 10, False)
        B.light(x, top - 0.4, 43.9, 2, 14.0, 9.0, (1.0, 0.92, 0.75), (0.3, 0.3), kind=0)


def solid_beam(C, a, b, w):
    """Collision of a sloping beam: its four sides."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    s = np.cross(d, (0, 1, 0))
    s = s / np.linalg.norm(s) if np.linalg.norm(s) > 1e-6 else np.array([1.0, 0, 0])
    u = np.cross(s, d)
    c = [(s * i + u * j) * w / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for i in range(4):
        k = (i + 1) % 4
        C.quad(tuple(a + c[i]), tuple(b + c[i]), tuple(b + c[k]), tuple(a + c[k]), TAG["metal"])


# ---------------------------------------------------------------- the atrium

def directory(B):
    """Number of the floor and what is where, on the wall beside the lift."""
    lines = ("4  FITNESS CENTER", "3  BALCONY - YOGA", "2  COURTS - LOCKERS", "1  LOBBY - OFFICES")
    for lv in (1, 2, 3, 4):
        y, m, z = B.floors[lv].y, B.mesh(lv), 37.03 - 0.045
        B.sign(m, str(lv), (25.0, z), (-1, 0), y + 1.98, 1.1, "int_text_accent")
        for i, t in enumerate(lines):
            write(m, "int_text_accent" if i == 4 - lv else "int_text_dark", t, np.array((24.6, z)), np.array((-1.0, 0.0)), y + 2.4 - i * 0.31, 0.155)


def atrium_parts(B):
    """Lamps under the skylight, a mobile of giant squash balls."""
    top = B.floors[4].y + B.floors[4].H
    for x, z in ((12.2, 26.4), (12.4, 29.4), (15.6, 28.9), (16.4, 31.9), (19.6, 32.4)):
        B.light(x, top - 0.15, z, 4, 26.0, 18.0, (0.9, 0.95, 1.0), (1.8, 1.8))
    m = B.mesh(1)
    for x, z, h, r in ((13.0, 26.0, 6.4, 0.5), (15.9, 29.2, 8.9, 0.62), (18.2, 32.0, 5.2, 0.42), (12.2, 28.9, 10.6, 0.46), (19.8, 33.0, 9.6, 0.5), (15.0, 27.7, 12.2, 0.4)):
        ball(m, x, h, z, r, top)


def paint_on(m, mat, g, p, r, y, off):
    """Flat shape g (metres to the right of p, metres above y) on a wall, seen by somebody who reads along r."""
    n = np.array([-r[1], r[0]])
    for q in polygons(g):
        t = triangulate(q).reshape(-1, 2)
        if len(t):
            c = np.asarray(p) + t[:, :1] * np.asarray(r) + n * off
            nr = np.tile((n[0], 0, n[1]), (len(t), 1))
            pos = np.stack([c[:, 0], y + t[:, 1], c[:, 1]], 1)
            m.tris(mat, pos, nr, np.stack([t[:, 0], -t[:, 1]], 1), m._wind(pos, nr, np.arange(len(t)).reshape(-1, 3)))


def mural(R, e):
    """Racquet and ball on the wall of the locker rooms, seen across the atrium. Our own picture."""
    a, b = max(e.free(0.0, 3.0, 0.1), key=lambda x: x[1] - x[0])
    m, y, p, rd = R.mesh, R.y, e.at((a + b) / 2 - 3.45, 0.004), e.d
    panel = rect(0, 0.1, 6.9, 3.1)
    head = affinity.scale(Point(0, 0).buffer(1.0, quad_segs=12), 1.12, 0.8)
    inner = affinity.scale(Point(0, 0).buffer(1.0, quad_segs=12), 1.02, 0.7)
    net = shapely.union_all([rect(-1.2, h - 0.007, 1.2, h + 0.007) for h in np.arange(-0.66, 0.7, 0.12)] + [rect(x - 0.007, -1, x + 0.007, 1) for x in np.arange(-0.96, 1.0, 0.12)])
    place = lambda g: affinity.translate(affinity.rotate(g, -24, origin=(0, 0)), 4.3, 1.86)
    ring = place(shapely.difference(head, inner))
    strings = shapely.difference(place(shapely.intersection(net, inner)), ring)
    throat = place(Polygon([(1.02, 0.34), (1.62, 0.05), (1.62, -0.05), (1.02, -0.34), (1.05, -0.24), (1.45, 0.0), (1.05, 0.24)]))
    grip = place(rect(1.6, -0.055, 2.75, 0.055))
    rays = [Polygon([(1.55 + 0.05 * i, 2.52 - 0.3 * i), (3.2, 2.4 - 0.24 * i), (3.2, 2.43 - 0.24 * i)]) for i in range(5)]
    ball_ = Point(1.15, 1.98).buffer(0.36, quad_segs=10)
    dots = [Point(1.03, 2.08).buffer(0.045, quad_segs=5), Point(1.17, 2.16).buffer(0.045, quad_segs=5)]
    stripes = [shapely.intersection(panel, Polygon([(a, 0), (a + 0.55, 0), (a + 2.4, 3.2), (a + 1.85, 3.2)])) for a in (-1.6, 0.2, 5.3)]
    layers = [("int_wall_charcoal", shapely.union_all(stripes)), ("drywall_white", shapely.union_all(rays + [throat])), ("drywall_white", shapely.union_all([ring, strings])),
              ("drywall_red", grip), ("rubber_black", ball_), ("int_metal_yellow", shapely.union_all(dots))]
    paint_on(m, ORANGE, panel, p, rd, y, 0.0)
    for i, (mat, g) in enumerate(layers):
        paint_on(m, mat, shapely.intersection(g, panel), p, rd, y, 0.003 * (i + 1))


def ball(m, x, y, z, r, top, n=16, k=10):
    """Black rubber ball with two yellow dots on a steel cable."""
    a, b = np.linspace(0, 2 * math.pi, n + 1), np.linspace(-math.pi / 2, math.pi / 2, k + 1)
    A, L = np.meshgrid(a, b)
    nr = np.stack([np.cos(L) * np.cos(A), np.sin(L), np.cos(L) * np.sin(A)], 2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(k), np.arange(n), indexing="ij")
    q = (i * (n + 1) + j).reshape(-1)
    idx = np.concatenate([np.stack([q, q + 1, q + n + 2], 1), np.stack([q, q + n + 2, q + n + 1], 1)])
    pos = nr * r + (x, y, z)
    keep = np.linalg.norm(np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]]), axis=1) > 1e-7
    m.tris("rubber_black", pos, nr, np.stack([A.reshape(-1) * r, L.reshape(-1) * r], 1), m._wind(pos, nr, idx[keep]))
    m.tube("metal_brushed", (x, y + r, z), (x, top, z), 0.012, 4)
    for sg in (-1, 1):                                        # dots, towards the gallery
        v = np.array([0.62, 0.1, -0.7]) + np.array([0.7 * 0.12, 0.2, 0.62 * 0.12]) * sg
        v = v / np.linalg.norm(v)
        s = np.cross(v, (0, 1, 0))
        s = s / np.linalg.norm(s)
        u = np.cross(s, v)
        t = np.linspace(0, 2 * math.pi, 11)[:-1]
        o = np.array([x, y, z]) + v * (r + 0.004)
        pts = np.concatenate([[o], o + r * 0.13 * (np.cos(t)[:, None] * s + np.sin(t)[:, None] * u)])
        nn = np.tile(v, (11, 1))
        m.tris("int_metal_yellow", pts, nn, np.zeros((11, 2)), m._wind(pts, nn, np.array([(0, 1 + e, 1 + (e + 1) % 10) for e in range(10)])))


# ---------------------------------------------------------------- furniture: floor 1

def stool(R, p, r=0.32, h=0.44, mat="int_fabric_orange"):
    """Round upholstered seat, as in the gallery and in front of the entrance."""
    p = np.asarray(p, float)
    if R.put_box(p, 2 * r * 0.9, 2 * r * 0.9, 0, h, 0.03):
        K.prism(R.B, R.key, K.disc(p[0], p[1], r - 0.02, 16), R.y, R.y + 0.05, "plastic_black", "", collide=False)
        K.prism(R.B, R.key, K.disc(p[0], p[1], r, 16), R.y + 0.05, R.y + h, mat, collide=False)
        R.B.col.box(p[0], p[1], R.y, R.y + h, 1.75 * r, 1.75 * r, 0, TAG["fabric"])


def lobby_lamps(R):
    """Thin lines of light side by side, parallel to the front, as they go on under the canopy outside."""
    a, k = math.atan2(FD[1], FD[0]), 0
    g = R.net.buffer(-0.85)
    for j in range(9):
        for i in range(8):
            p = FRONT[0] + FD * (0.6 + i * 1.62 + (j * 0.7) % 1.6) + FN * (2.3 + j * 1.45)
            if g.contains(Point(p)):
                k += 1
                if k % 3 == 1:
                    R.fixture(p, "strip", a, 8.0)
                else:
                    R.B.prop("light_strip", p[0], p[1], a, R.s.top, R.key)


def lobby(R):
    """Check-in desk in front of the yellow wall, the bay of student lockers, round seats."""
    B, k, y = R.B, R.key, R.y
    line = [(37.75, 34.35), (35.45, 38.75)]
    K.counter(B, k, line, y, 0.75, 1.08, ORANGE, "int_wood_white")
    c = (np.array(line[0]) + np.array(line[1])) / 2
    d = (np.array(line[1]) - np.array(line[0])) / np.hypot(*(np.array(line[1]) - np.array(line[0])))
    n = np.array([-d[1], d[0]])                              # to the staff side
    th = math.atan2(d[1], d[0])
    R.reserve(c, 5.0, 0.95, th)
    for s in (-1.4, 0.2, 1.5):
        p = c + d * s
        R.mesh.box("plastic_black", p[0], p[1], y + 1.08, y + 1.42, 0.5, 0.05, th)
        q = p + n * 0.027
        r = np.array([n[1], -n[0]])
        R.mesh.vrect("screen_on", q - r * 0.23, q + r * 0.23, y + 1.11, y + 1.39)
        R.put("chair_task_red", c + d * s + n * 0.85, yaw_of(-n), check=False)
    B.sign(R.mesh, "CHECK IN", c - n * 0.385, -d, y + 0.62, 0.26, "int_text_white")
    w = np.array(DESK_WALL, float)
    e = (w[1] - w[0]) / np.hypot(*(w[1] - w[0]))
    g = (w[0] + w[1]) / 2 + np.array([-e[1], e[0]]) * 0.085
    B.sign(R.mesh, "SQUASHBUSTERS", g, e, y + 2.62, 0.4, "int_text_dark")
    B.sign(R.mesh, "NORTHEASTERN RECREATION", g, e, y + 2.17, 0.17, "int_text_dark")
    bank(R, w[1], w[0], 14, 0.09)
    z = min((e.p[1] for e in R.walls(5.0) if abs(e.n[1] + 1) < 0.1 and e.p[1] > 42), default=43.4)
    bank(R, np.array([41.7, z]), np.array([33.5, z]), 20, 0.02)
    R.mesh.box("plastic_black", 37.6, z - 0.05, y + 2.15, y + 2.95, 1.36, 0.07, 0)
    R.mesh.vrect("screen_on", (38.24, z - 0.09), (36.96, z - 0.09), y + 2.19, y + 2.91)
    for s in (6.6, 8.1, 9.6):                                # orange blocks along the front glass
        c, a = np.array([42.35, 44.05]) - FD * (s - 6.0) + FN * 0.75, math.atan2(FD[1], FD[0])
        if R.put_box(c, 1.3, 0.5, a, 0.46):
            R.solid_box("int_fabric_orange", c, 0.05, 0.46, 1.3, 0.5, a, mark=False)
            R.solid_box("plastic_black", c, 0.0, 0.05, 1.24, 0.44, a, mark=False)
    for p in ((41.9, 31.9), (43.3, 32.9), (42.0, 33.4), (44.9, 34.3), (43.6, 35.3)):
        stool(R, p, mat=("int_fabric_orange", "fabric_grey", "fabric_red")[int(p[0] * 7) % 3])
    R.put("sofa_grey", (40.4, 29.9), math.pi + math.atan2(DIR[3][1], DIR[3][0]))
    for p in ((46.0, 35.0), (33.0, 41.4), (32.9, 38.9)):
        R.put("plant_pot", p)
    R.on_wall("vending", n=1, near=np.array([32.6, 42.0]))
    F.bins(R, np.array([36.0, 43.4]))


def bank(R, p, q, n, gap=0.02):
    """Row of student lockers with their backs to the line p-q; seen from the front it runs from left to right."""
    d = (q - p) / np.hypot(*(q - p))
    m = np.array([-d[1], d[0]])
    for i in range(n):
        c, yaw = (p + q) / 2 + d * 0.4 * (i - (n - 1) / 2) + m * (gap + 0.25), yaw_of(m)
        b = R.box("locker_closed", c, yaw)
        if not R.free(b, inside=False):
            continue
        if i % 5 == 2:
            R.take(b, ("loot", len(R.B.loot)))
            R.B.drop(c[0], c[1], R.y, 2, yaw, R.key)
        else:
            R.put("locker_closed", c, yaw, check=False)


def team_room(R):
    """Two halves of one room: red wall, white tables with red and orange chairs; the folding wall between them is drawn half back."""
    y = R.y
    a, b = at(6.4, 1.9), at(6.4, 9.4)
    d = (b - a) / np.hypot(*(b - a))
    th = math.atan2(d[1], d[0])
    m = R.mesh
    m.beam("metal_grey", (a[0], y + 3.0, a[1]), (b[0], y + 3.0, b[1]), 0.12, 0.12)
    for i in range(3):
        p = a + d * (0.55 + i * 1.12)
        if R.put_box(p, 1.1, 0.1, th, 2.9):
            R.solid_box("int_wood_white", p, 0.02, 2.92, 1.1, 0.08, th, skip="", mark=False)
            m.box("metal_brushed", *(p + d * 0.55), y + 0.02, y + 2.92, 0.02, 0.1, th)
    for i in range(5):                                       # the leaves that are drawn back
        p = b - d * (0.16 + i * 0.09)
        R.solid_box("int_wood_white", p, 0.02, 2.92, 0.06, 1.05, th, skip="")
    for t in (2.2, 4.3, 8.8, 11.0):
        for v in (3.9, 6.6):
            p = at(t, v)
            yaw = math.atan2(DIR[seg(t)][1], DIR[seg(t)][0]) + math.pi / 2
            if R.put("table_seminar", p, yaw, pad=0.03):
                F.chairs_at(R, ("chair_shell", "chair_shell_orange")[int(t + v) % 2], p, yaw, 1.8, 0.9, "fb", 2)
    R.on_wall("whiteboard_wall", n=1, near=np.array(at(12.0, 6.0)))
    R.on_wall("screen_tv", n=1)


def offices(R):
    """Open office along the park windows: desks in pairs, a meeting table, files and plants."""
    for p, d, n in row(4.4, 19.0, 38.4, 3.1):
        a = math.atan2(d[1], d[0])
        for sg in (-1, 1):
            q = p + d * sg * 0.42
            yaw = a + math.pi / 2 * sg
            if R.put("desk_office", q, yaw):
                R.put(("chair_task", "chair_task_orange")[sg > 0], q + d * sg * 0.75, yaw_of(-d * sg), pad=-0.05)
    for p, d, n in row(7.4, 22.0, 35.4, 4.3):
        F.round_table(R, p, "table_round", "chair_shell_orange", 4)
    R.on_wall("cabinet_file", n=5)
    R.on_wall("printer", n=1)
    R.on_wall("whiteboard_wall", n=1)
    R.on_wall("plant_pot", n=2)


def club_office(R):
    """Six computers and a television."""
    x0, z0, x1, z1 = R.net.bounds
    for j in range(3):
        for sg in (-1, 1):
            q = np.array([x0 + 2.2 + sg * 0.39, z0 + 1.6 + j * 1.5])
            if R.put("desk_computer", q, math.pi / 2 * sg):
                R.put("chair_task_red", q + np.array([sg * 0.75, 0]), -math.pi / 2 * sg, pad=-0.05)
    p = np.array([x0 + 2.4, z1 - 2.6])
    if R.put("table_seminar", p, 0):
        F.chairs_at(R, "chair_shell", p, 0, 1.8, 0.9, "fb", 2)
    R.on_wall("screen_tv", n=1, near=np.array([x0, z1 - 2.6]))
    S.lockers(R, 1, 9)
    R.on_wall("notice_board", n=1)
    R.on_wall("shelf_low", n=2, low=True)


def atrium_floor(R):
    R.take_poly(rect(STAIR[0] - 0.1, STAIR[1] - 0.1, STAIR[2] + 0.1, STAIR[3] + 0.1), 4.0)
    for p, a, c in (((12.2, 27.0), 0.8, "orange"), ((16.8, 32.2), 0.8, "grey")):
        F.sofa_group(R, np.array(p), a, c)
    for p in ((10.6, 23.6), (21.4, 33.3), (15.4, 30.0)):
        R.put("plant_pot", p)
    for p in ((14.0, 28.6), (19.2, 32.8), (11.2, 29.6), (13.0, 25.6)):
        stool(R, p)


def hall_floor(R):
    R.on_wall("notice_board", n=2)
    cups(R, near=np.array(at(6.0, 12.0)))
    R.on_wall("bench_campus_wood", n=2, low=True)
    for p, d, n in row(14.0, 14.0, 38.0, 6.0):
        stool(R, p), stool(R, p + d * 0.8, mat="fabric_grey")
    R.on_wall("water_fountain", n=1)
    F.bins(R)


def park_hall(R):
    """Wind lobby towards the playground: benches, notices, a rack for umbrellas and balls."""
    R.on_wall("bench_campus_wood", n=2, low=True)
    R.on_wall("notice_board", n=2)
    R.on_wall("ball_cage", n=1)
    paint(R)


def snack(R):
    R.on_wall("vending", n=2)
    F.round_table(R, np.array([30.2, 38.6]), "table_cafe", "chair_shell_orange", 3)


# ---------------------------------------------------------------- furniture: floor 2

def racquet(m, p, y, r, mat):
    """Squash racquet that hangs head up in a rack. r: direction across it."""
    k = 12
    t = np.linspace(0, 2 * math.pi, k + 1)
    q = [np.array([p[0] + r[0] * 0.095 * math.cos(a), y + 0.14 * math.sin(a), p[1] + r[1] * 0.095 * math.cos(a)]) for a in t]
    for u, v in zip(q, q[1:]):
        m.tube(mat, u, v, 0.008, 4)
    for x in (-0.05, 0.0, 0.05):
        h = 0.14 * math.sqrt(1 - (x / 0.095) ** 2)
        m.tube("plastic_white", (p[0] + r[0] * x, y - h, p[1] + r[1] * x), (p[0] + r[0] * x, y + h, p[1] + r[1] * x), 0.0016, 3)
    m.tube(mat, (p[0], y - 0.14, p[1]), (p[0], y - 0.3, p[1]), 0.008, 4)
    m.tube("rubber_black", (p[0], y - 0.3, p[1]), (p[0], y - 0.5, p[1]), 0.016, 5, True)


def cups(R, near, L=2.0):
    """Open shelf on a wall with cups and squash balls."""
    e, a, b = min(R.spots(L + 0.2, 0.0, 2.0), key=lambda x: np.hypot(*(x[0].at((x[1] + x[2]) / 2) - near)), default=(None, 0, 0))
    if e is None:
        return
    s, m, y = float(np.clip((near - e.p) @ e.d, a + L / 2 + 0.05, b - L / 2 - 0.05)), R.mesh, R.y
    th = math.atan2(e.d[1], e.d[0])
    if not R.put_box(e.at(s, 0.19), L, 0.36, th, 2.0):
        return
    q = lambda u, v: e.at(s + u, v)
    p = q(0, 0.19)
    m.box("int_wall_charcoal", *q(0, 0.02), y, y + 2.0, L, 0.03, th)
    for u in (-L / 2 + 0.02, L / 2 - 0.02):
        m.box("wood_oak", *q(u, 0.2), y, y + 2.0, 0.04, 0.34, th)
    for j, h in enumerate((0.1, 0.62, 1.1, 1.55, 1.96)):
        m.box("wood_oak", *p, y + h, y + h + 0.035, L - 0.08, 0.33, th)
        for i in range(5 if j < 4 else 0):
            c, k = q(-0.76 + i * 0.38, 0.2), 0.8 + 0.09 * ((i * 5 + j * 3) % 4)
            z = y + h + 0.035
            mat = "brass" if (i + j) % 3 else "chrome"
            m.box("plastic_black", *c, z, z + 0.05 * k, 0.12 * k, 0.12 * k, th)
            for h0, h1, rr in ((0.05, 0.13, 0.014), (0.13, 0.17, 0.036), (0.17, 0.28, 0.06)):
                m.cylinder(mat, *c, z + h0 * k, z + h1 * k, rr * k, 10)
            m.disc(mat, c[0], z + 0.17 * k, c[1], 0.06 * k, 10, False)
            m.disc("int_wall_charcoal", c[0], z + 0.272 * k, c[1], 0.058 * k, 10, True)
            for sg in (-1, 1):                               # handles
                a = np.array(c) + e.d * sg * 0.058 * k
                b_ = np.array(c) + e.d * sg * 0.1 * k
                m.tube(mat, (a[0], z + 0.26 * k, a[1]), (b_[0], z + 0.22 * k, b_[1]), 0.006, 4)
                m.tube(mat, (b_[0], z + 0.22 * k, b_[1]), (a[0], z + 0.175 * k, a[1]), 0.006, 4)
    R.B.col.box(p[0], p[1], y, y + 2.0, L, 0.36, th, TAG["wood"])


def rack(R, p, yaw, n=12, L=1.5):
    """Steel stand full of racquets."""
    p = np.asarray(p, float)
    if not R.put_box(p, L, 0.5, yaw, 1.2):
        return
    m, y, r, f = R.mesh, R.y, right(yaw), fwd(yaw)
    for s in (-L / 2, L / 2):
        for g in (-0.2, 0.2):
            a = p + r * s + f * g
            m.tube("metal_grey", (a[0], y, a[1]), (a[0], y + 1.0, a[1]), 0.016, 5)
    for g in (-0.2, 0.2, -0.03, 0.03):
        a, b = p - r * L / 2 + f * g, p + r * L / 2 + f * g
        m.tube("metal_grey", (a[0], y + (0.62 if abs(g) < 0.1 else 1.0), a[1]), (b[0], y + (0.62 if abs(g) < 0.1 else 1.0), b[1]), 0.014, 5)
    for i in range(n):
        a = p + r * (L * (i + 0.5) / n - L / 2)
        racquet(m, a, y + 0.86 + 0.02 * (i % 3), f, ("plastic_red", "int_metal_orange", "plastic_blue", "plastic_white", "int_metal_teal", "int_metal_yellow")[i % 6])
    R.B.col.box(p[0], p[1], y, y + 1.15, L, 0.45, yaw, TAG["metal"])


def mirrors(R, e, a, b, y0=0.32, y1=2.3):
    """Tall mirrors side by side on a wall."""
    lo, hi = props.meta("mirror_wall")["bounds"]["min"][1], props.meta("mirror_wall")["bounds"]["max"][1]
    k, n = (y1 - y0) / (hi - lo), int((b - a) / 1.42)
    for i in range(n):
        p = e.at((a + b) / 2 + (i - (n - 1) / 2) * 1.42, 0.004)
        R.B.prop("mirror_wall", p[0], p[1], e.yaw, R.y + y0 - lo * k, R.key, 1.0, k, 1.0)


def paint(R, skip=None):
    """Orange stripes round the walls: a broad one at the floor, a thin one at hand height."""
    m, y = R.mesh, R.y
    for e in R.walls(1.2, ("wall", "outer")):
        if e is skip or (e.wall is not None and e.wall.style == "glass"):
            continue
        for y0, y1 in ((0.1, 0.42), (1.12, 1.19)):
            for a, b in e.free(y0, y1, 0.0):
                if b - a > 0.12:
                    m.vrect(ORANGE, e.at(a, 0.004), e.at(b, 0.004), y + y0, y + y1)


def trim(R):
    """Stripes, pennants, posters."""
    pic = next((e for e in R.walls(8.0) if e.other is not None and e.other.type == "locker"), None)
    if pic is not None:
        mural(R, pic)
    paint(R, pic)
    m, y = R.mesh, R.y
    for p, d, n in row(13.9, 2.0, 46.0, 6.0):                # reflected light: without it the low white ceiling looks brown over the dark carpet
        if R.net.contains(Point(p)):
            R.B.light(p[0], y + 1.7, p[1], R.key, 2.2, 7.0, (0.95, 0.97, 1.0), (1.0, 1.0), kind=0)
    for e in sorted(R.walls(2.4), key=lambda e: -e.L)[:5]:
        if e is pic or (e.wall is not None and e.wall.style == "glass"):
            continue
        for a, b in e.free(2.35, 2.75, 0.3):
            k = int((b - a) / 0.62)
            for i in range(k):
                s = (a + b) / 2 + (i - k / 2) * 0.62
                p, q = e.at(s + 0.03, 0.012), e.at(s + 0.59, 0.012)
                nr = np.tile((e.n[0], 0, e.n[1]), (3, 1))
                pos = np.array([(p[0], y + 2.72, p[1]), (q[0], y + 2.6, q[1]), (p[0], y + 2.48, p[1])])
                m.tris(FLAGS[i % 6], pos, nr, np.zeros((3, 2)), m._wind(pos, nr, np.array([(0, 1, 2)])))
    F.posters(R, 4, [e for e in R.walls(1.0) if e is not pic])


def waiting(R):
    """Right behind the glass: a pair of round seats in front of every pier."""
    for i in range(1, N):
        a, b = COURTS[i - 1], COURTS[i]
        c, n = (P(a, a["w"], DEEP) + P(b, 0, DEEP)) / 2, (a["n"] + b["n"]) / 2
        d = np.array([n[1], -n[0]])
        for s in (-0.42, 0.42):
            stool(R, c + n * 1.0 + d * s, mat=("int_fabric_orange", "fabric_red")[(i + (s > 0)) % 2])


STAND = (39.7, 44.7, 13.7)                                   # three rows of seats opposite court 7: from, to, depth of the first row


def gallery(R):
    """Where one waits and watches: racquets, tables, a small stand opposite court 7."""
    B, y = R.B, R.y
    p, q, n = at(STAND[0], STAND[2]), at(STAND[1], STAND[2]), NRM[3]
    R.take_poly(Polygon([p, q, q + n * 2.4, p + n * 2.4]), 1.3)
    K.tribune(B, R.key, p, q, n, 3, y, 0.42, 0.8, "wood_oak", "int_wood_white")
    for t in (8.6, 22.8, 33.4):
        a = at(t, 14.55)
        rack(R, a, math.atan2(DIR[seg(t)][1], DIR[seg(t)][0]))
    for i, (x, z) in enumerate(((35.0, 43.9), (38.0, 42.9), (37.4, 40.4))):
        F.round_table(R, np.array([x, z]), "table_cafe", ("chair_shell_orange", "chair_shell_white")[i % 2], 4)
    cups(R, near=np.array([29.5, 42.4]))
    R.on_wall("vending", n=1, near=np.array([32.6, 44.5]))
    R.on_wall("water_fountain", n=1, near=np.array([28.0, 37.0]))
    R.on_wall("notice_board", n=2)
    R.on_wall("screen_tv", n=1)
    F.bins(R, np.array([28.2, 40.6]))
    for t in (12.0, 19.0, 28.0):
        a = at(t, INNER - 0.55)
        bench(R, a, 1.8, math.atan2(DIR[seg(t)][1], DIR[seg(t)][0]))


def front_seats(R):
    """Bicycles under the yellow wall and behind the front glass, as one sees them from the street."""
    for x in (40.1, 41.3, 42.5):
        R.put("bike_spin", (x, 44.75), 0.0)
    for s in (5.0, 6.3, 7.6):
        R.put("bike_spin", FRONT[0] + FD * s + FN * 1.6, yaw_of(-FN))
    for p in ((44.4, 40.6), (43.6, 42.0), (41.2, 41.0)):
        stool(R, p, mat="fabric_grey" if p[0] > 44 else "int_fabric_orange")


def stringing(R):
    """Workbench and shelves with racquets and balls."""
    R.on_wall("workbench", n=1, low=True)
    R.on_wall("shelf_lab", n=3)
    R.on_wall("ball_cage", n=1)
    R.on_wall("locker_closed", n=3)
    x0, z0, x1, z1 = R.net.bounds
    rack(R, (x1 - 3.0, z1 - 0.5), 0)
    F.cartons(R, 2)


def changing(D, x0, x1, name, accent, door):
    """Locker room with toilets, showers and a dry sauna along its back wall."""
    fl = D.fl
    main = D.room(rect(x0, SOUTH, x1, 40.6), "locker", name, door=(door, SOUTH), accent=(accent, "all"), furnish=locker_rows, opts=dict(one_door=True))
    xs = max(x0, 0.4)
    w = x1 - xs
    a, b = xs + w * 0.40, xs + w * 0.74
    wc = D.room(rect(x0, 40.6, a, 45), "restroom", name.replace("Locker Room", "Restroom"), opts=dict(one_door=True))
    sh = D.room(rect(a, 40.6, b, 45), "bath", "Showers", furnish=showers, opts=dict(one_door=True))
    sa = D.room(rect(b, 40.6, x1, 45), "bath", "Dry Sauna", floor="wood_oak", wall="wood_oak", ceil="wood_oak", ceil_h=2.3, furnish=sauna, opts=dict(one_door=True),
                light=dict(kind="globe", step=3, k=1.8, color=(1.0, 0.72, 0.42)))
    fl.door(wc, main, np.array([(xs + a) / 2, 40.6]), leaf="door_wood")
    fl.door(sh, main, np.array([(a + b) / 2, 40.6]), style="open")
    fl.door(sa, main, np.array([(b + x1) / 2, 40.6]), leaf="door_glass")


def locker_rows(R):
    for e in R.walls(1.4):
        for a, b in e.free(0, 1.85, 0.1):
            n = int((b - a) / 0.4)
            for i in range(n):
                s = (a + b) / 2 + (i - (n - 1) / 2) * 0.4
                R.container(2, e, s) if i % 8 == 4 else R.stand(e, "locker_closed", s, 0.02)
    x0, z0, x1, z1 = R.net.bounds
    for i in range(2):
        bench(R, (x0 + (x1 - x0) * (0.3 + 0.4 * i), (z0 + z1) / 2), 2.2, 0)
    R.on_wall("trash_bin", near=R.door_point())


def bench(R, p, L, yaw, mat="wood_oak"):
    p = np.asarray(p, float)
    if not R.put_box(p, L, 0.42, yaw, 0.46):
        return
    R.solid_box(mat, p, 0.4, 0.46, L, 0.4, yaw, skip="", mark=False)
    for s in (-0.4, 0.4):
        R.solid_box("metal_black", p + right(yaw) * L * s, 0, 0.4, 0.06, 0.34, yaw, mark=False)


def showers(R):
    """Stalls along both side walls, half-high tiled walls between them."""
    x0, z0, x1, z1 = R.net.bounds
    for s in (-1, 1):
        x = x0 if s < 0 else x1
        for i in range(2):
            z = z1 - 0.1 - 1.0 * (i + 0.5)
            R.mesh.tube("chrome", (x - s * 0.03, R.y + 2.05, z), (x - s * 0.32, R.y + 2.02, z), 0.012, 5)
            R.mesh.cylinder("chrome", x - s * 0.33, z, R.y + 1.98, R.y + 2.02, 0.08, 10)
            R.mesh.disc("chrome", x - s * 0.33, R.y + 1.98, z, 0.08, 10, False)
            R.mesh.box("chrome", x - s * 0.03, z, R.y + 1.05, R.y + 1.15, 0.05, 0.12, 0)
            R.solid_box("int_tile_teal", np.array([x - s * 0.45, z - 0.5]), 0, 1.9, 0.86, 0.06, 0)


def sauna(R):
    """Two steps of benches and a heater full of stones."""
    x0, z0, x1, z1 = R.net.bounds
    w = x1 - x0
    R.solid_box("wood_oak", np.array([(x0 + x1) / 2, z1 - 0.55]), 0, 0.42, w - 0.02, 1.1, 0)
    R.solid_box("wood_oak", np.array([(x0 + x1) / 2, z1 - 0.28]), 0.42, 0.84, w - 0.02, 0.56, 0, mark=False)
    R.solid_box("metal_black", np.array([x1 - 0.32, z0 + 0.75]), 0, 0.72, 0.44, 0.44)
    for i in range(4):
        for j in range(4):
            R.mesh.box("granite_dark", x1 - 0.47 + i * 0.1, z0 + 0.6 + j * 0.1, R.y + 0.72, R.y + 0.78 + 0.03 * ((i + j) % 2), 0.085, 0.09, i + j)


# ---------------------------------------------------------------- furniture: floor 3

def balcony(R):
    """Seats along the rail, high tables, the lounge above the stand."""
    for p, d, n in row(EDGE + 0.75, 3.0, 42.0, 5.2):
        for s in (-0.5, 0.5):
            R.put("stool_bar_red", p + d * s, yaw_of(-n))
    for i, (x, z) in enumerate(((29.8, 38.4), (30.6, 41.2), (33.4, 41.0))):
        F.round_table(R, np.array([x, z]), "table_cafe_wood", ("chair_shell_orange", "chair_shell_black")[i % 2], 4)
    F.sofa_group(R, np.array([35.0, 43.9]), 0.0, "orange")
    for t in (0.6, 1.5, 2.9, 3.8):                           # along the rail over the front hall
        a = np.array([39.8, 42.1]) + (np.array([37.8, 45.8]) - np.array([39.8, 42.1])) * t / 4.2 + FN * 0.75
        R.put("stool_bar_red", a, yaw_of(-FN))
    R.on_wall("notice_board", n=3)
    R.on_wall("shelf_low", n=1, low=True)
    for t in (12.5, 24.0, 37.0):
        R.put("plant_pot", at(t, INNER - 0.7))
    F.bins(R)


def yoga(R):
    """Mirrors on the back wall, mats in two rows, props on shelves."""
    for e in sorted([e for e in R.walls(4) if e.kind == "outer"], key=lambda e: -e.L)[:1]:
        for a, b in e.free(0.4, 2.1, 0.3):
            mirrors(R, e, a, b)
    x0, z0, x1, z1 = R.net.bounds
    for i in range(6):
        for j in range(2):
            R.put(("mat_exercise", "mat_exercise_blue", "mat_exercise_red")[(i + j) % 3], (x0 + 2.0 + j * 2.4, z0 + 1.7 + i * 1.7), math.pi / 2, solid=False)
    R.on_wall("mats_rolled", n=2, low=True)
    R.on_wall("stability_ball", n=3, low=True)


# ---------------------------------------------------------------- furniture: floor 4

STACK = ("machine_chest_press", "machine_lat_pulldown", "machine_cable", "machine_leg_press", "machine_leg_extension")


def groups(R, a, t0, t1, kinds, n, pitch, turn=0.0):
    """Machines of the given kinds in groups of n along the park side, a way through between the groups."""
    s, k = LineString(off(a, 0.0)), 0
    u0, u1 = s.project(Point(at(t0, a))), s.project(Point(at(t1, a)))
    step = (u1 - u0 - (n - 1) * pitch) / max(len(kinds) - 1, 1)
    for g, kind in enumerate(kinds):
        for i in range(n):
            u = u0 + g * step + i * pitch
            p, q = np.array(s.interpolate(u - 0.05).coords[0]), np.array(s.interpolate(u + 0.05).coords[0])
            d = (q - p) / np.hypot(*(q - p))
            k += R.put(kind, np.array(s.interpolate(u).coords[0]), yaw_of(np.array([d[1], -d[0]])) + turn, doors=False)
    return k


def fitness(R):
    """52 stations: two rows of cardio machines towards the park and the skyline, weight machines behind them, free weights by the front."""
    n = groups(R, 1.75, 3.0, 50.0, ("treadmill", "elliptical", "treadmill", "bike_exercise"), 6, 1.42)
    n += groups(R, 4.9, 9.0, 44.5, ("rower", "stair_climber", "bike_recumbent"), 4, 1.6)
    n += sum(groups(R, 8.4, 11.0 + 5.2 * i, 60, STACK[i % 5:i % 5 + 1], 2, 2.5) for i in range(5))
    # desk with towels beside the stair
    a, b = (29.4, 37.5), (29.4, 40.0)
    K.counter(R.B, R.key, [b, a], R.y, 0.7, 1.05, ORANGE, "int_wood_white")
    R.reserve(np.array((29.4, 38.75)), 2.6, 0.9, math.pi / 2)
    R.put("chair_task_red", (28.55, 38.4), math.pi / 2, check=False)
    R.mesh.box("plastic_black", 29.35, 38.3, R.y + 1.05, R.y + 1.4, 0.05, 0.5, 0)
    R.mesh.vrect("screen_on", (29.322, 38.53), (29.322, 38.07), R.y + 1.08, R.y + 1.37)
    B_, y = R.B, R.y
    B_.sign(R.mesh, "FITNESS", (29.4 + 0.362, 38.75), (0, -1), y + 0.62, 0.24, "int_text_white")
    R.on_wall("shelf_low", n=1, low=True, near=np.array((27.8, 39.0)))
    # free weights at the blank front wall: platforms with racks, benches, mirrors
    for i in range(3):
        p = FRONT[0] + FD * (4.6 + i * 2.75) + FN * 1.75
        if R.put("platform_lifting", p, yaw_of(-FN), solid=False):
            n += R.put("rack_squat", p - FN * 0.2, yaw_of(-FN))
    for x in (33.7, 35.9, 38.1):
        n += R.put("bench_weights", (x, 43.0), 0.0)
        R.put("rack_weights", (x, 45.35), math.pi)
    R.put("rack_kettlebell", (40.2, 45.35), math.pi)
    if n != 52:
        R.fl.problems.append(f"{n} work-out stations instead of 52")
    for e in R.walls(3.0, ("outer",)):
        if e.windows < 0.1:
            for a, b in e.free(0.4, 2.0, 0.3):
                mirrors(R, e, a, b)
    # stretching: mats and balls in the north-west tip and beside the atrium
    for t, a in ((2.0, 6.2), (2.0, 8.0), (2.0, 9.8), (4.4, 6.2), (4.4, 8.0), (4.4, 9.8)):
        R.put(("mat_exercise_blue", "mat_exercise_red")[int(a) % 2], at(t, a), math.atan2(DIR[0][1], DIR[0][0]) + math.pi / 2, solid=False)
    for t, kind in ((14.0, "medicine_ball_rack"), (20.0, "plyo_box"), (22.0, "plyo_box"), (28.0, "rack_kettlebell"), (34.0, "medicine_ball_rack")):
        R.put(kind, at(t, INNER - 1.0), yaw_of(-NRM[seg(t)]) + math.pi)
    R.on_wall("stability_ball", n=3, low=True, near=np.array([3.0, 8.0]))
    R.on_wall("water_fountain", n=2)
    R.on_wall("mats_rolled", n=2, low=True, near=np.array([3.0, 6.0]))
    F.bins(R)


def multi_room(R):
    """Open maple floor for fencing, martial arts and table tennis."""
    for e in sorted(R.walls(5, ("outer",)), key=lambda e: -e.L)[:1]:
        for a, b in e.free(0.4, 2.1, 0.3):
            mirrors(R, e, a, b)
    x0, z0, x1, z1 = R.net.bounds
    for x in (x0 + 3.4, x0 + 8.6):
        R.put("ping_pong", (x, (z0 + z1) / 2), 0, pad=0.3)
    for i in range(3):
        for j in range(2):
            R.mesh.box("int_fabric_blue", x1 - 3.6 + i * 1.5, z0 + 2.6 + j * 1.5, R.y, R.y + 0.05, 1.48, 1.48, 0, "b")
    R.on_wall("mats_rolled", n=2, low=True)
    R.on_wall("ball_cage", n=1)
    R.on_wall("bench_campus_wood", n=2, low=True)
