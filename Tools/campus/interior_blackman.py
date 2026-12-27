"""Two halls for an audience: Blackman Auditorium and the Raytheon Amphitheater.

Blackman, plan axes: x from Hayden Hall (west) to the lane beside the Mugar building (east), z from Ell Hall (north) to Curry (south).
The audience comes from Ell Hall into the foyer on the north side, the stage lies at the south end. The rows are arcs around one point
behind the stage, so the orchestra floor is part of a flat cone and the steps of the balcony are rings around the same point.
Foyer, stage and side doors lie on the floor of level 1; the orchestra slopes down from it towards the stage.
Sources and what is our own: docs/research/interiors.md.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import interior_furnish as F
import interior_kit as K
import interior_sets as S
from interior_builder import Builder
from interior_geom import TAG, fwd, multi, polygons, rect, right, tag_of, triangulate, yaw_of
from interior_hero import Draw


def draw(plan):
    return (blackman if plan.id == "blackman_auditorium" else raytheon)(plan)


# ---------------------------------------------------------------- measures of Blackman (metres, from the plan and the seating chart of the hall)

X0, ZC = 20.5, 56.0                                # centre line of the hall, centre of all arcs
ZB, ZP, ZR = 45.2, 37.4, 8.63                      # back wall of the stage, proscenium, rear wall
Y1, Y2, Y3, TOP = 1.60, 5.55, 9.50, 13.50          # floors of the storeys, ceiling of the hall
PIT = 1.22                                         # the stage stands this much above the floor in front of it
SIDE = [(ZR, 12.06), (13.2, 11.86), (27.2, 11.4), (ZP, 11.15)]           # z -> half width of the hall
AUD = Polygon([(X0 + h, z) for z, h in SIDE] + [(X0 - h, z) for z, h in SIDE[::-1]])
HOUSE = rect(X0 - 12.06, ZP, X0 + 12.06, ZB)
FRONT = Polygon([(9.0, ZP), (9.0, 35.1), (13.98, 35.1), (14.17, 35.69), (26.83, 35.69), (27.02, 35.1), (32.0, 35.1), (32.0, ZP)]).intersection(AUD)
R1, R2 = 23.0, 45.4                                # radii between which the floor rises
RF, AA, STEP, RISE, ROWS = 36.76, 1.25, 0.94, (Y3 - Y2) / 9, 9            # balcony: front edge, depth of the first row and of the others, rise
SOFFIT = 5.05
WALL, PANEL, PLANK, DECK, BLACK = "int_wood_birch", "wood_panel_oak", "wood_floor_maple", "int_wall_charcoal", "int_wall_charcoal"
RED, CLOTH = "fabric_red", "int_fabric_charcoal"
DEG = 1.5


def half(z):
    return float(np.interp(z, [s[0] for s in SIDE], [s[1] for s in SIDE])) if z < ZP else 12.06


def at(r, a):
    """Plan point at the radius r; a in radians from the centre line, positive towards the east."""
    return X0 + r * math.sin(a), ZC - r * math.cos(a)


def line(r, a=37.5):
    n = round(a / DEG)
    return [at(r, math.radians(i * DEG)) for i in range(-n, n + 1)]


def ring(r0, r1):
    return Polygon(line(r0) + line(r1)[::-1]) if r0 > 0 else Polygon(line(r1))


outer = lambda k: RF + AA + STEP * k               # far edge of balcony row k (0 = AA)
row_y = lambda k: Y2 + RISE * k
UNDER, EDGE = outer(6) + 0.0, outer(8)             # the rooms below the last rows begin here; edge of the aisle behind the last row


def level(x, z):
    """Height of the orchestra floor."""
    return Y1 - PIT + PIT * np.clip((np.hypot(np.asarray(x) - X0, np.asarray(z) - ZC) - R1) / (R2 - R1), 0, 1)


def sheet(B, key, mat, g, fn, up=True, tag=None, collide=True):
    """Uneven surface over a plan polygon; fn(x, z) gives its height."""
    m = B.mesh(key)
    for p in polygons(g):
        t = triangulate(p)
        if not len(t):
            continue
        u, inv = np.unique(np.round(t.reshape(-1, 2), 4), axis=0, return_inverse=True)
        idx, y, e = inv.reshape(-1, 3), fn(u[:, 0], u[:, 1]), 0.02
        c = p.representative_point()
        gx, gz = (float(fn(np.array([c.x + a]), np.array([c.y + b]))[0] - fn(np.array([c.x - a]), np.array([c.y - b]))[0]) / (2 * e) for a, b in ((e, 0), (0, e)))
        k = math.hypot(gx, gz)
        if fn is level and k > 1e-6:                                  # a cone: shaded smoothly
            o = np.stack([u[:, 0] - X0, u[:, 1] - ZC], 1)
            o /= np.hypot(*o.T)[:, None]
            n = np.stack([-k * o[:, 0], np.ones(len(u)), -k * o[:, 1]], 1)
        else:
            n = np.tile([-gx, 1.0, -gz], (len(u), 1))
        n *= (1 if up else -1) / np.linalg.norm(n, axis=1)[:, None]
        pos = np.stack([u[:, 0], y, u[:, 1]], 1)
        i = m._wind(pos, n, idx)
        m.tris(mat, pos, n, u, i)
        if collide:
            for a, b, c in pos[i]:
                B.col.tri(a, b, c, tag_of(mat) if tag is None else tag)


def board(B, key, g, fn, t, under, side):
    """Thick panel with a sloping underside at fn(x, z)."""
    sheet(B, key, under, g, fn, False, collide=False)
    sheet(B, key, side, g, lambda x, z: fn(x, z) + t, True, collide=False)
    m = B.mesh(key)
    for p in polygons(g):
        c = shapely.get_coordinates(shapely.orient_polygons(p).exterior)
        for a, b in zip(c, c[1:]):
            d = b - a
            n = np.array([d[1], -d[0]]) / max(np.hypot(*d), 1e-9)
            ya, yb = float(fn(*a)), float(fn(*b))
            m.facing(side, (a[0], ya, a[1]), (b[0], yb, b[1]), (b[0], yb + t, b[1]), (a[0], ya + t, a[1]), (n[0], 0, n[1]), ((0, t), (np.hypot(*d), t), (np.hypot(*d), 0), (0, 0)))


def drape(B, key, p, q, y0, y1, mat, fold=0.26, depth=0.12, seg=6, collide=True):
    """Curtain in soft folds from p to q, with both faces."""
    m, p, q = B.mesh(key), np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    d = (q - p) / L
    n, k = np.array([-d[1], d[0]]), max(1, round(L / fold))
    s = np.linspace(0, 1, k * seg + 1)
    c = p + np.outer(s * L, d) + np.outer(np.sin(2 * math.pi * k * s) * depth / 2, n)
    t = np.gradient(c, axis=0)
    t /= np.hypot(*t.T)[:, None]
    nn = np.stack([-t[:, 1], t[:, 0]], 1)
    u = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    N = len(s)
    i = np.arange(N - 1)
    idx = np.concatenate([np.stack([i, i + 1, i + N + 1], 1), np.stack([i, i + N + 1, i + N], 1)])
    for sg in (1, -1):
        e = c + nn * sg * 0.006
        pos = np.concatenate([np.stack([e[:, 0], np.full(N, y), e[:, 1]], 1) for y in (y0, y1)])
        nr = np.tile(np.stack([nn[:, 0] * sg, np.zeros(N), nn[:, 1] * sg], 1), (2, 1))
        m.tris(mat, pos, nr, np.concatenate([np.stack([u, np.full(N, -y)], 1) for y in (y0, y1)]), m._wind(pos, nr, idx))
    if collide:
        B.col.wall(p, q, y0, y1, depth, TAG["fabric"])


def spot(B, key, p, d, r=0.1, l=0.34, glow="light_warm", hang=None):
    """Stage lamp at the 3D point p that shines along d; hang: height of the pipe that carries it."""
    m, p, d = B.mesh(key), np.asarray(p, float), np.asarray(d, float) / np.linalg.norm(d)
    m.tube("metal_black", p - d * l * 0.6, p + d * l * 0.4, r, 8, True)
    m.tube(glow, p + d * l * 0.4, p + d * (l * 0.4 + 0.012), r * 0.82, 8, True)
    if hang:
        m.tube("metal_black", p, (p[0], hang, p[2]), 0.02, 4)


def screen(m, p, q, y0, y1):
    """Lit screen with one whole picture; p is its left end."""
    d = np.subtract(q, p) / np.hypot(*np.subtract(q, p))
    m.quad("screen_on", (p[0], y0, p[1]), (q[0], y0, q[1]), (q[0], y1, q[1]), (p[0], y1, p[1]), (-d[1], 0, d[0]), ((0, 1), (1, 1), (1, 0), (0, 0)))


def truss(B, key, p, q, y, w=0.36, h=0.36, mat="metal_black", pitch=0.72):
    """Box truss of round tubes, y = its underside."""
    m, p, q = B.mesh(key), np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    d = (q - p) / L
    n = np.array([-d[1], d[0]]) * w / 2
    A = lambda s, sg, v: (*(p + d * s + n * sg)[:1], y + v, *(p + d * s + n * sg)[1:])
    for sg in (-1, 1):
        for v in (0, h):
            m.tube(mat, A(0, sg, v), A(L, sg, v), 0.025, 5)
    k = max(2, round(L / pitch))
    for i in range(k):
        a, b = L * i / k, L * (i + 1) / k
        for sg in (-1, 1):
            m.tube(mat, A(a, sg, 0), A(b, sg, h), 0.013, 3)
        m.tube(mat, A(a, -1, 0), A(b, 1, 0), 0.013, 3)


def pipe_rail(B, key, pts, y, h=0.9, mat="metal_brushed", mid=(0.45,), post=1.5):
    """Pipe railing along a line of plan points; y is a height or a function of the point."""
    m, c = B.mesh(key), np.asarray(pts, float)
    Y = y if callable(y) else (lambda p: y)
    k = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    P = lambda s, v: (lambda x, z: (x, Y((x, z)) + v, z))(float(np.interp(s, k, c[:, 0])), float(np.interp(s, k, c[:, 1])))
    for a, b in zip(k, k[1:]):
        for v in (h, *mid):
            m.tube(mat, P(a, v), P(b, v), 0.022 if v == h else 0.013, 6)
        B.col.quad(P(a, 0), P(b, 0), P(b, h), P(a, h), TAG["metal"])
    n = max(1, round(k[-1] / post))
    for i in range(n + 1):
        m.tube(mat, P(k[-1] * i / n, 0), P(k[-1] * i / n, h), 0.018, 5)


# ---------------------------------------------------------------- Blackman: the storeys

PALETTE = dict(floor_lobby="terrazzo_light", floor_hall="terrazzo_light", floor_class="vct_beige", carpet="carpet_grey", ceil_lobby="drywall_white", ceil_open="ceiling_exposed", wall_accent="drywall_white",
               rail="rails", rail_metal="metal_black", frame="metal_black", door="door_wood", door_class="door_wood", light=(1.0, 0.93, 0.82))
STAIR = (27.7, 0.9, 32.6, 4.5)
LOBBY = dict(kind="panel", step=3.4, k=5.4)
HALL = dict(section="hall", group="hall", light=False, furnish=False, wall_t=0.3)
DOORS_REAR = (-9.9, -4.35, 4.35, 9.9)              # double doors in the rear wall, distance from the centre line
BRIDGE = rect(5.0, 27.2, 36.0, 28.8).intersection(AUD)
BOOTH = (16.7, 5.5, 24.3, ZR)
FLY = 1.75                                         # depth of the galleries beside the stage
CROSS, LAND = 22.4, 20.0                           # z of the side exits at the cross-aisle and of the doors from level 2 to the balcony


def blackman(plan):
    B = Builder(plan, PALETTE)
    B.default_draw = 70.0
    B.section(1), B.section(2), B.section(3)
    B.section("hall", "auditorium", 1, 120.0)
    stair = K.OpenStair(B, STAIR, "w", [1, 2, 3], tread="terrazzo_dark", riser="drywall_white", lip=0.05, nose=0.03, side="drywall_white", floor="terrazzo_dark", style="woodbars")
    ground(Draw(B, 1), stair)
    second(Draw(B, 2), stair)
    third(Draw(B, 3), stair)
    B.later.append(lambda: hall(B))
    return B


def ground(D, stair):
    fl = D.fl
    D.open_floor("lobby", "Blackman Lobby", ceil_h=3.3, light=LOBBY, furnish=False)
    D.area((-1, ZR, 14, 41.2), "corridor", "Ell Concourse", ceil_h=3.0)
    D.area((-1, 41.2, 14, 49), "lobby", "West Entrance", ceil_h=3.3, light=LOBBY)
    D.area((28, ZR, 41, 34.0), "corridor", "Dressing Room Hall", ceil_h=2.9)
    D.area((28, 34.0, 41, 44.4), "lobby", "East Entrance", ceil_h=3.3, light=LOBBY, furnish=False)
    D.area((8.44, ZB, 35.0, 49), "corridor", "Backstage Corridor", ceil_h=2.9, floor="vct_grey", furnish=backstage)
    D.area((14, ZR - 0.3, 28, 9.5), "lobby", "Blackman Lobby", ceil_h=3.3, light=LOBBY)
    bar = D.area((35.2, -1, 41, 7.9), "lounge", "Intermission Bar", ceil_h=3.0, floor="terrazzo_light", furnish=False)
    # the hall
    orch = D.room(AUD, "auditorium", "Blackman Auditorium", shaft=True, wall=WALL, floor=PLANK, base="", floor_poly=Polygon(), loot=0.0, opts=dict(drop=PIT, side=PANEL), **HALL)
    front = D.room(FRONT, "stage", "Blackman Stage", shaft=True, wall=WALL, floor=DECK, ceil=BLACK, base="", loot=0.0, **HALL)
    house = D.room(HOUSE, "stage", "Blackman Stage", shaft=True, wall=BLACK, floor=DECK, ceil=BLACK, base="", loot=0.4, **HALL)
    for o in DOORS_REAR:
        fl.door(orch, None, (X0 + o, ZR), w=2.0, leaf="door_wood")
    for sg in (-1, 1):
        fl.door(front, None, (X0 + sg * half(36.1), 36.15), w=2.0, leaf="door_wood")
        fl.door(orch, None, (X0 + sg * half(CROSS), CROSS), w=1.0, leaf="door_wood")
    fl.door(house, None, (X0 + 12.06, 40.4), w=2.0, leaf="door_metal")
    fl.door(house, None, (X0 - 12.06, 42.9), w=1.0, leaf="door_metal")
    fl.door(house, None, (28.95, ZB), w=2.0, leaf="door_metal")
    fl.door(house, None, (10.9, ZB), w=1.0, leaf="door_metal")
    # west side: tickets, gallery, restrooms
    t = D.room((-1, 8.6, 4.8, 13.4), "office", "Ticket Center", door="s.75", furnish=tickets)
    fl.door(t, None, (4.8, 10.6), w=2.4, style="counter")
    D.room((-1, 13.4, 4.8, 27.4), "gallery", "Gallery 360", door="e.2 e.8", glass=True, floor="wood_floor_oak", ceil_h=3.1, light=dict(kind="strip", step=2.6, k=5.2), furnish=gallery)
    D.room((-1, 27.4, 4.8, 32.2), "restroom", "Women's Restroom", door="e.3")
    D.room((-1, 32.2, 4.8, 37.0), "restroom", "Men's Restroom", door="e.7")
    D.room((-1, 37.0, 4.8, 41.2), "office", "House Manager", door="e.5")
    # east side: rooms of the performers, each at a window
    for i, (z0, z1) in enumerate(((7.9, 13.2), (13.2, 18.6), (18.6, 23.4))):
        r = D.room((35.2, z0, 41, z1), "studio", f"Dressing Room {i + 1}", door="w.25", floor="vct_beige", ceil="acoustic_tile", ceil_h=2.75, furnish=dressing, light=dict(kind="panel", step=2.8, k=5.0))
        b = D.room((35.2, z1 - 2.3, 37.2, z1), "restroom", "Shower", furnish=wash, opts=dict(one_door=True))
        fl.door(b, r, D.pt((36.2, z1 - 2.3)), leaf="door_wood")
        fl.wall(b, r)
    D.room((35.2, 23.4, 41, 29.2), "studio", "Costume Shop", door="w.3", ceil_h=2.9, floor="vct_beige", furnish=costumes, light=dict(kind="strip", step=2.6, k=5.0))
    D.room((35.2, 29.2, 41, 34.0), "lounge", "Green Room", door="w.4 s.5", accent=("int_wall_green", "long"), opts=dict(kitchen=True))
    stair.draw(D)
    D.entries(depth=0)
    D.inlay((9.2, 5.0, 26.9, 8.3), "int_carpet_burgundy")
    D.set((3.9, -1, 35.2, ZR), foyer)
    D.set((35.2, -1, 41, 7.9), bar_room)
    D.set((32.7, 34.0, 41, 44.4), east_lobby)


def second(D, stair):
    fl = D.fl
    D.open_floor("lobby", "Balcony Lobby", ceil_h=3.2, light=LOBBY, furnish=False)
    west = D.area((-1, ZR, 14, 49), "corridor", "West Hall", ceil_h=2.9)
    east = D.area((28, ZR, 41, 49), "corridor", "East Hall", ceil_h=2.9)
    D.area((8.44, ZB, 32.56, 49), "corridor", "Backstage Corridor", ceil_h=2.9, floor="vct_grey", furnish=backstage)
    D.area((14, ZR - 0.3, 28, 9.5), "lobby", "Balcony Lobby", ceil_h=3.2, light=LOBBY)
    D.area((35.2, -1, 41, 7.9), "lounge", "Donors' Lounge", ceil_h=2.9, floor="carpet_red", furnish=lounge2)
    # the hall: air above the orchestra, the balcony from its front row to the rooms below its last rows
    air = D.void(AUD, wall=WALL, base="", section="hall", group="hall", light=False, wall_t=0.3)
    rows = D.room(AUD.intersection(ring(RF, UNDER)), "auditorium", "Blackman Balcony", shaft=True, wall=WALL, base="", floor_poly=Polygon(), loot=0.0, opts=dict(no_rail=True), **HALL)
    back = AUD.intersection(ring(UNDER - 0.5, 60))
    gap = D.shaft(back.intersection(ring(UNDER - 0.5, UNDER)), "Structure")
    fl.open(gap, rows)
    for i, (x0, x1, type, name) in enumerate(((5, 15.2, "restroom", "Women's Restroom"), (15.2, 25.8, "storage", "Lighting Store"), (25.8, 36, "restroom", "Men's Restroom"))):
        D.room(back.intersection(ring(UNDER, 60)).intersection(rect(x0, 0, x1, 30)), type, name, door=[((12.4, 20.5, 28.6)[i], ZR)], ceil_h=2.4)
    D.void(HOUSE, wall=BLACK, base="", section="hall", group="hall", light=False, wall_t=0.3)
    for sg in (-1, 1):
        x = X0 + sg * 12.06
        g = D.room(rect(min(x, x - sg * FLY), 38.0, max(x, x - sg * FLY), ZB), "balcony", "Fly Gallery", shaft=True, wall=BLACK, base="", floor="rubber_black", loot=0.8, **HALL)
        fl.door(g, None, (x, 41.4), w=1.0, leaf="door_metal")
        fl.door(rows, None, (X0 + sg * half(LAND), LAND), w=1.1, leaf="door_wood")
    # west side
    D.room((-1, 8.6, 5.8, 20.2), "music", "Choral Rehearsal Room", door="e.2 e.8", ceil_h=3.2, floor="wood_floor_oak", furnish=choir, light=dict(kind="strip", step=2.8, k=5.4))
    D.rooms(-1, 5.8, 20.2, 33.4, 4, "music", "Practice Room", (201, 202, 203, 204), door="e", along="z")
    D.room((-1, 33.4, 5.8, 39.6), "music", "Percussion Studio", 205, door="e.4", furnish=drums)
    D.room((-1, 39.6, 5.8, 49), "conference", "Production Meeting Room", 206, door="e.3", glass=True)
    # east side
    D.room((35.2, 7.9, 41, 14.4), "conference", "Event Planning", 210, door="w.4", glass=True)
    D.rooms(35.2, 41, 14.4, 22.4, 2, "office", "Event Management", (211, 212), door="w", along="z")
    D.room((35.2, 22.4, 41, 34.2), "studio", "Scene Shop", 213, door="w.2 w.8", ceil_h=3.3, floor="concrete_polished", furnish=workshop, light=dict(kind="strip", step=2.8, k=5.4))
    D.room((35.2, 34.2, 41, 44.4), "studio", "Wardrobe", 214, door="w.3", floor="vct_beige", furnish=costumes, light=dict(kind="strip", step=2.8, k=5.0))
    stair.draw(D)
    D.set((3.9, -1, 35.2, ZR), foyer2)


def third(D, stair):
    fl = D.fl
    D.open_floor("lobby", "Upper Balcony Lobby", ceil_h=3.3, light=LOBBY, furnish=False)
    D.area((-1, ZR, 14, 49), "corridor", "West Hall", ceil_h=2.9)
    D.area((28, ZR, 41, 49), "corridor", "East Hall", ceil_h=2.9)
    D.area((8.44, ZB, 32.56, 49), "corridor", "Backstage Corridor", ceil_h=2.9, floor="vct_grey", furnish=backstage)
    D.area((14, ZR - 0.3, 28, 9.5), "lobby", "Upper Balcony Lobby", ceil_h=3.3, light=LOBBY)
    D.area((35.2, -1, 41, 7.9), "lounge", "Performers' Lounge", ceil_h=2.9, furnish=lounge2)
    # the hall up to its ceiling
    dark = dict(ceil="int_wall_charcoal", ceil_h=0, base="")
    D.void(AUD, shaft=False, wall=WALL, section="hall", group="hall", light=False, wall_t=0.3, **dark)
    aisle = D.room(AUD.intersection(ring(EDGE, 60)), "auditorium", "Blackman Balcony", wall=WALL, floor=PLANK, loot=0.6, opts=dict(no_rail=True), **dark, **HALL)
    bridge = D.room(BRIDGE, "balcony", "Lighting Bridge", wall=WALL, floor="rubber_black", loot=0.9, **dark, **HALL)
    D.void(HOUSE, shaft=False, wall=BLACK, section="hall", group="hall", light=False, wall_t=0.3, **dark)
    for sg in (-1, 1):
        fl.door(bridge, None, (X0 + sg * half(28.0), 28.0), w=1.0, leaf="door_metal")
        for o in (5.9, 10.1):
            fl.door(aisle, None, (X0 + sg * o, ZR), w=2.0, leaf="door_wood")
    booth = D.room(BOOTH, "studio", "Control Booth", 300, door="w.3 e.3", wall=BLACK, ceil=BLACK, ceil_h=2.8, floor="carpet_grey", furnish=control, light=dict(kind="globe", step=3.0, k=1.8))
    fl.door(booth, aisle, (X0, ZR), w=6.4, h=(0.95, 2.25), style="window")
    # west side
    D.room((-1, 8.6, 5.8, 21.6), "music", "Band Rehearsal Hall", 301, door="e.2 e.8", ceil_h=3.5, floor="wood_floor_oak", furnish=band, light=dict(kind="strip", step=2.8, k=5.6))
    c = D.room((-1, 21.6, 5.8, 25.6), "studio", "Recording Control", 302, door="e.4", furnish=control)
    r = D.room((-1, 25.6, 5.8, 32.0), "music", "Recording Studio", 303, door="e.6", floor="wood_floor_oak", furnish=drums)
    fl.door(c, r, (2.9, 25.6), w=3.2, h=(0.95, 2.15), style="window")
    D.rooms(-1, 5.8, 32.0, 41.6, 3, "music", "Practice Room", (304, 305, 306), door="e", along="z")
    D.room((-1, 41.6, 5.8, 49), "office", "Technical Director", 307, door="e.3")
    # east side
    D.room((35.2, 7.9, 41, 22.6), "studio", "Black Box Studio", 310, door="w.15 w.85", ceil_h=3.6, floor="wood_dark", wall=BLACK, furnish=black_box, light=dict(kind="strip", step=3.0, k=5.0))
    D.rooms(35.2, 41, 22.6, 34.6, 3, "office", "Faculty Office", (311, 312, 313), door="w", along="z")
    D.room((35.2, 34.6, 41, 44.4), "studio", "Projection and Sound Shop", 314, door="w.3", ceil_h=3.3, floor="concrete_polished", furnish=workshop, light=dict(kind="strip", step=2.8, k=5.2))
    stair.draw(D)
    D.set((3.9, -1, 35.2, ZR), foyer3)


# ---------------------------------------------------------------- Blackman: orchestra

LOW = Y1 - PIT
SEAT, SEAT2, AISLE = 0.53, 0.50, 1.2               # width of a seat below and on the balcony, width of the aisles
# seats per row: middle block, east side, west side (rows A to M, then N to V behind the cross-aisle)
FRONT_ROWS = list(zip((10, 11, 12, 13, 14, 15, 16, 17, 16, 17, 16, 16), (6, 7, 7, 8, 7, 7, 7, 7, 7, 8, 8, 8), (6, 7, 7, 8, 7, 7, 7, 7, 8, 8, 2, 3)))
BACK_ROWS = [(c, s, s) for c, s in zip((17, 16, 17, 16, 15, 14, 13, 12, 11), (9,) * 7 + (7, 7))]
FIRST, PITCH, SECOND = ZC - ZB + 13.2, 0.95, ZC - ZB + 25.95


def hall(B):
    orchestra(B)
    balcony(B)
    stage(B)
    shell(B)
    ceiling(B)
    house_lights(B)


def wing(sg):
    """Low wall between the orchestra and the ramp (east) or the steps (west) up to the stage."""
    p, c, q = ((X0 + sg * a, z) for a, z in ((6.33, 35.69), (7.4, 31.7), (9.85, 28.9)))
    return [tuple((1 - t) ** 2 * p[i] + 2 * t * (1 - t) * c[i] + t * t * q[i] for i in (0, 1)) for t in np.linspace(0, 1, 11)]


def seat(B, key, r, y, s0, n, w):
    """n seats side by side on the arc r, from the arc length s0 on: red backs, folded seats and shells of light wood, wood panels at both ends."""
    m, i = B.mesh(key), 0
    ends = []
    while i < n:
        k = 4 if n - i >= 4 else 1
        a = (s0 + (i + k / 2) * w) / r
        p, f = np.array(at(r, a)), np.array([-math.sin(a), math.cos(a)])
        yaw = yaw_of(f)
        R = right(yaw)
        h = float(y(*p)) if callable(y) else y
        B.prop("seats_arena_4_wood" if k == 4 else "seat_arena_wood", p[0], p[1], yaw, h - 0.008, key, sx=w / 0.5)
        P = lambda lx, v, lz: (p[0] + R[0] * lx - f[0] * lz, h + v, p[1] + R[1] * lx - f[1] * lz)
        F3, R3 = np.array([f[0], 0, f[1]]), np.array([R[0], 0, R[1]])
        for j in range(k):
            x0, x1 = (j - k / 2) * w + 0.022, (j + 1 - k / 2) * w - 0.022
            q = lambda mat, a, b, c, d, nn: m.facing(mat, a, b, c, d, nn, ((0, 0.35), (w, 0.35), (w, 0), (0, 0)))
            q(RED, P(x0, 0.62, -0.03), P(x1, 0.62, -0.03), P(x1, 0.96, 0.10), P(x0, 0.96, 0.10), F3 * 0.93 + (0, 0.36, 0))
            q(RED, P(x0, 0.96, 0.10), P(x1, 0.96, 0.10), P(x1, 0.955, 0.225), P(x0, 0.955, 0.225), (0, 1, 0))
            q(RED, P(x0, 0.87, 0.206), P(x1, 0.87, 0.206), P(x1, 0.955, 0.225), P(x0, 0.955, 0.225), -F3)
            q(WALL, P(x0, 0.43, 0.112), P(x1, 0.43, 0.112), P(x1, 0.87, 0.206), P(x0, 0.87, 0.206), -F3)
            q(WALL, P(x0, 0.40, -0.03), P(x1, 0.40, -0.03), P(x1, 0.62, 0.002), P(x0, 0.62, 0.002), F3)
            for x, sg in ((x0, -1), (x1, 1)):
                q(RED, P(x, 0.62, -0.03), P(x, 0.62, 0.15), P(x, 0.955, 0.225), P(x, 0.96, 0.10), R3 * sg)
        if i == 0:
            ends.append((P(k / 2 * w + 0.02, 0, 0), yaw, h))          # somebody who looks at the stage has the lower numbers on the right
        if i + k >= n:
            ends.append((P(-k / 2 * w - 0.02, 0, 0), yaw, h))
        i += k
    for c, yaw, h in ends:
        m.box(WALL, c[0], c[2], h - 0.03, h + 0.90, 0.034, 0.50, yaw, "b")


def orchestra(B):
    key, m, C = "hall", B.mesh("hall"), B.col
    orch = AUD.difference(FRONT)
    radii = [0, R1, 28.6, 34.2, 39.8, R2, 60]
    for a, b in zip(radii, radii[1:]):
        sheet(B, key, PLANK, orch.intersection(ring(a, b)), level)
    # ramp on the east side, broad steps on the west side, each behind a low curved wall
    for sg in (-1, 1):
        w = wing(sg)
        K.prism(B, key, K.path(w, 0.16), LOW - 0.1, Y1 + 0.12, PANEL, "int_wood_white")
        pipe_rail(B, key, w[:8], Y1 + 0.12, 0.78, mid=(0.4,))
        lane = Polygon(w + [(X0 + sg * 12, 28.9), (X0 + sg * 12, 35.69)]).intersection(AUD)
        if sg > 0:
            k = (Y1 - LOW - 0.31) / (35.1 - 28.9)
            sheet(B, key, "carpet_grey", lane.intersection(rect(0, 28.9, 41, 35.1)), lambda x, z: Y1 - (35.1 - np.asarray(z)) * k)
            m.tube("metal_brushed", (X0 + half(34.8) - 0.24, Y1 + 0.85, 34.9), (X0 + half(29.4) - 0.24, Y1 - 5.5 * k + 0.85, 29.4), 0.02, 6)
        else:
            for i in range(1, 7):
                K.prism(B, key, lane.intersection(rect(0, 35.1 - 0.3 * i, 41, 35.1 - 0.3 * (i - 1))), LOW - 0.05, Y1 - i * PIT / 7, PANEL, PLANK)
    for sg in (-1, 1):
        K.flight(B, key, (X0 + sg * 5.45, 33.95), (X0 + sg * 5.45, 35.69), 1.2, LOW, Y1, PLANK, PANEL, "lr", "rails", closed=True, lip=0.04, edge="rubber_black")
        # side exits at the cross-aisle
        x = X0 + sg * (half(CROSS) - 0.15)
        K.steps(B, key, (x, CROSS - 0.75), (x, CROSS + 0.75), (-sg, 0), Y1, 3, 0.19, 0.34, PLANK, PANEL)
    K.prism(B, key, rect(X0 - 3.5, 32.92, X0 + 3.5, 33.26), LOW - 0.05, LOW + 0.78, PANEL, "int_wood_white")
    for o in (-2.9, -1.9, 1.9, 2.9):
        m.box("plastic_black", X0 + o, 35.3, LOW, LOW + 0.62, 0.92, 0.7, 0, "b")
        C.box(X0 + o, 35.3, LOW, LOW + 0.62, 0.92, 0.7, 0, TAG["plastic"])
        m.vrect("metal_grey", (X0 + o + 0.4, 34.945), (X0 + o - 0.4, 34.945), LOW + 0.06, LOW + 0.56)
    for j, (c, e, w) in enumerate(FRONT_ROWS + BACK_ROWS):
        r = FIRST + PITCH * j if j < 12 else SECOND + PITCH * (j - 12)
        h = c * SEAT / 2
        for s, n in ((-8, 2), (-2, 4), (6, 2)) if j == 11 else ((-c / 2, c),):          # row M leaves room for wheelchairs
            seat(B, key, r, level, s * SEAT, n, SEAT)
        seat(B, key, r, level, h + AISLE, e, SEAT)
        seat(B, key, r, level, -h - AISLE - w * SEAT, w, SEAT)
    sound_desk(B)
    for x, z in ((X0 - 5.2, 30.0), (X0 + 5.3, 27.0), (X0 - 5.4, 22.3), (X0 + 9.6, 22.0), (X0, 22.4), (X0 - 10.6, 12.0), (X0 + 7.4, 11.4), (X0 - 2.2, 11.2), (X0 + 10.6, 26.4), (X0 - 10.4, 31.5)):
        B.drop(x, z, float(level(x, z)), 0, x, key)


def sound_desk(B):
    """Mixing place on the west side, turned towards the stage."""
    key, m, C = "hall", B.mesh("hall"), B.col
    c = np.array([X0 - 9.0, 21.95])
    f = np.array([X0 - 1.5, 40.0]) - c
    yaw = yaw_of(f / np.hypot(*f))
    f, r = fwd(yaw), right(yaw)
    y = float(level(*c))
    for p, w, d in ((c + f * 0.95, 3.3, 0.07), (c + f * 0.3 - r * 1.62, 0.07, 1.36), (c + f * 0.3 + r * 1.62, 0.07, 1.36)):
        m.box(PANEL, p[0], p[1], y - 0.08, y + 1.02, w, d, yaw, "b")
        C.box(p[0], p[1], y - 0.08, y + 1.02, w, d, yaw, TAG["wood"])
    p = c + f * 0.55
    m.box("plastic_black", p[0], p[1], y + 0.72, y + 0.76, 3.1, 0.7, yaw)
    C.box(p[0], p[1], y, y + 0.76, 3.1, 0.7, yaw, TAG["wood"])
    m.box("int_wall_charcoal", p[0] - r[0] * 0.2, p[1] - r[1] * 0.2, y + 0.76, y + 0.86, 1.9, 0.6, yaw, "b")
    for i in range(12):                                                    # faders and lamps of the desk
        q = p - r * (1.05 - i * 0.155)
        m.box("metal_grey", q[0], q[1], y + 0.86, y + 0.872, 0.03, 0.42, yaw, "b")
        m.box(("led_red", "led_blue", "int_glow_green")[i % 3], q[0] + f[0] * 0.24, q[1] + f[1] * 0.24, y + 0.86, y + 0.875, 0.05, 0.03, yaw, "b")
    for o in (0.95, 1.32):
        q = p + r * o
        m.box("plastic_black", q[0], q[1], y + 0.80, y + 1.12, 0.34, 0.03, yaw)
        e = q - f * 0.02
        screen(m, e - r * 0.15, e + r * 0.15, y + 0.83, y + 1.09)
    for o in (-0.6, 0.6):
        q = c - f * 0.15 + r * o
        B.prop("chair_task", q[0], q[1], yaw + 0.3 * o, y, key)
    B.light(p[0], y + 1.6, p[1], key, 1.6, 4.0, (0.7, 0.8, 1.0), (0.3, 0.3), kind=0)


# ---------------------------------------------------------------- Blackman: balcony

def balcony(B):
    key, m, C = "hall", B.mesh("hall"), B.col
    wood = TAG["wood"]
    side = unary([rect(X0 + sg * 9.85, 10, X0 + sg * 14, 30) for sg in (-1, 1)])
    land = ring(outer(0), outer(1) - 0.45).intersection(side)              # landings at the doors from level 2, with a step up to the third row
    first = AUD.intersection(unary([ring(RF, outer(0)), land]))
    m.flat(PLANK, first, Y2, True)
    C.flat(first, Y2, wood)
    for k in range(1, ROWS):
        g = AUD.intersection(ring(outer(k - 1), outer(k)))
        K.prism(B, key, multi(polygons(g.difference(land))) if k == 1 else g, row_y(k - 1), row_y(k), PANEL, PLANK)
    c = shapely.get_coordinates(LineString(line(EDGE)).intersection(AUD))
    for a, b in zip(c, c[1:]):                                             # last step up to the aisle at the back
        q = [(a[0], row_y(8), a[1]), (b[0], row_y(8), b[1]), (b[0], Y3, b[1]), (a[0], Y3, a[1])]
        m.facing(PANEL, *q, (0, 0, 1), ((a[0], RISE), (b[0], RISE), (b[0], 0), (a[0], 0)))
        C.quad(*q, wood)
    h = 13 * SEAT2 / 2
    for k in range(1, ROWS + 1):                                           # half steps in the aisles
        r = outer(k - 1)
        for sg in (-1, 1):
            q = Polygon([at(b, sg * s / b) for b, s in ((r - 0.45, h + 0.03), (r, h + 0.03), (r, h + AISLE - 0.03), (r - 0.45, h + AISLE - 0.03))])
            K.prism(B, key, q, row_y(k - 1), row_y(k - 1) + RISE / 2, PANEL, "wood_floor_oak")
    for k in range(ROWS):
        r, y = outer(k) - 0.235, row_y(k)
        n = 10 if k < 2 else 13
        for s, c in ((-6.5, 5), (1.5, 5)) if k == 0 else ((-6.5, 13),) if k < 8 else ():
            seat(B, key, r, y, s * SEAT2, c, SEAT2)
        seat(B, key, r, y, h + AISLE, n, SEAT2)
        seat(B, key, r, y, -h - AISLE - n * SEAT2, n, SEAT2)
    # underside, front, rail
    low = AUD.intersection(ring(RF - 0.02, 60))
    m.flat("drywall_white", low, SOFFIT, False)
    C.flat(low, SOFFIT, tag_of("drywall_white"))
    C.flat(AUD.intersection(ring(outer(3), UNDER)), 6.4, wood)               # nobody can stand inside the steps
    K.prism(B, key, AUD.intersection(ring(RF - 0.16, RF)), 4.85, 6.28, WALL, "int_wood_white", WALL)
    K.prism(B, key, AUD.intersection(ring(RF - 0.07, RF + 0.4)), 4.55, 4.85, BLACK, "", BLACK)
    rail = LineString(line(RF - 0.08)).intersection(AUD)
    pipe_rail(B, key, shapely.get_coordinates(rail), 6.28, 0.3, "metal_black", ())
    for sg in (-1, 1):                                                     # side walls between the rooms below the last rows and the storey above
        z0, z1 = 12.0, 15.2
        a, b = (X0 + sg * (half(z0) - 0.15), z0), (X0 + sg * (half(z1) - 0.15), z1)
        m.vrect(WALL, *((a, b) if sg > 0 else (b, a)), 7.7, Y3)
        C.quad((a[0], 7.7, a[1]), (b[0], 7.7, b[1]), (b[0], Y3, b[1]), (a[0], Y3, a[1]), wood)
    # projector with two moving heads in front of the middle, loudspeakers below the edge
    z = ZC - RF
    m.box("metal_black", X0, z + 0.62, 5.25, 5.85, 0.86, 0.7, 0)
    m.tube("glass_opaque", (X0, 5.55, z + 0.96), (X0, 5.55, z + 1.06), 0.11, 10, True)
    m.box("metal_black", X0, z + 0.2, 5.85, 5.95, 3.6, 0.09, 0)
    for o in (-1.6, -1.0, 1.0, 1.6):
        m.box("metal_black", X0 + o, z + 0.36, 5.72, 5.95, 0.24, 0.24, 0)
        spot(B, key, (X0 + o, 5.52, z + 0.38), (-o * 0.1, -0.25, 1), 0.13, 0.36)
    for i in range(6):
        a = math.radians(-13.5 + 5.4 * i)
        p = at(RF + 0.7, a)
        m.box("plastic_black", p[0], p[1], 4.62, SOFFIT, 0.62, 0.36, yaw_of(np.array([-math.sin(a), math.cos(a)])), "t")
    for sg in (-1, 1):                                                     # follow spots behind the last row
        p = np.array(at(EDGE + 0.75, sg * 5.1 / EDGE))
        d = np.array([X0 - sg * 1.0, 40.5]) - p
        d /= np.hypot(*d)
        for a in (0.5, 2.6, 4.7):
            m.tube("metal_black", (p[0], Y3 + 1.0, p[1]), (p[0] + math.cos(a) * 0.42, Y3, p[1] + math.sin(a) * 0.42), 0.02, 5)
        m.tube("metal_black", (p[0] - d[0] * 0.5, Y3 + 1.42, p[1] - d[1] * 0.5), (p[0] + d[0] * 0.6, Y3 + 1.13, p[1] + d[1] * 0.6), 0.16, 10, True)
        m.tube("metal_grey", (p[0] + d[0] * 0.6, Y3 + 1.13, p[1] + d[1] * 0.6), (p[0] + d[0] * 0.72, Y3 + 1.10, p[1] + d[1] * 0.72), 0.12, 10, True)
        C.box(p[0], p[1], Y3, Y3 + 1.5, 0.55, 0.55, 0, TAG["metal"])
    for x, z, y in ((X0 + 10.8, 19.6, Y2), (X0 - 10.8, 19.6, Y2), (X0 + 3.9, 18.4, Y2), (X0 - 7.0, 10.2, Y3), (X0 + 8.4, 10.0, Y3), (X0, 10.2, Y3)):
        B.drop(x, z, y, 0, x, key)


unary = lambda gs: shapely.union_all(list(gs), grid_size=1e-3)


# ---------------------------------------------------------------- Blackman: stage

def stage(B):
    key, m, C = "hall", B.mesh("hall"), B.col
    # proscenium: two piers and the wall above, 10.6 m wide and 5.9 m high
    head = Y1 + 5.9
    for sg in (-1, 1):
        g = Polygon([(X0 + sg * a, z) for a, z in ((11.02, 37.1), (6.6, 37.1), (6.3, 36.8), (5.95, 36.8), (5.31, 37.5), (5.31, 37.75), (11.93, 37.75), (11.93, 37.56), (11.02, 37.56))])   # ends inside the side walls
        K.prism(B, key, g, Y1, TOP, WALL, "")
        m.vrect(BLACK, *[(X0 + a, 37.762) for a in ((-11.95, -5.31) if sg < 0 else (5.31, 11.95))], Y1, TOP)
        m.box("wood_panel_walnut", X0 + sg * 6.12, 36.77, Y1, head + 0.34, 0.34, 0.05, 0, "b")
    K.prism(B, key, Polygon([(X0 + a, z) for a, z in ((-6.0, 36.8), (6.0, 36.8), (5.31, 37.5), (5.31, 37.75), (-5.31, 37.75), (-5.31, 37.5))]), head, TOP, WALL, "", WALL)
    m.vrect(BLACK, (X0 - 5.31, 37.762), (X0 + 5.31, 37.762), head, TOP)
    m.box("wood_panel_walnut", X0, 36.77, head, head + 0.34, 11.9, 0.05, 0)
    # curtains: red in front, black behind it, pale cloth at the back
    y0, y1 = Y1 + 0.03, head + 0.9
    for sg in (-1, 1):
        D = lambda a, b, z, mat, fold=0.26, depth=0.12, lo=y0, hi=y1: drape(B, key, (X0 + sg * a, z), (X0 + sg * b, z), lo, hi, mat, fold, depth)
        D(3.0, 5.9, 38.35, RED, 0.2, 0.2)
        D(4.7, 7.7, 40.45, CLOTH)
        D(5.0, 7.4, 41.8, CLOTH)
        D(4.4, 7.7, 43.2, CLOTH)
    drape(B, key, (X0 - 5.9, 38.12), (X0 + 5.9, 38.12), head - 0.75, y1, RED, 0.3, 0.14)
    for z in (40.25, 41.6, 43.0):
        drape(B, key, (X0 - 7.7, z), (X0 + 7.7, z), head - 0.35, y1, CLOTH, 0.4, 0.06, 4)
    drape(B, key, (X0 - 7.0, 44.15), (X0 + 7.0, 44.15), y0, y1, "int_fabric_white", 3.5, 0.02, 2)
    # pipes with lamps
    for z, n, w in ((39.35, 9, 8.0), (41.2, 7, 7.0), (42.6, 7, 7.0)):
        y = head + 0.55
        for o in (-0.18, 0.18):
            m.tube("metal_grey", (X0 - w, y + o + 0.18, z), (X0 + w, y + o + 0.18, z), 0.025, 6)
        for i in range(n):
            x = X0 + (i - (n - 1) / 2) * 1.35
            spot(B, key, (x, y - 0.22, z), (0.0, -1, 0.25), hang=y)
        for x in (X0 - w * 0.8, X0, X0 + w * 0.8):
            m.tube("metal_grey", (x, y + 0.36, z), (x, TOP, z), 0.008, 3)
    for x, c in ((-4.2, (0.35, 0.5, 1.0)), (0.0, (0.55, 0.45, 1.0)), (4.2, (0.35, 0.5, 1.0))):
        B.light(X0 + x, Y1 + 0.6, 43.55, key, 9.0, 8.0, c, (2.4, 0.3), direction=(0, 0.55, 0.83))
        m.box("metal_black", X0 + x, 43.66, Y1, Y1 + 0.16, 2.6, 0.2, 0, "b")
        m.box("led_blue", X0 + x, 43.66, Y1 + 0.16, Y1 + 0.165, 2.5, 0.1, 0, "b")
    for x, z in ((-3.4, 39.4), (0, 39.4), (3.4, 39.4), (-3.0, 41.4), (3.0, 41.4)):
        B.light(X0 + x, head - 0.1, z, key, 26.0, 10.0, (1.0, 0.9, 0.76), (0.85, 0.5), kind=1, direction=(0, -1, 0.12))
    for sg in (-1, 1):                                                     # work light in the wings
        for z in (39.6, 43.4):
            B.prop("light_globe", X0 + sg * 9.2, z, 0, 5.3, key)
            B.light(X0 + sg * 9.2, 4.8, z, key, 4.0, 7.0, (1.0, 0.86, 0.68), (0.3, 0.3), kind=0)
    # beams under the roof, ropes along the west wall
    for z in (39.3, 41.2, 43.1):
        m.box("metal_black", X0, z, 12.7, 12.95, 23.6, 0.16, 0)
    x = X0 - 12.06 + FLY + 0.1
    for i in range(14):
        z = 38.6 + i * 0.44
        m.tube(("fabric_tan", "int_fabric_white")[i % 3 == 1], (x, Y2 + 0.95, z), (x, 12.7, z), 0.009, 4)
    m.box(PANEL, x, 41.5, Y2 + 0.86, Y2 + 0.98, 0.14, 6.4, 0)
    platform_set(B)


def platform_set(B):
    """What stands on the stage: an ensemble ready to rehearse, the grand piano, cases and flats in the wings."""
    key, m, C = "hall", B.mesh("hall"), B.col
    y = Y1
    B.prop("piano", X0 + 4.4, 38.9 + 0.5, math.radians(-60), y, key)
    B.prop("piano_bench", X0 + 5.35, 39.95, math.radians(-60), y, key)
    c = np.array([X0 - 0.6, 37.2])
    K.prism(B, key, rect(c[0] - 0.6, c[1] - 0.5, c[0] + 0.6, c[1] + 0.5), y, y + 0.2, "metal_black", "carpet_grey")
    for r, n, a in ((2.3, 7, 74), (3.7, 9, 66)):
        for i in range(n):
            t = math.radians(-a + 2 * a * i / (n - 1))
            p = c + np.array([math.sin(t), math.cos(t)]) * r
            if p[0] > X0 + 3.0 and p[1] < 41.2 or abs(p[1] - 38.35) < 0.45 and abs(p[0] - X0) > 2.7:
                continue
            f = (c - p) / r
            B.prop("chair_cafe_black", p[0], p[1], yaw_of(f), y, key)
            q = p + f * 0.62
            m.tube("metal_black", (q[0], y, q[1]), (q[0], y + 1.0, q[1]), 0.012, 5)
            for k in range(3):
                b = 2.1 * k + t
                m.tube("metal_black", (q[0], y + 0.12, q[1]), (q[0] + math.cos(b) * 0.22, y + 0.01, q[1] + math.sin(b) * 0.22), 0.008, 3)
            w, g = right(yaw_of(f)) * 0.25, f * 0.1
            a_, b_, d_, e_ = ((q[0] + w[0] * u + g[0] * v, y + 1.02 + 0.3 * (v > 0), q[1] + w[1] * u + g[1] * v) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)))
            nn = np.array([f[0], -0.6, f[1]])
            m.facing("metal_black", a_, b_, d_, e_, nn, ((0, 0), (1, 0), (1, 1), (0, 1)))
            m.facing("paper_white" if (i + n) % 3 else "metal_black", a_, b_, d_, e_, -nn, ((0, 0), (1, 0), (1, 1), (0, 1)))
    # cases on wheels, flats, ladder
    for x, z, w, d, h, mat in ((30.9, 43.9, 1.2, 0.8, 1.1, "plastic_black"), (30.9, 42.9, 1.2, 0.8, 0.8, "int_wall_navy"), (31.7, 38.6, 0.8, 1.2, 1.3, "plastic_black"), (9.3, 38.8, 0.8, 1.2, 1.2, "plastic_black"),
                               (9.4, 40.3, 0.8, 1.2, 0.9, "int_wall_red"), (9.4, 41.5, 0.8, 1.0, 0.6, "wood_ply")):
        m.box(mat, x, z, y + 0.1, y + h, w, d, 0)
        for a in (-1, 1):
            m.box("metal_brushed", x + a * (w / 2 - 0.02), z, y + 0.1, y + h + 0.01, 0.06, d + 0.012, 0)
        C.box(x, z, y, y + h, w, d, 0, TAG["wood"])
    for i, mat in enumerate(("int_wall_teal", "int_wall_cream", "int_wall_coral")):
        K.prism(B, key, rect(32.2 - i * 0.13, 41.55 + i * 0.05, 32.24 - i * 0.13, 42.35), y, y + 3.0 - i * 0.25, mat, "wood_ply")
    # the lamp that always burns on an empty stage
    p = (X0 + 1.2, 40.2)
    m.box("metal_black", *p, y, y + 0.05, 0.5, 0.5, 0.3, "b")
    m.tube("metal_black", (p[0], y + 0.05, p[1]), (p[0], y + 1.55, p[1]), 0.016, 6)
    m.tube("int_glow_white", (p[0], y + 1.55, p[1]), (p[0], y + 1.7, p[1]), 0.05, 8, True)
    B.light(p[0], y + 1.75, p[1], key, 5.0, 8.0, (1.0, 0.85, 0.62), (0.1, 0.1), kind=0)
    for x, z in ((X0 - 3.6, 40.0), (X0 + 9.4, 41.8), (X0 - 9.6, 44.2), (X0 + 2.0, 36.3)):
        B.drop(x, z, y, 0, x, key)


# ---------------------------------------------------------------- Blackman: walls, ceiling, lamps

def shell(B):
    key, m = "hall", B.mesh("hall")
    # joints in the wood of the side walls, a rail of oak at the height of a hand
    for sg in (-1, 1):
        for z in np.arange(10.2, 36.6, 2.2):
            x = X0 + sg * (half(z) - 0.15)
            lo = 6.0 if z < 21.4 else float(level(x, z)) + 0.1
            for a, b in ((lo, 13.4),) if z > 21.4 else ((float(level(x, z)) + 0.1, SOFFIT), (row_y(max(0, min(8, int((math.hypot(x - X0, z - ZC) - RF - AA) / STEP + 1)))) + 0.1 if z > 12.2 else Y3 + 0.1, 13.4)):
                m.box(PANEL, x, z, a, b, 0.05, 0.09, 0, "tb")
        for z0, z1 in ((23.4, 35.0), (10.2, 21.4)):
            a, b = (np.array([X0 + sg * (half(z) - 0.17), z]) for z in (z0, z1))
            n = max(1, round((z1 - z0) / 2.4))
            for i in range(n):
                p, q = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
                yy = float(level(*((p + q) / 2)))
                m.beam(PANEL, (p[0], yy + 0.28, p[1]), (q[0], yy + 0.28, q[1]), 0.05, 0.5, "e")
    # rear wall below the balcony: panels of darker wood between the doors
    for a, b in ((-8.65, -5.6), (-3.1, 3.1), (5.6, 8.65)):
        n = max(1, round((b - a) / 1.5))
        for i in range(n):
            u, v = a + (b - a) * i / n + 0.03, a + (b - a) * (i + 1) / n - 0.03
            m.box(PANEL, X0 + (u + v) / 2, ZR + 0.17, Y1 + 0.12, Y1 + 3.2, v - u, 0.05, 0)
    # exit signs over all doors of the hall
    for o in DOORS_REAR:
        B.prop("sign_exit_wall", X0 + o, ZR + 0.18, math.pi, Y1 + 0.05, key)
    for o in (-10.1, -5.9, 5.9, 10.1):
        B.prop("sign_exit_wall", X0 + o, ZR + 0.18, math.pi, Y3 + 0.05, key)
    for sg in (-1, 1):
        for z, y in ((36.15, Y1), (CROSS, Y1), (LAND, Y2)):
            B.prop("sign_exit_wall", X0 + sg * (half(z) - 0.18), z, yaw_of(np.array([-sg, 0.0])), y + 0.05, key)
        for z in (23.6, 26.0, 30.4, 33.6):
            x = X0 + sg * (half(z) - 0.42)
            m.box("metal_black", x, z, 9.02, 9.2, 0.22, 0.22, 0)
            m.box("light_warm", x, z, 9.0, 9.02, 0.18, 0.18, 0, "t")
            B.light(x, 8.95, z, key, 9.0, 8.0, (1.0, 0.86, 0.66), (0.9, 0.5), kind=1, direction=(sg * 0.12, -1, 0))


def ceiling(B):
    """Veneer panels in two halves with dark slots between them, the lighting bridge in one of the slots."""
    key, m = "hall", B.mesh("hall")
    for z0, z1, y0, y1 in ((32.9, 36.5, 10.1, 9.0), (29.3, 32.4, 11.3, 10.4), (22.6, 26.7, 12.5, 11.9)):
        fn = lambda x, z, a=z0, b=z1, u=y0, v=y1: u + (v - u) * (np.asarray(z, float) - a) / (b - a)
        for sg in (-1, 1):
            w = half((z0 + z1) / 2) - 0.55
            for x0, x1 in ((0.45, w * 0.5 - 0.03), (w * 0.5 + 0.03, w)):
                board(B, key, rect(min(sg * x0, sg * x1) + X0, z0, max(sg * x0, sg * x1) + X0, z1), fn, 0.1, "wood_ply", BLACK)
        for i in range(10):                                                # small spots in the slot behind each panel
            x = X0 + (i - 4.5) * 2.1
            y = float(fn(0, z0)) + 0.1
            m.cylinder("metal_black", x, z0 - 0.22, y - 0.12, y + 0.25, 0.08, 10)
            m.disc("light_warm", x, y - 0.115, z0 - 0.22, 0.07, 10, False)
        for sg in (-1, 1):
            m.tube("metal_black", (X0 + sg * 6, y0 + 0.1, z0 + 0.3), (X0 + sg * 6, TOP, z0 + 0.3), 0.012, 4)
            m.tube("metal_black", (X0 + sg * 6, y1 + 0.1, z1 - 0.3), (X0 + sg * 6, TOP, z1 - 0.3), 0.012, 4)
    # over the balcony: dark, with a staggered grid of small lamps
    for j, z in enumerate(np.arange(10.0, 21.5, 1.6)):
        for i in range(9):
            x = X0 + (i - 4 + (0.5 if j % 2 else 0)) * 2.4
            if abs(x - X0) < half(z) - 0.8:
                m.cylinder("metal_black", x, z, TOP - 0.16, TOP, 0.09, 10)
                m.disc("light_warm", x, TOP - 0.155, z, 0.075, 10, False)
    # bridge: slab, trusses below its edges, lamps towards the stage
    K.slab(B, key, BRIDGE, Y3, 0.16, "", "metal_black", "metal_black")
    x0, x1 = X0 - half(28) + 0.2, X0 + half(28) - 0.2
    for z in (27.45, 28.55):
        truss(B, key, (x0, z), (x1, z), Y3 - 0.62)
    for i in range(12):
        x = X0 + (i - 5.5) * 1.55
        spot(B, key, (x, Y3 - 0.95, 28.75), ((X0 - x) * 0.04, -0.42, 1), 0.11, 0.42, hang=Y3 - 0.6)
    for sg in (-1, 1):                                                     # loudspeakers beside the proscenium
        for i in range(4):
            y, z = 9.3 - i * 0.46, 36.3 - 0.05 * i * i
            m.box("plastic_black", X0 + sg * 7.6, z, y - 0.42, y, 0.8, 0.5, 0)
        m.tube("metal_grey", (X0 + sg * 7.6, 9.3, 36.3), (X0 + sg * 7.6, TOP, 36.3), 0.012, 4)


def house_lights(B):
    key = "hall"
    warm = (1.0, 0.91, 0.78)
    for z, y in ((32.6, 9.9), (29.0, 11.0), (22.3, 12.2)):
        for x in (-7.2, -2.4, 2.4, 7.2):
            B.light(X0 + x, y, z, key, 46.0, 17.0, warm, (1.05, 0.55), kind=1)
    for i in range(5):                                                     # below the balcony
        for r in (38.6, 42.4, 46.0):
            p = at(r, math.radians(-12 + 6 * i))
            B.mesh(key).cylinder("metal_white", p[0], p[1], SOFFIT - 0.03, SOFFIT, 0.16, 14)
            B.mesh(key).disc("light_warm", p[0], SOFFIT - 0.028, p[1], 0.14, 14, False)
            B.light(p[0], SOFFIT - 0.08, p[1], key, 5.5, 8.0, warm, (0.3, 0.3))
        p = at(42.0, math.radians(-13 + 6.5 * i))                          # what the light floor throws back to the white ceiling
        B.light(p[0], SOFFIT - 1.5, p[1], key, 4.0, 8.0, (1.0, 0.95, 0.88), (0.3, 0.3), kind=0)
    for z, y in ((11.0, TOP - 0.3), (14.6, TOP - 0.3), (18.4, TOP - 0.3)):
        for x in (-8.0, -2.7, 2.7, 8.0):
            B.light(X0 + x, y, z, key, 22.0, 12.0, warm, (1.0, 0.5), kind=1)
    for x in (-3.6, 0.0, 3.6):                                             # front light from the bridge
        B.light(X0 + x * 1.6, 8.4, 28.9, key, 150.0, 24.0, (1.0, 0.92, 0.8), (0.34, 0.2), kind=1, direction=(-x * 0.03, -0.44, 0.9))


# ---------------------------------------------------------------- Blackman: foyers and side rooms

def door_names(R, y, items):
    """Lettering over the doors from the foyer to the hall; the reader looks south."""
    for t, x, h in items:
        R.B.sign(R.mesh, t, (x, ZR - 0.168), (-1, 0), R.y + y, h, "int_text_dark")


def side_sign(R, t, sg, z, y=2.5, h=0.2, mat="int_text_dark"):
    """Lettering over a side door of the hall, on the corridor side of the slanting wall."""
    d = np.array([sg * (half(z + 0.3) - half(z - 0.3)) / 0.6, 1.0])
    r = -sg * d / np.hypot(*d)
    c = np.array([X0 + sg * half(z), z]) + np.array([-r[1], r[0]]) * 0.166
    R.B.sign(R.mesh, t, c, r, R.y + y, h, mat)


def slat_wall(R, y1, gaps):
    """Wood slats on the foyer side of the rear wall between the doors."""
    x = 9.0
    for a, b in [*gaps, (32.0, 32.0)]:
        if a - x > 0.5:
            K.slats(R.B, R.key, (a, ZR - 0.15), (x, ZR - 0.15), R.y + 0.12, R.y + y1, 0.15, 0.05, 0.05, "wood_oak")
            R.reserve(((a + x) / 2, ZR - 0.3), a - x, 0.34, 0, 2.3)
        x = b


def foyer(R):
    B, m, y = R.B, R.mesh, R.y
    slat_wall(R, 2.45, [(X0 + o - 1.35, X0 + o + 1.35) for o in DOORS_REAR])
    door_names(R, 2.86, [("BLACKMAN AUDITORIUM", X0, 0.36)] + [(t, X0 + o, 0.15) for t, o in zip(("ORCHESTRA RIGHT", "ORCHESTRA RIGHT CENTER", "ORCHESTRA LEFT CENTER", "ORCHESTRA LEFT"), DOORS_REAR)])
    for sg, z in ((-1, CROSS), (1, CROSS), (-1, 36.15), (1, 36.15)):
        side_sign(R, "AUDITORIUM", sg, z)
    # coat check beside the north-west stair, open towards the lift
    K.counter(B, R.key, [(4.3, 3.7), (7.6, 3.7)], y, 0.62, 1.08, PANEL, "marble_light")
    racks(R, [((4.5, 1.0), (7.7, 1.0)), ((4.5, 2.2), (7.7, 2.2))])
    R.reserve((5.95, 3.7), 3.6, 0.75, 0)
    R.reserve((6.5, 2.0), 4.6, 2.8, 0)
    B.sign(m, "COAT CHECK", (5.95, 4.02), (1, 0), y + 0.62, 0.2, "int_text_white")
    for x in (15.0, 20.6, 23.4, 26.0):
        R.put("bench_campus_wood", (x, 0.95), math.pi)
    for x, z in ((14.3, 1.0), (24.7, 1.0), (32.9, 7.9), (16.0, 1.0)):
        R.put("plant_pot", (x, z))
    R.put("kiosk_info", (21.9, 1.0), math.pi)
    F.posters(R, 9)
    F.bins(R, np.array([13.6, 3.2]))
    for x in (12.2, 15.8, 25.2, 28.8):                                     # posts with a rope in front of the doors
        rope(R, (x, 6.9), (x, 5.6))


def rope(R, p, q):
    m, y = R.mesh, R.y
    for a in (p, q):
        m.tube("brass", (a[0], y + 0.02, a[1]), (a[0], y + 0.96, a[1]), 0.022, 8, True)
        m.cylinder("brass", *a, y, y + 0.025, 0.16, 14)
        m.disc("brass", a[0], y + 0.025, a[1], 0.16, 14)
    c = [np.array([p[0] + (q[0] - p[0]) * t, y + 0.86 - 0.8 * t * (1 - t), p[1] + (q[1] - p[1]) * t]) for t in np.linspace(0, 1, 7)]
    for a, b in zip(c, c[1:]):
        m.tube(RED, a, b, 0.02, 6)
    R.B.col.wall(p, q, y, y + 0.95, 0.08, TAG["fabric"])
    R.reserve(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), 0.35, abs(q[1] - p[1]) + 0.3, 0)


GARMENTS = ("int_fabric_burgundy", "fabric_navy", "int_fabric_green", "int_fabric_white", "fabric_red", "int_fabric_charcoal", "int_fabric_mustard", "int_fabric_plum", "fabric_tan", "int_fabric_teal")


def racks(R, lines, seed=3):
    """Clothes rails with garments, between plan points."""
    import random
    rnd, m, y = random.Random(seed + int(R.area)), R.mesh, R.y
    for p, q in lines:
        p, q = np.asarray(p, float), np.asarray(q, float)
        L = float(np.hypot(*(q - p)))
        d, c = (q - p) / L, (p + q) / 2
        yaw = math.atan2(d[1], d[0])
        if not R.put_box(c, L + 0.1, 0.55, yaw, 1.7):
            continue
        n = np.array([-d[1], d[0]])
        for e in (p, q):
            m.tube("chrome", (e[0], y + 0.06, e[1]), (e[0], y + 1.66, e[1]), 0.016, 6)
            m.beam("chrome", (*(e - n * 0.26)[:1], y + 0.05, *(e - n * 0.26)[1:]), (*(e + n * 0.26)[:1], y + 0.05, *(e + n * 0.26)[1:]), 0.03, 0.03)
        m.tube("chrome", (p[0], y + 1.65, p[1]), (q[0], y + 1.65, q[1]), 0.016, 6)
        s = 0.12
        while s < L - 0.1:
            w, h = rnd.uniform(0.40, 0.5), rnd.uniform(0.7, 1.25)
            k = p + d * s
            m.box(rnd.choice(GARMENTS), k[0], k[1], y + 1.6 - h, y + 1.58, 0.055, w, yaw)
            s += rnd.uniform(0.085, 0.16)
        R.B.col.box(c[0], c[1], y, y + 1.66, L, 0.4, yaw, TAG["fabric"])


def tickets(R):
    B, m, y = R.B, R.mesh, R.y
    R.solid_box(PANEL, (4.3, 10.6), 0, 0.98, 0.5, 2.6, 0)
    for z in (10.0, 11.2):
        m.box("plastic_black", 4.32, z, y + 0.98, y + 1.32, 0.04, 0.42, 0)
        screen(m, (4.295, z - 0.18), (4.295, z + 0.18), y + 1.03, y + 1.29)
        R.put("chair_task", (3.6, z), math.pi / 2)
    B.sign(m, "TICKETS", (4.8 + 0.08, 10.6), (0, -1), y + 2.52, 0.2, "int_text_accent")
    R.on_wall("cabinet_file", n=2)
    R.on_wall("printer", n=1)
    R.on_wall("shelf_low", n=1)
    F.posters(R, 2)


def painting(R, e, s, w, h, seed, y=1.55):
    """Framed picture of our own: fields of colour."""
    import random
    rnd, m = random.Random(seed), R.mesh
    cols = rnd.sample(["int_wall_navy", "int_wall_coral", "int_wall_mustard", "int_wall_teal", "int_wall_cream", "int_wall_plum", "int_wall_ice", "drywall_red", "int_wall_petrol", "int_wall_pink", "int_wall_lime"], 5)
    a, b, y0 = e.at(s - w / 2, 0.03), e.at(s + w / 2, 0.03), R.y + y - h / 2
    c = e.at(s, 0.015)
    m.box("wood_dark", c[0], c[1], y0 - 0.04, y0 + h + 0.04, w + 0.08, 0.03, e.yaw)
    lerp = lambda t: a + (b - a) * t
    m.vrect(cols[0], a + e.n * 0.002, b + e.n * 0.002, y0, y0 + h)
    for i in range(4):
        u, v = sorted((rnd.uniform(0.04, 0.96), rnd.uniform(0.04, 0.96)))
        f, g = sorted((rnd.uniform(0.04, 0.96), rnd.uniform(0.04, 0.96)))
        if v - u > 0.12 and g - f > 0.12:
            o = e.n * (0.005 + 0.003 * i)
            m.vrect(cols[1 + i], lerp(u) + o, lerp(v) + o, y0 + h * f, y0 + h * g)


def pictures(R, w=1.5, h=1.1, gap=1.1, walls=None, seed=1):
    k = seed
    for e in walls or R.walls(2.0):
        for a, b in e.free(0.7, 2.3, 0.4):
            n = int((b - a) / (w + gap) + 0.4)
            for i in range(n):
                s = a + (b - a) * (i + 0.5) / n
                k += 1
                ww = min(w * (0.8 + 0.4 * ((k * 7) % 5) / 4), (b - a) - 0.2)
                painting(R, e, s, ww, h * (0.8 + 0.5 * ((k * 3) % 4) / 3), k)
                p = e.at(s, 0.3)
                R.reserve(p, ww, 0.5, e.yaw, 0.2)


def gallery(R):
    """Gallery 360: pictures along the walls, two screens across the room, plinths."""
    B, y = R.B, R.y
    pictures(R, 1.6, 1.15, 1.0, [e for e in R.walls(2.0) if e.kind == "outer" or abs(e.n[1]) > 0.5], 5)
    x = (R.u0 + R.u1) / 2
    for i, z in enumerate((18.0, 22.8)):
        p = (x - 0.2, z)
        if R.put_box(p, 2.4, 0.16, 0, 2.5, 0.4):
            R.mesh.box("drywall_white", *p, y, y + 2.5, 2.4, 0.16, 0, "b")
            B.col.box(*p, y, y + 2.5, 2.4, 0.16, 0, tag_of("drywall_white"))
            for sg in (-1, 1):
                E = type("E", (), dict(at=staticmethod(lambda s, off=0.0, sg=sg, p=p: np.array([p[0] - sg * s, p[1] + sg * (0.08 + off)])), n=np.array([0.0, sg]), yaw=yaw_of(np.array([0.0, sg]))))
                painting(R, E, 0.0, 1.5, 1.2, 40 + 3 * i + sg)
    for p in ((x, 15.6), (x, 20.4), (x, 25.2)):
        R.put("sculpture_plinth", p, 0.3, pad=0.3)
    B.sign(R.mesh, "GALLERY 360", (4.8 + 0.09, 20.4), (0, -1), y + 2.78, 0.2, "int_text_accent")


def dressing(R):
    """Mirrors with bulbs over a counter along the wall to the north and the window, chairs, a rail with costumes."""
    B, m, y = R.B, R.mesh, R.y
    walls = sorted((e for e in R.walls(2.2)), key=lambda e: (e.door, -e.L))
    done = 0
    for e in walls:
        for a, b in e.free(0, 2.0, 0.12):
            if b - a < 1.7 or done >= 2:
                continue
            n = int((b - a) / 1.0)
            L = n * 1.0
            c = e.at((a + b) / 2, 0.25)
            if not R.put_box(c, L, 0.5, e.yaw, 0.78):
                continue
            done += 1
            m.box("int_wood_white", c[0], c[1], y + 0.73, y + 0.78, L, 0.5, e.yaw)
            B.col.box(c[0], c[1], y, y + 0.78, L, 0.5, e.yaw, TAG["wood"])
            for s in (-L / 2 + 0.03, L / 2 - 0.03):
                k = c + e.d * s
                m.box("int_wood_white", k[0], k[1], y, y + 0.73, 0.05, 0.46, e.yaw, "b")
            for i in range(n):
                s = (a + b) / 2 + (i - (n - 1) / 2) * 1.0
                p, q = e.at(s - 0.36, 0.02), e.at(s + 0.36, 0.02)
                k = e.at(s, 0.01)
                m.box("metal_black", k[0], k[1], y + 0.88, y + 1.88, 0.86, 0.02, e.yaw)
                m.vrect("mirror", p + e.n * 0.003, q + e.n * 0.003, y + 0.95, y + 1.81)
                for j in range(5):
                    for sg in (-1, 1):
                        g = e.at(s + sg * 0.395, 0.03)
                        m.box("int_glow_white", g[0], g[1], y + 0.98 + 0.195 * j, y + 1.03 + 0.195 * j, 0.05, 0.04, e.yaw)
                R.put("chair_cafe_black", e.at(s, 0.75), e.yaw + math.pi, pad=-0.05)
            k = e.at((a + b) / 2, 0.5)
            B.light(k[0], y + 1.5, k[1], R.key, 2.6, 5.0, (1.0, 0.85, 0.66), (0.3, 0.3), kind=0)
    c = R.net.centroid
    racks(R, [((c.x - 0.2, c.y + 0.9), (c.x + 1.5, c.y + 0.9))])
    R.on_wall("locker_closed", n=3)
    R.on_wall("armchair_navy", n=1)
    F.posters(R, 1)


def wash(R):
    """Toilet, basin and shower beside a dressing room."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    c = (x0 + 0.47, z1 - 0.47)
    if R.put_box(c, 0.9, 0.9, 0, 2.0):
        m.box("int_tile_teal", *c, y, y + 0.05, 0.9, 0.9, 0, "b")
        for p, w, d in (((c[0] + 0.45, c[1]), 0.02, 0.9), ((c[0] - 0.2, c[1] - 0.45), 0.5, 0.02)):
            m.box("glass_frosted", *p, y + 0.05, y + 2.0, w, d, 0, "b")
            B.col.box(*p, y, y + 2.0, w, d, 0, TAG["glass"])
        m.tube("chrome", (c[0] - 0.4, y + 2.05, c[1]), (c[0] - 0.1, y + 2.05, c[1]), 0.014, 6)
        m.cylinder("chrome", c[0] - 0.1, c[1], y + 2.0, y + 2.04, 0.09, 10)
    R.on_wall("toilet", n=1, far=np.array(c))
    R.on_wall("sink_counter", n=1)


def costumes(R):
    """Sewing tables, dress forms, rails with costumes, shelves with cloth."""
    B, m, y = R.B, R.mesh, R.y
    c = np.array(R.net.centroid.coords[0])
    long_z = R.net.bounds[3] - R.net.bounds[1] > 7
    for z in (c[1] - 2.2, c[1] + 1.6) if long_z else (c[1],):
        p = np.array([c[0] - 0.2, z])
        if R.put_box(p, 1.1, 2.2, 0, 0.9, 0.05):
            m.box("int_wood_white", *p, y + 0.86, y + 0.9, 1.1, 2.2, 0)
            for a in (-0.45, 0.45):
                for b in (-1.0, 1.0):
                    m.box("metal_black", p[0] + a, p[1] + b, y, y + 0.86, 0.06, 0.06, 0, "tb")
            B.col.box(*p, y, y + 0.9, 1.1, 2.2, 0, TAG["wood"])
            for k, (a, b) in enumerate(((0.1, -0.6), (-0.1, 0.5))):          # sewing machine, folded cloth
                if k:
                    for j in range(4):
                        m.box(GARMENTS[(j * 3 + int(z)) % 10], p[0] + a, p[1] + b, y + 0.9 + 0.05 * j, y + 0.945 + 0.05 * j, 0.5, 0.38, 0.1 * j, "b")
                else:
                    m.box("plastic_white", p[0] + a, p[1] + b, y + 0.9, y + 0.98, 0.42, 0.2, 0)
                    m.box("plastic_white", p[0] + a + 0.14, p[1] + b, y + 0.98, y + 1.2, 0.12, 0.16, 0, "b")
                    m.box("plastic_white", p[0] + a - 0.04, p[1] + b, y + 1.12, y + 1.22, 0.36, 0.14, 0)
            R.put("chair_task", (p[0] - 0.85, p[1] - 0.6), math.pi / 2)
    x0, z0, x1, z1 = R.net.bounds
    racks(R, [((x0 + 0.5, z1 - 0.5), (x1 - 0.6, z1 - 0.5)), ((x0 + 2.2, z0 + 0.45), (x1 - 0.6, z0 + 0.45))])
    for i, p in enumerate(((x1 - 0.6, c[1] - 0.9), (x1 - 0.7, c[1] + 0.2), (x0 + 1.0, z1 - 1.5))):
        if R.put_box(p, 0.45, 0.4, 0, 1.6, 0.05):
            mat = ("int_fabric_white", "fabric_red", "int_fabric_burgundy")[i]
            K.turned(B, R.key, p, y + 0.75, [(0.13, 0.0), (0.19, 0.12), (0.13, 0.32), (0.18, 0.52), (0.17, 0.62), (0.06, 0.70), (0.05, 0.78), (0.0, 0.79)], mat, 12)
            m.tube("metal_black", (p[0], y + 0.03, p[1]), (p[0], y + 0.76, p[1]), 0.016, 6)
            m.cylinder("metal_black", *p, y, y + 0.03, 0.2, 12)
            m.disc("metal_black", p[0], y + 0.03, p[1], 0.2, 12)
            B.col.box(*p, y, y + 1.5, 0.34, 0.34, 0, TAG["fabric"])
    R.on_wall("shelf_lab", n=2)
    R.on_wall("mirror_wall", n=1)


def bar_room(R):
    """Counter for the intermission with a back shelf, high tables."""
    B, m, y = R.B, R.mesh, R.y
    e = max((e for e in R.walls(1.0) if e.kind == "outer" and abs(e.n[0]) > 0.9), key=lambda e: e.L)
    on = lambda z, off: e.at((z - e.p[1]) / e.d[1], off)                   # point in front of the outer wall
    ln = [(38.7, 1.4), (38.7, 4.6)]
    K.counter(B, R.key, ln, y, 0.62, 1.1, PANEL, "int_marble_black")
    R.reserve((38.7, 3.0), 0.75, 3.4, 0)
    R.reserve(on(3.0, 0.65), 1.3, 3.6, 0)
    q = on(3.0, 0.21)
    m.box(PANEL, q[0], q[1], y, y + 0.9, 0.38, 3.2, 0, "b")
    m.box("int_marble_black", q[0], q[1], y + 0.9, y + 0.93, 0.42, 3.24, 0)
    B.col.box(q[0], q[1], y, y + 0.93, 0.4, 3.2, 0, TAG["wood"])
    q = on(3.0, 0.02)
    m.box("mirror", q[0], q[1], y + 1.05, y + 2.1, 0.02, 3.1, 0)
    for h in (1.3, 1.7):
        q = on(3.0, 0.17)
        m.box("wood_oak", q[0], q[1], y + h, y + h + 0.03, 0.26, 3.2, 0)
        for i in range(4):
            q = on(1.86 + i * 0.76, 0.17)
            B.prop("bottles_bar_a" if (i + (h > 1.5)) % 2 else "bottles_bar_b", q[0], q[1], e.yaw, y + h + 0.03, R.key)
    B.prop("register_top", 38.7, 2.0, math.pi / 2, y + 1.1, R.key)
    B.sign(m, "INTERMISSION BAR", on(3.0, 0.02), (0, 1), y + 2.36, 0.19, "int_text_dark")
    for p in ((36.5, 1.5), (36.7, 3.8), (36.6, 6.2)):
        R.put("table_high", p, 0.2)
        for a in (0.6, 2.7, 4.8):
            R.put("stool_bar", (p[0] + 0.75 * math.cos(a), p[1] + 0.75 * math.sin(a)), a, pad=-0.05)
    R.on_wall("plant_pot", n=1)


def east_lobby(R):
    B, y = R.B, R.y
    B.sign(R.mesh, "STAGE DOOR", (32.56 + 0.16, 40.4), (0, -1), y + 2.62, 0.18, "int_text_accent")
    m = R.mesh                                                             # desk of the porter: everybody who works here signs in
    K.counter(B, R.key, [(35.9, 42.7), (38.4, 42.7)], y, 0.62, 1.08, PANEL, "int_wood_white")
    R.reserve((37.15, 42.7), 2.7, 0.75, 0)
    R.reserve((37.15, 43.6), 2.7, 1.2, 0)
    B.sign(m, "SIGN IN", (37.15, 42.38), (-1, 0), y + 0.62, 0.2, "int_text_white")
    B.prop("chair_task", 37.0, 43.5, 0.2, y, R.key)
    m.box("plastic_black", 37.7, 42.72, y + 1.10, y + 1.42, 0.5, 0.03, 0, "b")
    screen(m, (37.47, 42.737), (37.93, 42.737), y + 1.12, y + 1.40)
    m.box("paper_white", 36.6, 42.65, y + 1.08, y + 1.095, 0.3, 0.22, 0.1, "b")
    R.on_wall("notice_board", n=1, near=np.array([37.2, 44.3]))
    R.on_wall("vending", n=1)
    R.put("bench_campus_wood", (33.15, 38.4), math.pi / 2)
    for p in ((40.1, 34.6), (40.1, 40.7), (33.2, 43.9)):
        R.put("plant_pot", p)
    F.posters(R, 5)
    F.bins(R, np.array([39.5, 35.0]))
    R.on_wall("water_fountain", n=1)


def backstage(R):
    """Passage behind the stage: cases on wheels, lockers, the call board, lettering."""
    B, m, y = R.B, R.mesh, R.y
    lv = R.fl.level
    if lv == 1:
        B.sign(m, "STAGE", (28.95, ZB + 0.16), (1, 0), y + 2.5, 0.18, "int_text_accent")
        B.sign(m, "QUIET DURING THE SHOW", (20.5, ZB + 0.16), (1, 0), y + 1.75, 0.2, "int_text_dark")
        R.on_wall("notice_board", n=1, near=np.array([26.4, ZB]))
    e = max((e for e in R.walls(4.0) if e.kind == "outer"), key=lambda e: e.L)
    for i, (t, w, h, mat) in enumerate(((0.16, 1.2, 0.95, "plastic_black"), (0.22, 0.8, 1.25, "int_wall_navy"), (0.55, 1.2, 0.75, "plastic_black"), (0.61, 1.0, 1.1, "int_wall_red"), (0.86, 1.2, 0.95, "plastic_black"))):
        p = e.at(e.L * (t + 0.04 * (lv - 1)), 0.29)
        if R.put_box(p, w, 0.5, e.yaw, h):
            m.box(mat, p[0], p[1], y + 0.1, y + h, w, 0.5, e.yaw)
            for sg in (-1, 1):
                k = p + e.d * sg * (w / 2 - 0.03)
                m.box("metal_brushed", k[0], k[1], y + 0.095, y + h + 0.008, 0.05, 0.512, e.yaw)
                for o in (-0.18, 0.18):
                    q = p + e.d * sg * (w / 2 - 0.1) + e.n * o
                    m.tube("rubber_black", (q[0] - e.d[0] * 0.02, y + 0.05, q[1] - e.d[1] * 0.02), (q[0] + e.d[0] * 0.02, y + 0.05, q[1] + e.d[1] * 0.02), 0.05, 8, True)
            m.box("metal_brushed", *p, y + h * 0.62, y + h * 0.62 + 0.03, w + 0.006, 0.508, e.yaw)
            B.col.box(p[0], p[1], y, y + h, w, 0.5, e.yaw, TAG["wood"])
            R.clear(p + e.n * 1.2, w + 0.3, 1.88, e.yaw)                   # nothing opposite: the passage stays 1.8 m wide
    R.on_wall("locker_closed", [w for w in R.walls() if w.n[1] > 0.5], n=8)
    R.on_wall("extinguisher", n=2)
    F.posters(R, 6)
    F.bins(R, np.array([17.0, 47.0]))


def lounge2(R):
    c = np.array(R.net.centroid.coords[0])
    F.sofa_group(R, c + (0, -2.2), math.pi, "grey")
    F.sofa_group(R, c + (0, 2.6), 0.0, "navy")
    R.on_wall("shelf_low", n=1)
    R.on_wall("plant_pot", n=2)
    pictures(R, 1.3, 0.9, 1.2, [e for e in R.walls(2.0) if e.kind == "outer"], 60 + R.fl.level)


def foyer2(R):
    """The doors in the middle lead to rooms below the last rows; the ways to the balcony run through both side corridors."""
    slat_wall(R, 2.45, [(X0 + x - 0.85, X0 + x + 0.85) for x in (-8.1, 0.0, 8.1)])
    door_names(R, 2.86, [("BALCONY RIGHT \u2192", X0 - 4.3, 0.26), ("\u2190 BALCONY LEFT", X0 + 4.3, 0.26), ("RESTROOM", X0 - 8.1, 0.17), ("RESTROOM", X0 + 8.1, 0.17), ("LIGHTING STORE", X0, 0.13)])
    for sg, t in ((-1, "BALCONY RIGHT"), (1, "BALCONY LEFT")):
        side_sign(R, t, sg, LAND)
    for x in (16.0, 20.4, 24.0):
        R.put("bench_campus_wood", (x, 0.95), math.pi)
    for x, z in ((14.5, 1.0), (22.2, 1.0), (26.2, 1.0), (32.9, 7.9)):
        R.put("plant_pot", (x, z))
    F.sofa_group(R, np.array([6.4, 1.4]), math.pi, "teal")
    F.posters(R, 8)
    F.bins(R, np.array([13.6, 3.2]))


def foyer3(R):
    for x in (16.0, 20.4, 24.0):
        R.put("bench_campus_wood", (x, 0.95), math.pi)
    for x, z in ((14.5, 1.0), (22.2, 1.0), (26.2, 1.0), (32.9, 7.9)):
        R.put("plant_pot", (x, z))
    for o, t in ((-10.1, "BALCONY RIGHT"), (-5.9, "BALCONY RIGHT CENTER"), (5.9, "BALCONY LEFT CENTER"), (10.1, "BALCONY LEFT")):
        R.B.sign(R.mesh, t, (X0 + o, ZR - 0.168), (-1, 0), R.y + 2.66, 0.17, "int_text_dark")
    for sg in (-1, 1):
        side_sign(R, "LIGHTING BRIDGE", sg, 28.0, h=0.17)
    F.sofa_group(R, np.array([6.4, 1.4]), math.pi, "teal")
    F.posters(R, 8)
    F.bins(R, np.array([13.6, 3.2]))


def risers(R, z0, z1, n=3, d=1.0, h=0.2):
    """Low platforms for a choir along the west wall."""
    B, x0 = R.B, R.net.bounds[0]
    for i in range(n):
        g = rect(x0, z0, x0 + d * (n - i), z1)
        K.prism(B, R.key, g, R.y + h * i, R.y + h * (i + 1), PANEL, "carpet_grey")
    R.take_poly(rect(x0, z0, x0 + d * n, z1), min(h * n, 0.41), 0.9)             # low enough to count as ground that one can walk on


def choir(R):
    """Three steps for the singers, the piano and a stand for the conductor, mirrors."""
    x0, z0, x1, z1 = R.net.bounds
    risers(R, z0 + 2.2, z1 - 1.6)
    for i in range(3):
        for z in np.arange(z0 + 2.7, z1 - 1.8, 0.62):
            R.B.prop("chair_cafe_black", x0 + 0.4 + i, z, math.pi / 2, R.y + 0.2 * (3 - i), R.key)
    c = (z0 + z1) / 2
    if R.put("piano", (x1 - 0.95, c + 1.2), 0.0):
        R.put("piano_bench", (x1 - 0.95, c + 2.25), 0.0, check=False)
    R.put("podium", (x1 - 1.0, c - 0.9), -math.pi / 2)
    R.on_wall("shelf_low", n=2)
    R.on_wall("whiteboard_wall", n=1)
    F.posters(R, 2)


def kit(R, c):
    """Drum kit on a rug; its player looks north."""
    B, m, y = R.B, R.mesh, R.y
    if not R.put_box(c, 1.8, 1.7, 0, 1.2, 0.05):
        return
    F.rug(R, c, 0.0)
    for dx, dz, r, h0, h1, mat in ((0, 0.25, 0.28, 0.0, 0.5, RED), (-0.42, 0.1, 0.17, 0.62, 0.82, RED), (0.42, 0.1, 0.17, 0.62, 0.82, RED), (0.72, -0.35, 0.21, 0.25, 0.62, RED), (-0.62, -0.42, 0.18, 0.5, 0.64, "chrome")):
        m.cylinder(mat, c[0] + dx, c[1] - dz, y + h0, y + h1, r, 14)
        m.disc("plastic_white", c[0] + dx, y + h1, c[1] - dz, r, 14)
        if h0 > 0.4:                                                       # stand below the drums that hang in the air
            m.disc(mat, c[0] + dx, y + h0, c[1] - dz, r, 14, False)
            m.tube("chrome", (c[0] + dx, y, c[1] - dz), (c[0] + dx, y + h0, c[1] - dz), 0.014, 5)
        elif h0:
            for k in range(3):
                a = 2.1 * k
                m.tube("chrome", (c[0] + dx + r * math.cos(a), y, c[1] - dz + r * math.sin(a)), (c[0] + dx + r * math.cos(a), y + h1, c[1] - dz + r * math.sin(a)), 0.01, 4)
            m.disc(mat, c[0] + dx, y + h0, c[1] - dz, r, 14, False)
    for dx, dz, h in ((-0.85, 0.35, 1.05), (0.9, 0.4, 1.15), (-0.95, -0.1, 0.9)):
        m.tube("chrome", (c[0] + dx, y, c[1] - dz), (c[0] + dx, y + h, c[1] - dz), 0.012, 5)
        m.cylinder("brass", c[0] + dx, c[1] - dz, y + h, y + h + 0.012, 0.22, 14)
        m.disc("brass", c[0] + dx, y + h + 0.012, c[1] - dz, 0.22, 14)
        m.disc("brass", c[0] + dx, y + h, c[1] - dz, 0.22, 14, False)
    B.col.box(c[0], c[1] + 0.05, y, y + 0.8, 1.5, 1.0, 0, TAG["wood"])
    R.put("stool_lab", (c[0], c[1] + 0.7), 0, check=False)


def timpani(R, c, r=0.34):
    """Kettle drum on three legs."""
    B, m, y = R.B, R.mesh, R.y
    if not R.put_box(c, 2 * r, 2 * r, 0, 0.9):
        return False
    K.turned(B, R.key, c, y, [(0.05, 0.30), (r * 0.6, 0.36), (r * 0.92, 0.55), (r, 0.80), (r + 0.02, 0.80), (r + 0.02, 0.84)], "brass", 16)
    m.disc("plastic_white", c[0], y + 0.84, c[1], r + 0.02, 16)
    for k in range(3):
        a = 2.1 * k
        m.tube("metal_black", (c[0] + 0.3 * math.cos(a), y, c[1] + 0.3 * math.sin(a)), (c[0] + 0.12 * math.cos(a), y + 0.36, c[1] + 0.12 * math.sin(a)), 0.014, 5)
    B.col.box(*c, y, y + 0.84, 2 * r, 2 * r, 0, TAG["metal"])
    return True


def drums(R):
    """Drum kit, kettle drums, mallet instruments, felt on the walls."""
    B, m, y = R.B, R.mesh, R.y
    c = np.array(R.net.centroid.coords[0])
    kit(R, c)
    for e, a, b in sorted(R.spots(1.5, 0, 1.2, 0.2), key=lambda t: t[1] - t[2])[:2]:
        q = e.at((a + b) / 2, 0.42)
        if R.put_box(q, 1.5, 0.6, e.yaw, 0.95):
            for i in range(16):
                k = q + e.d * (-0.68 + i * 0.09)
                m.box("wood_dark", k[0], k[1], y + 0.88, y + 0.91, 0.06, 0.46 - i * 0.012, e.yaw)
            for o in (-0.13, 0.13):
                k = q + e.n * o
                m.box("metal_black", k[0], k[1], y + 0.84, y + 0.88, 1.46, 0.03, e.yaw)
            for s in (-0.68, 0.68):
                k = q + e.d * s
                m.box("metal_black", k[0], k[1], y, y + 0.87, 0.04, 0.4, e.yaw, "b")
            B.col.box(q[0], q[1], y, y + 0.9, 1.5, 0.5, e.yaw, TAG["wood"])
    n = 0
    for e, a, b in R.spots(0.9, 0, 1.0, 0.1)[::-1]:
        for t in np.arange(a + 0.45, b - 0.4, 0.85):
            n += n < 2 and timpani(R, e.at(t, 0.5))
    for e, a, b in sorted(R.spots(1.4, 1.0, 2.2, 0.3), key=lambda t: t[1] - t[2])[:3]:
        n = int((b - a) / 0.95)
        for i in range(n):
            k = e.at((a + b) / 2 + (i - (n - 1) / 2) * 0.95, 0.03)
            m.box(("int_fabric_charcoal", "int_fabric_burgundy")[i % 2], k[0], k[1], y + 1.05, y + 2.25, 0.9, 0.06, e.yaw)
    R.on_wall("chair_cafe_black", n=2)


def band(R):
    """Chairs in three arcs around the conductor, drum kit and kettle drums at the back, piano."""
    x0, z0, x1, z1 = R.net.bounds
    c = np.array([x1 - 1.2, (z0 + z1) / 2])
    R.put("podium", c, -math.pi / 2)
    kit(R, np.array([x0 + 1.25, z1 - 1.2]))
    for i in range(3):
        timpani(R, np.array([x0 + 2.75 + 0.85 * i, z1 - 0.5]), 0.30 + 0.03 * i)
    if R.put("piano", (x0 + 0.85, z0 + 1.95), math.pi):
        R.put("piano_bench", (x0 + 0.85, z0 + 0.9), math.pi, check=False)
    for r, a, n in ((1.9, 62, 6), (3.0, 66, 9), (4.0, 62, 10)):
        for i in range(n):
            t = math.radians(-a + 2 * a * i / (n - 1))
            p = c + np.array([-math.cos(t), math.sin(t)]) * r
            R.put("chair_cafe_black", p, yaw_of((c - p) / r), pad=-0.04)
    R.on_wall("shelf_books", n=2)
    R.on_wall("whiteboard_wall", n=1)
    F.posters(R, 2)


def flats(R):
    """Painted flats that lean against the outer wall."""
    B, m, y, i = R.B, R.mesh, R.y, 0
    for e in sorted((e for e in R.walls(2.0) if e.kind == "outer"), key=lambda e: -e.L):
        for a, b in e.free(0, 2.6, 0.3):
            for s in np.arange(a + 0.65, min(b - 0.6, a + 7.5), 1.4):
                p = e.at(s, 0.26)
                if i > 5 or not R.put_box(p, 1.22, 0.4, e.yaw, 2.6):
                    continue
                mat = ("wood_ply", "int_wall_teal", "int_wall_cream", "int_wall_coral", "wood_ply", "int_wall_navy")[i]
                lo = [e.at(s - o, 0.42) for o in (-0.6, 0.6)]
                hi = [e.at(s - o, 0.10) for o in (-0.6, 0.6)]
                P = lambda q, h, k=0.0: np.array([q[0] - e.n[0] * k, y + h, q[1] - e.n[1] * k])
                f = [P(lo[0], 0), P(lo[1], 0), P(hi[1], 2.45), P(hi[0], 2.45)]
                k = [P(lo[0], 0, 0.05), P(lo[1], 0, 0.05), P(hi[1], 2.45, 0.05), P(hi[0], 2.45, 0.05)]
                uv = ((0, 2.45), (1.2, 2.45), (1.2, 0), (0, 0))
                m.facing(mat, *f, (e.n[0], 0.13, e.n[1]), uv)
                m.facing("wood_ply", *k, (-e.n[0], -0.13, -e.n[1]), uv)
                m.facing("wood_ply", f[3], f[2], k[2], k[3], (0, 1, 0), ((0, 0.05), (1.2, 0.05), (1.2, 0), (0, 0)))
                for u, v, sg in ((0, 3, 1), (1, 2, -1)):
                    m.facing("wood_ply", f[u], k[u], k[v], f[v], (e.d[0] * sg, 0, e.d[1] * sg), ((0, 2.45), (0.05, 2.45), (0.05, 0), (0, 0)))
                B.col.box(p[0], p[1], y, y + 2.45, 1.2, 0.36, e.yaw, TAG["wood"])
                i += 1


def backdrop(R, p, w=2.4, h=2.7):
    """Painted scene on a frame with two braces: hills and a low sun, our own picture. Its front looks north."""
    B, m, y = R.B, R.mesh, R.y
    if not R.put_box(p, w, 1.1, 0, h):
        return
    x, z = p[0], p[1] - 0.45
    m.box("wood_ply", x, z, y, y + h, w, 0.05, 0, "b")
    B.col.box(x, z, y, y + h, w, 0.08, 0, TAG["wood"])
    X = lambda t: x + w / 2 - 0.05 - (w - 0.1) * t                         # t runs from left to right for somebody who looks at it
    m.vrect("int_wall_ice", (X(0), z - 0.028), (X(1), z - 0.028), y + 0.06, y + h - 0.06)
    n = 20
    a = np.linspace(0, 2 * math.pi, n + 1)
    fan = lambda c, q, mat, o: m.tris(mat, np.array([(X(c[0]), y + c[1], z - o)] + [(X(u), y + v, z - o) for u, v in q]), np.tile([0.0, 0.0, -1.0], (len(q) + 1, 1)), np.array([c] + list(q)),
                                      m._wind(np.array([(X(c[0]), y + c[1], z - o)] + [(X(u), y + v, z - o) for u, v in q]), np.tile([0.0, 0.0, -1.0], (len(q) + 1, 1)), np.array([(0, i, i + 1) for i in range(1, len(q))])))
    fan((0.68, 1.75), [(0.68 + 0.12 * math.cos(t), 1.75 + 0.28 * math.sin(t)) for t in a], "int_wall_mustard", 0.031)
    for mat, o, base, f in (("int_wall_petrol", 0.034, 0.06, lambda t: 1.35 + 0.35 * math.sin(3.6 * t + 0.4)), ("int_wall_green", 0.037, 0.06, lambda t: 0.95 + 0.25 * math.sin(4.4 * t + 2.2)), ("int_wall_teal", 0.040, 0.06, lambda t: 0.55 + 0.12 * math.sin(6.0 * t))):
        t = np.linspace(0, 1, 15)
        for u, v in zip(t, t[1:]):
            m.facing(mat, (X(u), y + base, z - o), (X(v), y + base, z - o), (X(v), y + f(v), z - o), (X(u), y + f(u), z - o), (0, 0, -1), ((u, 1), (v, 1), (v, 0), (u, 0)))
    for o in (-w * 0.3, w * 0.3):                                          # braces with weights
        m.beam("wood_oak", (x + o, y + 1.9, z + 0.03), (x + o, y + 0.04, z + 0.95), 0.05, 0.05)
        m.beam("wood_oak", (x + o, y + 0.03, z + 0.03), (x + o, y + 0.03, z + 0.98), 0.05, 0.05)
        m.box("metal_black", x + o, z + 0.85, y + 0.055, y + 0.16, 0.24, 0.2, 0)
        B.col.box(x + o, z + 0.5, y, y + 1.0, 0.06, 0.95, 0, TAG["wood"])


def workshop(R):
    """Workbenches and shelves; what else stands here depends on the trade."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    c = np.array(R.net.centroid.coords[0])
    scene, sound = "Scene" in R.s.name, "Sound" in R.s.name
    if scene:
        flats(R)
        backdrop(R, (c[0] - 0.3, c[1] + 0.1))
        k = (c[0] - 0.4, c[1] + 2.2)                                       # platforms in a pile
        if R.put_box(k, 2.4, 1.2, 0, 0.9):
            for i in range(4):
                m.box("wood_ply", k[0] + 0.02 * (-1) ** i, k[1] + 0.03 * (i % 3), y + 0.21 * i, y + 0.21 * i + 0.2, 2.4, 1.2, 0, "b" if i == 0 else "")
            B.col.box(*k, y, y + 0.83, 2.4, 1.2, 0, TAG["wood"])
        k = (c[0] + 0.2, c[1] - 1.75)                                      # table saw
        if R.put_box(k, 1.2, 0.8, 0, 1.1):
            m.box("metal_grey", *k, y, y + 0.82, 0.62, 0.6, 0, "b")
            m.box("metal_brushed", *k, y + 0.82, y + 0.86, 1.2, 0.76, 0)
            m.box("metal_black", k[0] - 0.1, k[1], y + 0.86, y + 0.98, 0.012, 0.3, 0, "b")
            m.box("metal_red", k[0] - 0.1, k[1] + 0.02, y + 0.98, y + 1.03, 0.07, 0.38, 0)
            m.box("metal_black", k[0] + 0.34, k[1], y + 0.86, y + 0.92, 0.05, 0.76, 0, "b")
            B.col.box(*k, y, y + 0.88, 1.2, 0.76, 0, TAG["metal"])
        for i in range(7):                                                 # cans of paint
            p = (x0 + 0.5 + (i % 3) * 0.34, z1 - 0.45 - (i // 3) * 0.34)
            if R.put_box(p, 0.3, 0.3, 0, 0.35):
                m.cylinder("metal_white", *p, y, y + 0.32, 0.14, 12)
                m.disc(("int_wall_red", "int_wall_blue", "int_wall_mustard", "int_wall_green")[i % 4], p[0], y + 0.32, p[1], 0.14, 12)
                B.col.box(*p, y, y + 0.32, 0.24, 0.24, 0, TAG["metal"])
    for z in (z0 + 1.5, z1 - 1.5) if scene else np.linspace(z0 + 2.2, z1 - 2.4, max(2, int((z1 - z0) / 4))):
        R.put("workbench", (c[0] - 0.1, z), 0.0 if scene else math.pi / 2)
    if sound:                                                              # loudspeakers along the outer wall, reels of cable
        for e in sorted((e for e in R.walls(2.0) if e.kind == "outer"), key=lambda e: -e.L)[:1]:
            for i in range(5):
                h, p = (1.15, 0.95, 1.15, 1.5, 0.6)[i], e.at(e.L * 0.22 + 0.85 * i, 0.32)
                if R.put_box(p, 0.62, 0.5, e.yaw, h):
                    m.box("plastic_black", p[0], p[1], y, y + h, 0.6, 0.48, e.yaw, "b")
                    f = p + e.n * 0.242
                    for v, r in ((0.3, 0.2), (h - 0.22, 0.12)) if h > 0.8 else ((0.3, 0.2),):
                        m.tube("metal_grey", (f[0], y + v, f[1]), (f[0] + e.n[0] * 0.012, y + v, f[1] + e.n[1] * 0.012), r, 14, True)
                        m.tube("metal_black", (f[0], y + v, f[1]), (f[0] + e.n[0] * 0.018, y + v, f[1] + e.n[1] * 0.018), r * 0.8, 14, True)
                    B.col.box(p[0], p[1], y, y + h, 0.6, 0.48, e.yaw, TAG["wood"])
        for i, p in enumerate(((x0 + 0.6, z0 + 0.5), (x0 + 1.3, z0 + 0.5), (x0 + 0.95, z0 + 1.15))):
            if R.put_box(p, 0.6, 0.4, 0, 0.6):
                q = lambda o: (p[0], y + 0.28, p[1] + o)
                m.tube(("metal_red", "int_wall_blue", "metal_grey")[i], q(-0.17), q(-0.14), 0.28, 16, True)
                m.tube(("metal_red", "int_wall_blue", "metal_grey")[i], q(0.14), q(0.17), 0.28, 16, True)
                m.tube("rubber_black", q(-0.14), q(0.14), 0.2, 14)
                B.col.box(*p, y, y + 0.56, 0.5, 0.36, 0, TAG["metal"])
        R.on_wall("server_rack", n=1)
    if not (scene or sound):
        R.on_wall("printer_3d", n=2)
        R.on_wall("lab_equipment", n=2)
    R.on_wall("shelf_lab", n=3)
    R.on_wall("carton_stack_a", n=1)
    R.on_wall("extinguisher", n=1)


def control(R):
    """Desk with the lighting console along the window, screens, racks."""
    B, m, y = R.B, R.mesh, R.y
    e = max(R.walls(2.0), key=lambda e: (sum(h[1] - h[0] for h in e.holes if h[4] == "glass"), e.L * (not e.door)))
    L = min(e.L - 0.8, 6.2)
    c = e.at(e.L / 2, 0.4)
    if R.put_box(c, L, 0.76, e.yaw, 0.76):
        m.box("plastic_black", c[0], c[1], y + 0.71, y + 0.75, L, 0.76, e.yaw)
        B.col.box(c[0], c[1], y, y + 0.75, L, 0.76, e.yaw, TAG["wood"])
        for s in (-L / 2 + 0.05, 0, L / 2 - 0.05):
            k = c + e.d * s
            m.box("metal_black", k[0], k[1], y, y + 0.71, 0.05, 0.7, e.yaw, "b")
        for j, s in enumerate(np.arange(-L / 2 + 0.8, L / 2 - 0.5, 1.45)):
            k = c + e.d * s
            m.box("int_wall_charcoal", k[0], k[1], y + 0.75, y + 0.82, 1.05, 0.5, e.yaw, "b")
            for i in range(9):
                g = k + e.d * (-0.42 + i * 0.105)
                m.box("metal_grey", g[0], g[1], y + 0.82, y + 0.832, 0.02, 0.34, e.yaw, "b")
                m.box(("led_red", "led_blue", "int_glow_amber", "int_glow_green")[(i + j) % 4], g[0] - e.n[0] * 0.2, g[1] - e.n[1] * 0.2, y + 0.82, y + 0.834, 0.04, 0.025, e.yaw, "b")
            g = k + e.d * 0.72
            m.box("plastic_black", g[0], g[1], y + 0.78, y + 1.1, 0.46, 0.03, e.yaw)
            f = g + e.n * 0.017
            screen(m, f - e.d * 0.21, f + e.d * 0.21, y + 0.8, y + 1.08)
            R.put("chair_task", e.at(e.L / 2 + s, 1.15), e.yaw + math.pi, pad=-0.05)
    R.on_wall("server_rack", n=2)
    R.on_wall("shelf_lab", n=1)
    B.light(c[0], y + 1.7, c[1], R.key, 1.4, 4.5, (0.6, 0.75, 1.0), (0.3, 0.3), kind=0)


def black_box(R):
    """Small stage for rehearsals: black curtains, pipes with lamps, two rows of chairs, a low platform."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    drape(B, R.key, (x1 - 0.25, z0 + 0.4), (x1 - 0.25, z1 - 0.4), y + 0.03, y + 3.2, CLOTH, 0.3, 0.12, 4)
    g = rect(x0 + 1.4, z1 - 4.4, x1 - 0.6, z1 - 1.4)
    K.prism(B, R.key, g, y, y + 0.3, PANEL, "wood_dark")
    R.take_poly(g, 0.3, 0.9)
    for z in (z1 - 5.2, z1 - 2.0, z0 + 4.0):
        m.tube("metal_grey", (x0 + 0.1, y + 3.1, z), (x1 - 0.1, y + 3.1, z), 0.024, 6)
        for i in range(4):
            spot(B, R.key, (x0 + 0.9 + i * 1.2, y + 2.86, z), (0.1, -1, 0.5 if z < z1 - 3 else -0.4), 0.08, 0.26, hang=y + 3.1)
    for j in range(3):
        for i in range(5):
            R.put("chair_cafe_black", (x0 + 1.7 + i * 0.62, z0 + 3.2 + j * 1.0), math.pi, pad=-0.03)
    R.on_wall("carton_stack_b", n=1)


# ---------------------------------------------------------------- Raytheon Amphitheater

# plan axes: x from the curved window front (west) to the Egan center (east), z from the outside door (north) to the south
CURVE = [(11.9, 2.7), (8.5, 3.1), (5.7, 4.1), (3.5, 6.1), (1.8, 8.5), (0.7, 11.3), (0.4, 14.3), (0.7, 17.3), (1.7, 20.1), (3.4, 22.5), (5.7, 24.5), (8.3, 25.9), (11.7, 26.7)]
INNER, MIDDLE = 13.4, 14.6                         # wall between hall and lobby, axis of the hall
CHERRY, INSET = "wood_panel_walnut", "wood_panel_oak"
PALETTE_R = dict(floor_lobby="vct_beige", floor_hall="vct_beige", floor_class="vct_beige", floor_studio="vct_beige", ceil_open="acoustic_tile", ceil_lobby="drywall_white", door="door_wood", door_class="door_wood",
                 frame="metal_grey", rail="rails", light=(1.0, 0.95, 0.87))


def raytheon(plan):
    B = Builder(plan, PALETTE_R)
    B.section(1), B.section(2, draw=80.0)
    ray_service(Draw(B, 1))
    ray_hall(Draw(B, 2))
    return B


def ray_service(D):
    """Level 1: entrance from the lane, laboratories and workshops along the curve, kitchen and store for the hall above."""
    fl = D.fl
    lamps = dict(kind="panel", step=3.2, k=5.4)
    D.open_floor("lobby", "Amphitheater Lobby", ceil_h=3.4, light=lamps)
    D.area((11.0, 2.5, INNER, 29.5), "corridor", "Laboratory Corridor", ceil_h=2.9)
    D.area((INNER, -1, 21, 8.4), "lobby", "North Entrance", ceil_h=3.4, light=lamps)
    D.area((11.0, -1, INNER, 8.4), "lobby", "North Entrance", ceil_h=3.4, light=lamps)
    k = dict(ceil="acoustic_tile", ceil_h=3.1, floor="vct_beige", light=dict(kind="panel", step=2.9, k=5.4))
    D.room(rect(-1, 2, 11.0, 8.5), "kitchen", "Event Kitchen", 110, door=[(11.0, 6.4)], ceil_h=3.0)
    D.room(rect(-1, 8.5, 11.0, 14.3), "studio", "Materials Laboratory", 112, door=[(11.0, 9.6), (11.0, 13.2)], furnish=F.lab, **k)
    D.room(rect(-1, 14.3, 11.0, 20.1), "studio", "Imaging Laboratory", 114, door=[(11.0, 15.4), (11.0, 19.0)], furnish=F.lab, **k)
    D.room(rect(-1, 20.1, 11.0, 28), "studio", "Instrument Workshop", 116, door=[(11.0, 21.4), (11.0, 25.0)], furnish=workshop, **k)
    D.room((INNER, 20.9, 17.0, 25.4), "restroom", "All-Gender Restroom", 118, door="n.5")
    D.room((INNER, 25.4, 17.0, 29.5), "mech", "Mechanical Room", 119, door="w.4")
    D.room((11.0, 26.6, INNER, 29.5), "storage", "Chair Store", 117, door="n.5")
    D.entries(depth=0)
    D.set((INNER, 8.4, 21, 20.9), ray_lobby)


def ray_hall(D):
    """Level 2: the curved hall, the lobby at the way from the Egan center, pantry, restrooms, projection room."""
    fl = D.fl
    lamps = dict(kind="panel", step=3.2, k=5.4)
    D.open_floor("lobby", "Amphitheater Lobby", ceil_h=3.3, light=lamps, floor="carpet_grey")
    hall = D.room(rect(-1, 2.6, INNER, 26.75), "auditorium", "Raytheon Amphitheater", 240, floor="carpet_grey", wall="drywall_white", ceil="acoustic_tile", ceil_h=4.5, light=False, loot=0.8, furnish=ray_room, wall_t=0.2)
    lobby = lambda z: fl.door(hall, None, (INNER, z), w=2.0, leaf="door_wood")
    lobby(9.7), lobby(19.5)
    pantry = D.room([(11.0, -1), (17.0, -1), (17.0, 8.4), (INNER, 8.4), (INNER, 2.6), (11.0, 2.6)], "servery", "Catering Pantry", 241, door=[(15.2, 8.4)], ceil_h=2.9)
    fl.door(pantry, hall, (INNER, 5.6), w=1.0, leaf="door_wood")
    D.room((INNER, 20.9, 17.0, 25.0), "restroom", "All-Gender Restroom", 243, door="n.5")
    av = D.room([(INNER, 25.0), (17.0, 25.0), (17.0, 29.5), (11.0, 29.5), (11.0, 26.75), (INNER, 26.75)], "studio", "Projection and Chair Store", 245, ceil_h=2.9, furnish=control, floor="carpet_grey")
    fl.door(av, hall, (INNER, 25.9), w=1.0, leaf="door_wood")
    D.set((INNER, 8.4, 21, 20.9), ray_lobby)
    stripes = [rect(x, 2.6, x + 0.04, 26.8) for x in np.arange(0.5, INNER - 0.2, 0.45)]
    D.inlay(shapely.union_all(stripes), "int_carpet_charcoal")


def ray_lobby(R):
    B, m, y = R.B, R.mesh, R.y
    if R.fl.level == 2:
        K.slats(B, R.key, (INNER + 0.1, 17.9), (INNER + 0.1, 11.3), y + 0.12, y + 2.3, 0.15, 0.05, 0.05, CHERRY)
        R.reserve((INNER + 0.25, 14.6), 0.34, 6.6, 0, 2.3)
        B.sign(m, "RAYTHEON AMPHITHEATER", (INNER + 0.115, 14.6), (0, -1), y + 2.72, 0.24, "int_text_dark")
        B.sign(m, "240", (INNER + 0.115, 14.6), (0, -1), y + 2.44, 0.14, "int_text_dark")
        for z in (12.4, 16.8):
            R.put("bench_campus_wood", (INNER + 0.78, z), math.pi / 2)
        x = 19.84                                                          # sideboard with coffee urns and cups
        K.counter(B, R.key, [(x, 10.4), (x, 13.6)], y, 0.56, 0.92, CHERRY, "marble_light")
        R.reserve((x, 12.0), 0.7, 3.4, 0)
        for z in (10.8, 11.3):
            m.cylinder("chrome", x, z, y + 0.92, y + 1.3, 0.12, 14)
            m.disc("metal_black", x, y + 1.3, z, 0.12, 14)
        for i in range(10):
            m.cylinder("plastic_white", x - 0.07 + 0.14 * (i // 5), 12.2 + 0.11 * (i % 5), y + 0.92, y + 1.01, 0.04, 8)
        F.rug(R, np.array([16.7, 12.2]), math.pi / 2)
        F.sofa_group(R, np.array([17.6, 12.2]), -math.pi / 2, "grey")
        for p in ((16.3, 15.6), (15.9, 17.6)):
            R.put("table_high", p, 0.3)
    else:
        F.sofa_group(R, np.array([15.6, 12.4]), -math.pi / 2, "grey")
        F.rug(R, np.array([14.7, 12.4]), math.pi / 2)
        R.put("kiosk_info", (17.2, 19.9), 0)
        R.on_wall("notice_board", n=2)
        R.on_wall("vending", n=2)
    for p in ((19.7, 17.7), (14.0, 9.0)):
        R.put("plant_pot", p)
    F.posters(R, 4)
    F.bins(R, np.array([17.0, 20.0]))


def ray_room(R):
    """Room 240: piers of cherry wood with paper lamps between the windows, soffits in rings, black curtains and the screen on the straight side."""
    B, key, m, C, y = R.B, R.key, R.mesh, R.B.col, R.y
    c = np.array([12.35, 14.7])
    edge, area = LineString(CURVE), R.net
    strip = lambda a, b: area.intersection(edge.buffer(b, join_style="mitre").difference(edge.buffer(a, join_style="mitre")) if a else edge.buffer(b, join_style="mitre"))
    soffit, top = y + 3.62, R.s.top
    # ring along the windows with a coffer in front of each of them, a deeper beam at its inner edge
    ring_ = strip(0, 2.3)
    holes = []
    for a, b in zip(CURVE, CURVE[1:]):
        a, b = np.array(a), np.array(b)
        d = (b - a) / np.hypot(*(b - a))
        n = np.array([-d[1], d[0]])
        n = n if n @ (c - (a + b) / 2) > 0 else -n
        w = np.hypot(*(b - a)) / 2 - 0.55
        q = (a + b) / 2
        holes.append(Polygon([q - d * w + n * 0.45, q + d * w + n * 0.45, q + d * (w - 0.25) + n * 1.85, q - d * (w - 0.25) + n * 1.85]))
        m.flat("acoustic_tile", holes[-1], soffit + 0.22, False)
        co = shapely.get_coordinates(shapely.orient_polygons(holes[-1]).exterior)
        for u, v in zip(co, co[1:]):
            g = (v - u) / np.hypot(*(v - u))
            m.facing("drywall_white", (u[0], soffit, u[1]), (v[0], soffit, v[1]), (v[0], soffit + 0.22, v[1]), (u[0], soffit + 0.22, u[1]), (-g[1], 0, g[0]), ((0, 0.22), (1, 0.22), (1, 0), (0, 0)))
        # window: cabinet of cherry wood below, pale curtains drawn to the sides
        for s in (-1, 1):
            p0, p1 = q + d * s * (w + 0.1) + n * 0.3, q + d * s * (w - 0.42) + n * 0.3
            drape(B, key, p0, p1, y + 0.86, soffit - 0.02, "int_fabric_white", 0.13, 0.09, 4, collide=False)
        k, yaw = q + n * 0.34, math.atan2(d[1], d[0])
        L = 2 * w + 0.2
        m.box(CHERRY, k[0], k[1], y + 0.06, y + 0.78, L, 0.44, yaw, "b")
        m.box("wood_dark", k[0], k[1], y + 0.78, y + 0.82, L + 0.02, 0.48, yaw)
        C.box(k[0], k[1], y, y + 0.82, L, 0.46, yaw, TAG["wood"])
        for i in range(4):
            e = k + d * (L * (i + 0.5) / 4 - L / 2) + n * 0.225
            m.box(INSET, e[0], e[1], y + 0.14, y + 0.70, L / 4 - 0.12, 0.012, yaw)
        R.reserve(k, L, 0.6, yaw, 2.0)
    for g in polygons(ring_):
        K.prism(B, key, g, soffit, top, "drywall_white", "", collide=False)
    m.flat("drywall_white", multi(polygons(ring_.difference(shapely.union_all(holes)))), soffit, False)
    for g in polygons(strip(2.3, 2.62)):
        K.prism(B, key, g, soffit - 0.32, top, "drywall_white", "", "drywall_white", collide=False)
    # piers
    for a, p, b in zip(CURVE, CURVE[1:], CURVE[2:]):
        p = np.array(p)
        d = np.array(b) - np.array(a)
        d = d / np.hypot(*d)
        n = np.array([-d[1], d[0]])
        n = n if n @ (c - p) > 0 else -n
        yaw = math.atan2(d[1], d[0])
        k = p + n * 0.24
        m.box(CHERRY, k[0], k[1], y, soffit, 0.96, 0.5, yaw, "tb")
        C.box(k[0], k[1], y, soffit, 0.96, 0.5, yaw, TAG["wood"])
        R.reserve(k, 1.0, 0.6, yaw, 2.0)
        r = d if np.cross(np.append(d, 0), np.append(n, 0))[2] > 0 else -d      # to the right of somebody who looks at the pier
        f = p + n * 0.502
        for z0, z1 in ((0.95, 1.52), (2.4, 3.3)):                          # paler fields above and below the lamp
            m.box(INSET, f[0], f[1], y + z0, y + z1, 0.5, 0.012, yaw)
        q = p + n * 0.5
        for i in range(6):                                                 # half round shade of paper
            t0, t1 = math.pi * i / 6, math.pi * (i + 1) / 6
            v = d * math.cos((t0 + t1) / 2) + n * math.sin((t0 + t1) / 2)
            for mat, o, h0, h1 in (("light_warm", 0.0, 1.62, 2.26), *(("wood_dark", 0.005, h, h + 0.012) for h in (1.72, 1.78, 2.09, 2.15))):
                e = [q + d * math.cos(t) * (0.17 + o) + n * (0.05 + math.sin(t) * (0.13 + o)) for t in (t0, t1)]
                m.facing(mat, (e[0][0], y + h0, e[0][1]), (e[1][0], y + h0, e[1][1]), (e[1][0], y + h1, e[1][1]), (e[0][0], y + h1, e[0][1]), (v[0], 0, v[1]), ((0, 1), (1, 1), (1, 0), (0, 0)))
        for h in (1.6, 2.26):
            m.box("wood_dark", *(q + n * 0.09), y + h, y + h + 0.02, 0.37, 0.21, yaw)
        l = q + n * 0.35
        B.light(l[0], y + 1.95, l[1], key, 2.6, 5.5, (1.0, 0.82, 0.58), (0.3, 0.3), kind=0)
        g = p + n * 1.15
        m.disc("light_warm", g[0], soffit - 0.004, g[1], 0.09, 12, False)
    # small round lamps in the inner field, square grilles
    field = area.difference(edge.buffer(2.7, join_style="mitre")).difference(rect(11.2, 0, 14, 30))
    for r, k in ((2.6, 4), (5.2, 7), (7.9, 10)):
        for i in range(k):
            t = math.radians(118 + 124 * (i + 0.5) / k)
            p = c + np.array([math.cos(t), math.sin(t)]) * r
            if not field.covers(Point(p).buffer(0.3)):
                continue
            m.cylinder("metal_white", p[0], p[1], top - 0.02, top, 0.13, 14)
            m.disc("light_warm", p[0], top - 0.018, p[1], 0.11, 14, False)
            B.light(p[0], top - 0.1, p[1], key, 9.0, 10.0, (1.0, 0.92, 0.8), (0.3, 0.3))
    for p in ((8.8, 9.6), (8.8, 19.6), (5.0, 14.6)):
        m.box("metal_white", *p, top - 0.03, top, 0.6, 0.6, 0, "t")
        for i in range(5):
            m.box("metal_grey", p[0] - 0.22 + 0.11 * i, p[1], top - 0.034, top - 0.03, 0.03, 0.5, 0, "t")
    # stage side: curved soffit with spots, black curtains, screen, lectern
    face = INNER - 0.1
    g = Polygon([(face, 4.6)] + [(face - 1.15 - 0.75 * math.sin(math.pi * t), 4.6 + 20.0 * t) for t in np.linspace(0, 1, 15)] + [(face, 24.6)]).intersection(area)
    for q in polygons(g.difference(edge.buffer(2.63, join_style="mitre"))):
        K.prism(B, key, q, soffit - 0.1, top, "drywall_white", "", "drywall_white", collide=False)
    for i in range(7):
        z = 8.4 + i * 2.07
        m.disc("light_warm", face - 1.1, soffit - 0.106, z, 0.1, 12, False)
        B.light(face - 1.1, soffit - 0.2, z, key, 9.0, 7.0, (1.0, 0.9, 0.76), (0.8, 0.45), kind=1, direction=(0.12, -1, 0))
    for a, b in ((6.5, 8.4), (11.1, 18.1), (20.8, 25.0)):
        drape(B, key, (face - 0.14, a), (face - 0.14, b), y + 0.03, soffit - 0.08, CLOTH, 0.24, 0.14)
        R.reserve((face - 0.15, (a + b) / 2), 0.4, b - a, 0, 2.4)
    m.box("metal_black", face - 0.36, MIDDLE, y + 1.0, y + 3.46, 0.03, 3.94, 0)
    screen(m, (face - 0.377, MIDDLE - 1.92), (face - 0.377, MIDDLE + 1.92), y + 1.03, y + 3.43)
    k = (11.6, 11.9)
    if R.put_box(k, 0.6, 0.75, 0, 1.2):
        m.box(CHERRY, *k, y, y + 1.08, 0.5, 0.66, 0, "b")
        m.box(INSET, k[0] - 0.255, k[1], y + 0.2, y + 0.95, 0.012, 0.42, 0)
        m.box("wood_dark", *k, y + 1.08, y + 1.13, 0.58, 0.74, 0)
        C.box(*k, y, y + 1.13, 0.5, 0.66, 0, TAG["wood"])
        m.tube("metal_black", (k[0] + 0.1, y + 1.13, k[1] + 0.2), (k[0], y + 1.42, k[1] + 0.12), 0.008, 5)
    R.clear((face - 1.3, MIDDLE), 1.6, 5.2)
    # chairs in arcs around the speaker, round tables behind them
    o = np.array([12.9, MIDDLE])
    for r, a, n in ((3.9, 52, 10), (4.9, 54, 13), (5.9, 54, 16)):
        for i in range(n):
            t = math.radians(-a + 2 * a * i / (n - 1))
            p = o - np.array([math.cos(t), math.sin(t)]) * r
            if min(abs(t - math.radians(b)) * r for b in (-20, 20)) > 0.5:      # two aisles
                R.put("chair_cafe_wood", p, yaw_of((o - p) / r), pad=-0.03)
    for t in (-66, -44, -22, 0, 22, 44, 66):
        p = o - np.array([math.cos(math.radians(t)), math.sin(math.radians(t))]) * (8.2 if abs(t) < 60 else 7.6)
        F.round_table(R, p, "table_round", "chair_cafe_wood", 6)
    F.round_table(R, np.array([11.0, 6.3]), "table_round", "chair_cafe_wood", 5)
    F.round_table(R, np.array([10.9, 23.2]), "table_round", "chair_cafe_wood", 5)
    for z in (9.7, 19.5):
        B.prop("sign_exit_wall", INNER - 0.13, z, yaw_of(np.array([-1.0, 0.0])), y + 0.05, key)
