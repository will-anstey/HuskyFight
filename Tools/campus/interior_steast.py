"""Stetson East: the dining hall in the low hall between two wings of bedrooms. A round counter under a light blue ceiling stands in the middle,
carpeted dining rooms open on both sides, a bright atrium lies in front of it.

Plan axes: x from the west wing to the east wing, z from the back towards the main entrance. Sources and what is our own: docs/research/interiors.md.
"""
import math

import numpy as np
import shapely
from shapely.geometry import Polygon

import interior_food as E
import interior_furnish as F
import interior_generic as G
import interior_kit as K
import interior_programs as pr
import interior_sets as S
from interior_builder import Builder
from interior_geom import TAG, fwd, multi, rect, right, yaw_of
from interior_hero import Draw

PALETTE = dict(G.DORM, floor_dining="int_carpet_charcoal", floor_lobby="int_tile_cream", ceil_open="acoustic_tile", ceil_lobby="acoustic_tile", frame="metal_black", rail="glass", lockers=False)
MX0, MX1, MZ0, MZ1 = 17.65, 40.75, 16.5, 44.1                 # the low hall between the wings
WALL, BEAM = 18.9, 36.0                                       # wall behind the counters, beam towards the atrium
ISL, RI = np.array([29.2, 27.4]), 3.3                         # the round counter
TX0, TX1 = 23.2, 35.2                                         # tiles around it, carpet beside them
COLS = (22.2, 27.8, 33.4, 39.0)
AMBER, BLACK, WHITE, SKY, STONE = "chair_cafe_amber", "int_wall_charcoal", "drywall_white", "int_wall_ice", "int_stone_brown"
CARPET, TILE, SLATE = "int_carpet_charcoal", "int_tile_cream", "int_tile_slate"
WARM = (1.0, 0.9, 0.76)


def draw(plan):
    B = Builder(plan, PALETTE)
    B.section(1, draw=75.0)
    # the university calls it a traditional hall: rooms on a corridor and shared bathrooms
    baths = [pr.S("restroom", 42, 5.0, 6.4, name="Shared Bathroom", at=q) for q in ((14.1, 22.0), (14.0, 54.0), (43.8, 17.0), (43.7, 52.0))]
    G.draw(B, {**G.T["stetson_east"], "must": {(2, 4): baths}}, levels=(2, 3, 4))
    ground(Draw(B, 1))
    B.later.append(lambda: hall(B))
    B.last.append(lambda: under_the_bed(B))
    return B


def under_the_bed(B, num="249", kind=5):
    """Somebody in this room hides things under the bed on the right as one comes in. The mark lies at the middle of the bed and faces its open side."""
    s = next(s for fl in B.floors.values() for s in fl.spaces if s.num == num)
    y, middle = next(fl.y for fl in B.floors.values() if s in fl.spaces), np.array(s.poly.centroid.coords[0])
    door = min((np.array(d["position"][0]) for d in B.doors if abs(d["position"][1] - y) < 0.1), key=lambda p: s.poly.distance(shapely.Point(p)))
    side = right(yaw_of(middle - door))
    beds = [i for i in B.inst if i[0].startswith("bed_dorm") and abs(i[2] - y) < 0.1 and s.poly.contains(shapely.Point(i[1], i[3]))]
    b = max(beds, key=lambda i: float((np.array([i[1], i[3]]) - middle) @ side))
    out = right(b[4])
    B.drop(b[1], b[3], y, kind, yaw_of(out if out @ side < 0 else -out))


def ground(D):
    fl = D.fl
    eat = dict(floor=CARPET, ceil="acoustic_tile", ceil_h=0, light=False, furnish=False)
    D.open_floor("dining", "Stetson East Dining Hall", **eat)
    D.area((MX0, BEAM, MX1, 44.3), "lobby", "Dining Hall Atrium", floor=TILE, ceil=WHITE, ceil_h=0, light=False, furnish=False, opts=dict(entry=True))
    D.area((MX0, 16.3, MX1, BEAM), "servery", "Stetson East Dining Hall", floor=CARPET, wall=STONE, ceil="acoustic_tile", ceil_h=0, light=False, furnish=False)
    D.area((0.2, 12.5, MX0, 46.6), "dining", "West Dining Room", **eat)
    D.area((MX1, 16.3, 59.4, 46.4), "dining", "East Dining Room", **eat)
    # kitchens behind the counters
    kitchen = Polygon([(4.3, 6.2), (17.5, 6.2), (17.5, 16.3), (25.7, 16.3), (25.7, WALL), (4.3, WALL)])
    D.room(kitchen, "kitchen", "Kitchen", "", door=[(4.95, WALL), (18.15, WALL), (4.3, 14.4)], ceil_h=0)
    D.room((32.3, 16.3, MX1, WALL), "kitchen", "Bakery", "", door="w.5", ceil_h=0)
    D.room((40.9, 35.2, 43.9, 40.5), "storage", "Chair Store", "", door="n.5")
    # west wing towards the residence entrance
    D.room((0.2, 46.6, 8.4, 50.2), "office", "Dining Services Office", 100, door="e.5")
    for i, n in enumerate(("Women's Restroom", "Men's Restroom")):
        D.room((10.4 + 3.75 * i, 46.6, 14.15 + 3.75 * i, 50.2), "restroom", n, "", door="n.5")
    D.area((0.2, 50.2, 8.4, 53.2), "corridor", "Link", floor="carpet_grey", ceil_h=0)
    D.area((8.4, 46.6, 10.4, 70.4), "corridor", "West Corridor", floor="carpet_grey", ceil_h=0)
    D.area((10.4, 50.2, 11.5, 58.3), "corridor", "West Corridor", floor="carpet_grey", ceil_h=0)
    D.room((0.2, 53.2, 8.4, 56.64), "restroom", "Shared Bathroom", "", door="e.5")
    D.rooms(0.2, 8.4, 56.64, 70.4, 4, "dorm", "", nums=[113, 115, 117, 119], door="e", along="z")
    D.room(Polygon([(10.4, 58.3), (13.9, 58.3), (13.9, 53.5), (17.9, 53.5), (17.9, 64.4), (10.4, 64.4)]), "laundry", "Laundry", 104, door=(10.4, 61.4))
    D.room(Polygon([(10.4, 64.4), (17.9, 64.4), (17.9, 77.2), (13.7, 77.2), (13.7, 70.4), (10.4, 70.4)]), "lounge", "Common Room", 106, door=(10.4, 67.4), glass=True)      # up to the walls of stair D
    D.area((0.2, 70.4, 13.83, 77.2), "lobby", "Stetson East Lobby", floor="terrazzo_light", ceil_h=0, opts=dict(entry=True))
    # east wing
    D.area((46.4, 35.2, 49.4, 46.4), "corridor", "Elevator Lobby", floor=TILE, ceil_h=0)
    D.area((47.2, 46.4, 49.2, 62), "corridor", "East Corridor", floor="carpet_grey", ceil_h=0)
    D.area((46.4, 44.2, 47.2, 46.4), "corridor", "East Corridor", floor="carpet_grey", ceil_h=0)
    D.area((47.2, 0.2, 49.2, 16.3), "corridor", "North Corridor", floor="carpet_grey", ceil_h=0)
    D.area((49.2, 0.2, 53.0, 4.4), "corridor", "North Corridor", floor="carpet_grey", ceil_h=0)
    D.rooms(40.4, 47.2, 0.2, 13.08, 4, "dorm", "", nums=[151, 153, 155, 157], door="e", along="z")
    D.room((40.4, 13.08, 47.2, 16.3), "restroom", "Shared Bathroom", "", door="e.5")
    D.rooms(49.2, 59.4, 4.4, 16.3, 4, "dorm", "", nums=[152, 154, 156, 158], door="w", along="z")
    D.room((40.6, 46.4, 47.2, 49.52), "restroom", "Shared Bathroom", "", door="e.5")
    D.rooms(40.6, 47.2, 49.52, 62, 4, "dorm", "", nums=[163, 165, 167, 169], door="e", along="z")
    D.room((40.6, 44.1, 46.4, 46.4), "storage", "Custodial", "", door="e.5")
    D.rooms(49.2, 59.4, 46.4, 62, 5, "dorm", "", nums=[162, 164, 166, 168, 170], door="w", along="z")
    # columns under the long walls of the wings
    D.columns([(MX0, z) for z in COLS] + [(MX1, z) for z in COLS[:-1]], 0.56, WHITE)
    D.columns([(9.0, z) for z in (25.0, 30.8, 36.6, 42.4)] + [(50.0, z) for z in (19.6, 25.0, 30.4)], 0.5, WHITE)
    D.columns([(TX0 - 0.5, BEAM), (TX1 + 0.5, BEAM)], 0.6, WHITE)
    fl.columns.append((rect(*(ISL - 0.45), *(ISL + 0.45)), STONE))
    # floor: tiles around the counter and along the wall, dark bands in front of it
    bands = [rect(ISL[0] - w, z, ISL[0] + w, z + 0.3) for z, w in ((31.5, 1.9), (32.1, 2.5), (32.7, 3.1), (33.3, 3.7), (33.9, 4.3))]
    tiles = shapely.union_all([rect(TX0, WALL, TX1, BEAM), rect(MX0, WALL, MX1, 23.3), rect(25.7, 16.3, 32.3, WALL + 0.1)])
    D.inlay(tiles.difference(multi(bands)), TILE)
    for b in bands:
        D.inlay(b, SLATE)
    D.inlay(rect(5.2, WALL, MX0, 23.0), TILE)
    for z in (37.2, 38.4):
        D.inlay(rect(18.6, z, 39.8, z + 0.3), SLATE)
    D.set((TX0, WALL, TX1, BEAM), island)
    D.set((MX0, WALL, 25.7, 23.3), grill)
    D.set((32.3, WALL, MX1, 23.3), pizza)
    D.set((25.7, 16.5, 32.3, 20.6), north_gate)
    for x0, x1 in ((MX0 + 0.3, TX0), (TX1, MX1 - 0.3)):
        D.set((x0, 23.4, x1, BEAM - 0.3), side_tables)
    D.set((0.2, 12.5, 4.2, 23.0), corner)
    D.set((4.4, WALL, MX0, 23.0), homestyle)
    D.set((0.2, 23.0, MX0, 46.6), west)
    D.set((MX1, 16.3, 59.4, 35.0), east)
    D.set((49.6, 35.2, 59.4, 46.4), quiet)
    D.set((MX0, BEAM + 0.3, MX1, 44.1), atrium)


# ---------------------------------------------------------------- parts that belong to the building

def hall(B):
    """Beam with the names of the counters, edges of the wings, rooflights."""
    fl = B.floors[1]
    m, y, top = B.mesh(1), fl.y, fl.y + fl.H
    w = (MX1 - MX0) - 0.1
    K.prism(B, 1, rect(MX0 + 0.05, BEAM - 0.2, MX1 - 0.05, BEAM + 0.2), y + 2.42, top, WHITE, "", WHITE)
    for x, z1 in ((MX0, 44.0), (MX1, 35.2)):
        K.prism(B, 1, rect(x - 0.24, 19.0 if x < 20 else 16.6, x + 0.24, z1), y + 2.62, top, WHITE, "", WHITE)
    f = BEAM + 0.2
    for x, t, s in ((ISL[0] - 1.55, "DELI", "SLICED WHILE YOU WAIT"), (ISL[0] + 1.55, "GARDEN BAR", "SOMETHING GREEN EVERY DAY")):
        plate(B, (x, f), (1, 0), y + 2.48, 1.5, 0.5, t, s)
    K.clock(B, 1, (ISL[0], f), (0, 1), y + 2.73, 0.2, (10, 8))
    # the same on the back of the beam for those who leave
    plate(B, (ISL[0], BEAM - 0.2), (-1, 0), y + 2.48, 1.9, 0.5, "SEE YOU TOMORROW", "TRAYS GO TO THE WINDOW BY THE KITCHEN")
    for x0, x1 in ((19.2, 25.0), (26.3, 32.1), (33.4, 39.2)):              # rooflights of the atrium
        g = rect(x0, 38.0, x1, 42.6)
        m.flat("int_skylight", g, top - 0.012, False)
        for x in np.linspace(x0, x1, 5):
            m.box("metal_white", x, 40.3, top - 0.16, top, 0.07, 4.67, 0, "t")
        for z in np.linspace(38.0, 42.6, 4):
            m.box("metal_white", (x0 + x1) / 2, z, top - 0.14, top, x1 - x0, 0.07, 0, "t")
        B.light((x0 + x1) / 2, top - 0.2, 40.3, 1, 15.0, 13.0, (0.93, 0.97, 1.0), (4.6, 3.6))
    letters = "STEAST"
    K.letters_at(B, 1, letters, (MX1 - 0.5, 43.2), (0, -1), y + 1.95, 0.42) if hasattr(K, "letters_at") else None


def plate(B, c, r, y, w, h, title, sub, mat="plastic_black"):
    """Black sign with a thin white frame, a name and a line below it."""
    m = B.mesh(1)
    r = np.asarray(r, float)
    n, th = np.array([-r[1], r[0]]), math.atan2(r[1], r[0])
    c = np.asarray(c, float) + n * 0.02
    m.box(mat, c[0], c[1], y, y + h, w, 0.04, th, "")
    q = c + n * 0.0225
    e = 0.055
    for s in (-1, 1):
        a = q + r * s * (w / 2 - e)
        m.box("plastic_white", a[0], a[1], y + e, y + h - e, 0.012, 0.004, th, "f")
    m.box("plastic_white", q[0], q[1], y + h - e - 0.012, y + h - e, w - 2 * e, 0.004, th, "f")
    cap = 0.062 if sub else 0
    m.box("plastic_white", q[0], q[1], y + e, y + e + 0.012, w - 2 * e, 0.004, th, "f")
    q = c + n * 0.0235
    s = min(h * 0.34, h * 0.34 * (w - 0.3) / max(E.text.width(title, h * 0.34), 1e-3))
    B.sign(m, title, q, r, y + h * 0.57, s, "int_text_white")
    if sub:
        s = min(0.045, 0.045 * (w - 0.3) / max(E.text.width(sub, 0.045), 1e-3))
        B.sign(m, sub, q, r, y + h * 0.25, s, "int_text_white")


# ---------------------------------------------------------------- counters

def fruit(R, p, y, kind):
    """White bowl on a foot, full of apples or bananas. y above the floor."""
    B, key, m = R.B, R.key, R.mesh
    y = R.y + y
    K.turned(B, key, p, y, [(0.11, 0.0), (0.07, 0.03), (0.05, 0.12), (0.07, 0.17), (0.2, 0.2), (0.25, 0.235), (0.245, 0.24), (0.0, 0.225)], "plastic_white", 16)
    if kind == "apple":
        for i in range(15):
            a, r = i * 2.4, 0.155 * math.sqrt((i % 10 + 0.4) / 9)
            q = (p[0] + math.cos(a) * r, p[1] + math.sin(a) * r)
            K.turned(B, key, q, y + 0.23 + (0.055 if i > 9 else 0.0) + 0.015 * (i % 2), [(0.012, 0.0), (0.036, 0.018), (0.036, 0.046), (0.01, 0.062)], ("drywall_red", "drywall_red", "int_wall_green", "int_wall_coral")[i % 4], 7)
    else:
        for i in range(13):
            a = i * 1.1
            c = np.array([p[0] + math.cos(a) * 0.09, p[1] + math.sin(a) * 0.09])
            d = np.array([math.cos(a + 1.3), math.sin(a + 1.3)])
            h = y + 0.25 + 0.013 * (i // 3)
            for s0, s1 in ((-0.1, 0.0), (0.0, 0.1)):
                u, v = c + d * s0, c + d * s1
                m.tube("drywall_yellow", (u[0], h + 0.02 - abs(s0) * 0.25, u[1]), (v[0], h + 0.02 - abs(s1) * 0.25, v[1]), 0.017, 5)


def island(R):
    """Round counter: fluted white front that leans out, dark red edge, food under glass, staff inside, a stone column in the middle."""
    B, key, m, y, c = R.B, R.key, R.mesh, R.y, ISL
    A0, A1 = 240.0, -60.0                                             # from the left of the guests around the front to the right
    pts = lambda r, a0=A0, a1=A1, n=None: K.arc(c[0], c[1], r, a0, a1, n)
    body = K.ring(c[0], c[1], 2.5, RI, A1, A0, 60)
    K.prism(B, key, K.ring(c[0], c[1], 2.55, RI - 0.36, A1, A0, 60), y, y + 0.24, SLATE, "", collide=False)
    n = 300
    t = np.radians(np.linspace(A1, A0, 2 * n + 1))
    o = np.where(np.arange(2 * n + 1) % 2, 0.02, 0.0)
    C, S_ = np.cos(t), np.sin(t)
    r0, r1 = RI - 0.33 + o, RI - 0.05 + o
    lo = np.stack([c[0] + C * r0, np.full(2 * n + 1, y + 0.2), c[1] + S_ * r0], 1)
    hi = np.stack([c[0] + C * r1, np.full(2 * n + 1, y + 0.875), c[1] + S_ * r1], 1)
    pos = np.stack([lo[:-1], lo[1:], hi[1:], hi[:-1]], 1)
    nr = np.cross(pos[:, 1] - pos[:, 0], pos[:, 3] - pos[:, 0])
    nr /= np.linalg.norm(nr, axis=1)[:, None]
    mid = (t[:-1] + t[1:]) / 2
    nr *= np.sign(nr[:, 0] * np.cos(mid) + nr[:, 2] * np.sin(mid))[:, None]
    nr = np.repeat(nr, 4, 0)
    i = np.arange(2 * n)[:, None] * 4
    P = pos.reshape(-1, 3)
    uv = np.stack([np.repeat(np.arange(2 * n) * 0.028, 4), -P[:, 1]], 1)
    m.tris("plastic_white", P, nr, uv, m._wind(P, nr, np.concatenate([i + (0, 1, 2), i + (0, 2, 3)])))
    m.flat("plastic_white", K.ring(c[0], c[1], RI - 0.4, RI - 0.3, A1, A0, 60), y + 0.2, False)
    K.prism(B, key, K.ring(c[0], c[1], 2.46, RI + 0.04, A1, A0, 72), y + 0.875, y + 0.93, "int_wood_cherry", "int_granite_black", "int_wood_cherry", collide=False)
    K.prism(B, key, K.ring(c[0], c[1], 2.5, 2.56, A1, A0, 48), y, y + 0.875, "metal_brushed", "", collide=False)
    K.prism_col(B, body, y, y + 0.93, TAG["tile"] if "tile" in TAG else TAG["concrete"])
    R.reserve(c, 2 * RI + 0.1, 2 * RI + 0.1, 0, 1.0)
    # food under glass: cold cuts and bread on the left, the garden bar on the right, plates and fruit in the middle
    for a, b, k in ((234, 180, "bread"), (176, 124, "hot"), (56, 4, "salad"), (0, -54, "salad")):
        E.pans(R, pts(2.86, a, b, 9), 0.93, k, 0.5, 0.3)
        E.guard(R, pts(3.06, a, b, 5), 0.93, 0.46, 0.16, 0.34)
    for j, a in enumerate((104, 97, 90, 83, 76)):
        q = c + np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) * (2.98 if j % 2 else 2.8)
        E.plates(R, q, 0.93, j, "plastic_red")
    for a, k in ((115, "apple"), (65, "banana")):
        fruit(R, c + np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) * 2.9, 0.93, k)
    # work ring and screens at the column
    K.prism(B, key, K.ring(c[0], c[1], 0.64, 1.25, 0, 360, 28), y, y + 0.9, "metal_brushed", "metal_brushed", tag=TAG["metal"])
    for d in ((0, 1), (1, 0), (-1, 0)):
        d = np.array(d, float)
        q, r = c + d * 0.46, np.array([d[1], -d[0]])
        m.box("plastic_black", q[0], q[1], y + 1.5, y + 2.02, 0.84, 0.05, math.atan2(r[1], r[0]), "")
        q = q + d * 0.027
        m.vrect("screen_on", q - r * 0.39, q + r * 0.39, y + 1.53, y + 1.99)
        E.machine(R, c + d * 0.98, yaw_of(d))
    # ceiling: two light blue discs, spots on a rail
    top = R.s.top
    K.prism(B, key, K.disc(c[0], c[1], 5.1, 56), top - 0.15, top, SKY, "", SKY, collide=False)
    K.prism(B, key, K.disc(c[0], c[1], 3.5, 48), top - 0.33, top - 0.15, SKY, "", SKY, collide=False)
    K.prism(B, key, K.ring(c[0], c[1], 5.1, 5.14, 0, 360, 56), top - 0.13, top - 0.02, "int_wall_petrol", "", "int_wall_petrol", collide=False)
    n = 18
    for i in range(n):
        a = 2 * math.pi * (i + 0.5) / n
        d = np.array([math.cos(a), math.sin(a)])
        p0, p1 = c + d * 4.2, c + d * 4.06
        q = c + d * 4.3
        m.tube("metal_white", (p0[0], top - 0.24, p0[1]), (p1[0], top - 0.38, p1[1]), 0.045, 8, True)
        e = p1 - d * 0.004
        m.disc("light_warm", e[0], top - 0.386, e[1], 0.036, 8, False)
        m.tube("metal_white", (p0[0], top - 0.24, p0[1]), (p0[0], top - 0.15, p0[1]), 0.012, 4)
        if i % 2 == 0:
            B.light(p1[0], top - 0.5, p1[1], key, 5.0, 6.0, WARM, (0.3, 0.3))
    K.prism(B, key, K.ring(c[0], c[1], 4.17, 4.21, 0, 360, 40), top - 0.18, top - 0.15, "metal_white", "", "metal_white", collide=False)


def lamp(R, x, z, k=2.4):
    """White drum on a cord, a little above head height. It lights the ceiling as well."""
    m, y, top = R.mesh, R.y + 2.08, R.s.top
    m.tube("metal_black", (x, y + 0.27, z), (x, top, z), 0.007, 4)
    m.cylinder("light_warm", x, z, y, y + 0.27, 0.27, 18)
    m.disc("light_warm", x, y, z, 0.27, 18, False)
    m.disc("plastic_white", x, y + 0.27, z, 0.27, 18, True)
    R.B.light(x, y + 0.13, z, R.key, k, 7.0, WARM, (0.4, 0.4), kind=0)


def spots(R, step=2.6, k=2.8):
    """Small round lamps in the ceiling."""
    b = R.net.bounds
    nx, nz = max(1, round((b[2] - b[0]) / step)), max(1, round((b[3] - b[1]) / step))
    for i in range(nx):
        for j in range(nz):
            x, z = b[0] + (b[2] - b[0]) * (i + 0.5) / nx, b[1] + (b[3] - b[1]) * (j + 0.5) / nz
            R.mesh.disc("light_warm", x, R.s.top - 0.012, z, 0.085, 12, False)
            R.mesh.cylinder("metal_white", x, z, R.s.top - 0.014, R.s.top, 0.1, 12)
            if (i + j) % 2 == 0:
                R.B.light(x, R.s.top - 0.06, z, R.key, k * 1.6, 6.5, WARM, (0.3, 0.3))


def grill(R):
    E.station(R, (19.0, 21.2), (25.2, 21.2), "GRILL + GRIDDLE", front="tile_subway", sign="plastic_black", kind="hot", back=2.27, titles=("FROM THE GRILL", "TODAY"),
              menu=("SMASH BURGER", "SWEET POTATO FRIES", "BLACK BEAN BURGER", "PANCAKES UNTIL TEN", "GRILLED CHEESE", "EGGS ANY WAY"), till=False, hoods=2, fascia_y=2.3)
    spots(R)


def pizza(R):
    E.station(R, (32.7, 21.2), (37.3, 21.2), "ROUND PIES", front="int_tile_red", sign="plastic_black", kind="pizza", back=2.27, titles=("SLICES",), menu=("PLAIN", "MUSHROOM", "SAUSAGE + PEPPER"),
              till=False, hoods=0, fascia_y=2.3, oven_=True)
    E.oven(R, np.array([33.9, 19.85]), math.pi)
    E.station(R, (37.7, 21.2), (40.4, 21.2), "WITHOUT NINE", front="int_wall_purple", sign="int_wall_purple", kind="hot", back=2.27, titles=("NO COMMON ALLERGENS",), menu=("RICE BOWL", "ROAST CHICKEN", "GREEN BEANS"),
              till=False, hoods=1, fascia_y=2.3)
    spots(R)


def homestyle(R):
    """Long line along the kitchen, the window for the trays beside it."""
    B, m, y = R.B, R.mesh, R.y
    E.station(R, (5.8, 21.2), (13.4, 21.2), "HOME PLATE", front="int_wood_birch", sign="plastic_black", kind="hot", back=2.27, titles=("LUNCH", "DINNER", "SIDES"),
              menu=("BAKED ZITI", "POT ROAST", "ROAST POTATOES", "TOFU STIR FRY", "BAKED COD", "GARLIC BROCCOLI", "TOMATO SOUP", "VEGGIE CHILI", "CORN BREAD"), till=False, hoods=2, fascia_y=2.3)
    x0, x1, z = 14.3, 16.9, WALL + 0.07
    m.vrect("rubber_black", (x0, z + 0.012), (x1, z + 0.012), y + 0.92, y + 1.62)
    for a, b, c_, d in ((x0 - 0.08, x1 + 0.08, 1.62, 1.7), (x0 - 0.08, x0, 0.92, 1.62), (x1, x1 + 0.08, 0.92, 1.62)):
        m.box("metal_brushed", (a + b) / 2, z + 0.03, y + c_, y + d, b - a, 0.06, 0, "")
    R.solid_box("metal_brushed", ((x0 + x1) / 2, z + 0.33), 0.82, 0.92, x1 - x0 + 0.16, 0.6, 0, skip="")
    R.solid_box("metal_panel_silver", ((x0 + x1) / 2, z + 0.3), 0.0, 0.82, x1 - x0, 0.5, 0)
    for i in range(3):
        m.box("rubber_black", (x0 + x1) / 2, z + 0.18 + 0.13 * i, y + 0.92, y + 0.935, x1 - x0, 0.05, 0, "b")
    for i, x in enumerate((14.75, 15.6, 16.3)):                         # trays that wait on the belt
        m.box(("plastic_red", "int_wood_cherry", "plastic_red")[i], x, z + 0.32, y + 0.936, y + 0.952, 0.45, 0.34, 0.06 * (i - 1), "b")
        K.prism(B, R.key, K.disc(x + 0.05, z + 0.32, 0.11, 12), y + 0.952, y + 0.97, "plastic_white", collide=False)
    E.fascia(R, (x0, z + 0.1), (x1, z + 0.1), 2.0, 0.34, "TRAYS HERE", "plastic_black", t=0.06, lamps=False, drop=False)
    spots(R)


def north_gate(R):
    K.gates(R, (26.6, 19.6), (31.4, 19.6), 4)
    R.put("notice_board", (25.76, 17.6), math.pi / 2) if False else None
    S.things(R, "notice_board", "plant_pot")
    spots(R, 2.2)


# ---------------------------------------------------------------- dining rooms

def tables(R, xs, zs, w=1.22, d=0.78, per=2, chair=AMBER, top="int_wood_birch", lamps=True, skip=(), long_=()):
    """Rows of tables with a lamp over every other one."""
    for i, x in enumerate(xs):
        for j, z in enumerate(zs):
            if (i, j) in skip:
                continue
            lw, k = (2.44, 4) if (i, j) in long_ else (w, per)
            c = np.array([x + (lw - w) / 2, z])
            if K.table(R, c, 0, lw, d, 0.74, top, "metal_brushed", pad=-0.12):
                F.chairs_at(R, chair, c, 0, lw, d, "fb", k, pull=-0.03)
                if lamps and (i + j) % 2 == 0:
                    lamp(R, c[0], z)


def ledge(R, p, q, side, stools="stool_bar"):
    """High dark red counter with stools."""
    S.bar(R, (p, q), stool=stools, top="int_wood_cherry", side=side, depth=0.45, step=0.68)


def west(R):
    ledge(R, (0.76, 45.6), (0.76, 24.2), 1)
    tables(R, (3.6, 6.0, 11.0, 13.4), np.arange(24.6, 46.0, 2.42))
    drinks(R, (16.35, 25.2), (16.35, 32.6), "DRINKS", -1)
    for x in (15.6,):
        for z in (35.0, 37.6, 40.2, 42.8):
            booth(R, (x + 0.4, z))
    for p in ((8.0, 45.9), (0.9, 23.4), (16.9, 45.9)):
        R.put("plant_pot", p)
    F.bins(R, np.array([16.6, 23.9]))
    F.posters(R, 4)
    spots(R, 3.7, 3.4)


def east(R):
    ledge(R, (58.82, 17.6), (58.82, 34.4), 1)
    tables(R, (43.8, 46.2, 52.4, 54.8), np.arange(18.0, 34.6, 2.42))
    drinks(R, (42.1, 28.6), (42.1, 23.2), "SWEET SHELF", 1, sweet=True)
    for p in ((41.6, 17.2), (58.4, 16.9), (50.0, 34.3)):
        R.put("plant_pot", p)
    F.bins(R, np.array([48.2, 34.4]))
    F.posters(R, 4)
    spots(R, 3.7, 3.4)


def quiet(R):
    """Corner behind the elevators: round tables and sofas."""
    for x, z in ((52.2, 37.2), (55.6, 37.6), (52.4, 40.6), (55.8, 41.0)):
        if K.table(R, (x, z), 0, 1.2, 1.2, 0.74, "int_wood_birch", "metal_brushed", round_=True, pad=-0.14):
            for i in range(5):
                a = 2 * math.pi * i / 5 + 0.3
                q = np.array([x + math.cos(a) * 0.74, z + math.sin(a) * 0.74])
                R.put(AMBER, q, yaw_of(np.array([x, z]) - q), pad=-0.05)
            lamp(R, x, z)
    F.sofa_group(R, np.array([55.4, 44.4]), math.pi, "teal")
    S.things(R, "shelf_low", "notice_board", "vending")
    F.posters(R, 2)
    spots(R, 3.4, 3.2)


def side_tables(R):
    b = R.net.bounds
    x = (b[0] + b[2]) / 2
    tables(R, (x - 1.15, x + 1.15), np.arange(25.0, 35.6, 2.42), w=1.22)
    spots(R, 3.2, 3.2)


def booth(R, p, w=1.5):
    """Two benches with high backs and a table, open towards the room (low x)."""
    m, y, p = R.mesh, R.y, np.asarray(p, float)
    if not R.put_box(p, 1.5, 2.1, 0, 1.3):
        return
    for s in (-1, 1):
        R.solid_box("int_wood_cherry", (p[0], p[1] + s * 1.0), 0, 1.25, 1.45, 0.08, 0, mark=False, tag=TAG["wood"])
        R.solid_box("int_wood_cherry", (p[0], p[1] + s * 0.76), 0, 0.36, 1.4, 0.42, 0, mark=False, tag=TAG["wood"])
        m.box("fabric_red", p[0], p[1] + s * 0.755, y + 0.36, y + 0.45, 1.4, 0.45, 0, "b")
        m.box("fabric_red", p[0], p[1] + s * 0.93, y + 0.45, y + 1.15, 1.4, 0.07, 0, "b")
    m.box("int_wood_birch", p[0], p[1], y + 0.705, y + 0.74, 1.3, 0.72, 0)
    m.box("metal_brushed", p[0], p[1], y, y + 0.705, 0.08, 0.08, 0, "tb")
    R.B.col.box(p[0], p[1], y, y + 0.74, 1.3, 0.72, 0, TAG["wood"])
    lamp(R, p[0], p[1], 2.2)


def drinks(R, p, q, name, side, sweet=False):
    """Free-standing cabinet with machines, or with cakes under glass. The guests stand on its left hand side in plan."""
    B, m, y = R.B, R.mesh, R.y
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    r = (q - p) / L
    n = np.array([-r[1], r[0]])
    K.counter(B, R.key, [p, q], y, 0.8, 0.92, "int_wood_birch", "int_granite_black")
    R.take_poly(K.path([p, q], 0.8), 0.95)
    if sweet:
        E.pans(R, [p + r * 0.2 - n * 0.05, q - r * 0.2 - n * 0.05], 0.92, "bread", 0.46, 0.4)
        E.guard(R, [p + r * 0.15 + n * 0.12, q - r * 0.15 + n * 0.12], 0.92)
        fruit(R, p + r * (L - 0.3) - n * 0.1, 0.92, "banana") if False else None
    else:
        for i in range(int(L / 0.95)):
            c = p + r * (0.6 + i * 0.95) - n * 0.12
            E.machine(R, c, yaw_of(n))
            for j in range(2):                                          # stacks of cups
                u = c + r * 0.42 + n * (0.05 + 0.13 * j)
                K.prism(B, R.key, K.disc(u[0], u[1], 0.04, 8), y + 0.92, y + 1.14 + 0.05 * j, ("plastic_white", "int_wall_mustard")[j], collide=False)
    E.fascia(R, p + r * 0.3, q - r * 0.3, 2.2, 0.34, name, "plastic_black", t=0.08)


def corner(R):
    """End of the west room at the back stair."""
    S.things(R, "water_fountain", "vending", "notice_board")
    R.put("plant_pot", (3.6, 22.3))
    spots(R, 3.0)


def atrium(R):
    """Entrance with the desk where the cards are read, gates, benches under the rooflights."""
    B, m, y = R.B, R.mesh, R.y
    K.gates(R, (19.9, 40.6), (25.7, 40.6), 5)
    for a, b in (((MX0 + 0.35, 40.6), (19.8, 40.6)), ((25.8, 40.6), (37.6, 40.6))):
        B.railing(None, a, b, "glass", m, y=y)
        R.take_poly(K.path([a, b], 0.12), 1.05)
    line = [(26.9, 42.6), (26.9, 41.5), (29.2, 41.5)]                   # desk of birch with a white top
    K.counter(B, R.key, line, y, 0.62, 1.04, "int_wood_birch", "marble_light")
    R.take_poly(K.path(line, 0.7), 1.05)
    R.put("chair_task", (28.2, 42.4), 0, check=False)
    B.prop("register_top", 28.0, 41.55, 0.0, y + 1.04, R.key)
    R.put("kiosk_info", (20.0, 38.6), math.pi)
    R.put("kiosk_info", (38.6, 38.6), math.pi)
    for x in (31.6, 34.6):
        R.put("bench_campus_wood", (x, 43.2), 0)
    for p in ((18.6, 43.3), (30.0, 43.4), (36.4, 43.3), (39.9, 43.2), (18.5, 37.0), (39.9, 37.0)):
        R.put("planter" if p[1] > 43.25 and S.have("planter") and False else "plant_pot", p)
    F.sofa_group(R, np.array([33.4, 38.6]), 0, "teal")
    F.bins(R, np.array([37.4, 43.2]))
    F.posters(R, 3)
