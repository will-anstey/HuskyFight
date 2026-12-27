"""International Village: dining hall along an open boulevard of cooking stations, residence lobby in the tower, commons on the second floor,
bedrooms above.

Plan axes: x from the west tower to the main entrance in the east tower, z from the long glass front into the block. Sources and what is our
own: docs/research/interiors.md.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

import interior_food as E
import interior_furnish as F
import interior_generic as G
import interior_kit as K
import interior_programs as pr
import interior_sets as S
from interior_builder import Builder
from interior_geom import TAG, fwd, rect, right
from interior_hero import Draw

PALETTE = dict(G.DORM, floor_dining="terrazzo_light", floor_lobby="terrazzo_light", ceil_open="drywall_white", ceil_lobby="drywall_white", frame="metal_grey", rail="glass", lockers=False)
WHITE, STONE, BIRCH, RED, STEEL = "drywall_white", "marble_light", "int_wood_birch", "int_tile_long", "metal_brushed"
TOWER = [(73.8, 5.2), (71.5, 13.5), (70.6, 23.0), (66.2, 41.0)]
LINES = {2: [TOWER + [(66.0, 51.6), (7.4, 51.6), (7.4, 14.5), (57.0, 8.6), 2.0], [(7.4, 32.6), (68.3, 32.6), 2.2]],
         (3, 6): [TOWER + [(66.0, 51.6), (7.4, 51.6), (7.4, 14.0), (57.0, 9.6), (62.0, 11.6), 1.9]], None: [TOWER + [1.9]]}
X0, X1 = 14.6, 57.2                                          # the dining hall: west and east end
WALLZ = 34.2                                                 # red wall, the kitchen lies behind it
FRONT = 30.4                                                 # guests' side of the counters along that wall
DOORS = (24.6, 40.9, 56.2)                                   # kitchen doors in the red wall
COLX, COLZ = (18.2, 26.2, 34.2, 42.2, 50.2), (20.4, 29.2)
WARM, AMBER = (1.0, 0.92, 0.8), (1.0, 0.56, 0.22)
front = lambda x: 8.1 - 0.139 * (x - 1.2)                    # z of the long glass front


def draw(plan):
    B = Builder(plan, PALETTE)
    B.section(1, draw=80.0)
    spec = dict(lines=LINES, fill={2: pr.commons, None: pr.pairs}, depth={2: 15.0, None: 17.0}, palette={}, must={2: [pr.S("restrooms", 46, 6.4, 8.4, at=(20.0, 42.0)), pr.S("restrooms", 46, 6.4, 8.4, at=(58.0, 23.0))], None: [pr.S("lounge", 90, 7, 14, name="Floor Lounge", at=(79.0, 8.0), opts={"kitchen": True})]}, lobby=3.0, lobby_name=None, zones={}, base=None,
                wall_t=0.14, angle=None, w=1.9, after=blocks)
    G.draw(B, spec, levels=[l for l in B.floors if l > 1])
    ground(Draw(B, 1))
    B.later.append(lambda: hall(B))
    return B


def blocks(B, fl, L):
    """Ducts fill the corners behind the lifts and the stairs that no door can reach."""
    for s in fl.spaces:
        if s.type in ("storage", "dorm") and s.poly.area < 40 and any(s.poly.distance(shapely.Point(q)) < 0.2 for q in ((69.3, 5.2), (67.5, 8.4), (15.1, 22.5), (13.2, 36.8))):
            s.solid, s.type, s.name, s.num = True, "solid", "Shaft", ""


def ground(D):
    open_ = dict(floor="terrazzo_light", ceil=WHITE, ceil_h=0, light=False, furnish=False, base="")
    hall_ = dict(floor="terrazzo_light", ceil=WHITE, ceil_h=0, light=dict(kind="panel", step=3.2, k=5.0))
    D.open_floor("dining", "International Village Dining Hall", **open_)
    D.area((X0, 20.4, X1, WALLZ), "servery", "International Village Dining Hall", **open_)
    # residence lobby in the tower
    D.area((57.6, 12.0, 84, 23.0), "lobby", "International Village Lobby", furnish=False, opts=dict(entry=True), **hall_)
    D.area((66.0, 2.0, 84, 14.6), "lobby", "International Village Lobby", furnish=False, opts=dict(entry=True), **hall_)
    D.area((57.6, 23.0, 84, 44.4), "lounge", "Game Lounge", **dict(hall_, floor="int_carpet_charcoal"), furnish=False)
    # kitchen and rooms on the south side
    D.room((X0, WALLZ, 46.4, 60), "kitchen", "Main Kitchen", "", door=[(DOORS[0], WALLZ), (DOORS[1], WALLZ), (46.4, 45.6)], ceil_h=0)
    D.room((46.4, WALLZ, 57.6, 44.4), "kitchen", "Kosher Kitchen", "", door=[(DOORS[2], WALLZ), (52.0, 44.4)], ceil_h=0)
    D.area((46.4, 44.4, 84, 46.8), "corridor", "Service Corridor", floor="terrazzo_light", ceil_h=0)
    D.rooms(46.4, 74, 46.8, 60, 3, "lecture", "Meeting Hall", nums=["012", "014", "016"], door="n", along="x")
    # west tower
    D.area((0.2, 7.0, 13.5, 20.4), "lobby", "West Lobby", opts=dict(entry=True), **hall_)
    D.area((6.4, 20.4, 8.4, 58.4), "corridor", "West Corridor", floor="carpet_grey", ceil_h=0)
    for z0, z1, t, n, k in ((20.4, 28.0, "office", "Residential Life", "020"), (28.0, 36.0, "study", "Study Room", "022"), (36.0, 44.0, "laundry", "Laundry", ""),
                            (44.0, 51.0, "music", "Practice Room", "024"), (51.0, 58.4, "study", "Study Room", "026")):
        D.room((-1, z0, 6.4, z1), t, n, k, door="e.5", w=1.6 if t == "laundry" else 1.0)
    D.room((8.4, 23.9, X0, 32.0), "seminar", "Seminar Room", "018", door="w.5")
    D.room((8.4, 32.0, X0, 39.9), "seminar", "Seminar Room", "019", door="w.5")
    D.room(Polygon([(8.4, 58.4), (X0, 58.4), (X0, 43.1), (10.8, 43.1), (10.8, 47.8), (8.4, 47.8)]), "mailroom", "Mail Room", "", door=(8.4, 53.0))
    D.area((-1, 58.4, 18.4, 64), "commons", "Bike Room", floor="concrete_smooth", ceil_h=0)
    # columns: round, white, later with a steel sleeve
    D.columns([(x, z) for x in COLX for z in COLZ] + [(x, 12.6) for x in (10.2, 18.2, 26.2, 34.2, 42.2, 50.2)] + [(60.6, 17.0), (60.6, 27.4), (67.6, 30.6), (74.4, 20.6)], 0.62, WHITE, round_=True)
    D.set((X0, 26.6, X1, WALLZ), wall_line)
    D.set((X0, 20.4, X1, 26.6), islands)
    D.set((13.6, 0, 57.4, 20.2), seats)
    D.set((57.8, 12.2, 80, 22.9), lobby)
    D.set((57.8, 23.2, 82, 44.2), games)


# ---------------------------------------------------------------- walls, ceilings, columns

def _cut(a, b, holes):
    out = [(a, b)]
    for x0, x1 in holes:
        out = [t for u, v in out for t in ((u, min(v, x0)), (max(u, x1), v)) if t[1] - t[0] > 0.03]
    return out


def long_tiles(m, p, q, y0, y1, mat="int_tile_long", w=1.2, h=0.3, off=0.012, holes=()):
    """Long tiles in a running bond, each a little in front of the wall so that the white joints show. p-q from left to right as the viewer
    sees them; holes: (distance from p, to, y, to)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    r = (q - p) / L
    n = np.array([-r[1], r[0]])
    j = 0.006
    for k in range(int(math.ceil((y1 - y0) / h - 0.01))):
        a, b = y0 + k * h + j, min(y0 + (k + 1) * h, y1) - j
        s = -w * 0.5 * (k % 2)
        while s < L:
            s0, s1 = max(s, 0) + j, min(s + w, L) - j
            s += w
            if s1 - s0 > 0.05:
                for u0, u1 in _cut(s0, s1, [(x0, x1) for x0, x1, lo, hi in holes if lo < b and hi > a]):
                    m.vrect(mat, p + r * u0 + n * off, p + r * u1 + n * off, a, b)


def cove(B, g, y0, t=0.16, k=5.0):
    """Lowered piece of ceiling with a lit slot above its edge."""
    fl = B.floors[1]
    top = fl.y + fl.H
    K.prism(B, 1, g, y0, y0 + t, WHITE, WHITE, WHITE, collide=False)
    inner = g.buffer(-0.22, join_style="mitre")
    K.prism(B, 1, inner, y0 + t, top, WHITE, "", None, collide=False)
    K.prism(B, 1, inner.buffer(0.03, join_style="mitre").difference(inner), y0 + t + 0.03, y0 + t + 0.08, "int_glow_white", "int_glow_white", collide=False)
    x0, z0, x1, z1 = g.bounds
    n = max(1, round((x1 - x0) / 6))
    for i in range(n):
        for z in (z0 - 0.25, z1 + 0.25):
            B.light(x0 + (x1 - x0) * (i + 0.5) / n, y0 + t + 0.1, z, 1, k, 6.0, WARM, (3.0, 0.2), kind=0)


def downlights(B, pts, y, k=4.0, rng=6.0, every=1, r=0.085, soft=False):
    m = B.mesh(1)
    for i, (x, z) in enumerate(pts):
        m.disc("light_warm", x, y - 0.014, z, r, 12, False)
        m.cylinder("metal_white", x, z, y - 0.014, y, r + 0.018, 12)
        if i % every == 0:
            if soft:                                          # hangs free in the room so that the ceiling gets its share
                B.light(x, y - 1.05, z, 1, k * 0.62, rng, WARM, (0.5, 0.5), kind=0)
            else:
                B.light(x, y - 0.06, z, 1, k, rng, WARM, (0.3, 0.3))


def banner(B, c, r0, y0, y1, word, yaws):
    """Black cloth around a column with tall letters below each other."""
    m, r = B.mesh(1), r0 + 0.012
    K.prism(B, 1, K.disc(c[0], c[1], r, 20), y0 + 0.16, y1, "int_wall_charcoal", "int_wall_charcoal", "", collide=False)
    K.prism(B, 1, K.disc(c[0], c[1], r, 20), y0, y0 + 0.16, "int_wall_red", "", "int_wall_red", collide=False)
    h = min((y1 - y0 - 0.4) / len(word), 0.3)
    for yaw in yaws:
        q = np.asarray(c, float) + fwd(yaw) * (r + 0.02)
        for i, ch in enumerate(word):
            B.sign(m, ch, q, -right(yaw), y1 - 0.12 - h * (i + 0.5), h * 0.74, "int_text_white")


def hall(B):
    fl = B.floors[1]
    m, y, top = B.mesh(1), fl.y, fl.y + fl.H
    names = {(18.2, 29.2): "TANDOOR", (26.2, 29.2): "SPICE", (34.2, 29.2): "GRILL", (42.2, 29.2): "ROAST", (50.2, 29.2): "SWEETS",
             (18.2, 20.4): "ROLLS", (34.2, 20.4): "GREENS", (50.2, 20.4): "PIZZA"}
    for g, _ in fl.columns:                                   # steel sleeves and banners
        c = (g.centroid.x, g.centroid.y)
        K.prism(B, 1, K.disc(c[0], c[1], 0.335, 22), y, y + 1.3, STEEL, STEEL, collide=False)
        k = min(names, key=lambda t: abs(t[0] - c[0]) + abs(t[1] - c[1]))
        if abs(k[0] - c[0]) + abs(k[1] - c[1]) < 0.2:
            banner(B, c, 0.31, y + 1.42, y + 3.02 if k[1] < 25 else y + 2.95, names[k], (math.pi / 2, -math.pi / 2, 0.0 if k[1] > 25 else math.pi))
    # red wall, washed with warm light from a slot in the ceiling
    a, b = X0 + 0.1, X1 - 0.1
    long_tiles(m, (b, WALLZ - 0.07), (a, WALLZ - 0.07), y + 0.1, top, holes=[(b - x - 0.59, b - x + 0.59, 0, y + 2.25) for x in DOORS])
    soffit = Polygon([(a, 30.0), (22.0, 30.0), (23.4, 29.7), (37.0, 29.7), (38.4, 30.2), (b, 30.2), (b, WALLZ - 0.62), (a, WALLZ - 0.62)])
    K.prism(B, 1, soffit, y + 2.82, top, WHITE, "", WHITE, collide=False)
    m.box("int_glow_amber", (a + b) / 2, WALLZ - 0.595, y + 3.1, y + 3.16, b - a, 0.03, 0, "")
    for i in range(13):
        B.light(a + (b - a) * (i + 0.5) / 13, y + 3.2, WALLZ - 0.42, 1, 7.0, 4.2, AMBER, (2.8, 0.16))
    downlights(B, [(x, 31.6) for x in np.arange(15.6, 56.6, 1.9)], y + 2.82, 4.2, 5.0, 2)
    # lit clouds over the islands
    cove(B, Polygon([(X0 + 1.2, 21.0), (28.4, 21.0), (29.6, 22.2), (29.6, 25.6), (28.4, 26.4), (X0 + 1.2, 26.4)]), y + 3.05)
    cove(B, Polygon([(31.6, 22.2), (32.8, 21.0), (43.0, 21.0), (43.0, 26.4), (31.6, 26.4)]), y + 3.05)
    cove(B, Polygon([(44.6, 21.0), (54.0, 21.0), (56.0, 23.2), (56.0, 26.4), (44.6, 26.4)]), y + 3.05)
    downlights(B, [(x, z) for x in np.arange(17.0, 55.8, 2.2) for z in (22.6, 25.0) if not 29.0 < x < 32.8 and not 42.5 < x < 45.3], y + 3.05, 4.0, 5.5, 2)
    downlights(B, [(x, 28.0) for x in np.arange(16.0, 56.8, 2.6)], top, 6.0, 7.5, 2, 0.1, True)
    # rooflights and lamps over the tables
    for x0 in (15.6, 24.6, 33.6, 42.6):
        z = lambda x: front(x) + 2.6
        x1 = x0 + 6.4
        g = Polygon([(x0, z(x0)), (x1, z(x1)), (x1, z(x1) + 1.3), (x0, z(x0) + 1.3)])
        m.flat("int_skylight", g, top - 0.012, False)
        K.prism(B, 1, g.buffer(0.09, join_style="mitre").difference(g), top - 0.1, top, "metal_white", "", "metal_white", collide=False)
        for x in np.linspace(x0, x1, 6)[1:-1]:
            m.box("metal_white", x, z(x) + 0.65, top - 0.08, top, 0.05, 1.3, 0, "t")
        B.light((x0 + x1) / 2, top - 0.2, z((x0 + x1) / 2) + 0.65, 1, 13.0, 11.0, (0.93, 0.97, 1.0), (6.0, 1.2))
    downlights(B, [(x, front(x) + s) for x in np.arange(15.5, 57.0, 3.0) for s in (1.2, 5.6, 8.4, 11.2) if front(x) + s < 19.6], top, 5.5, 8.0, 1, 0.1, True)


# ---------------------------------------------------------------- counters

def white_counter(R, line, depth=0.9, h=0.92, face=BIRCH, top=STONE, relief=False, over=0.06):
    """Counter with a thick stone top on a recessed foot. The guests stand on the left hand side of the line in plan."""
    B, key, m, y = R.B, R.key, R.mesh, R.y
    P = [np.asarray(p, float) for p in line]
    strip = lambda w: LineString(P).buffer(w, cap_style="flat", join_style="mitre")
    g = strip(depth / 2)
    K.prism(B, key, strip(depth / 2 - 0.07), y, y + 0.12, "metal_grey", "", collide=False)
    K.prism(B, key, g, y + 0.12, y + h - 0.1, face, "", face, collide=False)
    K.prism(B, key, strip(depth / 2 + over), y + h - 0.1, y + h, top, top, top, collide=False)
    K.prism_col(B, g, y, y + h, TAG["wood"] if face == BIRCH else TAG["concrete"])
    R.take_poly(g, h)
    if not relief:
        return g
    lo, hi = y + 0.16, y + h - 0.13                                   # diamonds in low relief on the guests' side
    for a, b in zip(P, P[1:]):
        L = float(np.hypot(*(b - a)))
        r = (b - a) / L
        n = np.array([-r[1], r[0]])
        o, k = a + n * (depth / 2 + 0.006), max(1, round(L / 0.42))
        w, hh = L / k, (hi - lo) / 2
        Q = lambda s, v, e: np.array((o[0] + r[0] * s + n[0] * e, v, o[1] + r[1] * s + n[1] * e))
        for i in range(k):
            for j in range(2):
                c = Q((i + 0.5) * w, lo + (j + 0.5) * hh, 0.035)
                e = [Q(i * w, lo + (j + 0.5) * hh, 0.0), Q((i + 0.5) * w, lo + j * hh, 0.0), Q((i + 1) * w, lo + (j + 0.5) * hh, 0.0), Q((i + 0.5) * w, lo + (j + 1) * hh, 0.0)]
                for u, v in zip(e, e[1:] + e[:1]):
                    nr = np.cross(v - u, c - u)
                    nr = nr / np.linalg.norm(nr)
                    nr = np.tile(nr if nr @ np.array([n[0], 0, n[1]]) > 0 else -nr, (3, 1))
                    m.tris("plastic_white", [u, v, c], nr, [(0, 0), (1, 0), (0, 1)], m._wind(np.array([u, v, c]), nr, np.array([(0, 1, 2)])))
    return g


def branches(R, p, y, h=1.5, seed=1, n=7, pot=True, r0=0.16):
    """Bare branches, in a tall ribbed vase or not. y above the floor."""
    B, key, m = R.B, R.key, R.mesh
    rnd = np.random.default_rng(seed)
    y = R.y + y
    ph = 0.0
    if pot:
        ph = 0.62
        prof = [(r0 * 0.62, 0.0), (r0 * 0.8, 0.06)] + [(r0 * (0.8 + 0.22 * math.sin(math.pi * t) + 0.018 * (i % 2)), 0.06 + 0.5 * t) for i, t in enumerate(np.linspace(0.05, 1, 12))]
        K.turned(B, key, p, y, prof + [(r0 * 0.72, 0.62), (r0 * 0.6, 0.6)], "int_wall_mustard", 14)

    def twig(a, d, L, r, lev):
        b = a + d * L
        m.tube("bark_brown", tuple(a), tuple(b), r, 4 if lev > 1 else 5)
        if lev < 3:
            for _ in range(2 if lev > 1 else 3):
                v = d + rnd.normal(0, 0.42, 3)
                v[1] = abs(v[1]) * 0.8 + 0.2
                twig(b, v / np.linalg.norm(v), L * rnd.uniform(0.55, 0.8), r * 0.62, lev + 1)
    for _ in range(n):
        d = np.array([rnd.normal(0, 0.3), 1.0, rnd.normal(0, 0.3)])
        twig(np.array([p[0] + rnd.normal(0, 0.03), y + ph - 0.03, p[1] + rnd.normal(0, 0.03)]), d / np.linalg.norm(d), h * 0.36 * rnd.uniform(0.8, 1.15), 0.011, 1)


LINE = (  # x from-to, food, title and lines of the board, hood, front
    ((14.9, 17.3), "salad", "MADE WITHOUT", ("EGG  WHEAT  SOY", "MILK  NUTS  FISH", "SESAME  SHELLFISH"), False, WHITE),
    ((19.1, 24.0), "bread", "CLAY OVEN", ("NAAN ALL DAY", "CHANA MASALA", "CHICKEN SAAG"), False, WHITE),
    ((25.3, 32.4), "hot", "SPICE BOWL", ("RICE  NOODLES  GREENS", "GINGER BEEF", "MAPO TOFU"), True, WHITE),
    ((33.0, 40.2), "hot", "OFF THE GRILL", ("BURGERS ALL DAY", "HALAL CHICKEN", "GRILLED SQUASH"), True, WHITE),
    ((41.6, 47.6), "hot", "ROAST + CARVE", ("TURKEY", "HERB POTATOES", "GLAZED CARROTS"), True, WHITE),
    ((48.2, 55.4), "bread", "BAKED TODAY", ("COOKIES", "APPLE CAKE", "TWO SOUPS"), False, BIRCH))


def wall_line(R):
    """The cooking line in front of the red wall: five stations and the one without allergens."""
    B, m, y = R.B, R.mesh, R.y
    z = FRONT + 0.48
    for (x0, x1), food, title, lines, hood, face in LINE:
        white_counter(R, [(x1, z), (x0, z)], 0.92, 0.92, face, "int_granite_black" if hood else STONE, relief=face == WHITE)
        E.pans(R, [(x1 - 0.3, z + 0.02), (x0 + 0.3, z + 0.02)], 0.925, food, 0.52, 0.38)
        E.guard(R, [(x1 - 0.2, z - 0.16), (x0 + 0.2, z - 0.16)], 0.92, 0.46, 0.17, 0.36)
        E.tray_rail(R, [(x1 - 0.1, z - 0.46), (x0 + 0.1, z - 0.46)], 0.84)
        R.reserve(((x0 + x1) / 2, z - 0.64), x1 - x0, 0.36, 0, 0.9)
        a, b = x0 + 0.2, x1 - 0.2                                      # work top at the wall
        K.counter(B, R.key, [(b, WALLZ - 0.42), (a, WALLZ - 0.42)], y, 0.62, 0.92, STEEL, STEEL, 0.0)
        R.take_poly(rect(a, WALLZ - 0.73, b, WALLZ - 0.1), 0.95)
        w, c = min(1.7, x1 - x0 - 0.6), (x0 + x1) / 2
        L = (x1 - x0) * 0.52
        if hood:
            c = x0 + w / 2 + 0.3
            hx, hz = x1 - L / 2 - 0.35, WALLZ - 0.74
            m.box(STEEL, hx, hz, y + 2.25, y + 2.82, L, 1.1, 0, "t")
            m.box(STEEL, hx, hz, y + 2.02, y + 2.25, L + 0.12, 1.2, 0, "")
            m.box("metal_black", hx, hz, y + 2.012, y + 2.02, L - 0.1, 1.0, 0, "t")
            B.light(hx, y + 1.98, hz, R.key, 3.0, 3.6, (1.0, 0.86, 0.68), (L * 0.7, 0.12))
            m.box("rubber_black", hx, WALLZ - 0.42, y + 0.92, y + 0.95, L * 0.8, 0.5, 0, "b")            # hot plate
        for j in range(max(1, int((b - a - (L if hood else 0)) / 1.6))):
            E.machine(R, (a + 0.8 + 1.6 * j, WALLZ - 0.42), 0.0, "drink")
        E.board(R, (c, WALLZ - 0.11), (-1, 0), 1.66, w, 0.62, title, lines, mat="int_wall_navy")
    for x in DOORS:
        R.clear((x, WALLZ - 1.6), 1.0, 3.6)
    for x in (20.6, 21.9):                                             # clay ovens
        K.turned(B, R.key, (x, 32.35), y, [(0.36, 0), (0.42, 0.3), (0.4, 0.75), (0.3, 0.95), (0.2, 0.98), (0.17, 0.9)], "terracotta_panel", 18)
        B.col.box(x, 32.35, y, y + 0.95, 0.7, 0.7, 0, TAG["concrete"])
        R.reserve((x, 32.35), 0.86, 0.86, 0, 1.0)
        B.light(x, y + 1.15, 32.35, R.key, 0.9, 2.4, AMBER, (0.3, 0.3), kind=0)
    for i, x in enumerate((26.0, 26.4, 34.0, 34.4, 42.4, 42.8)):       # stacks of plates
        E.plates(R, (x, z + 0.335), 0.92, i, "plastic_white" if i % 4 < 2 else "plastic_red")


def islands(R):
    """Pizza, salad and sushi stand free between the walk and the tables."""
    B, m, y = R.B, R.mesh, R.y
    z0, z1 = 21.9, 25.7
    ring = lambda x0, x1, o: [(x0 + o, z0 + 1.35), (x0 + o, z1 - o), (x1 - o, z1 - o), (x1 - o, z0 + o), (x0 + o, z0 + o)]      # the gap lets the cooks in
    # pizza: birch with a thick white top, vases with branches on the corner towards the entrance
    x0, x1 = 45.0, 54.6
    white_counter(R, ring(x0, x1, 0.45))
    E.pans(R, [(x0 + 1.4, z1 - 0.45), (x1 - 3.4, z1 - 0.45)], 0.925, "pizza", 0.56, 0.6)
    E.guard(R, [(x0 + 1.2, z1 - 0.28), (x1 - 3.2, z1 - 0.28)], 0.92, 0.42)
    E.tray_rail(R, [(x0 + 1.0, z1), (x1 - 3.2, z1)], 0.84)
    pizza_oven(R, (48.6, 23.5))
    for i, (a, b, s) in enumerate(((x1 - 0.62, z1 - 0.5, 1.0), (x1 - 1.35, z1 - 0.42, 0.78), (x1 - 0.5, z1 - 1.35, 0.7))):
        branches(R, (a, b), 0.92, 1.5 * s, 11 + i, 7, True, 0.15 * s)
    for x in (x1 - 2.4, x0 + 2.0, x0 + 4.0):
        m.tube("metal_black", (x, y + 2.42, z1 - 0.6), (x, y + 3.05, z1 - 0.6), 0.006, 4)
        m.cylinder(STEEL, x, z1 - 0.6, y + 2.1, y + 2.42, 0.05, 10)
        m.disc("light_warm", x, y + 2.1, z1 - 0.6, 0.045, 10, False)
        B.light(x, y + 2.05, z1 - 0.6, R.key, 2.0, 3.6, WARM, (0.15, 0.15))
    # salad: chilled cases on both sides, green pots with branches at the ends
    x0, x1 = 32.2, 41.4
    white_counter(R, ring(x0, x1, 0.45), 0.9, 0.86, "metal_panel_silver")
    for a, b in (((x0 + 1.0, z1 - 0.45), (x1 - 1.0, z1 - 0.45)), ((x1 - 1.0, z0 + 0.45), (x0 + 1.6, z0 + 0.45))):
        n = np.array([0.0, 0.2 if b[0] > a[0] else -0.2])
        E.pans(R, [a, b], 0.865, "salad", 0.6, 0.34)
        E.guard(R, [np.array(a) + n, np.array(b) + n], 0.86, 0.5, 0.14, 0.44)
    for i, p in enumerate(((x0 + 0.5, z1 - 0.5), (x1 - 0.5, z1 - 0.5), (x1 - 0.5, z0 + 0.5))):
        K.turned(B, R.key, p, y + 0.86, [(0.12, 0), (0.2, 0.12), (0.21, 0.24), (0.16, 0.34), (0.18, 0.36), (0.15, 0.33)], "int_wall_green", 14)
        branches(R, p, 1.16, 1.2, 31 + i, 6, False)
    # sushi: counter with stools on both long sides, paper lamps above
    x0, x1 = 18.9, 28.6
    white_counter(R, ring(x0, x1, 0.4), 0.8, 1.0, "wood_panel_walnut")
    E.pans(R, [(x0 + 1.4, z1 - 0.3), (x1 - 1.4, z1 - 0.3)], 1.0, "fruit", 0.3, 0.3)
    E.guard(R, [(x0 + 1.3, z1 - 0.16), (x1 - 1.3, z1 - 0.16)], 1.0, 0.3, 0.08, 0.3)
    for a, b in (((x0 + 1.0, z1 + 0.32), (x1 - 0.9, z1 + 0.32)), ((x1 - 0.9, z0 - 0.32), (x0 + 1.0, z0 - 0.32))):
        a, b = np.array(a), np.array(b)
        k = int(np.hypot(*(b - a)) / 0.74)
        for i in range(k):
            R.put(S.have("stool_bar_red", "stool_bar"), a + (b - a) * (i + 0.5) / k, R.rnd.uniform(0, 6), pad=-0.04)
    for x in np.arange(x0 + 1.4, x1 - 0.8, 1.7):
        m.tube("metal_black", (x, y + 2.38, z1 - 0.4), (x, y + 3.05, z1 - 0.4), 0.006, 4)
        K.turned(B, R.key, (x, z1 - 0.4), y + 2.06, [(0.05, 0.0), (0.17, 0.08), (0.19, 0.17), (0.15, 0.27), (0.05, 0.33)], "light_warm", 14)
        B.light(x, y + 2.0, z1 - 0.4, R.key, 1.7, 4.0, WARM, (0.25, 0.25))
    # drinks at the west end
    K.counter(B, R.key, [(15.2, 22.2), (15.2, 26.2)], y, 0.8, 0.92, BIRCH, "int_granite_black")
    R.take_poly(rect(14.8, 22.2, 15.6, 26.2), 1.5)
    for z, k in ((22.75, "drink"), (23.6, "coffee"), (24.55, "cereal"), (25.6, "soup")):
        E.machine(R, (15.1, z), math.pi / 2, k)


def pizza_oven(R, p):
    """Oven clad in small dark tiles with a wide mouth towards the walk; its flue goes up into the ceiling."""
    B, m, y = R.B, R.mesh, R.y
    if S.have("oven_pizza"):
        K.prism(B, R.key, K.disc(p[0], p[1] - 0.35, 0.26, 16), y + 1.95, y + 3.05, STEEL, "", collide=False)
        return E.oven(R, p, math.pi)
    K.prism(B, R.key, K.disc(p[0], p[1], 0.98, 26), y, y + 1.95, "int_tile_black", STEEL)
    K.prism(B, R.key, K.disc(p[0], p[1], 0.3, 16), y + 1.95, y + 3.05, STEEL, "", collide=False)
    m.box(STEEL, p[0], p[1] + 0.93, y + 1.02, y + 1.52, 1.1, 0.16, 0, "")
    m.vrect("int_glow_amber", (p[0] - 0.42, p[1] + 1.02), (p[0] + 0.42, p[1] + 1.02), y + 1.1, y + 1.42)
    m.box(STONE, p[0], p[1] + 1.1, y + 0.96, y + 1.02, 1.3, 0.34, 0, "")
    B.light(p[0], y + 1.25, p[1] + 1.35, R.key, 2.2, 3.4, (1.0, 0.5, 0.2), (0.4, 0.3), kind=0)
    R.reserve(p, 2.0, 2.4, 0, 2.0)


# ---------------------------------------------------------------- tables, lobby, games

def seats(R):
    """From the entrance to the west: tables for two and four, long tables, high tables, sofas; a counter with stools along the glass."""
    B, stool = R.B, S.have("stool_bar_red", "stool_bar")
    S.window_bar(R, 6.0, 0.3, stool=stool, top=STONE)
    for i, x in enumerate(np.arange(45.0, 56.4, 2.25)):
        two = bool(i % 3)
        for z in np.arange(front(x) + 2.7, 19.2, 2.35):
            if K.table(R, (x, z), 0, 0.95 if two else 1.2, 0.85, 0.74, "plastic_white", STEEL, pad=-0.12):
                F.chairs_at(R, ("chair_cafe", "chair_cafe_wood")[i % 2], np.array([x, z]), 0, 0.95 if two else 1.2, 0.85, "fb", 1 if two else 2, pull=-0.02)
    for x in (31.6, 34.6, 37.6, 40.6):                                    # communal tables
        for z in (front(x) + 4.4, front(x) + 8.4):
            if z < 18.4 and K.table(R, (x, z), math.pi / 2, 3.2, 0.95, 0.74, BIRCH, "metal_black", pad=-0.1):
                F.chairs_at(R, ("chair_cafe_wood", "chair_cafe_black")[int(x) % 2], np.array([x, z]), math.pi / 2, 3.2, 0.95, "fb", 5, pull=-0.02)
    for x in (22.6, 25.0, 27.6):                                          # high tables
        for z in np.arange(front(x) + 3.0, 18.8, 2.6):
            if K.table(R, (x, z), math.pi / 2, 1.8, 0.75, 1.06, "plastic_white", "metal_black"):
                F.chairs_at(R, stool, np.array([x, z]), math.pi / 2, 1.8, 0.75, "fb", 2)
    for x, z, a, c in ((16.0, front(16) + 3.4, 0.0, "teal"), (19.4, front(19) + 3.4, 0.0, "yellow"), (15.8, front(16) + 8.2, math.pi, "black"), (19.6, front(19) + 8.0, math.pi, "orange")):
        F.sofa_group(R, np.array([x, z]), a, c)
    for x in (30.0, 43.4):
        for z in (front(x) + 3.4, front(x) + 6.6):
            if R.put_box((x, z), 0.5, 0.5, 0, 1.0):
                K.prism(B, R.key, K.disc(x, z, 0.24, 16), R.y, R.y + 0.7, "plastic_white", "int_wall_charcoal")
                branches(R, (x, z), 0.68, 1.9, int(x * 7 + z), 8, False)
    F.bins(R, np.array([29.6, 19.4]))
    F.bins(R, np.array([44.0, 19.4]))


def lobby(R):
    """Desk and gates of the dining hall on the west side, sofas in the middle."""
    B, m, y = R.B, R.mesh, R.y
    white_counter(R, [(60.6, 19.4), (58.6, 19.4), (58.6, 21.9)], 0.7, 1.02)
    R.put("chair_task", (59.8, 20.9), 0.0, check=False)
    B.prop("register_top", 58.7, 20.4, -math.pi / 2, y + 1.02, R.key)
    K.gates(R, (58.2, 18.4), (58.2, 14.6), 3)
    E.fascia(R, (60.0, 14.4), (60.0, 21.8), 2.5, 0.5, "DINING HALL", "int_wall_charcoal", t=0.12)
    F.sofa_group(R, np.array([64.2, 17.4]), math.pi / 2, "teal")
    F.sofa_group(R, np.array([69.6, 19.8]), math.pi, "orange")
    for p in ((62.6, 21.8), (71.6, 21.6), (64.0, 14.8)):
        R.put("plant_pot", p)
    S.things(R, "notice_board", "kiosk_info")
    F.posters(R, 3)


def games(R):
    for p in ((66.0, 27.0), (71.0, 27.4)):
        K.pool_table(R, p, 0.0)
    R.put("ping_pong", (62.4, 33.2), 0.3)
    R.put("ping_pong", (70.6, 34.2), 0.3)
    F.sofa_group(R, np.array([75.0, 24.6]), -math.pi / 2, "black")
    F.sofa_group(R, np.array([66.8, 40.4]), math.pi, "yellow")
    S.things(R, "vending", "vending", "notice_board", "shelf_low", "screen_tv")
    F.posters(R, 3)
    F.bins(R)
