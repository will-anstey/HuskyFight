"""Furniture and fittings of the Curry Student Center; the storeys themselves are in interior_curry.py."""
import math

import numpy as np
import shapely
from shapely.geometry import Polygon

import interior_food as E
import interior_furnish as F
import interior_kit as K
import interior_sets as S
from interior_geom import TAG, fwd, rect, right, triangulate, yaw_of

AX0, AX1, AZ0, AZ1 = 22.6, 42.6, 9.6, 50.0                   # the atrium
RX0, RX1, RZ0, RZ1 = 20.2, 45.0, 7.2, 52.6                   # outer edge of the balconies around it
PIT, DEEP = (30.6, 14.0, 42.6, 38.0), 0.9
BOX = (22.6, 22.0, 29.6, 36.0)                               # meeting rooms that hang into the atrium, two storeys
S1 = (23.1, 25.2, 15.2)                                      # stair from the quad to the first balcony: x0, x1, z of its foot
COLX, COLZ = (22.5, 42.7), (11.0, 20.0, 29.0, 38.0, 46.5)
MID = [(29.3, 22.45), (29.3, 29.0), (29.3, 35.55)]           # columns under the box
VX, WX, ZZ = (25.55, 22.95), (28.1, 25.5), [13.0 + 4.55 * i for i in range(7)]
V = [(VX[i % 2], z) for i, z in enumerate(ZZ)]               # zig-zag of the counters
W = [(WX[i % 2], z) for i, z in enumerate(ZZ)]               # and of the kitchen wall behind them
RED, BIRCH, WHITE, DARK = "drywall_red", "int_wood_birch", "drywall_white", "int_wall_charcoal"
STEP1, STEP2 = 12.4, 6.0                                     # edges at which the dining room steps down
LOW, MIDL = 0.6, 0.3


def food_columns():
    return [(14.3, z) for z in (14.4, 20.2, 26.0, 31.8, 37.6, 43.4)] + [(6.42, z) for z in (22.6, 28.4, 34.2, 40.0)]


def around(R, p, r, n, chair, a0=0.0, pad=-0.05):
    """n chairs in a circle, looking at p."""
    p = np.asarray(p, float)
    for i in range(n):
        t = a0 + 2 * math.pi * i / n
        q = p + np.array([math.cos(t), math.sin(t)]) * r
        R.put(chair[i % len(chair)] if isinstance(chair, tuple) else chair, q, yaw_of(p - q) + R.rnd.uniform(-0.15, 0.15), pad=pad)


def cube(R, p, mat=BIRCH, w=0.46):
    if R.put_box(p, w, w, 0.3, 0.42):
        R.solid_box(mat, p, 0, 0.42, w, w, 0.3, mark=False)


# ---------------------------------------------------------------- ground floor

def info(R):
    """Desk at the entrance with a sign above it."""
    B, y = R.B, R.y
    line = [(15.2, 4.2), (18.6, 4.2), (19.6, 3.2), (19.6, 1.6)]
    K.counter(B, R.key, line, y, 0.7, 1.06, RED, "marble_light")
    R.take_poly(K.path(line, 0.75), 1.1)
    K.prism(B, R.key, K.path([(15.3, 3.72), (18.4, 3.72)], 0.45), y + 0.72, y + 0.75, "int_wood_white", collide=False)
    for x in (16.0, 17.8):
        R.mesh.box("plastic_black", x, 3.74, y + 0.8, y + 1.12, 0.5, 0.035, 0)
        R.mesh.vrect("screen_on", (x + 0.23, 3.72), (x - 0.23, 3.72), y + 0.83, y + 1.1)
        R.put("chair_task", (x, 3.0), math.pi, check=False)
    B.sign(R.mesh, "INFORMATION", (16.9, 4.2 + 0.36), (1, 0), y + 0.62, 0.24, "int_text_white")
    E.fascia(R, (15.0, 4.6), (19.2, 4.6), 2.3, 0.4, "CAMPUS CROSSROADS", RED)
    S.things(R, "notice_board", "shelf_low", "shelf_low")
    R.put("plant_pot", (14.9, 5.3))


def concourse(R):
    """Tables of student clubs along the wall, benches, bins."""
    B, y = R.B, R.y
    names = ("CHESS CLUB", "SKI TEAM", "ROBOTICS", "GARDEN CLUB", "A CAPPELLA", "FILM NIGHT")
    for i, x in enumerate((24.6, 27.0, 33.9, 36.4, 41.0, 43.4)):
        p = np.array([x, 8.0])
        if not K.table(R, p, 0, 1.8, 0.7, 0.74, "plastic_white", "metal_grey"):
            continue
        R.mesh.box(("fabric_navy", "fabric_red", "int_fabric_teal", "int_fabric_green", "int_fabric_mustard", "int_fabric_pink")[i], p[0], p[1] + 0.02, y + 0.1, y + 0.748, 1.84, 0.76, 0, "b")
        B.sign(R.mesh, names[i], (p[0], p[1] + 0.405), (1, 0), y + 0.45, 0.13, "int_text_white")
        for sg in (-0.45, 0.45):
            R.put("chair_cafe_black", (p[0] + sg, p[1] - 0.55), math.pi, pad=-0.05)
        for j in range(3):
            R.mesh.box(("paper_white", RED, "drywall_yellow")[j], p[0] - 0.6 + j * 0.55, p[1], y + 0.748, y + 0.76 + 0.02 * j, 0.21, 0.28, 0.2 * j, "b")
    for x in (18.4, 30.6, 47.6):
        R.put("bench_campus_wood", (x, 11.3), 0)
    for x in (20.4, 49.8):
        F.bins(R, np.array([x, 11.0]))
    R.put("kiosk_info", (21.6, 11.2), math.pi)
    for e in R.walls(2.0):
        if e.n[1] > 0.9:
            R.on_wall("screen_tv", [e], 1)


def ne_lobby(R):
    S.things(R, "vending", "vending", "notice_board", "shelf_low")
    F.sofa_group(R, np.array([57.6, 8.6]), math.radians(200), "grey")
    R.put("plant_pot", (59.4, 11.2))
    R.put("bench_campus_wood", (53.2, 4.0), math.pi / 2)


STALLS = (dict(name="SLICE HALL", front="int_tile_red", sign=RED, kind="pizza", titles=("BY THE SLICE", "WHOLE PIES"), menu=("CHEESE  3.5", "GARDEN  4.0", "PEPPER STEAK  4.5", "GARLIC KNOTS  3", "WHITE PIE  4.5", "SODA  2"), oven_=True),
          dict(name="TANDOOR + TIN", front="int_tile_yellow", sign="int_wall_orange", kind="hot", titles=("BOWLS", "BREADS"), menu=("CHICKEN TIKKA  9.5", "NAAN  2", "PANEER  9", "GARLIC NAAN  2.5", "LENTILS  7.5", "MANGO LASSI  4")),
          dict(name="PACIFIC BOWL", front="wood_dark", sign="int_wall_petrol", kind="hot", titles=("BUILD A BOWL", "SAUCES"), menu=("RICE OR NOODLES", "GINGER SOY", "SALMON  10.5", "SESAME", "TOFU  9", "CHILI LIME")),
          dict(name="CLUCK STREET", front="int_tile_black", sign="int_wall_mustard", kind="bread", ink="int_text_dark", titles=("CRISPY", "SIDES"), menu=("3 TENDERS  7", "FRIES  3", "SANDWICH  8", "SLAW  2.5", "SPICY  8.5", "BISCUIT  2")),
          dict(name="LONG ROLL SUBS", front="int_wood_white", sign="int_wall_green", kind="salad", titles=("SMALL OR LARGE", "EXTRAS"), menu=("TURKEY CLUB  8", "CHIPS  2", "STEAK + CHEESE  9", "SOUP  4", "VEGGIE  7", "COOKIE  1.5")),
          dict(name="OLIVE + FIRE", front="int_tile_teal", sign="int_wall_navy", kind="salad", titles=("PLATES", "WRAPS"), menu=("CHICKEN  9.5", "FALAFEL  8", "LAMB  11", "CHICKEN  9", "MEZZE  8", "HUMMUS  5")))


def counters(R):
    """Six counters in a zig-zag, high tables between them and the dining room."""
    y = R.y
    for i, k in enumerate(STALLS):
        a, b = np.array(V[i], float), np.array(V[i + 1], float)
        r = (b - a) / np.hypot(*(b - a))
        n = np.array([-r[1], r[0]])
        k, door = dict(k), i in (2, 5)                                 # the kitchen doors are behind these two
        off = 0.55 * float((np.array(W[i], float) - a) @ r)            # the wall behind is the same zig-zag further east, so each of its pieces lies more to one side
        E.station(R, a + r * 0.5, b - r * 0.5, back=2.12, backbar=not door, hoods=0 if door else 1, along=off, **k)
        if k.get("oven_"):
            E.oven(R, a + r * (1.7 + off) - n * 1.45, yaw_of(n))
        for s in (-1.5, 0.0, 1.5):
            R.fixture((a + b) / 2 + r * s - n * 0.62, "pendant", 0, 2.4)      # above the food, behind the sign
        R.clear((a + b) / 2 + n * 1.6, 4.6, 1.5, math.atan2(r[1], r[0]))
    for i, z in enumerate((15.6, 18.0, 22.0, 24.4, 27.8, 30.2, 33.6, 36.0, 39.4)):       # high tables with lime tops
        for x in (17.4,) if i % 2 else (16.7, 19.6):
            if K.table(R, (x, z), 0, 1.7, 0.72, 1.06, "int_wall_lime", "metal_brushed"):
                F.chairs_at(R, "stool_bar", np.array([x, z]), 0, 1.7, 0.72, "fb", 2)
    for z in (13.2, 44.6):
        for i, k in enumerate(("trash_bin", "recycling_bin", "trash_bin")):
            R.put(k, (15.4 + 0.6 * i, z))
    for p in ((20.6, 13.1), (21.6, 44.8), (18.2, 44.6)):
        R.put("plant_pot", p)
    for z in (43.6, 45.4):
        R.put(S.have("tray_return", "shelf_low"), (27.4, z), -math.pi / 2)
    for c in food_columns():
        K.panel_column(R.B, R.key, c, 0.66, y if c[0] > STEP1 else y - MIDL, R.B.floors[1].y + 3.35, RED if c[1] > 25 or c[0] < 10 else "metal_panel_silver")


def dining_mid(R):
    """Long tables with lime tops under the mezzanine."""
    K.steps(R.B, R.key, (STEP1, 46.9), (STEP1, 12.3), (-1, 0), R.B.floors[1].y, 2, 0.15, 0.36, "int_slate_tile")
    for j, z in enumerate(np.arange(14.3, 46.4, 2.55)):
        for i, x in enumerate((7.65, 10.85)):
            if K.table(R, (x, z), 0, 1.95, 0.8, 0.74, "int_wall_lime" if (i + j) % 3 else "plastic_white", "metal_black", pad=-0.12):
                F.chairs_at(R, ("chair_cafe_black", "chair_cafe")[(i + j) % 2], np.array([x, z]), 0, 1.95, 0.8, "fb", 3, pull=-0.02)


def dining_low(R):
    """Round red tables along the glass, lamps on long cords."""
    B = R.B
    K.steps(B, R.key, (STEP2, 40.8), (STEP2, 17.3), (-1, 0), B.floors[1].y - MIDL, 2, 0.15, 0.36, "int_slate_tile")
    R.reserve((2.0, 21.8), 2.2, 4.2, 0, 3.0)
    R.reserve((3.6, 19.1), 5.2, 2.2, 0, 3.0)
    R.clear((2.0, 24.6), 2.0, 1.6)
    for j, z in enumerate(np.arange(25.9, 40.4, 2.15)):
        for i, x in enumerate((1.65, 4.1)):
            p = np.array([x, z + (0.6 if i else 0)])
            if K.table(R, p, 0, 0.95, 0.95, 0.74, RED, "metal_brushed", round_=True, pad=-0.16):
                around(R, p, 0.6, 4, "chair_cafe_black", 0.6)
    top = B.floors[2].y + B.floors[2].H
    for z in np.arange(19.5, 40.5, 3.4):
        for x in (1.8, 4.2):
            if z > 24 or x > 3:
                K.hang(B, R.key, x, z, top, B.floors[1].y + 4.0 + 0.7 * math.sin(z * 1.7 + x), 0.24, 0.3, 11.0, 9.0, "metal_white")


def quad_lobby(R):
    F.sofa_group(R, np.array([14.4, 56.0]), math.pi, "black")
    F.sofa_group(R, np.array([18.4, 48.6]), math.pi, "orange")
    S.things(R, "notice_board", "vending", "vending")
    R.put("kiosk_info", (17.6, 56.6), 0)
    for p in ((13.0, 47.9), (19.6, 56.9), (12.7, 56.8)):
        R.put("plant_pot", p)
    F.bins(R, np.array([19.8, 50.0]))


def south_hall(R):
    S.things(R, "water_fountain", "notice_board", "shelf_low")
    R.put("bench_campus_wood", (24.6, 50.7), 0)
    F.posters(R, 3)


def after_hours(R):
    """Coffee bar by day, club with a small stage by night."""
    B, y, m = R.B, R.y, R.mesh
    x0, z0, x1, z1 = R.net.bounds
    b, c = np.array([x1 - 8.6, z1]), np.array([x1, z1 - 4.6])          # triangular stage in the corner
    g = Polygon([(x1, z1), tuple(b), tuple(c)])
    K.prism(B, R.key, g, y, y + 0.45, "wood_dark", "wood_floor_oak")
    R.take_poly(g, 2.0)
    L = float(np.hypot(*(c - b)))
    d = (c - b) / L
    n = np.array([-d[1], d[0]])
    n = n if n @ (np.array([x0, z0]) - b) > 0 else -n                  # towards the room
    a = math.atan2(d[1], d[0])
    m.beam("int_glow_purple", (b[0] + n[0] * 0.03, y + 0.4, b[1] + n[1] * 0.03), (c[0] + n[0] * 0.03, y + 0.4, c[1] + n[1] * 0.03), 0.05, 0.05)
    for t in (0.3, 0.72):                                             # a step on the front
        q = b + d * L * t + n * 0.18
        m.box("wood_dark", q[0], q[1], y, y + 0.22, 1.2, 0.34, a, "b")
        B.col.box(q[0], q[1], y, y + 0.22, 1.2, 0.34, a, TAG["wood"])
        R.clear(q, 1.4, 1.6, a)
    R.put("piano", (x1 - 1.6, z1 - 1.3), math.radians(-35), y=0.45, check=False)
    for p in ((x1 - 4.6, z1 - 0.7), (x1 - 0.7, z1 - 3.2)):
        m.box("plastic_black", p[0], p[1], y + 0.45, y + 1.35, 0.5, 0.45, math.radians(-40))
    E.station(R, (x0 + 2.0, z0 + 2.3), (x0 + 7.6, z0 + 2.3), "MIDNIGHT ROAST", "wood_panel_walnut", "int_wall_purple", "int_marble_black", "bread", back=2.1, titles=("COFFEE", "TEA", "SNACKS"), rail=False,
              menu=("DRIP  3", "GREEN  3", "MUFFIN  3", "LATTE  4.5", "CHAI  4", "BAGEL  3.5", "MOCHA  5", "MINT  3", "COOKIE  2"), hoods=0, fascia_y=2.36)
    for i, e in enumerate(R.walls(3.0)):                               # screens and lines of light
        if abs(e.n[0]) > 0.9 or e.n[1] > 0.9:
            R.on_wall("screen_tv", [e], 2)
        for s0, s1 in e.free(2.6, 3.1, 0.1):
            u, v = e.at(s0, 0.03), e.at(s1, 0.03)
            m.beam(("int_glow_purple", "led_blue")[i % 2], (u[0], y + 2.85, u[1]), (v[0], y + 2.85, v[1]), 0.04, 0.04)
    for i, (x, z) in enumerate((x, z) for z in (z0 + 5.6, z0 + 7.9, z0 + 10.0) for x in np.arange(x0 + 1.6, x1 - 1.6, 2.35)):
        if K.table(R, (x, z), 0, 0.8, 0.8, 0.74, "int_marble_black", "metal_black", round_=True):
            around(R, (x, z), 0.68, 3 + i % 2, ("chair_cafe_black", "chair_cafe_wood")[i % 2], i)
    for x in np.arange(x0 + 2.2, x1 - 1, 3.4):
        for z in (z0 + 4.4, z0 + 8.6):
            R.fixture((x, z), "globe", 0, 2.6, (1.0, 0.78, 0.6))
    for x, z, col in ((x1 - 3.4, z1 - 2.4, (0.55, 0.3, 1.0)), (x1 - 1.6, z1 - 1.4, (0.3, 0.55, 1.0)), (x0 + 12.0, z0 + 6.0, (0.6, 0.35, 1.0)), (x0 + 5, z1 - 1.5, (0.3, 0.5, 1.0))):
        B.light(x, y + 2.9, z, R.key, 5.0, 8.0, col, (0.3, 0.3), kind=0)


CLOTH = ("fabric_red", "fabric_red", "int_fabric_charcoal", "int_fabric_white", "fabric_navy", "fabric_grey")


def store(R):
    """Campus store: folded and hanging clothes, books, a register near each door."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    for i, x in enumerate(np.arange(x0 + 3.0, x1 - 2.0, 3.1)):
        p = np.array([x, z0 + 3.5])
        if i % 3 == 1:
            K.gondola(R, p, 1.2, 0, 1.4, "wood_oak")
        elif K.table(R, p, 0, 1.7, 0.95, 0.72, "wood_oak", "metal_black"):
            for a in range(8):
                m.box(CLOTH[(a * 5 + i) % 6], p[0] - 0.6 + 0.4 * (a % 4), p[1] - 0.22 + 0.44 * (a // 4), y + 0.72, y + 0.82 + 0.07 * R.rnd.random(), 0.32, 0.36, 0, "b")
    for e in R.walls(3.0):                                            # racks along the back wall
        if e.n[1] < 0.9:
            continue
        for s0, s1 in e.free(0, 2.1, 0.4):
            k = int((s1 - s0) / 2.6)
            for i in range(k):
                s = s0 + (s1 - s0) * (i + 0.5) / k
                c = e.at(s, 0.42)
                if i % 3 == 2:
                    R.stand(e, "shelf_books", s)
                    continue
                if not R.put_box(c, 2.3, 0.7, 0, 1.6):
                    continue
                for yy in (0.85, 1.75):
                    m.tube("metal_black", (c[0] - 1.1, y + yy, c[1]), (c[0] + 1.1, y + yy, c[1]), 0.014, 5)
                    for j in range(15):
                        m.box(R.rnd.choice(CLOTH), c[0] - 0.98 + j * 0.14, c[1], y + yy - 0.72, y + yy - 0.04, 0.05, 0.46, 0.0, "b")
                for sg in (-1.12, 1.12):
                    m.tube("metal_black", (c[0] + sg, y, c[1]), (c[0] + sg, y + 1.8, c[1]), 0.018, 5)
                B.col.box(c[0], c[1], y, y + 1.75, 2.3, 0.5, 0, TAG["fabric"])
    for x in (x0 + 1.4, x1 - 2.0):
        z = z1 - 2.2
        if R.put_box((x, z), 1.9, 0.7, 0, 1.0):
            K.counter(B, R.key, [(x - 0.9, z), (x + 0.9, z)], y, 0.65, 0.96, "int_wood_white", "marble_light")
            B.prop("register_top", x, z, 0, y + 0.96, R.key)
    B.sign(m, "CAMPUS STORE", ((x0 + x1) / 2, z0 + 0.03), (1, 0), y + 2.45, 0.34, "int_text_dark")


def market_(R):
    """Small shop: coolers at the back, shelves, a counter."""
    B, y = R.B, R.y
    for e in sorted(R.walls(4.0), key=lambda e: -e.at(e.L / 2)[1])[:1]:
        for a, b in e.free(0, 2.2, 0.3):
            K.coolers(R, e, a, b)
    for x in (30.4, 32.7, 35.0, 37.3):
        K.gondola(R, (x, 17.0), 3.0, math.pi / 2)
    if R.put_box((34.8, 13.9), 2.9, 0.7, 0, 1.0):
        K.counter(B, R.key, [(33.4, 13.9), (36.2, 13.9)], y, 0.65, 0.96, "int_wood_white", "marble_light")
        for x in (34.0, 35.5):
            B.prop("register_top", x, 13.9, math.pi, y + 0.96, R.key)
    E.fascia(R, (33.2, 14.2), (36.4, 14.2), 2.02, 0.32, "THE MARKET", "int_wall_green")


# ---------------------------------------------------------------- the quad

def white_table(R, p, w=0.85, n=4, top="plastic_white", chair="chair_cafe_white"):
    if K.table(R, p, 0.0, w, w, 0.74, top, "metal_grey", pad=-0.18):    # chairs are pushed in
        around(R, p, w / 2 + 0.07, n, chair)


def tables(R):
    """Rows of white tables on the main floor, the birch desk with two touch screens beside the stair."""
    for x, z in MID:                                                   # posts of the red gates
        R.reserve((AX0 + 0.57, z), 0.5, 1.1, 0, 3.0)
        R.reserve((x + 0.2, z), 0.6, 1.1, 0, 3.0)
    R.clear(((S1[0] + S1[1]) / 2, S1[2] + 1.0), 2.6, 2.0)
    kiosk(R, (27.4, 17.0))
    for z in (19.6, 24.4, 26.6, 31.4, 33.4, 37.8, 40.0, 42.2, 44.5):
        for x in (24.6, 26.9) if z < 36.5 else (24.4, 26.8, 29.2):
            white_table(R, (x, z))
    x = PIT[0] - 0.32
    for a, b in ((14.2, 20.0), (32.0, 37.8)):                          # birch counters along the edge of the Pit
        S.bar(R, ((x, b), (x, a)), stool=S.have("stool_bar_red", "stool_bar"), top=BIRCH, side=1)
    totem(R, (24.0, 46.6), math.radians(150))


def kiosk(R, p):
    """Birch desk with two large tilted touch screens."""
    m, y, p = R.mesh, R.y, np.asarray(p, float)
    if not R.put_box(p, 2.6, 0.9, 0, 1.3):
        return
    m.box(BIRCH, p[0], p[1], y, y + 0.86, 2.5, 0.55, 0, "b")
    m.box(RED, p[0], p[1] + 0.02, y, y + 0.1, 2.52, 0.56, 0, "b")
    R.B.col.box(p[0], p[1], y, y + 1.0, 2.5, 0.6, 0, TAG["wood"])
    for sg in (-0.62, 0.62):
        a, b = np.array([p[0] + sg - 0.52, y + 0.88, p[1] + 0.34]), np.array([p[0] + sg + 0.52, y + 0.88, p[1] + 0.34])
        u, uv = np.array([0, 0.62, -0.5]), ((0, 1), (1, 1), (1, 0), (0, 0))
        n = np.cross(b - a, u)
        n, e, f = n / np.linalg.norm(n), (b - a) / np.linalg.norm(b - a), u / np.linalg.norm(u)
        m.quad("plastic_black", a, b, b + u, a + u, tuple(n), uv)
        m.quad("plastic_black", b - n * 0.05, a - n * 0.05, a + u - n * 0.05, b + u - n * 0.05, tuple(-n), uv)
        k = 0.05
        m.quad("screen_on", *[v + n * 0.004 for v in (a + e * k + f * k, b - e * k + f * k, b + u - e * k - f * k, a + u + e * k - f * k)], tuple(n), uv)
        for o in (a, b):
            m.tube("metal_brushed", tuple(o - n * 0.03), (o[0], y + 0.8, o[2] - 0.16), 0.014, 5)
    R.B.light(p[0], y + 1.5, p[1] + 0.5, R.key, 0.9, 3.0, (0.8, 0.88, 1.0), (1.6, 0.6), kind=0)


def totem(R, p, yaw, w=1.1, h=2.35):
    """Upright screen with bands of red and pink."""
    p, m, y = np.asarray(p, float), R.mesh, R.y
    if not R.put_box(p, w, 0.4, yaw, h):
        return
    f, r = fwd(yaw), right(yaw)
    m.box("plastic_black", p[0], p[1], y, y + h, w, 0.16, yaw, "b")
    R.B.col.box(p[0], p[1], y, y + h, w, 0.18, yaw, TAG["metal"])
    for sg in (1, -1):
        c, k = p + f * sg * 0.083, 9
        t = (w - 0.12) / k
        for i in range(k):
            u, v = c + r * sg * (w / 2 - 0.06 - t * i), c + r * sg * (w / 2 - 0.06 - t * (i + 1))
            cut = y + 0.1 + (h - 0.2) * (0.5 + 0.42 * math.sin(i * 0.9))
            m.vrect("int_glow_pink", u, v, y + 0.1, cut)
            m.vrect("int_glow_red", u, v, cut, y + h - 0.1)
    R.B.light(p[0] + f[0] * 0.5, y + 1.3, p[1] + f[1] * 0.5, R.key, 1.6, 5.0, (1.0, 0.35, 0.45), (0.8, 1.6), kind=0)


def north_end(R):
    """Curved sofas in red and charcoal below the piano balcony."""
    for c, r, a0, a1 in (((29.4, 12.2), 1.5, 200, 340), ((36.6, 12.4), 1.9, 195, 345)):
        K.curved_sofa(R, c, r, a0, a1)
        for dx in (-0.55, 0.6):
            cube(R, (c[0] + dx, c[1] - 0.2))
    R.put("plant_pot", (41.6, 10.4))
    R.put("plant_pot", (26.4, 10.4))


def south_end(R):
    """Red sofas in front of the lift tower, a laptop counter, a few tables."""
    K.curved_sofa(R, (38.6, 45.4), 1.7, 20, 160, ("fabric_red",))
    K.curved_sofa(R, (32.4, 44.2), 1.5, 180, 360, ("fabric_red", "int_fabric_charcoal"))
    cube(R, (32.4, 44.4)), cube(R, (38.6, 45.2))
    for x in (32.2, 34.8, 39.6):
        white_table(R, (x, 39.9))
    S.bar(R, ((36.6, 42.2), (41.0, 42.2)), stool="stool_bar", top=BIRCH, side=0)


def nw_lounge(R):
    K.curved_sofa(R, (17.2, 9.6), 1.9, 100, 260)
    K.curved_sofa(R, (17.4, 3.6), 1.6, 200, 340, ("int_fabric_charcoal", "fabric_red"))
    for p in ((17.0, 9.4), (17.9, 10.3), (17.3, 3.6)):
        cube(R, p)
    S.window_bar(R, 3.0, stool="stool_bar", top=BIRCH)
    R.put("plant_pot", (15.2, 13.6))
    F.posters(R, 2)


def laptops(R):
    """Counters for laptops at the windows, armchairs, printers."""
    S.window_bar(R, 3.0, stool="stool_bar", top=BIRCH)
    for x, c in ((23.0, "orange"), (27.0, "black"), (39.0, "grey"), (42.8, "orange")):
        R.put(f"armchair_{c}", (x - 0.8, 54.2), math.radians(150))
        R.put(f"armchair_{c}", (x + 0.8, 54.2), math.radians(210))
        R.put("table_cafe", (x, 54.9), 0)
    S.things(R, "printer", "vending", "water_fountain")
    F.bins(R, np.array([36.0, 57.0]))


def walkway(R):
    for z in (24.0, 32.0):
        R.put("bench_campus_wood", (44.5, z), -math.pi / 2)
    R.put("plant_pot", (44.4, 10.2))


def pit_seats(R):
    """White tables for four on the sunken floor; bleachers and steps stay free."""
    x0, z0, x1, z1 = PIT
    for g in (rect(x0, z0 + 6.1, x0 + 1.65, z0 + 17.9), rect(35.1, z1 - 1.65, 37.9, z1), rect(x1 - 1.65, z0 + 0.3, x1, z0 + 2.9)):
        R.take_poly(g, 0.3)
    R.clear((x0 + 2.4, z0 + 12), 1.8, 3.4)
    R.clear((36.5, z1 - 2.4), 2.8, 1.8)
    R.clear((x1 - 2.4, z0 + 1.6), 1.8, 2.6)
    for j in range(10):
        for i in range(4):
            if (i, j) not in ((0, 5), (0, 4)):
                white_table(R, (x0 + 3.0 + i * 2.35, z0 + 1.45 + j * 2.32), 0.85, 4, "plastic_white", "chair_cafe_white" if (i + j) % 5 else "chair_cafe")


def mezzanine(R):
    """Round lime tables with white shell chairs; a counter at the glass rail."""
    ch = S.have("chair_shell_white", "chair_cafe_white")
    R.clear((7.0, 19.1), 1.8, 2.4)
    for j, z in enumerate(np.arange(13.6, 46.5, 2.35)):
        for i, x in enumerate((9.6, 12.2)):
            p = np.array([x, z + (0.5 if i else 0)])
            if K.table(R, p, 0, 0.92, 0.92, 0.74, "int_wall_lime", "metal_brushed", round_=True, pad=-0.16):
                around(R, p, 0.58, 4, ch, 0.4)
    for a, b in ((22.0, 28.4), (30.0, 38.4)):
        S.bar(R, ((STEP2 + 0.42, a), (STEP2 + 0.42, b)), stool="stool_bar", top="int_wall_lime", side=-1)


def radio(R):
    """Broadcast desk with microphones, felt on the walls."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    c = np.array([(x0 + x1) / 2, (z0 + z1) / 2 - 1.5])
    line = K.arc(*c, 1.7, 160, 20, 6)
    K.counter(B, R.key, line, y, 0.75, 0.76, "wood_panel_walnut", "int_marble_black")
    R.take_poly(K.path(line, 0.8), 0.8)
    for a in (140, 90, 40):
        u = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        p, o = c + u * 1.6, yaw_of(u)
        m.box("plastic_black", p[0], p[1], y + 0.76, y + 0.8, 0.5, 0.3, o, "b")
        q = p - u * 0.2
        m.tube("metal_black", (p[0], y + 0.78, p[1]), (q[0], y + 1.2, q[1]), 0.01, 4)
        m.box("plastic_black", q[0], q[1], y + 1.17, y + 1.26, 0.06, 0.13, o)
        R.put("chair_task", c + u * 0.8, o, check=False)
    B.sign(m, "ON AIR", (c[0], z1 - 0.03), (-1, 0), y + 2.4, 0.2, "int_text_accent")
    S.things(R, "server_rack", "shelf_books", "shelf_books", "screen_tv")
    F.posters(R, 4)


def center(R):
    """Meeting place: laptop counter along the glass, sofas, long tables, a kitchenette."""
    x0, z0, x1, z1 = R.net.bounds
    d = z1 - z0
    for a, b in ((z0 + 0.9, z0 + d * 0.24), (z1 - d * 0.36, z1 - 0.9)):
        S.bar(R, ((x0 + 0.42, a), (x0 + 0.42, b)), stool="stool_bar", top=BIRCH, side=-1)
    for g, f, kw in (((x0 + 2.2, z0, x0 + 9.0, z1), S.soft, dict(colors=("teal", "orange", "yellow", "navy"))),
                     ((x0 + 9.0, z0, x1, z1), S.tables, dict(table="table_study", chair=("chair_cafe_wood", "chair_cafe_white"), pu=2.7, pv=2.9))):
        r = R.sub(rect(*g))
        if r:
            f(r, **kw)
    F.kitchenette(R)
    S.things(R, "screen_tv", "shelf_books", "notice_board", "plant_pot", "plant_pot")
    F.posters(R, 4)


def forum(R):
    """Hall for sixty, laptop counter along the glass, sofas at the back."""
    x0, z0, x1, z1 = R.net.bounds
    S.bar(R, ((x0 + 0.42, z0 + 1.0), (x0 + 0.42, z0 + 8.4)), stool="stool_bar", top=BIRCH, side=-1)
    p = np.array([x1 - 1.4, z0 + 5.5])
    R.on_wall("screen_tv", n=2, near=p)
    R.put("podium", p + np.array([0.2, 3.4]), -math.pi / 2)
    for i in range(6):
        for j in range(10):
            R.put(("chair_cafe_white", "chair_cafe")[(i + j) % 5 == 0], (x0 + 4.4 + i * 1.25, z0 + 1.8 + j * 0.68 + (1.2 if j > 4 else 0)), math.pi / 2, pad=-0.03)
    r = R.sub(rect(x0 + 2.0, z1 - 5.0, x1, z1))
    if r:
        S.soft(r, colors=("orange", "teal"))
    S.things(R, "piano", "shelf_books", "plant_pot", "plant_pot")


# ---------------------------------------------------------------- balconies and halls above

def balcony_north(R):
    R.put("piano", (36.4, 11.3), math.pi, check=False)
    if S.have("piano_bench"):
        R.put("piano_bench", (36.4, 12.45), 0, check=False)
    F.husky(R, (31.4, 8.0), math.pi)
    R.put("bench_campus_wood", (27.6, 7.75), 0)
    F.posters(R, 3)


def terrace_lounge(R):
    F.sofa_group(R, np.array([17.0, 27.6]), math.pi, "orange")
    F.sofa_group(R, np.array([18.2, 31.2]), 0.0, "grey")
    R.put("plant_pot", (15.2, 31.6))
    R.put("plant_pot", (19.6, 26.9))


def before_ballroom(R):
    """Wall of slats over a red base that rises around the doors."""
    B, m, y, top = R.B, R.mesh, R.y, R.s.top
    x, z0, z1, h, doors = 46.0 - 0.07, 7.4, 24.5, 0.95, (12.6, 21.0)
    K.slats(B, R.key, (x, z0), (x, z1), y + h, top - 0.02, 0.13, 0.05, 0.09, BIRCH, [(z - z0 - 1.6, z - z0 + 1.6) for z in doors])
    n, r, pts, A = 5, 0.55, [(z0, 0.0), (z0, h)], np.linspace(0, math.pi / 2, 5)
    for z in doors:
        pts += [(z - 1.55 - r + r * math.sin(a), h + r - r * math.cos(a)) for a in A] + [(z - 1.55 + r * (1 - math.cos(a)), 2.62 - r + r * math.sin(a)) for a in A]
        pts += [(z + 1.55 - r * (1 - math.cos(a)), 2.62 - r + r * math.sin(a)) for a in A[::-1]] + [(z + 1.55 + r - r * math.sin(a), h + r - r * math.cos(a)) for a in A[::-1]]
    g = Polygon(pts + [(z1, h), (z1, 0.0)]).buffer(0)
    for z in doors:
        g = g.difference(rect(z - 1.08, -0.1, z + 1.08, 2.2))
    xf = x - 0.11
    for t in triangulate(g):
        pos, nr = [(xf, y + b, a) for a, b in t], np.tile((-1.0, 0, 0), (3, 1))
        m.tris(RED, pos, nr, [(a, -b) for a, b in t], m._wind(pos, nr, np.array([(0, 1, 2)])))
    for p in getattr(g, "geoms", [g]):
        c = shapely.get_coordinates(shapely.orient_polygons(p).exterior)
        for a, b in zip(c, c[1:]):                                    # edges back to the wall
            L = float(np.hypot(*(b - a)))
            if L < 1e-3 or max(a[1], b[1]) < 0.01:
                continue
            q = [(xf, y + a[1], a[0]), (xf, y + b[1], b[0]), (x, y + b[1], b[0]), (x, y + a[1], a[0])]
            nr = np.tile((0, -(b - a)[0] / L, (b - a)[1] / L), (4, 1))
            m.tris(RED, q, nr, [(0, 0), (L, 0), (L, 0.1), (0, 0.1)], m._wind(q, nr, np.array([(0, 1, 2), (0, 2, 3)])))
    for a, b in ((z0, doors[0] - 1.1), (doors[0] + 1.1, doors[1] - 1.1), (doors[1] + 1.1, z1)):
        B.col.box(x - 0.05, (a + b) / 2, y, y + 2.6, 0.12, b - a, 0, TAG["wood"])
    for z in doors:
        B.sign(m, "BALLROOM", (xf - 0.004, z), (0, 1), y + 2.41, 0.18, "int_text_white")
        B.light(x - 0.8, top - 0.1, z, R.key, 5.0, 7.0, (1.0, 0.85, 0.66), (0.4, 1.6))
    for z in (9.4, 16.8):
        R.put("bench_campus_wood", (45.2, z), -math.pi / 2)


def ballroom(R):
    """Oak vaults that grow out of six columns, navy walls, a stage at the end, two blocks of chairs."""
    B, m, y = R.B, R.mesh, R.y
    top = B.floors[4].y + B.floors[4].H
    x0, z0, x1, z1 = R.net.bounds
    sx, sw, sd = (x0 + 60.0) / 2, 10.4, 6.0
    g = rect(sx - sw / 2, z0, sx + sw / 2, z0 + sd)
    K.prism(B, R.key, g, y, y + 0.46, "wood_dark", "wood_floor_oak")
    R.take_poly(g, 3.0)
    for sg in (-1, 1):
        K.steps(B, R.key, (sx + sg * 4.4 - 0.7, z0 + sd), (sx + sg * 4.4 + 0.7, z0 + sd), (0, 1), y + 0.46, 3, 0.46 / 3, 0.3, "wood_dark", edge="metal_brushed")
        R.clear((sx + sg * 4.4, z0 + sd + 0.9), 1.6, 1.8)
        for i in range(9):                                            # navy curtains beside the screen
            m.box("int_carpet_navy", sx + sg * (3.1 + i * 0.24), z0 + 0.26 + 0.05 * (i % 2), y + 0.46, top - 0.7, 0.2, 0.12, 0.35 * (-1) ** i, "tb")
    m.box("plastic_black", sx, z0 + 0.3, y + 1.5, y + 4.6, 5.6, 0.06, 0)
    m.vrect("screen_on", (sx - 2.7, z0 + 0.34), (sx + 2.7, z0 + 0.34), y + 1.6, y + 4.5)
    R.put("podium", (sx - 3.4, z0 + 4.6), math.pi, y=0.46, check=False)
    for x in (50.2, 57.4):                                            # columns with their fans
        for z in (9.4, 15.0, 20.6):
            K.prism(B, R.key, K.disc(x, z, 0.3, 16), y, top, "int_wall_navy", "")
            R.reserve((x, z), 0.7, 0.7, 0)
            K.fan_vault(B, R.key, (x, z), (3.6, 2.8), y + 2.1, top - 0.35, 0.33, 3.5, "wood_ply")
            for a in (45, 135, 225, 315):
                m.box("int_glow_amber", x + 0.5 * math.cos(math.radians(a)), z + 0.5 * math.sin(math.radians(a)), y + 2.02, y + 2.05, 0.12, 0.12, math.radians(a), "t")
            B.light(x, y + 2.35, z, R.key, 6.0, 7.0, (1.0, 0.82, 0.6), (0.9, 0.9), direction=(0, 1, 0))
    for z in (7.4, 12.2, 17.8, 23.2):                                 # black trusses with spots
        a, L, k = x0 + 0.2, x1 - x0 - 0.4, 12
        for dy in (0.0, 0.32):
            m.tube("metal_black", (a, top - 0.75 + dy, z), (a + L, top - 0.75 + dy, z), 0.028, 6)
        for i in range(k):
            m.tube("metal_black", (a + L * i / k, top - 0.75 + (i % 2) * 0.32, z), (a + L * (i + 1) / k, top - 0.75 + ((i + 1) % 2) * 0.32, z), 0.014, 4)
        for i in range(5):
            x = x0 + (x1 - x0) * (i + 0.5) / 5
            m.box("metal_black", x, z, top - 1.06, top - 0.78, 0.2, 0.26, 0.4)
            m.box("light_warm", x, z, top - 1.075, top - 1.06, 0.14, 0.14, 0.4, "t")
        for x in (x0 + 3.0, x1 - 3.4):
            B.light(x, top - 1.1, z, R.key, 24.0, 12.0, (1.0, 0.88, 0.7), (0.5, 0.5))
    ch = S.have("chair_stack_green", "chair_shell_green", "chair_cafe_white")
    for i in range(8):                                                # chairs in two blocks, round tables behind
        for j in range(12):
            R.put(ch, (x0 + 2.9 + j * 0.62 + (1.5 if j > 5 else 0), z0 + sd + 2.4 + i * 0.95), 0.0, pad=-0.04)
    for x in (x0 + 2.2, x0 + 5.4, x0 + 9.4, x0 + 12.6):
        if K.table(R, (x, z1 - 2.0), 0, 1.5, 1.5, 0.74, "int_fabric_white", "metal_black", round_=True):
            around(R, (x, z1 - 2.0), 1.0, 7, ch, pad=-0.04)


def foyer(R):
    """Desk of the event staff, sofas, high tables."""
    B, y = R.B, R.y
    if R.put_box((47.3, 29.4), 2.8, 0.8, 0, 1.1):
        K.counter(B, R.key, [(46.0, 29.4), (48.6, 29.4)], y, 0.7, 1.06, "wood_panel_walnut", "marble_light")
        B.sign(R.mesh, "EVENTS", (47.3, 29.4 + 0.36), (1, 0), y + 0.6, 0.22, "int_text_white")
        R.put("chair_task", (47.3, 28.6), math.pi, check=False)
    for z, c in ((33.6, "navy"), (40.0, "grey"), (45.4, "navy")):
        F.sofa_group(R, np.array([47.4, z]), 0.0 if z < 45 else math.pi, c)
    for z in (36.8, 42.8):
        if K.table(R, (48.2, z), 0, 0.7, 0.7, 1.06, "wood_dark", "metal_black", round_=True):
            around(R, (48.2, z), 0.6, 3, "stool_bar", pad=-0.03)
    R.put("plant_pot", (45.8, 47.9))


def suite(R):
    """Hall for dinners and talks: round tables with white cloths."""
    x0, z0, x1, z1 = R.net.bounds
    for i, x in enumerate((x0 + 2.2, x0 + 5.4, x0 + 8.6)):
        for z in (z0 + 1.95, z1 - 1.95):
            if K.table(R, (x, z), 0, 1.45, 1.45, 0.74, "int_fabric_white", "metal_black", round_=True):
                around(R, (x, z), 0.98, 7, "chair_cafe_black", i, -0.04)
    S.things(R, "screen_tv", "podium")


def senate(R):
    """Council room: chairs in arcs around a long desk."""
    x0, z0, x1, z1 = R.net.bounds
    c = np.array([(x0 + x1) / 2, z0 + 1.6])
    if R.put_box(c, 4.2, 0.8, 0, 0.78):
        K.counter(R.B, R.key, [(c[0] - 2.1, c[1]), (c[0] + 2.1, c[1])], R.y, 0.75, 0.76, "wood_panel_walnut", "wood_dark")
        for i in range(5):
            R.put("chair_task", (c[0] - 1.6 + i * 0.8, c[1] - 0.75), math.pi, pad=-0.05)
    for k, r in enumerate((3.0, 4.2, 5.4, 6.6)):
        n = int(r * math.radians(100) / 0.72)
        for i in range(n):
            a = math.radians(40 + 100 * (i + 0.5) / n)
            if abs(a - math.pi / 2) > 0.62 / r:
                q = c + np.array([math.cos(a), math.sin(a)]) * r
                R.put(("chair_tablet_wood", "chair_tablet_grey")[k % 2], q, yaw_of(c - q), pad=-0.04)
    S.things(R, "screen_tv", "plant_pot", "plant_pot")


def games(R):
    """Six pool tables, table tennis, consoles, board games, a desk, a mural of our own."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    for i in range(3):
        for j in range(2):
            p = (x0 + 4.0 + i * 3.4, z0 + 2.9 + j * 4.3)
            K.pool_table(R, p, 0.0, lamp=False)
            B.light(p[0], y + 2.0, p[1], R.key, 3.6, 5.0, (1.0, 0.88, 0.7), (1.8, 0.3))
            m.box("metal_black", p[0], p[1], y + 2.02, y + 2.1, 1.9, 0.34, 0)
            m.box("int_glow_white", p[0], p[1], y + 2.01, y + 2.02, 1.8, 0.26, 0, "t")
            for sg in (-0.7, 0.7):
                m.tube("metal_black", (p[0] + sg, y + 2.1, p[1]), (p[0] + sg, R.s.top, p[1]), 0.008, 3)
    for i in range(2):
        R.put("ping_pong", (x0 + 4.4 + i * 4.4, z1 - 2.6), 0.0, pad=0.2)
    for i in range(3):
        z = z0 + 2.2 + i * 2.6
        R.put("armchair_black", (x1 - 2.1, z), math.pi / 2)
        R.put("armchair_navy", (x1 - 2.1, z + 1.0), math.pi / 2)
    e = max((e for e in R.walls(2.0) if e.n[0] < -0.9), key=lambda e: e.L, default=None)
    if e is not None:
        R.on_wall("screen_tv", [e], 3)
    white_table(R, (x1 - 2.6, z1 - 2.0), 1.1, 4, "wood_oak", "chair_cafe_wood")
    if R.put_box((x0 + 1.0, z1 - 2.9), 0.8, 3.1, 0, 1.1):
        K.counter(B, R.key, [(x0 + 1.0, z1 - 4.4), (x0 + 1.0, z1 - 1.4)], y, 0.7, 1.06, "int_wall_blue", "marble_light")
        B.prop("register_top", x0 + 1.0, z1 - 3.0, -math.pi / 2, y + 1.06, R.key)
    for x in np.arange(x0 + 2.4, x1 - 1, 3.6):
        for z in (z0 + 1.0, z0 + 5.0, z0 + 9.4, z1 - 2.6):
            R.fixture((x, z), "panel", 0, 3.2)
    e = max((e for e in R.walls(3.0) if e.n[1] > 0.9), key=lambda e: e.L, default=None)
    if e is not None:
        k = int(e.L / 1.1)
        for i in range(k):
            s, h, o = e.L * (i + 0.5) / k, 0.5 + 0.9 * abs(math.sin(i * 1.3)), 0.6 + 0.4 * (i % 3)
            m.vrect(("int_wall_sky", RED, "int_wall_mustard", "int_wall_teal", "int_wall_navy")[i % 5], e.at(s - 0.4, 0.012), e.at(s + 0.4, 0.012), y + o, y + o + h)
