"""Snell Library after its renovation: four floors and the lower level, drawn from the published floor plans (room numbers are the real ones).

Plan axes: x runs from the plaza side (west) to Snell Engineering (east), z from the front (north) to the saw-tooth facade (south).
The spine at x 23 to 30 holds the main stair, the lifts and the cafe; stair 2 has its own house in front, 3 stands in the south-west, 4 in the east.
Sources and what is our own: docs/research/interiors.md.
"""
import math
import random

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon

import interior_furnish as F
import interior_kit as K
import interior_sets as S
from interior_builder import Builder
from interior_geom import TAG, fwd, multi, polygons, rect, right, yaw_of
from interior_hero import Draw
from interior_room import obb

STONE, WHITE, CARPET = "int_slate_tile", "drywall_white", "carpet_grey"
NAVY, BLUE, MUSTARD, RUST = "int_wall_navy", "int_wall_blue", "int_wall_mustard", "int_carpet_orange"
PALETTE = dict(floor_lobby=STONE, floor_hall=CARPET, carpet=CARPET, floor_class=CARPET, ceil_lobby=WHITE, ceil_open="ceiling_exposed",
               stair_floor="rubber_floor", door="door_wood", door_class="door_wood_glass", rail="glass", frame="metal_black", lockers=False)
STAIR = (24.0, 34.9, 29.3, 40.9)
COLORS = ("teal", "navy", "yellow", "orange", "grey")
SOFT = ("int_fabric_blue", "int_fabric_mustard", "int_fabric_orange")             # curved sofas of the fourth floor: blue, mustard, coral
GRID = [(x, z) for x in (36.8, 44.2, 51.6, 59.0, 66.4, 73.8, 81.2) for z in (14.4, 21.8, 29.2, 36.6, 44.0, 51.4, 58.8, 66.2)]


BOOKS = Polygon([(23.3, 78.5), (39.8, 78.5), (39.8, 73.5), (55.6, 73.5), (55.6, 66.2), (54.3, 66.2), (54.3, 41.6), (47.4, 41.6), (47.4, 33.6), (40.5, 33.6), (40.5, 29.8), (33.4, 29.8), (33.4, 34.6), (23.3, 34.6)])
ROOMS = shapely.union_all([rect(0.6, 65.2, 23.3, 77.6), rect(0.6, 77.6, 20.7, 83.7), rect(8.4, 56.9, 23.3, 65.2), rect(12.5, 34.2, 23.3, 56.9), rect(16.2, 25.0, 23.3, 34.2), rect(20.7, 18.0, 23.9, 25.0),
                           rect(18.2, 15.2, 23.9, 18.1), rect(20.8, 77.5, 24.0, 84.0), rect(20.7, 21.0, 67.7, 23.4), rect(24.3, 10.6, 67.7, 21.2), rect(64.7, 10.6, 72.7, 38.2), rect(61.5, 35.0, 72.7, 43.0), rect(59.1, 38.8, 61.7, 41.2)])
LOWER = multi([shapely.union_all([BOOKS, ROOMS])])
LOW = 2.35                                                   # ceilings of the lower level
ROOMCOLORS = ("int_wall_navy", "int_wall_teal", "int_wall_mustard", "int_wall_coral", "int_wall_slate")


def draw(plan):
    B = Builder(plan, PALETTE)
    B.basement(4.9, LOWER, None)                             # deep enough to stay clear of the foundations of the facade
    for lv in B.floors:
        B.section(lv, draw=70.0)
    main = K.OpenStair(B, STAIR, "s", [0, 1, 2, 3, 4], tread="int_wood_white", side=WHITE, floor=CARPET, style="glass", lip=0.04, nose=0.03)
    for lv, f in ((0, lower), (1, ground), (2, second), (3, third), (4, fourth)):
        f(Draw(B, lv), main)
    return B


def facet(D, pts, num, door, name="Group Study", type="study", **kw):
    """Room with angled glass walls that stands free on the floor; the furniture follows its longest side."""
    P = np.array(pts, float)
    e = np.roll(P, -1, 0) - P
    d = e[np.hypot(*e.T).argmax()]
    d = d / np.hypot(*d)
    kw.setdefault("accent", (MUSTARD, "long"))
    return D.room(Polygon(pts), type, name, num, door=door, glass=True, opts=dict(axis=(tuple(d), (-d[1], d[0]))), **kw)


def pillars(D, skip=()):
    """Round navy columns on the grid of the building, wherever the floor is open around them."""
    free = [s.poly for s in D.fl.spaces if s.group == "circ" and not s.void and not s.solid]
    shut = [s.poly for s in D.fl.spaces if s.group != "circ" or s.void or s.solid]
    ok = [p for p in GRID if any(g.contains(Point(p)) for g in free) and all(g.distance(Point(p)) > 0.75 for g in shut) and D.fl.outline.boundary.distance(Point(p)) > 1.0]
    D.columns([p for p in ok if p not in skip], 0.6, NAVY, True)


def spine(D, main, lifts=True):
    """What stands in the middle of the upper floors: main stair, lifts, rest rooms and ducts."""
    lv = D.lv
    main.draw(D)
    D.shaft((23.6, 30.4, 30.0, 34.7), "Shaft")
    D.room((23.6, 48.1, 29.8, 51.6), "restroom", "Restroom", f"{lv}02", door=(29.8, 49.0))
    D.room((23.6, 51.6, 29.8, 55.2), "restroom", "All-Gender Restroom", f"{lv}04", door=(29.8, 54.2))
    D.fl.fittings.append(numeral)


FLOORS = {2: ("2", "RESEARCH + TEACHING", "int_wall_teal"), 3: ("3", "DIGITAL SCHOLARSHIP", "int_wall_orange"), 4: ("4", "SILENT + GROUP STUDY", MUSTARD)}


def numeral(fl):
    """The number of the floor, two metres high, on the coloured end of the lift block."""
    B, m = fl.b, fl.b.mesh(fl.level)
    n, t, mat = FLOORS[fl.level]
    x = 23.6 - 0.082
    m.vrect(mat, (x, 48.2), (x, 55.1), fl.y + 0.1, fl.y + 2.9)               # seen from the west side
    B.sign(m, n, (x - 0.008, 49.7), (0, 1), fl.y + 1.55, 1.75, "int_text_white")
    B.sign(m, t, (x - 0.008, 53.0), (0, 1), fl.y + 1.0, 0.24, "int_text_white")


def service(D, z1=45.6, x1=74):
    """Rest rooms and corridor beside stair 4 and the service lift."""
    lv = D.lv
    D.area((61.7, 30.8, 64.0, z1), "corridor", "Service Corridor", floor=CARPET)
    D.room((64.0, 30.8, x1, 34.6), "restroom", "Women's Restroom", f"{lv}40", door=(64.0, 33.0))
    D.room((64.0, 34.6, x1, 38.1), "restroom", "Men's Restroom", f"{lv}42", door=(64.0, 35.8))


# ---------------------------------------------------------------- lower level

def lower(D, main):
    """Two halves: the library with the stacks round the main stair, and the classrooms round stair 2. Only two fire doors join them."""
    fl = D.fl
    kw = dict(ceil_h=LOW, ceil="acoustic_tile")
    hall = fl.add(BOOKS, "commons", "Lower Level Reading Area", floor=CARPET, light=dict(step=3.4, k=5.4), furnish=False, group="circ", **kw)
    for g in polygons(ROOMS):
        fl.add(g, "corridor", "Lower Level Classroom Hall", floor="vct_grey", light=dict(step=3.4, k=4.6), group="hall", opts=dict(lockers=0.55), **kw)
    # library half
    stacks = D.area((23.3, 66.2, 56, 79), "stacks", "Library Stacks", floor=CARPET, light=dict(step=3.0, k=5.0), furnish=False, **kw)
    D.room([(40.4, 66.2), (56, 66.2), (56, 58.2), (42.9, 58.2), (40.4, 60.6)], "openoffice", "Archives and Special Collections", "070", door=(41.6, 59.4), glass=False, **kw)
    D.room([(51.0, 58.2), (42.9, 58.2), (42.2, 55.2), (43.0, 49.6), (51.0, 49.6)], "study", "University Archives Reading Room", "072", door=(42.6, 53.0), glass=True, w=1.8, accent=("wood_panel_oak", "long"), furnish=archive, **kw)
    D.room([(51.0, 58.2), (51.0, 49.6), (56, 49.6), (56, 58.2)], "storage", "Archives Vault", "071", door=(51.0, 56.6), leaf="door_metal", furnish=vault, **kw)
    D.room([(56, 49.6), (43.0, 49.6), (40.4, 45.2), (42.4, 41.6), (56, 41.6)], "complab", "Library Instruction Room", "077", door=(41.4, 47.0), glass=True, **kw)
    D.room([(47.6, 41.6), (43.0, 41.6), (41.4, 33.6), (47.6, 33.6)], "seminar", "Library Instruction Room", "079", door=(42.6, 39.6), glass=True, **kw)
    D.room([(37.0, 33.6), (40.6, 33.6), (40.6, 29.6), (37.0, 29.6)], "study", "Group Study", "092", door=(39.4, 33.6), glass=True, accent=(MUSTARD, "long"), **kw)
    D.room([(33.3, 33.6), (37.0, 33.6), (37.0, 29.6), (33.3, 29.6)], "study", "Group Study", "091", door=(34.8, 33.6), glass=True, accent=("int_wall_teal", "long"), **kw)
    D.room([(23.3, 48.1), (29.8, 48.1), (29.8, 52.6), (23.3, 52.6)], "restroom", "Restroom", "002", door=(29.8, 49.2), **{**kw, "ceil": WHITE})
    D.room([(23.3, 55.2), (32.4, 55.2), (32.4, 66.2), (23.3, 66.2)], "classroom", "Classroom", "012", door=(23.3, 57.0), **kw)
    main.draw(D)
    # classroom half
    for k, x0, z0, x1, z1, d in (("001", 14.9, 76.0, 20.7, 84, (17.6, 76.0)), ("003", 8.3, 76.0, 14.9, 84, (12.0, 76.0)), ("005", 0, 74.7, 8.3, 84, (8.3, 75.4)), ("007", 0, 65.2, 8.3, 74.7, (8.3, 67.0)),
                                 ("011", 15.0, 56.6, 20.9, 65.2, (18.0, 65.2)), ("009", 8.0, 56.6, 15.0, 65.2, (12.0, 65.2)), ("013", 12, 49.5, 20.9, 56.9, (20.9, 51.0)), ("015", 12, 42.6, 20.9, 49.5, (20.9, 48.0)),
                                 ("017", 12, 34.2, 20.9, 42.6, (20.9, 36.0)), ("031", 24.3, 10, 32.0, 21.0, (26.2, 21.0)), ("033", 32.0, 10, 40.3, 21.0, (38.6, 21.0)), ("035", 40.3, 10, 49.2, 21.0, (42.2, 21.0)),
                                 ("037", 49.2, 10, 56.9, 21.0, (55.2, 21.0)), ("039", 56.9, 10, 64.7, 21.0, (58.8, 21.0)), ("041", 67.7, 10, 73, 16.2, (67.7, 14.8)), ("043", 67.7, 16.2, 73, 22.8, (67.7, 17.6)),
                                 ("045", 67.7, 22.8, 73, 28.4, (67.7, 27.0)), ("047", 67.7, 28.4, 73, 33.2, (67.7, 29.8)), ("049", 67.7, 33.2, 73, 38.2, (67.7, 36.8))):
        small = (x1 - x0) * (z1 - z0) < 46
        D.room([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], "seminar" if small else "classroom", "Classroom", k, door=d, accent=(ROOMCOLORS[int(k) // 2 % len(ROOMCOLORS)], "long"), **kw)
    D.room([(16, 24.8), (20.9, 24.8), (20.9, 28.8), (16, 28.8)], "restroom", "Restroom", "019", door=(20.9, 26.0), **{**kw, "ceil": WHITE})
    D.room([(16, 28.8), (20.9, 28.8), (20.9, 34.2), (16, 34.2)], "mech", "Mechanical Room", "018", door=(20.9, 31.4), **{**kw, "ceil": "ceiling_exposed"})
    D.area([(8.3, 65.2), (24, 65.2), (24, 76.0), (8.3, 76.0)], "commons", "Classroom Lounge", floor=CARPET, light=dict(step=3.4, k=5.0), furnish=False, **{**kw, "group": "hall"})
    # furniture of the library half: ranges as on the published plan, collections along the walls
    D.set((25.0, 68.4, 54.6, 72.2), S.ranges, axis=90, pitch=1.78, end=0.1, cross=0)
    D.set((25.0, 73.4, 38.9, 77.2), S.ranges, axis=90, pitch=1.78, end=0.1, cross=0)
    D.set((23.0, 66.0, 56.4, 80), collection, signs=(("PERIODICALS", (31.5, 78.5), (0, -1)), ("REFERENCE", (47.5, 73.5), (0, -1))))
    D.set((32.4, 55.0, 40.4, 66.0), children)
    D.set((30.2, 40.8, 40.2, 54.6), S.soft, colors=COLORS)
    D.set((30.4, 34.2, 41.0, 40.4), S.tables, chair=("chair_cafe_wood", "chair_cafe_black"), pu=2.7, pv=2.5)
    D.set((8.4, 65.3, 23.2, 75.9), classroom_lounge)
    for g in ((23.4, 34.7, 28.6, 40.8), (29.6, 34.7, 33.3, 36.2), (23.4, 41.4, 24.4, 44.6), (23.4, 52.7, 32.2, 55.1)):
        D.set(g, spines)
    fl.door(stacks, None, (23.3, 71.4), w=1.8, leaf="door_metal")
    fl.door(hall, None, (23.3, 53.9), w=1.8, leaf="door_metal")
    fl.fittings.append(low_signs)


def wall_books(R, e, shelf="shelf_books", w=0.92, h=2.0):
    for a, b in e.free(0, h, 0.12):
        R.line(e, shelf, a, b, w)


def collection(R, signs=()):
    """Shelves along the outer walls with the names of the collections above them."""
    for e in R.walls(2.0):
        if e.kind in ("wall", "outer"):
            wall_books(R, e)
    for t, p, n in signs:
        n = np.array(n, float)
        q = np.array(p) + n * 0.09
        R.B.sign(R.mesh, t, (q[0], q[1]), (n[1], -n[0]), R.y + 2.16, 0.14, "int_text_dark")


def children(R):
    """Favat Collection: low shelves, bright seats and small tables among picture books."""
    for e in R.walls(2.0):
        if e.kind == "wall":
            wall_books(R, e, "shelf_low" if S.have("shelf_low") else "shelf_books", 0.92, 1.1)
    S.poufs(R, 9, ("fabric_red", "drywall_yellow", "int_fabric_teal", "int_fabric_blue"))
    for p in ((35.2, 58.6), (37.6, 61.6)):
        if K.table(R, p, 0, 1.0, 1.0, h=0.55, top="int_wall_mustard", round_=True):
            for a in (30, 150, 270):
                q = K.arc(p[0], p[1], 0.78, a, a, 1)[0]
                if R.put_box(q, 0.36, 0.36, 0, 0.34):
                    K.prism(R.B, R.key, K.disc(q[0], q[1], 0.17, 12), R.y, R.y + 0.33, "int_wall_teal", "int_wall_teal", collide=False)
    S.things(R, "plant_pot", "armchair_yellow", "armchair_teal", n=1)


def spines(R):
    """Mural of our own: a shelf of giant books, as tall as a person, in the colours of the house."""
    m, y = R.mesh, R.y
    colors = ("int_wall_navy", "int_wall_teal", "int_wall_mustard", "int_wall_coral", "int_wall_petrol", "int_wall_cream", "int_wall_slate", "int_wall_red")
    for e in R.walls(0.9):
        if e.kind != "wall":
            continue
        rnd = random.Random(int(e.p[0] * 31 + e.p[1] * 17))
        for a, b in e.free(0.1, 2.15, 0.05):
            x, last = a, None
            while x < b - 0.12:
                w = min(rnd.choice((0.16, 0.2, 0.26, 0.34, 0.44)), b - x)
                h = rnd.uniform(1.25, 1.98)
                c = rnd.choice([k for k in colors if k != last])
                last = c
                q = e.at(x + w / 2, 0.013)
                m.box(c, q[0], q[1], y + 0.12, y + 0.12 + h, w - 0.008, 0.022, e.yaw, "k")
                ink = "int_wall_navy" if c in ("int_wall_cream", "int_wall_mustard") else "int_wall_cream"
                n = e.at(x + w / 2, 0.03)
                for y0, y1 in ((0.1, 0.13), (0.16, 0.175), (h - 0.2, h - 0.185), (h - 0.155, h - 0.125)):                       # bands
                    m.vrect(ink, n - e.d * (w / 2 - 0.004), n + e.d * (w / 2 - 0.004), y + 0.12 + y0, y + 0.12 + y1)
                if w > 0.19:                                                                                                    # label
                    m.vrect(ink, n - e.d * (w * 0.28), n + e.d * (w * 0.28), y + 0.12 + h * 0.52, y + 0.12 + h * 0.52 + min(0.4, h * 0.26))
                x += w
            p = e.at((a + b) / 2, 0.02)
            R.take(obb(p[0], p[1], (b - a) / 2, 0.03, e.yaw, 0.1, 2.15))


def classroom_lounge(R):
    """Where the classroom halls meet: sofas, machines, boards, and the way to the rooms in big letters."""
    B, m, y = R.B, R.mesh, R.y
    S.soft(R.sub(rect(9.6, 67.0, 20.6, 74.6)), colors=("navy", "grey", "yellow"))
    S.things(R, "vending", "vending", "notice_board", "plant_pot", "plant_pot", "shelf_low", "trash_bin", "recycling_bin", n=1)
    F.posters(R, 5)


def boxes_on(R, e, a, b, rows=6, d=0.36):
    """Steel shelf along a wall, full of grey archive boxes."""
    n = int((b - a) / 1.0)
    if n < 1:
        return
    m, y, rnd = R.mesh, R.y, R.rnd
    s0 = (a + b) / 2 - n / 2
    c = e.at(s0 + n / 2, d / 2 + 0.02)
    if not R.put_box(c, n, d, e.yaw, 2.1):
        return
    for i in range(n + 1):
        q = e.at(s0 + i, d / 2 + 0.02)
        m.box("metal_grey", q[0], q[1], y, y + 2.12, 0.03, d, e.yaw, "b")
    for j in range(rows):
        h = y + 0.08 + j * 0.34
        m.box("metal_grey", c[0], c[1], h - 0.025, h, n, d, e.yaw)
        for i in range(n):
            x = 0.03
            while x < 0.86:
                w = rnd.choice((0.13, 0.13, 0.26))
                if x + w > 0.98:
                    break
                if rnd.random() < 0.93:
                    q = e.at(s0 + i + x + w / 2, d / 2 + 0.02)
                    m.box(rnd.choice(("cardboard", "drywall_grey", "drywall_grey", "int_wall_slate")), q[0], q[1], h, h + 0.265, w - 0.008, d - 0.04, e.yaw, "bk")
                x += w
    R.B.col.box(c[0], c[1], y, y + 2.12, n, d, e.yaw, TAG["metal"])


def archive(R):
    """Reading room of the archives: broad oak tables with lamps, glass cases, boxes ready on the shelves behind the desk."""
    for e in sorted((e for e in R.walls(2.0) if e.kind == "wall"), key=lambda e: -e.L)[:2]:
        for a, b in e.free(0, 2.1, 0.15):
            boxes_on(R, e, a, b)
    S.tables(R, pu=3.0, pv=2.7, chair=("chair_cafe_wood",), per=2, skip=0.0)
    for p in ((44.4, 56.6), (44.4, 51.0)):                   # glass cases
        if R.put_box(p, 0.7, 1.5, 0, 1.0):
            m, y = R.mesh, R.y
            m.box("wood_panel_oak", p[0], p[1], y, y + 0.78, 0.66, 1.46, 0, "b")
            m.box("fabric_grey", p[0], p[1], y + 0.78, y + 0.785, 0.6, 1.4, 0, "b")
            m.box("paper_white", p[0] - 0.1, p[1] - 0.35, y + 0.785, y + 0.79, 0.21, 0.3, 0.1, "b")
            m.box("cardboard", p[0] + 0.05, p[1] + 0.25, y + 0.785, y + 0.83, 0.24, 0.32, -0.1, "b")
            m.box("glass_clear", p[0], p[1], y + 0.79, y + 1.02, 0.64, 1.44, 0, "b")
            R.B.col.box(p[0], p[1], y, y + 1.02, 0.66, 1.46, 0, TAG["wood"])
    S.things(R, "plant_pot", "trash_bin", n=1)


def vault(R):
    """Store of the archives: rows of steel shelves with boxes."""
    for e in R.walls(2.0):
        if e.kind != "door":
            for a, b in e.free(0, 2.1, 0.1):
                boxes_on(R, e, a, b)


def low_signs(fl):
    B, m, y = fl.b, fl.b.mesh(fl.level), fl.y
    # lettering on the walls: (text, wall point, reading direction, height of the line, height of the letters, colour)
    for t, p, r, h, k, ink in (("CHILDREN'S COLLECTION", (32.4, 60.6), (0, -1), 1.72, 0.24, "int_text_accent"),
                               ("001 - 017", (23.3, 62.0), (0, 1), 1.75, 0.3, "int_text_dark"), ("CLASSROOMS", (23.3, 59.6), (0, 1), 1.75, 0.16, "int_text_dark"),
                               ("031 - 049", (44.0, 23.4), (-1, 0), 1.75, 0.3, "int_text_dark"), ("CLASSROOMS", (47.0, 23.4), (-1, 0), 1.75, 0.16, "int_text_dark")):
        n = np.array([-r[1], r[0]], float)
        w = min((w for w in fl.walls if w.style == "wall" and w.a is not None and LineString([w.p, w.q]).distance(Point(p)) < 0.3), key=lambda w: LineString([w.p, w.q]).distance(Point(p)), default=None)
        q = np.array(p, float) + n * ((w.t / 2 if w is not None else 0.0) + 0.006)
        B.sign(m, t, (q[0], q[1]), r, y + h, k, ink)
    for t, p, r, h in (("LIBRARY STACKS", (36.5, 66.2 + 0.0), (-1, 0), 0.2),):
        m.box(BLUE, p[0], p[1], y + 1.98, y + LOW, 3.4, 0.14, 0)
        for s in (1, -1):
            B.sign(m, t, (p[0], p[1] - 0.078 * s), (-s, 0), y + 2.165, h, "int_text_white")


# ---------------------------------------------------------------- floor 1

def ground(D, main):
    fl = D.fl
    slate = dict(floor=STONE, ceil=WHITE, ceil_h=3.35, light=dict(step=3.8, k=6.2))
    D.open_floor("commons", "24-Hour Study Commons", floor=CARPET, ceil="ceiling_exposed", light=dict(step=4.0, k=6.4), furnish=False)
    D.area([(18, 27), (18, 16), (45.6, 16), (45.6, 21.4), (49.2, 24.7), (47.3, 33.2), (50.4, 33.2), (50.4, 45.7), (32.2, 45.7), (32.2, 52.6), (18, 52.6)], "lobby", "Snell Lobby",
           opts=dict(entry=True), furnish=False, **slate)
    D.room([(31.6, 16), (41.4, 16), (40.4, 21.9), (32.4, 21.9)], "vestibule", "Library Entrance", door=[(34.3, 21.9), (37.4, 21.9)], glass=True, w=2.0, floor="rubber_black", ceil=WHITE, furnish=False)
    D.shaft([(40.4, 21.9), (41.2, 17.3), (42.6, 17.3), (43.0, 23.8), (41.9, 26.4), (39.7, 26.1), (39.7, 23.6), (40.2, 22.9)])
    # classroom wing in the south-west, reached from the arcade
    D.area([(28.7, 52.6), (32.2, 52.6), (32.2, 82), (24.1, 82), (24.1, 78.4), (8.2, 78.4), (8.2, 74.1), (24.8, 74.1), (28.7, 70.2)], "corridor", "Classroom Hall", floor=CARPET)
    D.room((32.2, 52.6, 40.5, 61.4), "classroom", "Classroom", 107, door=[(32.2, 60.2)])
    D.room((32.2, 61.4, 40.5, 70.0), "classroom", "Classroom", 109, door=[(32.2, 62.8)])
    D.room((32.2, 70.0, 40.5, 80), "classroom", "Classroom", 111, door=[(32.2, 71.4)])
    D.room((19.2, 57.4, 28.7, 65.2), "seminar", "Classroom", 115, door=(28.7, 61.0))
    D.room([(15.9, 63), (20.9, 63), (20.9, 65.2), (28.7, 65.2), (28.7, 70.2), (24.8, 74.1), (15.9, 74.1)], "classroom", "Classroom", 117, door=[(26.75, 72.1), (17.2, 74.1)])
    D.room((8.2, 63, 15.9, 74.1), "classroom", "Classroom", 119, door=(14.4, 74.1))
    D.room((-1, 63, 8.2, 76.3), "classroom", "Classroom", 121, door=(8.2, 75.2))
    D.room((-1, 76.3, 8.2, 85), "classroom", "Classroom", 123, door=(8.2, 77.4))
    D.room((8.2, 78.4, 14.2, 85), "seminar", "Classroom", 125, door=(12.8, 78.4))
    D.room((14.2, 78.4, 20.8, 85), "restroom", "All-Gender Restroom", door=(17.4, 78.4))
    D.room((19.2, 52.6, 28.7, 57.4), "mech", "Mechanical Room", 113, door=(28.7, 55.0))
    # spine
    D.room([(23.4, 48.1), (32.2, 48.1), (32.2, 50.2), (23.4, 50.2)], "storage", "Book Return Room", 105, door=(30.6, 50.2))
    D.room((23.4, 29.4, 29.8, 34.8), "kitchen", "Cafe Kitchen", 103, door=[(23.4, 33.4), (24.9, 29.4)])
    main.draw(D)
    # staff, makerspace and the hall for events
    D.room([(54.7, 30.7), (62.0, 30.7), (62.0, 38.6), (58.9, 38.6), (58.9, 41.6), (50.4, 41.6), (50.4, 33.2), (54.7, 33.2)], "openoffice", "Library Staff", 150, door=[(50.4, 40.4), (62.0, 34.5)])
    D.room([(49.2, 24.7), (54.7, 24.7), (54.7, 33.2), (47.3, 33.2)], "makerspace", "AI Makerspace", 161, door=(47.75, 31.2), w=2.0, leaf="door_glass", floor="int_carpet_charcoal", ceil="metal_black", ceil_h=3.3,
           light=dict(step=2.3, k=4.6), furnish=ai_lab)
    D.shaft([(63.5, 24.7), (68.5, 20.9), (72.6, 24.7)])
    D.room([(42.6, 17.0), (44.7, 20.9), (49.2, 24.7), (63.5, 24.7), (68.5, 20.9), (72.6, 24.7), (74, 24.7), (74, 10), (49.8, 10)], "lecture", "Event Space", 160, door=[(43.7, 19.2)], w=2.0, floor=CARPET, ceil="ceiling_exposed",
           ceil_h=0, accent=("wood_panel_oak", "long"), furnish=event)
    D.room((54.7, 24.7, 74, 30.7), "mech", "Mechanical Room", 164, door=(62.9, 30.7), leaf="door_metal")
    service(D)
    # group study rooms along the east side
    D.rooms(55.5, 61.7, 41.6, 45.7, 2, "study", "Group Study", ["130H", "130J"], door="s", glass=True, accent=("int_wall_teal", "long"))
    D.shaft((64.0, 41.6, 66.5, 45.7))
    D.rooms(66.5, 89.5, 41, 45.7, 7, "study", "Group Study", ["130K", "130L", "130M", "130N", "130O", "130P", "130Q"], door="s", glass=True, accent=("int_wall_orange", "long"))
    D.room((68.2, 62.4, 73, 69), "study", "Group Study", "130V", door="n.3", glass=True, accent=(MUSTARD, "long"))
    D.room((64.1, 62.4, 68.2, 69), "study", "Group Study", "130U", door="n.7", glass=True, accent=(MUSTARD, "long"))
    D.room((60.2, 62.4, 64.1, 69), "study", "Group Study", "130T", door="n.3", glass=True, accent=("int_wall_teal", "long"))
    D.room((56.8, 65.6, 60.2, 69), "study", "Group Study", "130R", door=(56.8, 66.4), glass=True)
    D.room((56.8, 62.4, 60.2, 65.6), "study", "Group Study", "130S", door=(56.8, 64.8), glass=True)
    D.area([(17, 13), (25, 13), (25, 15.2), (17, 15.2)], "vestibule", "Lower Level Entrance", floor=STONE, ceil=WHITE, ceil_h=3.0)
    D.entries(depth=0)
    pillars(D)
    D.columns([(30.8, 24.4)], 0.6, NAVY, True)
    # finishes: coloured islands in the grey carpet
    D.inlay(K.ring(45, 78, 20.5, 23.5, 270, 346), RUST)
    D.inlay(K.disc(80.5, 53.5, 4.2, 36), "int_carpet_teal")
    D.inlay(K.disc(47.0, 66.8, 3.4, 32), "int_carpet_mustard")
    # furniture
    D.set([(29.9, 26.8), (39.4, 26.8), (47.2, 26.2), (47.2, 34.6), (29.9, 34.6)], gate_line)
    D.set((23.2, 22.8, 31.2, 29.3), cafe)
    D.set((44.0, 34.8, 50.3, 48.8), desks)
    D.set((31.8, 22.4, 39.2, 27.6), S.rounds, table="table_cafe_wood", chair=("chair_cafe_wood", "chair_cafe_white"), n=3, pitch=2.5)
    D.set((30.4, 35.6, 43.4, 44.6), S.soft, colors=COLORS)
    D.set((32.4, 46.4, 40.4, 52.4), hub)
    D.set((41.4, 53.0, 48.5, 60.8), tech_bar)
    D.set((40.6, 62.0, 42.0, 73.6), S.lockers)
    D.set((42.6, 61.8, 55.6, 73.4), S.soft, colors=COLORS)
    D.set((50.0, 49.4, 64.0, 61.6), S.tables, chair=("chair_cafe_wood", "chair_cafe_black"), pu=2.9, pv=2.6)
    D.set((65.0, 48.6, 75.4, 61.4), S.pcs)
    D.set((76.2, 47.4, 85.6, 61.4), S.rounds, table="table_round", chair=("chair_cafe", "chair_cafe_wood"), n=4)
    D.set((86.2, 47.0, 90, 64), S.window_bar)
    fl.fittings.append(lambda f: rings(f, [((36.5, 40.0), 2.1), ((57, 55), 2.0), ((80.5, 53.5), 2.4), ((47.0, 66.8), 1.8), ((70.2, 55.0), 1.7)]))
    fl.fittings.append(welcome)


# ---------------------------------------------------------------- floor 2

def second(D, main):
    fl = D.fl
    D.open_floor("commons", "Second Floor Study Area", floor=CARPET, ceil="acoustic_tile", ceil_h=3.0, light=dict(step=3.8, k=5.8), furnish=False)
    spine(D, main)
    # neck of the stair house
    D.room([(17, 9), (25, 9), (25, 15.2), (17, 15.2)], "study", "Tower Reading Nook", "201", furnish=nook)
    # south-west: teaching hub
    D.room([(-1, 63), (16.5, 63), (16.5, 85), (-1, 85)], "classroom", "Research and Teaching Hub", "215", door=(16.5, 70.2), w=1.8, glass=True, furnish=teaching_hub)
    D.room([(16.5, 76.0), (20.8, 76.0), (20.8, 85), (16.5, 85)], "conference", "Teaching Studio", "215A", door=(16.5, 78.0))
    D.room([(8.5, 55.5), (17.3, 55.5), (17.3, 57.3), (21.7, 57.3), (21.7, 65.2), (8.5, 65.2)], "seminar", "Research and Teaching Hub", "216", door=(21.7, 62.8), glass=True)
    # spine: staff and two small rooms
    D.room((23.6, 55.2, 29.8, 59.4), "mech", "Mechanical Room", "230", door=(29.8, 57.2))
    D.room((23.6, 59.4, 29.8, 63.9), "office", "Library Staff", "232", door=(29.8, 61.6), glass=True)
    D.room((23.6, 26.6, 26.8, 30.4), "study", "Group Study", "220", door=(24.8, 26.6), glass=True)
    D.room((26.8, 26.6, 30.0, 30.4), "study", "Group Study", "221", door=(28.8, 26.6), glass=True)
    # quiet study with two rooms of its own
    D.room([(43.9, 42.6), (50.8, 42.6), (50.8, 34.2), (41.5, 34.2)], "study", "Quiet Study", "255", door=(45.4, 42.6), glass=True, w=1.8, furnish=quiet)
    D.room([(41.5, 34.2), (45.9, 34.2), (45.9, 30.4), (40.4, 30.4)], "study", "Group Study", "256", door=(43.4, 30.4), glass=True)
    D.room([(45.9, 34.2), (50.8, 34.2), (50.8, 30.4), (45.9, 30.4)], "study", "Group Study", "257", door=(47.6, 30.4), glass=True)
    # free-standing glass rooms
    facet(D, [(43.8, 53.4), (48.4, 50.9), (46.6, 47.1), (40.6, 50.5)], "251", (46.2, 52.1), accent=("int_wall_orange", "long"))
    facet(D, [(48.6, 50.9), (53.4, 50.9), (54.5, 47.1), (46.8, 47.1)], "252", (51.6, 50.9), accent=("int_wall_teal", "long"))
    # staff areas in the east
    D.room([(50.8, 14.6), (68.4, 14.6), (68.4, 30.8), (61.7, 30.8), (61.7, 38.6), (58.9, 38.6), (58.9, 42.6), (50.8, 42.6)], "openoffice", "Library Staff", "260", door=[(50.8, 27.4), (61.7, 33.0)])
    D.rooms(50.8, 64.6, 9, 14.6, 4, "office", "Office", [f"260{c}" for c in "ABCD"], door="s")
    D.rooms(68.4, 74, 14.6, 30.8, 4, "office", "Office", [f"260{c}" for c in "GHJK"], door="w", along="z")
    D.room((64.6, 9, 74, 14.6), "conference", "Staff Meeting Room", "260F", door=(66.4, 14.6))
    D.room([(64.0, 43.6), (72.4, 43.6), (72.4, 48.8), (64.0, 48.8)], "complab", "GIS Lab", "269A", door=(64.0, 47.4), glass=True)
    D.shaft((64.0, 41.4, 72.4, 43.6))
    D.room([(64.0, 48.8), (72.4, 48.8), (72.4, 41), (84.6, 41), (84.6, 64), (72.1, 64), (72.1, 69), (64.4, 69), (64.4, 57.4), (64.0, 57.4)], "openoffice", "Library Staff", "270", door=(64.0, 50.4))
    D.rooms(84.6, 90, 41, 64, 5, "office", "Office", [f"270{c}" for c in "ABCDE"], door="w", along="z")
    service(D)
    D.shaft((58.8, 50.0, 62.2, 55.8))
    # recording studios
    D.room([(46.6, 57.5), (55.9, 57.5), (55.9, 60.3), (64.4, 60.3), (64.4, 62.5), (46.6, 62.5)], "commons", "Recording Studios", "200", door=(54.6, 57.5), glass=True, w=1.8, group="studio", floor="int_carpet_charcoal", furnish=media)
    D.room((55.9, 57.5, 60.2, 60.3), "music", "Podcast Booth", "202", door=(57.2, 57.5), furnish=recording)
    D.room((60.2, 57.5, 64.4, 60.3), "music", "Podcast Booth", "203", door=(61.6, 57.5), furnish=recording)
    for a, b, n, k in ((46.6, 50.9, "Audio Studio", "204"), (50.9, 55.9, "Video Studio", "205"), (55.9, 60.2, "Audio Studio", "206"), (60.2, 64.4, "Editing Room", "207")):
        D.room([(a, 62.5), (b, 62.5), (b, 69.2), (a, 69.2)], "music", n, k, door=((a + b) / 2, 62.5), furnish=recording)
    D.room((43.4, 57.9, 46.6, 63.4), "study", "Group Study", "211", door=(43.4, 60.0), glass=True)
    D.room([(40.6, 69.3), (55.9, 69.3), (55.9, 75), (40.6, 75)], "openoffice", "Library Staff", "212", door=(44.0, 69.3), glass=True)
    pillars(D)
    D.inlay(K.ring(36, 44, 6.4, 8.8, 200, 330), RUST)
    D.inlay(affinity.scale(K.disc(33.6, 66.5, 1, 36), 3.0, 5.4), "int_carpet_teal")
    # furniture of the open floor
    D.set((21.2, 19.0, 40.2, 26.0), S.tables, chair=("chair_cafe_wood", "chair_cafe_black"), pu=2.9, pv=2.6)
    D.set((30.6, 27.0, 39.6, 34.0), S.pcs)
    D.set((41.0, 11.0, 50.4, 29.8), S.carrels)
    D.set((30.8, 35.6, 40.4, 47.0), sofa_island)
    D.set((16, 34.6, 19.2, 56.0), S.window_bar)
    D.set((19.4, 35.4, 23.0, 56.2), S.rounds, table="table_cafe_wood", chair=("chair_cafe_white", "chair_cafe_wood"), n=3, pitch=2.7)
    D.set((30.4, 50.6, 40.2, 60.4), S.tables, chair=("chair_cafe_wood",), pu=2.8, pv=2.6)
    D.set((24.6, 64.6, 40.0, 78.4), S.soft, colors=COLORS)
    D.set((40.8, 58.0, 43.2, 68.8), booths)
    D.set((52.2, 43.2, 61.0, 46.6), S.pcs)
    D.set((55.6, 51.4, 58.6, 56.8), prints)
    fl.fittings.append(lambda f: rings(f, [((35.4, 41.0), 1.9), ((33.6, 66.5), 2.2), ((30.6, 22.4), 1.8)]))


# ---------------------------------------------------------------- floor 3

def third(D, main):
    fl = D.fl
    D.open_floor("commons", "Third Floor Study Area", floor=CARPET, ceil="acoustic_tile", ceil_h=3.0, light=dict(step=3.8, k=5.8), furnish=False)
    spine(D, main)
    # west side: dean's office and research data services
    D.room([(17.2, 30.3), (23.6, 30.3), (23.6, 55.2), (17.2, 55.2)], "openoffice", "Library Dean's Office", "325", door=[(22.5, 30.3)], accent=("int_wall_teal", "long"))
    D.rooms(12, 17.2, 33.6, 55.5, 6, "office", "Office", [f"325{c}" for c in "ABCDEF"], door="e", along="z")
    D.room([(17.2, 55.2), (29.8, 55.2), (29.8, 61.6), (17.2, 61.6)], "conference", "Dean's Conference Room", "325H", door=[(29.8, 58.6), (20.4, 55.2)], glass=True)
    D.room([(16, 21.0), (24.4, 21.0), (24.4, 30.3), (16, 30.3)], "openoffice", "Research Data Services", "341", door=(24.4, 28.9), glass=True)
    D.room([(24.4, 21.0), (31.5, 21.0), (29.8, 27.7), (24.4, 27.7)], "office", "Library Staff", "342", door=(27.6, 27.7), glass=True)
    facet(D, [(25.0, 68.6), (31.7, 68.6), (29.8, 61.6), (25.0, 61.6)], "321", (31.0, 66.0), name="Quiet Study", furnish=quiet_small)
    D.room([(8.5, 55.5), (17.2, 55.5), (17.2, 61.6), (13.4, 61.6), (12.6, 65.0), (8.5, 65.0)], "seminar", "Seminar Room", "326", door=(13.0, 63.4), glass=True)
    # graduate silent study with four faceted rooms
    D.room([(-1, 63), (12.4, 63.0), (12.4, 85), (-1, 85)], "study", "Graduate Silent Study", "320", door=(12.4, 66.6), glass=True, w=1.8, furnish=silent)
    facet(D, [(9.0, 82.2), (12.4, 81.0), (12.4, 78.0), (9.0, 78.0)], "320A", (9.0, 80.0))
    facet(D, [(9.0, 78.0), (12.4, 78.0), (12.4, 75.6), (9.0, 75.2)], "320B", (9.0, 76.4))
    facet(D, [(12.4, 75.6), (9.0, 74.8), (10.9, 71.4), (14.2, 73.2)], "320C", (10.0, 73.0))
    facet(D, [(14.2, 73.2), (10.9, 71.4), (12.4, 69.0), (15.4, 71.2)], "320D", (11.6, 70.2))
    # digital scholarship behind a zigzag of glass rooms
    D.room([(51.2, 71.4), (55.4, 72.6), (55.4, 76), (90, 76), (90, 62.8), (80.4, 62.8), (79.5, 57.9), (79.6, 51.0), (75.7, 45.0), (75.9, 43.8), (51.0, 43.8), (48.5, 46.8), (51.2, 51.3), (51.2, 56.3), (55.0, 57.1), (51.5, 58.2),
            (48.5, 60.8), (51.2, 65.5)], "openoffice", "Centers for Digital Scholarship", "360", door=(53.0, 57.7), w=1.8, glass=True, furnish=scholars)
    facet(D, [(51.2, 71.2), (55.0, 71.8), (55.0, 64.5), (51.2, 65.5)], "361", (55.0, 68.4), "Project Room", accent=("int_wall_orange", "long"))
    facet(D, [(55.0, 64.4), (51.2, 65.5), (48.5, 60.8), (51.5, 58.2)], "362", (53.6, 61.9), "Project Room", accent=("int_wall_orange", "long"))
    facet(D, [(55.0, 57.0), (51.2, 56.3), (51.2, 53.7), (55.0, 53.7)], "363", (55.0, 55.6), "Project Room", accent=("int_wall_teal", "long"))
    facet(D, [(55.0, 53.7), (51.2, 53.7), (51.2, 51.3), (55.0, 50.3)], "364", (55.0, 52.2), "Project Room", accent=("int_wall_teal", "long"))
    facet(D, [(55.0, 50.3), (51.2, 51.3), (49.8, 49.0), (53.3, 47.1)], "365", (54.2, 48.7), "Project Room")
    facet(D, [(53.3, 47.1), (49.8, 49.0), (48.5, 46.8), (51.0, 43.8), (51.8, 43.8)], "366", (52.6, 45.6), "Project Room")
    facet(D, [(57.2, 43.8), (63.0, 43.8), (63.0, 47.7), (58.6, 47.7)], "367", (60.8, 47.7), "Project Room")
    facet(D, [(63.0, 43.8), (69.3, 43.8), (70.4, 47.7), (63.0, 47.7)], "368", (65.0, 47.7), "Project Room")
    facet(D, [(75.7, 45.0), (72.6, 48.0), (75.2, 52.0), (79.6, 51.0)], "369", (73.9, 50.0), "Project Room", accent=("int_wall_orange", "long"))
    facet(D, [(79.6, 51.0), (75.2, 52.0), (75.2, 56.6), (79.5, 57.9)], "370", (75.2, 54.6), "Project Room", accent=("int_wall_orange", "long"))
    D.room([(75.9, 41), (90, 41), (90, 62.8), (80.4, 62.8), (79.5, 57.9), (79.6, 51.0), (75.7, 45.0)], "openoffice", "Digital Scholarship Group", "371", door=(80.0, 60.6), glass=True)
    # teaching rooms of the centre
    D.room([(56.5, 17.6), (65.3, 17.6), (65.3, 29.7), (52.8, 29.7), (52.5, 24.7), (55.2, 20.2)], "complab", "Digital Teaching Studio", "350", door=(55.8, 19.0), glass=True)
    D.room([(65.3, 17.6), (74, 17.6), (74, 30.8), (65.3, 30.8)], "seminar", "Digital Teaching Studio", "350A", door=[(66.8, 17.6)], glass=True)
    facet(D, [(52.8, 29.7), (49.0, 31.0), (49.0, 23.6), (52.5, 24.7)], "352", (49.0, 28.0), "Consultation Room")
    facet(D, [(52.5, 24.7), (49.0, 23.4), (52.7, 17.8), (55.2, 20.0)], "351", (50.8, 20.7), "Consultation Room")
    D.shaft((58.9, 29.7, 61.7, 32.6))
    D.room((58.9, 32.6, 61.7, 38.6), "restroom", "All-Gender Restroom", "344", door=(61.7, 37.4))
    D.shaft((55.9, 29.7, 58.9, 41.6))
    service(D, 43.8)
    pillars(D)
    D.inlay(affinity.scale(K.disc(40.0, 38.4, 1, 40), 6.0, 3.6), "int_carpet_mustard")
    D.inlay(affinity.scale(K.disc(38.6, 69.0, 1, 40), 5.2, 3.2), RUST)
    D.set((24.8, 9, 74, 17.2), long_front)
    D.set((32.4, 18.2, 48.4, 29.6), S.carrels)
    D.set((30.8, 31.6, 48.6, 45.4), sofa_island)
    D.set((30.6, 47.2, 47.6, 59.0), S.tables, chair=("chair_cafe_wood", "chair_cafe_black"), pu=2.9, pv=2.6)
    D.set((13.6, 66.0, 24.4, 77.0), S.armchairs, colors=COLORS, pitch=3.0)
    D.set((32.6, 61.6, 48.0, 72.8), S.soft, colors=COLORS)
    D.set((24.4, 73.4, 48.8, 82), S.window_bar)
    fl.fittings.append(lambda f: rings(f, [((40.0, 38.4), 2.2), ((38.6, 69.0), 1.9)]))


# ---------------------------------------------------------------- floor 4

def fourth(D, main):
    fl = D.fl
    D.open_floor("commons", "Fourth Floor Study Area", floor="int_carpet_taupe", ceil="acoustic_tile", ceil_h=3.05, light=dict(step=3.6, k=6.0), furnish=False)
    spine(D, main)
    # spine: small rooms at both ends
    D.room((23.6, 55.2, 26.6, 59.8), "office", "Wellness Room", "404", door=(23.6, 57.4))
    D.shaft((26.6, 55.2, 29.8, 59.8))
    D.room((23.6, 59.8, 26.7, 62.8), "study", "Group Study", "434", door=(25.2, 62.8), glass=True)
    D.room((26.7, 59.8, 29.8, 62.8), "study", "Group Study", "435", door=(28.4, 62.8), glass=True)
    D.room((23.6, 27.2, 26.8, 30.4), "study", "Group Study", "424", door=(25.2, 27.2), glass=True)
    D.room((26.8, 27.2, 30.0, 30.4), "study", "Group Study", "425", door=(28.4, 27.2), glass=True)
    # clusters of faceted glass rooms
    for num, pts, door in (
            ("423", [(30.7, 23.4), (27.2, 23.4), (27.2, 19.6), (29.8, 19.6)], (28.9, 23.4)), ("422", [(27.2, 23.4), (23.6, 23.4), (24.8, 19.6), (27.2, 19.6)], (25.4, 23.4)),
            ("421", [(23.6, 23.4), (20.6, 21.6), (22.2, 18.3), (24.8, 19.6)], (22.1, 22.5)), ("420", [(20.6, 21.6), (17.9, 19.8), (20.2, 17.0), (22.2, 18.3)], (19.2, 20.7)),
            ("461", [(42.6, 65.2), (45.7, 65.2), (45.7, 61.5), (41.6, 61.5)], (43.6, 61.5)), ("462", [(45.7, 65.2), (48.0, 65.2), (49.1, 61.5), (45.7, 61.5)], (47.4, 61.5)),
            ("463", [(48.0, 65.2), (50.1, 66.6), (52.0, 63.3), (49.1, 61.5)], (50.5, 62.4)), ("464", [(50.1, 66.6), (52.2, 67.8), (54.8, 65.2), (52.0, 63.3)], (53.3, 64.2)),
            ("467", [(54.8, 54.2), (51.0, 54.2), (51.0, 50.0), (53.5, 50.0)], (52.8, 54.2)), ("466", [(51.0, 54.2), (47.2, 54.2), (47.9, 50.0), (51.0, 50.0)], (49.2, 54.2)),
            ("465", [(47.0, 54.2), (43.0, 52.0), (45.0, 48.4), (47.9, 50.0)], (45.0, 53.1)),
            ("470", [(53.4, 41.8), (50.8, 41.8), (50.8, 37.6), (54.7, 37.6)], (52.8, 37.6)), ("469", [(50.8, 41.8), (47.8, 41.8), (47.1, 37.6), (50.8, 37.6)], (49.0, 37.6)),
            ("468", [(47.8, 41.8), (45.0, 43.4), (43.0, 39.8), (47.1, 37.6)], (45.0, 38.7)),
            ("471", [(42.3, 31.0), (45.8, 31.0), (45.8, 27.1), (43.4, 27.1)], (44.2, 31.0)), ("472", [(45.8, 31.0), (49.2, 31.0), (48.6, 27.1), (45.8, 27.1)], (47.4, 31.0)),
            ("473", [(49.2, 31.0), (52.4, 29.4), (50.7, 25.9), (48.6, 27.1)], (50.8, 30.2)), ("474", [(52.4, 29.4), (55.6, 27.6), (53.0, 24.5), (50.7, 25.9)], (54.0, 28.5)),
            ("454", [(68.4, 51.2), (72.3, 52.2), (72.3, 54.7), (68.4, 54.7)], (68.4, 53.2)), ("455", [(68.4, 54.7), (72.3, 54.7), (72.3, 57.3), (68.4, 57.9)], (68.4, 56.2)),
            ("456", [(68.4, 57.9), (72.3, 57.3), (73.6, 59.7), (70.0, 61.4)], (69.2, 59.6)), ("457", [(70.0, 61.4), (73.6, 59.7), (75.0, 61.6), (71.9, 64.2)], (70.9, 62.8))):
        facet(D, pts, num, door, accent=(MUSTARD if int(num) % 2 else "int_wall_teal", "long"))
    D.rooms(64.0, 73.4, 41.6, 45.0, 3, "study", "Group Study", ["451", "452", "453"], door="s", glass=True, accent=(MUSTARD, "long"))
    D.shaft([(56.0, 51.8), (62.2, 51.8), (63.4, 55.8), (56.0, 55.8)])
    # east core
    D.shaft([(55.9, 29.8), (61.7, 29.8), (61.7, 34.6), (58.9, 34.6), (58.9, 33.0), (55.9, 33.0)])
    D.room((58.9, 34.6, 61.7, 38.6), "restroom", "All-Gender Restroom", "444", door=(61.7, 37.4))
    D.room((55.9, 33.0, 58.9, 38.8), "storage", "Vending", "", door=(55.9, 36.0), glass=True, floor=CARPET, furnish=vending)
    D.shaft((55.9, 38.8, 58.9, 42.4))
    service(D, 41.6)
    # silent study in the south-west
    D.room([(5, 85), (20.7, 85), (20.7, 75.4), (24.6, 75.4), (24.6, 68.4), (20.8, 64.4), (20.8, 59.6), (13.6, 57.6), (13.4, 55.6), (5, 55.6)], "study", "Silent Reading Room", "490", door=[(24.6, 72.0), (16.4, 58.4)], w=1.8, glass=True,
           floor=CARPET, furnish=silent)
    facet(D, [(20.4, 70.0), (23.4, 67.3), (21.6, 65.3), (18.4, 67.4)], "490A", (19.4, 68.7))
    facet(D, [(18.4, 67.4), (21.6, 65.3), (20.8, 64.4), (17.3, 64.4)], "490B", (17.8, 65.8))
    facet(D, [(17.3, 64.4), (20.8, 64.4), (20.8, 61.8), (17.3, 61.8)], "490C", (17.3, 63.0))
    facet(D, [(17.3, 61.8), (20.8, 61.8), (20.8, 59.6), (17.3, 58.7)], "490D", (17.3, 60.4))
    pillars(D)
    for x, z, a, b in ((36.6, 35.6, 3.2, 5.4), (36.6, 55.4, 3.0, 4.8), (60.6, 62.0, 5.4, 2.8), (62.6, 24.6, 5.8, 3.0), (36.2, 71.0, 4.4, 2.8), (75.6, 48.6, 2.6, 2.4)):
        D.inlay(affinity.scale(K.disc(x, z, 1, 40), a, b), RUST)
    D.set((31.4, 28.6, 41.8, 43.0), sofa_island)
    D.set((31.4, 49.0, 41.8, 60.4), sofa_island)
    D.set((55.4, 57.2, 66.6, 65.6), sofa_island)
    D.set((56.6, 19.6, 72.4, 29.2), S.tables, chair=("chair_cafe_wood", "chair_cafe_black"), pu=2.8, pv=2.6)
    D.set((31.6, 11.0, 41.0, 26.6), pods)
    D.set((42.4, 19.2, 55.0, 23.8), S.pcs)
    D.set((31.4, 44.0, 42.0, 48.4), S.pcs)
    D.set((17.8, 11.0, 24.2, 16.4), S.armchairs, colors=COLORS, pitch=2.8)
    D.set((12, 33, 23.2, 56.4), west_tables)
    D.set((30.6, 64.4, 41.6, 77.4), S.rounds, table="table_round", chair=("chair_cafe", "chair_cafe_wood"), n=4)
    D.set((76.4, 41, 83, 67), S.window_bar)
    D.set((24.8, 77.8, 70, 82), S.window_bar)
    D.set((56.6, 43.8, 62.6, 50.8), S.pcs)
    fl.fittings.append(lambda f: rings(f, [((36.6, 35.6), 1.9), ((36.6, 55.4), 1.9), ((60.6, 61.6), 1.7), ((36.2, 71.0), 1.8)]))


# ---------------------------------------------------------------- fittings

def rings(fl, items, drop=0.55):
    for (x, z), r in items:
        s = fl.at(x, z)
        if s is not None and getattr(s, "room", None):
            K.ring_lamp(s.room, (x, z), r, s.top - drop)
            K.ring_lamp(s.room, (x, z), r * 0.55, s.top - drop - 0.18, k=1.0)


def gate_line(R):
    """Round access desk between two rows of gates."""
    B, y = R.B, R.y
    K.gates(R, (30.1, 32.6), (39.4, 32.6), 8)
    K.gates(R, (43.9, 33.6), (46.9, 33.6), 3)
    g = K.counter(B, R.key, K.arc(41.7, 32.0, 1.5, 115, 425, 30), y, 0.62, 1.06, BLUE, "marble_light")
    R.take_poly(g, 1.1)
    R.put("chair_task", (41.5, 32.1), math.radians(170), check=False)
    K.prism(B, R.key, K.ring(41.7, 32.0, 1.35, 1.85), y + 2.72, y + 3.1, BLUE, WHITE, WHITE, collide=False)
    for a in (30, 150, 270):
        p = K.arc(41.7, 32.0, 1.6, a, a, 1)[0]
        B.light(p[0], y + 2.6, p[1], R.key, 2.4, 5.0, (1.0, 0.93, 0.82), (0.3, 0.3))


def cafe(R):
    """Long rounded blue counter at the front of the core."""
    m, y = R.mesh, R.y
    line = K.arc(26.6, 29.3, 2.65, 200, 340, 18)
    g = K.counter(R.B, R.key, line, y, 0.66, 1.08, BLUE, "marble_light")
    R.take_poly(g, 1.1)
    K.prism(R.B, R.key, K.path(K.arc(26.6, 29.3, 2.95, 200, 340, 20), 0.5), y + 2.55, y + 3.3, BLUE, "", WHITE, collide=False)
    for a in (225, 247, 270, 293, 315):
        x, z = K.arc(26.6, 29.3, 2.65, a, a, 1)[0]
        R.B.prop("light_pendant", x, z, 0, y + 2.6, R.key)
        R.B.light(x, y + 1.7, z, R.key, 1.6, 6.0, (1.0, 0.84, 0.64), (0.25, 0.25), kind=0)
    p = np.array(K.arc(26.6, 29.3, 3.215, 270, 270, 1)[0])
    K.letters(R, "CORNER CUP", p, (-1, 0), y + 2.93, 0.3, "int_text_white")
    for a, k in ((300, "register_top"), (262, "coffee_machine_big"), (236, "fruit_bowl_stand")):
        q = K.arc(26.6, 29.3, 2.62, a, a, 1)[0]
        if S.have(k):
            R.B.prop(k, q[0], q[1], math.radians(180 if k != "register_top" else 0) + math.radians(a - 270), y + 1.08, R.key)


def desks(R):
    """Help and Information Desk in the lobby, Research Help Desk towards the commons."""
    y = R.y
    for (cx, cz), r, a0, a1, txt in (((49.6, 38.2), 3.0, 128, 232, "HELP & INFORMATION"), ((49.4, 45.9), 2.5, 105, 262, "RESEARCH HELP")):
        g = K.counter(R.B, R.key, K.arc(cx, cz, r, a0, a1), y, 0.7, 1.05, "int_wood_white", "marble_light")
        R.take_poly(g, 1.1)
        K.prism(R.B, R.key, K.path(K.arc(cx, cz, r, a0 + 4, a1 - 4), 0.35), y + 2.5, y + 2.85, "int_wall_orange", "int_wall_orange", "int_wall_orange", collide=False)
        a = math.radians((a0 + a1) / 2)
        p = np.array([cx + math.cos(a) * (r + 0.19), cz + math.sin(a) * (r + 0.19)])
        K.letters(R, txt, p, (math.sin(a), -math.cos(a)), y + 2.675, 0.2, "int_text_white")
        for t in (0.3, 0.7):
            b = math.radians(a0 + (a1 - a0) * t)
            q = (cx + math.cos(b) * (r - 0.85), cz + math.sin(b) * (r - 0.85))
            R.put("chair_task", q, math.atan2(math.cos(b), -math.sin(b)), pad=-0.05)


def welcome(fl):
    """Lettering of the main floor: the name above the gates and the blue wall of the makerspace."""
    B, y = fl.b, fl.y
    m = B.mesh(fl.level)
    m.box(WHITE, 34.75, 32.6, y + 2.72, y + 3.12, 9.3, 0.16, 0)
    for r, dz in (((-1, 0), -0.09), ((1, 0), 0.09)):
        B.sign(m, "SNELL LIBRARY", (34.75, 32.6 + dz), r, y + 2.92, 0.25, "int_text_dark")
    a, b = np.array((49.2, 24.7)), np.array((47.3, 33.2))
    r = (b - a) / np.hypot(*(b - a))
    n = np.array((-r[1], r[0]))
    at = lambda s, o: a + r * s + n * o
    m.vrect(BLUE, at(0.12, 0.078), at(5.5, 0.078), y + 0.1, y + 3.34)
    for t, h in (("AI", 2.68), ("MAKER", 1.76), ("SPACE", 0.84)):
        B.sign(m, t, at(2.75, 0.09), r, y + h, 0.66, "int_text_white")


def hub(R):
    """New books and faculty publications on display shelves."""
    e = max(R.walls(2.0), key=lambda e: e.L, default=None)
    if e is None:
        return
    for a, b in e.free(0, 1.9, 0.1):
        R.line(e, "shelf_books", a, b, 0.92, limit=7)
    p = e.at(e.L / 2, 0.08)
    R.B.sign(R.mesh, "NEW BOOKS", (p[0], p[1]), (-1, 0) if e.n[1] < 0 else (1, 0), R.y + 2.5, 0.22, "int_text_dark")
    S.armchairs(R, colors=COLORS, pitch=2.8)


def ai_lab(R):
    """White high tables under a black ceiling, screens and machines along the walls."""
    a = math.atan2(R.d[1], R.d[0])
    for p, i, j in S.cells(R, 2.7, 2.7, 0.5):
        if K.table(R, p, a, 1.7, 0.75, h=1.02, top=WHITE, pad=0.05):
            for s, t in ((-0.45, 1), (0.45, 1), (-0.45, -1), (0.45, -1)):
                R.put("stool_bar", p + R.d * s + R.n * t * 0.62, R.rnd.uniform(0, 6), pad=-0.04)
    S.things(R, "screen_tv", "screen_tv", "printer_3d", "printer_3d", "cabinet_file", "whiteboard_wall", "trash_bin", n=1)


def dome_lamp(R, p, k=2.4):
    """Black floor lamp with a dome."""
    if not R.put_box(p, 0.46, 0.46, 0, 1.9):
        return
    B, m, y = R.B, R.mesh, R.y
    m.cylinder("metal_black", p[0], p[1], y, y + 0.03, 0.2, 16)
    m.cylinder("metal_black", p[0], p[1], y + 0.03, y + 1.7, 0.016, 6)
    K.turned(B, R.key, p, y + 1.52, [(0.31, 0.0), (0.295, 0.09), (0.23, 0.17), (0.12, 0.225), (0.0, 0.24)], "metal_black", 20)
    m.disc("light_warm", p[0], y + 1.525, p[1], 0.29, 20, False)
    B.light(p[0], y + 1.45, p[1], R.key, k, 5.0, (1.0, 0.82, 0.6), (0.3, 0.3))
    B.col.box(p[0], p[1], y, y + 1.75, 0.12, 0.12, 0, TAG["metal"])


def sofa_island(R):
    """Two curved sofas round a table and a dome lamp; larger places hold two or more."""
    long_ = R.d if R.W >= R.D else R.n
    L, w = max(R.W, R.D), min(R.W, R.D)
    n = max(1, int(L / 6.2))
    c0 = R.uv((R.u0 + R.u1) / 2, (R.v0 + R.v1) / 2)
    r = max(1.35, min(2.2, w / 2 - 1.5, L / n / 2 - 1.3))
    for i in range(n):
        c = c0 + long_ * (i - (n - 1) / 2) * (L / n)
        t = 35 + 70 * i
        k = i % 3
        K.curved_sofa(R, c, r, t, t + 130, mats=(SOFT[k], SOFT[k], SOFT[(k + 1) % 3]))
        K.curved_sofa(R, c, r, t + 180, t + 310, mats=(SOFT[(k + 1) % 3], SOFT[(k + 1) % 3], SOFT[k]))
        R.put("table_cafe_wood", c, 0.2)
        dome_lamp(R, np.array(K.arc(c[0], c[1], r + 0.45, t + 155, t + 155, 1)[0]))
    S.poufs(R, 3 * n, SOFT)


def pod(R, p, yaw, mat):
    """Desk inside a curved felt screen, open behind the chair."""
    if not R.put_box(p, 1.6, 1.6, yaw, 1.4):
        return
    a = math.degrees(yaw) - 90
    g = K.ring(p[0], p[1], 0.7, 0.76, a - 125, a + 125, 24)
    K.prism(R.B, R.key, g, R.y + 0.06, R.y + 1.38, mat, mat, collide=False)
    K.prism_col(R.B, g, R.y, R.y + 1.38, TAG["fabric"])
    q = np.asarray(p) + fwd(yaw) * 0.38
    R.mesh.box("int_wood_white", q[0], q[1], R.y + 0.71, R.y + 0.74, 1.02, 0.48, yaw)
    R.B.col.box(q[0], q[1], R.y + 0.6, R.y + 0.74, 1.0, 0.46, yaw, TAG["wood"])
    k = np.asarray(p) - fwd(yaw) * 0.22
    R.B.prop("chair_task", k[0], k[1], yaw + R.rnd.uniform(-0.3, 0.3), R.y, R.key)


def pods(R):
    for p, i, j in S.cells(R, 2.3, 2.5, 0.2):
        pod(R, p, (math.pi if j % 2 else 0) + yaw_of(R.n), ("fabric_navy", "int_fabric_mustard", "fabric_grey")[(i + j) % 3])


def silent(R):
    """Reading room: long tables with lamps in rows, a bar along the windows, no group seats."""
    S.window_bar(R)
    S.tables(R, pu=2.7, pv=2.7, chair=("chair_cafe_wood",), skip=0.03)
    S.things(R, "shelf_books", "shelf_books", "plant_pot", "trash_bin", "notice_board", n=1)


def quiet(R):
    S.tables(R, pu=2.6, pv=2.5, chair=("chair_cafe_wood", "chair_cafe_white"), skip=0.03)
    S.things(R, "plant_pot", "shelf_books", "trash_bin", n=1)


def quiet_small(R):
    S.tables(R, pu=2.5, pv=2.4, chair=("chair_cafe_wood",), skip=0.0)
    S.things(R, "plant_pot", n=1)


def nook(R):
    S.window_bar(R)
    S.armchairs(R, colors=COLORS, pitch=3.8)
    S.things(R, "plant_pot", n=1)


def teaching_hub(R):
    """Room for active teaching: groups at round tables, a screen or a board on every wall."""
    S.rounds(R, table="table_round", chair=("chair_task", "chair_task_orange"), n=4, pitch=3.0)
    S.things(R, "screen_tv", "whiteboard_wall", "screen_tv", "whiteboard_wall", "shelf_books", "cabinet_file", "trash_bin", n=1)


def scholars(R):
    F.openoffice(R)
    S.things(R, "whiteboard_wall", "screen_tv", "shelf_books", "plant_pot", "trash_bin", n=1)


def long_front(R):
    S.window_bar(R)
    S.tables(R, pu=3.0, pv=2.8, chair=("chair_cafe_wood", "chair_cafe_black"))


def west_tables(R):
    S.window_bar(R)
    S.tables(R, pu=2.9, pv=2.7, chair=("chair_cafe_wood", "chair_cafe_white"))


def vending(R):
    S.things(R, "vending", "vending", "trash_bin", "recycling_bin", n=1)


def booths(R):
    """Phone and video booths with their backs to the studios."""
    for i, z in enumerate((64.3, 65.6, 66.9)):
        K.booth(R, (45.9, z), math.radians(90), mat=("metal_black", "int_wall_teal", "metal_black")[i])


def prints(R):
    k = S.have("printer")
    for z in (52.6, 54.2):
        if k:
            R.put(k, (57.9, z), math.radians(-90))
    S.things(R, "trash_bin", "recycling_bin", n=1)


def media(R):
    """Front room of the studios: soft seats, screens, equipment on shelves."""
    S.armchairs(R, colors=("grey", "teal"), pitch=2.8)
    S.things(R, "screen_tv", "shelf_lab", "cabinet_file", "plant_pot", n=1)


def recording(R):
    """Studio with padded walls, desk, microphone and a red light over the door."""
    B, m, y = R.B, R.mesh, R.y
    k = 0
    for e in R.walls(1.2):
        if e.kind != "wall":
            continue
        for a, b in e.free(0.6, 1.9, 0.1):
            n = int((b - a) / 0.66)
            for i in range(n):
                c = e.at((a + b) / 2 + (i - (n - 1) / 2) * 0.66, 0.035)
                m.box(("int_fabric_charcoal", "fabric_grey", "int_fabric_teal", "int_fabric_charcoal")[(i + k) % 4], c[0], c[1], y + 0.75, y + 1.95, 0.6, 0.06, e.yaw)
        k += 1
    if R.on_wall("desk_computer", low=True):
        b = R.occ[-1]
        f = np.array([b[5], -b[4]])
        q = np.array([b[0], b[1]])
        R.put("chair_task", q + f * 0.75, math.atan2(b[5], b[4]) + math.pi, pad=-0.05)
        t = np.array([-f[1], f[0]])
        p = q + t * 0.45
        m.tube("metal_black", (p[0], y + 0.74, p[1]), (p[0], y + 1.2, p[1]), 0.012, 5)
        g = p + f * 0.3 - t * 0.15
        m.tube("metal_black", (p[0], y + 1.2, p[1]), (g[0], y + 1.28, g[1]), 0.01, 5)
        m.cylinder("metal_black", g[0], g[1], y + 1.12, y + 1.28, 0.03, 10)
    d = R.door_point()
    if d is not None and R.area > 14:
        c = np.array(R.net.centroid.coords[0])
        v = c - np.asarray(d, float)
        v = np.array([v[0], 0.0]) if abs(v[0]) > abs(v[1]) else np.array([0.0, v[1]])
        v /= max(np.hypot(*v), 1e-6)
        q = np.asarray(d, float) + v * 0.09
        m.box("plastic_black", q[0], q[1], y + 2.24, y + 2.4, 0.5, 0.05, yaw_of(v))
        o = q + v * 0.032
        B.sign(m, "ON AIR", (o[0], o[1]), (v[1], -v[0]), y + 2.32, 0.09, "int_text_led_red")
        if R.area > 26:
            R.put("sofa_grey", c, yaw_of(v))
    S.things(R, "screen_tv", "shelf_lab", n=1)


def tech_bar(R):
    """Island where the IT desk helps with laptops."""
    S.bar(R, ((42.4, 56.8), (47.6, 56.8)), side=0, depth=1.1, top="int_wood_white")
    m, y = R.mesh, R.y
    for x in (43.3, 45.0, 46.7):
        m.box("screen_on", x, 56.8, y + 1.2, y + 1.5, 0.52, 0.03, 0)
        m.box("metal_black", x, 56.8, y + 1.06, y + 1.2, 0.08, 0.08, 0, "b")
    b, top = y + 2.36, R.s.top                                                      # its name on a board that hangs above it
    m.box("int_wall_navy", 45.0, 56.8, b, b + 0.42, 2.0, 0.05, 0)
    for x in (44.2, 45.8):
        m.tube("metal_black", (x, b + 0.41, 56.8), (x, top, 56.8), 0.008, 5)
    for sg in (-1, 1):
        K.letters(R, "TECH BAR", (45.0, 56.8 + sg * 0.029), (sg, 0), b + 0.21, 0.24, "int_text_white")
    for z in (54.0, 59.6):
        S.bar(R, ((43.2, z), (46.8, z)), side=0)


def event(R):
    """Flat hall with a low stage at the wall, screen and rows of chairs."""
    e = max((x for x in R.walls(5) if x.kind == "wall" and not x.door and abs(x.n[1]) > 0.9), key=lambda x: x.L, default=None)
    F.classroom(R) if e is None else None
    if e is not None:
        c = e.at(e.L / 2, 1.3)
        K.prism(R.B, R.key, rect(c[0] - 4.5, c[1] - 1.25, c[0] + 4.5, c[1] + 1.25), R.y, R.y + 0.3, "wood_dark", "wood_floor_oak")
        R.put_box(c, 9.0, 2.5, 0, 0.3)
        for s in (-1.3, 1.3):
            R.stand(e, "screen_projector_on" if s < 0 else "screen_projector", e.L / 2 + s)
        R.B.prop("podium", e.at(e.L / 2 - 3.4, 1.6)[0], e.at(e.L / 2 - 3.4, 1.6)[1], e.yaw, R.y + 0.3, R.key)
        F.seats(R, e, e.L / 2, 5.0, "seat", "chair_cafe_black", 1.05, 0.62, 1.4, 9, skip=0.05)
    S.things(R, "plant_pot", "trash_bin", n=2)
