"""West Village H: Khoury College on floors 1 to 4 round an atrium, a residence tower with four-person apartments above it.

Plan axes: x from the low wing in the south-west to the main entrance in the north-east, z from Huntington Avenue into the block. The low wing
stands at 45 degrees and has axes of its own: u along it, away from the atrium, and v from the avenue to the passage.
Sources and what is our own: docs/research/interiors.md.
"""
import math

import numpy as np
from shapely.geometry import Point, Polygon

import interior_furnish as F
import interior_kit as K
import interior_sets as S
from interior_builder import Builder
from interior_geom import TAG, rect
from interior_hero import Draw

TILE, WHITE, PLUM, LILAC = "terrazzo_light", "drywall_white", "int_wall_plum", "int_wall_lilac"
PALETTE = dict(floor_lobby=TILE, floor_hall=TILE, floor_class="carpet_grey", carpet="carpet_grey", ceil_lobby=WHITE, ceil_open="ceiling_exposed", door="door_wood",
               door_class="door_wood_glass", rail="glass", frame="metal_grey", floor_dorm="wood_floor_oak", lockers=False)
EU = np.array((-0.70379, 0.71040))
EV = np.array((0.71040, 0.70379))
ATRIUM = [(33.6, 12.4), (41.0, 12.4), (41.0, 26.4), (31.6, 26.4), (25.6, 20.45)]
STAIR = (36.4, 19.4, 41.0, 26.4)
V0, V1 = 37.6, 39.9                                          # corridor of the low wing
MID = 55.9                                                   # middle of the tower
PLUMS = ("int_fabric_plum", "int_fabric_lilac", "fabric_grey")


AX = (tuple(EU), tuple(EV))                                  # furniture in the low wing follows its walls


def P(u, v):
    return EU * u + EV * v


def wing(D, u0, v0, u1, v1):
    """Rectangle in the axes of the low wing; its cross walls move aside where they would meet a window."""
    u0 += D._shift(P(u0, v0), P(u0, v1), EU)
    u1 += D._shift(P(u1, v0), P(u1, v1), EU)
    v0 += D._shift(P(u0, v0), P(u1, v0), EV)
    v1 += D._shift(P(u0, v1), P(u1, v1), EV)
    return Polygon([P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)])


def row(D, z):
    """z of a wall that runs from side to side of the tower, moved so that it meets both fronts beside the windows."""
    return z + Draw._shift(D, np.array((38.0, z)), np.array((76.0, z)), np.array((0.0, 1.0)))


def join(*g):
    a = g[0]
    for b in g[1:]:
        a = a.union(b.buffer(0.01, join_style="mitre"))
    return a.buffer(0)


def draw(plan):
    B = Builder(plan, PALETTE)
    for lv in (1, 2, 3, 4):
        B.section(lv, draw=80.0)
    stair = K.OpenStair(B, STAIR, "s", [1, 2, 3, 4], tread="int_wood_white", side=WHITE, floor=TILE, style="glass", lip=0.04, nose=0.03)
    for lv in B.floors:
        D = Draw(B, lv)
        ground(D, stair) if lv == 1 else college(D, stair) if lv <= 4 else tower(D)
    B.later.append(lambda: atrium_parts(B))
    return B


def core(D, lv):
    """The rooms round the lifts, the same on the four college floors."""
    D.room((51.2, 15.6, 55.8, 21.9), "restroom", "Women's Restroom", f"{lv}50", door="s.3")
    D.room((55.8, 15.6, 60.4, 21.9), "restroom", "Men's Restroom", f"{lv}52", door="s.7")
    D.room((47.9, 19.8, 51.2, 21.9), "storage", "Janitor", "", door="s")
    D.room((60.4, 19.8, 63.7, 21.9), "restroom", "All-Gender Restroom", f"{lv}54", door="s")


# ---------------------------------------------------------------- floor 1

def ground(D, stair):
    fl = D.fl
    lamp = dict(step=3.4, k=5.2)
    zn = 9.4 + D._shift(np.array((57.0, 9.4)), np.array((74.0, 9.4)), np.array((0.0, 1.0)))
    D.open_floor("lobby", "Khoury Lobby", floor=TILE, ceil=WHITE, ceil_h=3.35, light=lamp, furnish=False, opts=dict(entry=True))
    D.area(ATRIUM, "atrium", "West Village H Atrium", floor=TILE, shaft=True, light=False, furnish=False)
    D.area(rect(43.4, zn, 70, 13.1), "lobby", "Elevator Lobby", floor=TILE, ceil=WHITE, ceil_h=3.0, light=dict(step=3.0, k=5.0), furnish=False)
    D.area((63.7, 13.1, 70, 24.8), "lobby", "Residence Lobby", floor=TILE, ceil=WHITE, ceil_h=3.0, light=dict(step=3.0, k=5.0), furnish=False)
    # towards the avenue: the plum room and the glass lab opposite the lifts
    D.room([(39, -1), (57.0, -1), (57.0, zn), (43.4, zn), (43.4, 6), (39, 6)], "lounge", "Khoury Student Room", 102, door=[(46.0, zn), (54.4, zn)], glass=True, w=1.8,
           floor="int_carpet_plum", wall=PLUM, ceil="ceiling_exposed", ceil_h=0, light=dict(step=3.0, k=5.4), furnish=plum_room)
    D.room(rect(57.0, -1, 74, zn), "complab", "Digital Learning Lab", 104, door=[(59.2, zn), (66.4, zn)], glass=True, floor="int_carpet_charcoal", ceil="ceiling_exposed", ceil_h=0,
           light=dict(step=3.0, k=5.6))
    core(D, 1)
    D.room((43.4, 13.1, 47.9, 21.9), "conference", "Conference Room", 118, door=(43.4, 20.4), glass=True)
    # low wing
    D.room(wing(D, -1.0, 26, 9.7, V0), "classroom", "Classroom", 108, door=[tuple(P(0.6, V0)), tuple(P(8.2, V0))], opts=dict(axis=AX))
    D.room(wing(D, 9.7, 26, 20.4, V0), "classroom", "Classroom", 110, door=[tuple(P(11.2, V0)), tuple(P(18.8, V0))], opts=dict(axis=AX))
    for i, u in enumerate((6.0, 10.8, 15.6)):
        D.room(wing(D, u, V1, u + 4.8, 50), "conference", "Conference Room", 112 + 2 * i, door=tuple(P(u + 1.1, V1)), glass=True, wall=WHITE, opts=dict(axis=AX))
    D.room(join(wing(D, 23.8, 26, 30, V1), wing(D, 24.1, V1, 30, 45), wing(D, 20.4, 26, 23.8, 31.1)), "makerspace", "Digital Lab", 116, door=tuple(P(23.8, 38.7)), glass=True, floor="carpet_grey", opts=dict(axis=AX),
           furnish=digital_lab)
    D.area(wing(D, 20.4, V1, 24.1, 50), "lobby", "Quad Entrance", floor=TILE, ceil=WHITE, ceil_h=3.0, furnish=False)
    D.area(join(wing(D, -1.0, V0, 23.8, V1)), "corridor", "College Hall", floor=TILE, ceil="acoustic_tile", ceil_h=2.9)
    D.area(wing(D, 1.0, V1, 6.0, 50), "lobby", "Passage Entrance", floor=TILE, ceil=WHITE, ceil_h=3.0, furnish=False)
    stair.draw(D)
    D.entries(depth=0)
    D.columns([(43.4, 13.1), (43.4, 26.4), (50.6, 26.4), (57.8, 26.4), tuple(P(-3.5, 32.6)), (33.6, 12.4)], 0.5, WHITE, True)
    # furniture
    D.set(Polygon([(33.4, 12.8), (40.6, 12.8), (40.6, 19.0), (35.9, 19.0), (35.9, 26.0), (31.8, 26.0), (26.3, 20.5)]), seats_atrium)
    D.set((44.2, 22.4, 62.6, 29.4), lobby)
    D.set((63.9, 13.3, 68.5, 24.4), residence)
    D.set(Polygon([P(-3.0, 28.8), P(-3.0, 31.9), (33.4, 11.8), (42.8, 11.8), (42.8, 8.0), (33.4, 8.0)]), S.window_bar)
    fl.fittings.append(lift_signs)


def lift_signs(fl):
    B = fl.b
    m = B.mesh(fl.level)
    for x, t in ((53.5, "KHOURY COLLEGE  1-4"), (58.1, "RESIDENCES  5-16")):
        B.sign(m, t, (x, 13.1 - 0.108), (-1, 0), fl.y + 2.62, 0.15, "int_text_dark")


def plum_room(R):
    """Shared student room: plum walls and furniture, tables that can be moved, a work bar along the glass towards the avenue."""
    B, y = R.B, R.y
    S.window_bar(R, top="int_wood_white")
    for c, r, a0, a1 in (((50.2, 8.2), 1.75, 186, 354),):           # between the two doors, its back to the tables
        K.curved_sofa(R, c, r, a0, a1, mats=("int_fabric_plum", "int_fabric_lilac"))
        R.put("table_cafe", c, 0.2, pad=-0.05)

    S.tables(R.sub(rect(44.6, 1.6, 56.4, 5.0)), "table_study", ("chair_task", "chair_cafe_white"), per=2, pu=2.7, pv=2.6)
    S.poufs(R, 8, PLUMS)
    S.things(R, "whiteboard_wall", "screen_tv", "plant_pot", "trash_bin", n=1)
    for x in (45.4, 48.6, 51.8, 55.0):                       # round felt lamps under the open ceiling
        K.ring_lamp(R, (x, 4.6), 0.75, y + 3.0, k=2.2)


def digital_lab(R):
    S.window_bar(R)
    a = R.sub(wing_rect(24.6, 29.4, 27.2, 36.8))
    S.pcs(a, chair=("chair_task",))
    S.things(R, "screen_tv", "whiteboard_wall", "printer_3d", "cabinet_file", "trash_bin", n=1)


def wing_rect(u0, v0, u1, v1):
    return Polygon([P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)])


def seats_atrium(R):
    """About fifty seats at white tables, planters between them."""
    S.rounds(R, table="table_round", chair=("chair_shell_white", "chair_shell_white", "chair_cafe_white", "chair_shell_black"), n=4, pitch=2.55)
    S.things(R, "trash_bin", "recycling_bin", n=1)


def lobby(R):
    B, y, m = R.B, R.y, R.mesh
    # desk of the systems help team, on the axis of the main entrance
    line = K.arc(47.2, 30.6, 3.2, 215, 325, 16)
    g = K.counter(B, R.key, line, y, 0.68, 1.06, PLUM, "marble_light")
    R.take_poly(g, 1.1)
    p = np.array((47.2, 30.6 - 3.2 - 0.36))
    B.sign(m, "SYSTEMS HELP", (p[0], p[1] - 0.012), (-1, 0), y + 0.62, 0.17, "int_text_white")
    for a in (245, 295):
        q = K.arc(47.2, 30.6, 2.3, a, a, 1)[0]
        R.put("chair_task", q, math.radians(180 if a < 270 else 170), check=False)
    # name of the college on the wall beside the lifts
    B.sign(m, "KHOURY COLLEGE OF COMPUTER SCIENCES", (55.8, 21.9 + 0.075), (1, 0), y + 2.83, 0.27, "int_text_plum" if False else "int_text_dark")
    for x in (52.4, 57.2):
        R.put("sofa_grey", (x, 28.6), 0.0)
        R.put("table_cafe", (x, 27.4), 0.1)
        for s in (-1, 1):
            R.put("armchair_grey" if s < 0 else "armchair_black", (x + s * 0.85, 26.1), math.pi + s * 0.2)
    R.put("totem_screen", (61.4, 28.4), math.radians(70))
    for q in ((54.8, 28.9), (49.7, 28.8), (62.6, 22.9)):
        R.put("plant_pot", q, 0.0)
    for x in (45.2, 48.6):
        R.put("kiosk_info", (x, 22.9), math.pi)


def residence(R):
    """Lobby of the residence tower: gates, proctor desk, parcel lockers."""
    K.gates(R, (64.0, 21.4), (68.4, 21.4), 4)
    R.put("desk_front", (67.7, 17.4), math.radians(-90))
    R.put("chair_task", (68.35, 17.0), math.radians(-90), check=False)
    for z in (14.6, 15.4, 16.2, 17.0, 17.8, 18.6, 19.4):
        R.put("locker_closed", (63.95, z), math.radians(90), pad=-0.02)
    R.B.sign(R.mesh, "WEST VILLAGE H RESIDENCES", (63.7 + 0.075, 17.0), (0, -1), R.y + 2.45, 0.2, "int_text_dark")
    R.put("plant_pot", (68.2, 14.0), 0.0)


# ---------------------------------------------------------------- floors 2 to 4

NAMES = {
    2: dict(north=None, sofa="Second Floor Lounge", nw=[("complab", "Teaching Lab", "210A"), ("complab", "Teaching Lab", "210B"), ("complab", "Teaching Lab", "212")], south="Khoury Advising", se="Graduate Programs",
            west=[("conference", "Meeting Room", "204"), ("copy", "Kitchenette and Copy", "206")]),
    3: dict(north=[(40, 52.0, "complab", "Data Science Lab", 310), (52.0, 62.4, "openoffice", "Theory and Formal Methods", 312), (62.4, 74, "conference", "Conference Room", 366)], sofa="Open Study Area",
            nw=[("complab", "Lab", "308"), ("openoffice", "Programming Research Lab", "314"), ("complab", "Visualization Lab", "316")], south="Faculty Offices", se="Research Offices",
            west=[("study", "Group Study", "304"), ("study", "Group Study", "306")]),
    4: dict(north=[(40, 52.8, "studio", "Motion Capture Lab", 410), (52.8, 62.4, "complab", "Game Design Lab", 412), (62.4, 74, "openoffice", "Civic AI Lab", 414)], sofa="Break Area",
            nw=[("openoffice", "Systems Lab", "420"), ("server", "Server Room", "422"), ("openoffice", "PhD Desks", "424")], south="Faculty Offices", se="Research Offices",
            west=[("conference", "Meeting Room", "404"), ("copy", "Kitchenette and Copy", "406")]),
}


def college(D, stair):
    lv, fl, N = D.lv, D.fl, NAMES[D.lv]
    c = str(lv)
    D.open_floor("corridor", "Atrium Gallery", floor=TILE, ceil="acoustic_tile", ceil_h=2.85, light=dict(step=3.2, k=5.0), furnish=False)
    D.area((43.4, 10.4, 65.7, 13.1), "corridor", "Elevator Lobby", floor=TILE, ceil=WHITE, ceil_h=2.8, light=dict(step=3.0, k=5.0), furnish=False)
    D.area(Polygon([P(-3.4, 26), P(-3.4, 32.6), (33.6, 12.4), (43.4, 12.4), (43.4, 6), (30, 6)]), "commons", N["sofa"], floor="int_carpet_lilac" if lv != 3 else "carpet_grey", ceil="ceiling_exposed", ceil_h=0,
           light=dict(step=3.0, k=5.0), furnish={2: gallery_lounge, 3: gallery_study, 4: gallery_break}[lv])
    core(D, lv)
    for i, (t, n, k) in enumerate(N["west"]):
        z = 13.1 + 4.4 * i
        D.room((43.4, z, 47.9, z + 4.4), t, n, k, door=(43.4, z + 1.0), glass=t != "copy")
    # east side: small offices behind the metal front
    D.rooms(65.7, 70, 10.4, 24.8, 4, "office", "Office", [f"{c}{k}" for k in (68, 70, 72, 74)], door="w", along="z")
    # towards the avenue
    if lv == 2:
        D.room([(43.2, 4.4), (55.9, 4.4), (55.9, 10.4), (43.2, 10.4)], "openoffice", "Dean and Staff Collaboration Suite", "202", door=[(49.6, 10.4)], glass=True, w=1.8, accent=(PLUM, "long"))
        for i, (a, b) in enumerate(((39, 45.0), (45.0, 48.6), (48.6, 52.2), (52.2, 55.9))):
            D.room((a, -1, b, 4.4), "conference" if i == 3 else "office", ("Dean", "Associate Dean", "Office", "Meeting Room")[i], "202" + "ABCD"[i], door=(max(a, 43.2) + 0.9, 4.4), glass=i == 3)
        D.room([(55.9, 4.4), (70, 4.4), (70, 10.4), (55.9, 10.4)], "openoffice", "Finance and Operations", "266", door=[(61.0, 10.4)], glass=True)
        for i, (a, b) in enumerate(((55.9, 59.6), (59.6, 63.2), (63.2, 66.8), (66.8, 74))):
            D.room((a, -1, b, 4.4), "office", "Office", "266" + "ABCD"[i], door=(a + 0.9, 4.4))
    else:
        for x0, x1, t, n, k in N["north"]:
            own = {410: dict(furnish=motion, floor="int_carpet_charcoal", wall="int_wall_charcoal", ceil="ceiling_exposed", ceil_h=0), 412: dict(furnish=games, wall=WHITE)}.get(k, {})
            g = [(x0, -1), (x1, -1), (x1, 10.4), (43.4, 10.4), (43.4, 6), (x0, 6)] if x0 < 43 else (x0, -1, x1, 10.4)
            D.room(g, t, n, k, door=[(max(x0, 43.4) + 1.6, 10.4), (min(x1, 65.4) - 1.4, 10.4)], glass=k != 410, **own)
    # south strip and the low wing: suites with offices along the front
    for i, (a, b) in enumerate(((43.4, 54.2), (54.2, 65.4))):
        suite(D, rect(a, 23.8, b, 26.1), [rect(a + (b - a) * j / 3, 26.1, a + (b - a) * (j + 1) / 3, 31) for j in range(3)], N["south"], f"{c}{40 + i * 2}", (a + 1.6, 23.8), [(a + (b - a) * (j + 0.5) / 3, 26.1) for j in range(3)])
    for i, (a, b) in enumerate(((-1.0, 9.7), (9.7, 20.4))):
        w3 = (b - a) / 3
        suite(D, wing(D, a, V1, b, 44.3), [wing(D, a + w3 * j, 44.3, a + w3 * (j + 1), 50) for j in range(3)], N["se"], f"{c}{30 + i * 2}", tuple(P(a + 2.0, V1)), [tuple(P(a + w3 * (j + 0.5), 44.3)) for j in range(3)], axis=AX)
    cut = (-1.0, 6.1, 13.2, 20.4)
    for (t, n, k), a, b in zip(N["nw"], cut, cut[1:]):
        D.room(wing(D, a, 26, b, V0), t, n, k, door=tuple(P(b - 1.2, V0)), glass=t != "server", opts=dict(axis=AX))
    D.room(wing(D, 20.4, V1, 24.1, 50), "conference", "Meeting Room", f"{c}34", door=tuple(P(21.6, V1)), glass=True, opts=dict(axis=AX))
    D.room(wing(D, 24.1, V1, 30, 45), "office", "Office", f"{c}36", door=tuple(P(25.6, V1)), opts=dict(axis=AX))
    D.room(join(wing(D, 23.8, 26, 30, V0), wing(D, 20.4, 26, 23.8, 31.1)), "seminar", "Seminar Room", f"{c}26", door=tuple(P(25.6, V0)), opts=dict(axis=AX))
    D.area(wing(D, -1.0, V0, 30, V1), "corridor", "College Hall", floor=TILE, ceil="acoustic_tile", ceil_h=2.75)
    D.void(ATRIUM, shaft=lv < 4, **({} if lv < 4 else dict(ceil=WHITE, ceil_h=0)))
    stair.draw(D, **({} if lv < 4 else dict(ceil=WHITE, ceil_h=0)))
    fl.fittings.append(lift_signs)


def suite(D, outer, offices, name, num, door, doors, **ax):
    s = D.room(outer, "openoffice", name, num, door=door, glass=True, opts=dict(ax))
    for i, (g, d) in enumerate(zip(offices, doors)):
        D.room(g, "office", "Office", num + "ABC"[i], door=tuple(d), opts=dict(ax))
    return s


def gallery_lounge(R):
    """Sofas and stools, about ten seats, in the colours of the student room."""
    a = R.sub(wing_rect(-3.0, 28.8, 3.0, 32.2)) if False else R
    K.curved_sofa(R, (39.4, 9.6), 1.6, 180, 360, mats=("int_fabric_plum", "int_fabric_lilac"))
    R.put("table_cafe", (39.4, 9.4), 0.1, pad=-0.05)
    S.poufs(a, 6, PLUMS)
    S.window_bar(R, top="int_wood_white")
    S.things(R, "plant_pot", "screen_tv", "trash_bin", "recycling_bin", n=1)


def gallery_study(R):
    S.tables(R.sub(rect(33.6, 8.2, 42.9, 12.0)), "table_study", ("chair_shell_white", "chair_cafe_wood"), per=2, pu=2.5, pv=2.4)
    S.window_bar(R, top="int_wood_white")
    q = R.sub(Polygon([P(-3.2, 29.6), P(-3.2, 32.3), (33.0, 12.2), (30.2, 11.0)]))
    S.rounds(q, table="table_cafe_wood", chair=("chair_shell_white", "chair_cafe_wood"), n=3, pitch=2.3)
    S.things(R, "plant_pot", "whiteboard_wall", "trash_bin", "recycling_bin", n=1)


def gallery_break(R):
    S.rounds(R.sub(rect(33.6, 8.0, 42.9, 12.0)), table="table_round", chair=("chair_shell_white", "chair_shell_black"), n=4, pitch=2.9)
    F.kitchenette(R, 1)
    S.soft(R.sub(Polygon([P(-3.2, 28.8), P(-3.2, 32.3), (33.0, 12.2), (30.2, 10.4)])), colors=("grey", "black"))
    S.things(R, "vending", "plant_pot", "trash_bin", "recycling_bin", n=1)


def motion(R):
    """Motion capture stage: a marked floor, cameras on a truss all round, operators' desks."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = 44.6, 1.4, 51.4, 8.4
    h = y + 2.95
    for a, b in (((x0, z0), (x1, z0)), ((x1, z0), (x1, z1)), ((x1, z1), (x0, z1)), ((x0, z1), (x0, z0))):
        for o in (0.0, 0.22):
            m.tube("metal_black", (a[0], h + o, a[1]), (b[0], h + o, b[1]), 0.025, 6)
        a, b = np.array(a), np.array(b)
        d = (b - a) / np.hypot(*(b - a))
        n = np.array([-d[1], d[0]])
        for t in (0.12, 0.5, 0.88):
            c = a + (b - a) * t
            yaw = math.atan2(n[0], -n[1])
            m.box("metal_black", c[0], c[1], h - 0.2, h - 0.02, 0.13, 0.16, yaw)
            q = c + n * 0.09
            m.vrect("int_glow_red", q - d * 0.045, q + d * 0.045, h - 0.16, h - 0.07)
            m.vrect("int_glow_red", q + d * 0.045, q - d * 0.045, h - 0.16, h - 0.07)
    for x in (x0, x1):
        for z in (z0, z1):
            m.tube("metal_black", (x, y, z), (x, h + 0.22, z), 0.035, 8)
            R.put_box((x, z), 0.1, 0.1, 0, 2.2)
            B.col.box(x, z, y, y + 2.2, 0.09, 0.09, 0, TAG["metal"])
    e = 0.012
    K.prism(B, R.key, rect(x0 + 0.5, z0 + 0.5, x1 - 0.5, z1 - 0.5), y + 0.002, y + e, "rubber_black", "int_carpet_plum", collide=False)
    for t in np.linspace(x0 + 1.0, x1 - 1.0, 6):
        m.box("road_marking_white", t, (z0 + z1) / 2, y + e, y + e + 0.004, 0.03, z1 - z0 - 1.4, 0)
    R.block(rect(x0 + 0.4, z0 + 0.4, x1 - 0.4, z1 - 0.4)) if hasattr(R, "block") else None
    S.things(R, "desk_computer", "desk_computer", "cabinet_file", "whiteboard_wall", "trash_bin", n=1)


def games(R):
    """Game design lab: computers, and a corner with sofas and screens to try things out."""
    S.pcs(R.sub(rect(53.4, 4.6, 61.8, 10.0)), chair=("chair_task_red", "chair_task"))
    R.put("sofa_navy", (55.0, 3.1), 0.0)
    R.put("sofa_navy", (59.4, 3.1), 0.0)
    S.poufs(R, 5, PLUMS)
    S.things(R, "screen_tv", "screen_tv", "shelf_books", "trash_bin", n=1)


# ---------------------------------------------------------------- floors 5 to 16

LOUNGES = (5, 11)


def tower(D):
    lv = D.lv
    D.z = [row(D, z) for z in (4.5, 5.9, 11.3, 13.1, 21.1)]      # slab, hall, corridor, corridor, bedrooms
    D.open_floor("corridor", "Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.45, light=dict(step=3.4, k=4.2))
    flip = Draw(D.B, lv, to=lambda x, z: (2 * MID - x, z))
    flip.z = D.z
    north(D, f"{lv}01")
    north(flip, f"{lv}02")
    south(flip, f"{lv}03")
    if lv in LOUNGES:
        z3 = D.z[3]
        D.room([(42, z3), (47.9, z3), (47.9, 19.7), (51.2, 19.7), (51.2, 26), (42, 26)], "lounge", "TV Lounge", "", door=(46.4, z3), glass=True, floor="carpet_grey", accent=("int_wall_teal", "long"))
        D.room([(51.2, 15.6), (MID, 15.6), (MID, 26), (51.2, 26)], "laundry", "Laundry", "", door=(51.2, 22.4))
    else:
        south(D, f"{lv}04")


def one():
    return dict(one_door=True)


def north(D, n):
    """Apartment towards the avenue: living room and three bedrooms behind the aqua glass, the fourth bedroom at the side."""
    z0, z1, z2 = D.z[:3]
    D.room([(49.9, -1), (MID, -1), (MID, 8.4), (52.9, 8.4), (52.9, z2), (49.9, z2)], "living", "Apartment", n, door=(51.4, z2), opts=dict(kitchen=True))
    D.room([(52.9, 8.4), (MID, 8.4), (MID, z2), (52.9, z2)], "bath", "Bathroom", "", door=(52.9, 9.6), opts=one())
    D.room([(42, z0), (49.9, z0), (49.9, z1), (42, z1)], "corridor", "Apartment Hall", "", door=(49.9, (z0 + z1) / 2), group="flat" + n, furnish=False, floor="wood_floor_oak")
    cut = [39] + [x + Draw._shift(D, D.pt((x, -1)), D.pt((x, z0)), np.array((1.0, 0.0))) * (1 if D.pt((1, 0))[0] > D.pt((0, 0))[0] else -1) for x in (44.9, 47.4)] + [49.9]
    for a, b, k in zip(cut, cut[1:], "ABC"):
        D.room([(a, -1), (b, -1), (b, z0), (a, z0)], "bedroom", "Bedroom", n + k, door=(max(a, 43.4) + 0.75, z0), opts=one())
    D.room([(42, z1), (47.0, z1), (47.0, z2), (42, z2)], "bedroom", "Bedroom", n + "D", door=(45.8, z1), opts=one())
    D.room([(47.0, z1), (49.9, z1), (49.9, 8.6), (47.0, 8.6)], "bath", "Bathroom", "", door=(48.0, z1), opts=one())
    D.room([(47.0, 8.6), (49.9, 8.6), (49.9, z2), (47.0, z2)], "storage", "Closet", "", door=(49.9, 10.3), opts=dict(closet=True, one_door=True))


def south(D, n):
    """Apartment towards the quad: living room at the side front, bedrooms in a row, baths behind the lifts."""
    z3, z4 = D.z[3:]
    D.room([(42, z3), (47.9, z3), (47.9, z4), (42, z4)], "living", "Apartment", n, door=(46.4, z3), opts=dict(kitchen=True))
    D.room([(47.9, 19.7), (MID, 19.7), (MID, z4), (47.9, z4)], "corridor", "Apartment Hall", "", door=(47.9, (19.75 + z4) / 2), group="flat" + n, furnish=False, floor="wood_floor_oak")
    cut = [42] + [x + Draw._shift(D, D.pt((x, z4)), D.pt((x, 26)), np.array((1.0, 0.0))) * (1 if D.pt((1, 0))[0] > D.pt((0, 0))[0] else -1) for x in (46.7, 49.8, 52.9)] + [MID]
    for a, b, k in zip(cut, cut[1:], "ABCD"):
        D.room([(a, z4), (b, z4), (b, 26), (a, 26)], "bedroom", "Bedroom", n + k, door=(a + 0.8 if a > 43 else 45.4, z4), opts=one())
    D.room([(51.2, 15.6), (53.9, 15.6), (53.9, 19.7), (51.2, 19.7)], "bath", "Bathroom", "", door=(52.4, 19.7), opts=one())
    D.room([(53.9, 15.6), (MID, 15.6), (MID, 19.7), (53.9, 19.7)], "bath", "Bathroom", "", door=(54.9, 19.7), opts=one())


# ---------------------------------------------------------------- atrium

def atrium_parts(B):
    """Skylight and a hanging network of nodes and lines, an original piece for the computer scientists' hall."""
    top = B.floors[4]
    y1 = top.y + top.H
    hole = Polygon(ATRIUM)
    inner = hole.buffer(-0.7, join_style="mitre")
    K.prism(B, 4, inner, y1 - 0.05, y1 - 0.02, WHITE, "", "int_skylight", collide=False)
    K.waffle(B, 4, inner, y1 - 0.06, pitch=1.55, h=0.34, rib=0.1, mat=WHITE)
    for x, z in ((36.5, 15.6), (38.8, 16.4), (33.2, 20.6), (34.6, 23.8), (30.0, 21.4)):
        B.light(x, y1 - 0.6, z, 4, 9.0, 16.0, (0.93, 0.96, 1.0), (1.6, 1.6))
    for lv in (2, 3):
        y = B.floors[lv].y
        for x, z in ((36.6, 15.4), (32.4, 21.6)):
            B.light(x, y + 2.2, z, lv, 4.0, 11.0, (1.0, 0.96, 0.9), (0.6, 0.6), kind=0)
    # the network
    free = hole.buffer(-1.0).difference(rect(STAIR[0] - 0.9, STAIR[1] - 0.9, STAIR[2] + 1, STAIR[3] + 1))
    rnd = np.random.default_rng(16)
    x0, z0, x1, z1 = free.bounds
    lo, hi = B.floors[2].y + 0.2, y1 - 1.3
    N = []
    while len(N) < 40:
        p = np.array([rnd.uniform(x0, x1), rnd.uniform(lo, hi), rnd.uniform(z0, z1)])
        if free.contains(Point(p[0], p[2])) and all(np.linalg.norm(p - q) > 1.15 for q in N):
            N.append(p)
    N = np.array(N)
    m = B.mesh(3)
    done = set()
    for i, p in enumerate(N):
        for j in np.argsort(np.linalg.norm(N - p, axis=1))[1:4]:
            k = (min(i, j), max(i, j))
            if k in done or np.linalg.norm(N[j] - p) > 4.2:
                continue
            done.add(k)
            m.tube("metal_white", tuple(p), tuple(N[j]), 0.013, 5)
    for i, p in enumerate(N):
        r = (0.24, 0.15, 0.19, 0.13)[i % 4]
        mat = ("int_glow_white", "int_wall_plum", "metal_white", "int_wall_lilac", "int_glow_white", "int_wall_plum")[i % 6]
        prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, 9)]
        K.turned(B, 3, (p[0], p[2]), p[1], prof, mat, 14)
        if i % 5 == 0:
            m.tube("metal_grey", (p[0], p[1] + r, p[2]), (p[0], y1 - 0.4, p[2]), 0.006, 4)
