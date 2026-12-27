"""Curry Student Center: food court and glass dining room on the ground floor, the Indoor Quad with its sunken Pit in an atrium four
storeys high, balconies with the ballroom, meeting rooms and the game room around it.

Plan axes: x from the glass West Addition towards Robinson Hall, z from Blackman Auditorium towards Snell Library.
World level 1 is the "Ground Floor", level 2 the "First Floor" and so on. Sources and what is our own: docs/research/interiors.md.
"""
import math

import numpy as np
import shapely
from shapely.geometry import Polygon

import interior_curry_rooms as C
import interior_kit as K
from interior_builder import Builder
from interior_curry_rooms import AX0, AX1, AZ0, AZ1, BIRCH, BOX, COLX, COLZ, DARK, DEEP, LOW, MID, MIDL, PIT, RED, RX0, RX1, RZ0, RZ1, S1, STEP1, STEP2, W, WHITE
from interior_geom import TAG, multi, rect
from interior_hero import Draw

PALETTE = dict(floor_lobby="terrazzo_light", floor_hall="terrazzo_light", carpet="carpet_grey", floor_class="carpet_grey", ceil_lobby="drywall_white", ceil_open="drywall_white",
               wall_accent="drywall_white", rail="glass", rail_metal="metal_brushed", frame="metal_grey", glass_frame="metal_white", floor_dining="int_carpet_charcoal",
               light=(1.0, 0.96, 0.9), lockers=False)
ATRIUM = rect(AX0, AZ0, AX1, AZ1)
FL = (40.25, 42.15)                                          # flights between the upper balconies: x
RUN = {3: (35.4, 33.2, 27.6, 25.4), 4: (49.6, 47.4, 41.8, 39.6)}   # storey: foot landing z1, z0; head landing z1, z0 one storey higher
NOSE = Polygon([(34.0, AZ0 - 0.2)] + [tuple(p) for p in K.arc(36.4, 11.2, 2.4, 180, 0, 10)] + [(38.8, AZ0 - 0.2)])     # small balcony for the piano
TOWER = rect(30.2, 47.6, 35.0, 50.0)
OFFICE = "int_carpet_charcoal"


def draw(plan):
    B = Builder(plan, PALETTE)
    B.names = {1: "G", 2: "1", 3: "2", 4: "3", 5: "4"}
    B.glass_lifts = (2, 3, 4, 5)
    B.default_draw = 70.0
    for i in range(1, 6):
        B.section(i, draw=95.0 if i == 2 else 80.0)
    for f, lv in ((ground, 1), (first, 2), (second, 3), (third, 4), (fourth, 5)):
        f(Draw(B, lv))
    B.later.append(lambda: hall(B))
    return B


# ---------------------------------------------------------------- the five storeys

def ground(D):
    fl = D.fl
    lamps = dict(kind="panel", step=3.1, k=5.2)
    D.open_floor("lobby", "Campus Crossroads", ceil_h=0, light=lamps, furnish=False)
    D.area((-1, 12.0, 28.1, 46.9), "servery", "Curry Food Court", floor="vct_grey", wall=WHITE, ceil=WHITE, ceil_h=0, light=lamps, furnish=False)
    D.area((STEP2, 12.0, STEP1, 46.9), "dining", "West Addition Dining Room", ceil=WHITE, ceil_h=0, base="", furnish=False, light=dict(kind="panel", step=3.4, k=4.6), opts=dict(drop=MIDL, side="int_slate_tile"))
    D.area((-1, 12.0, STEP2, 46.9), "dining", "West Addition Dining Room", shaft=True, base="", furnish=False, light=False, opts=dict(drop=LOW, side="int_slate_tile", fascia=WHITE))
    D.area((11, 46.9, 20.4, 58), "lobby", "Snell Quad Lobby", ceil_h=0, light=lamps, opts=dict(entry=True))
    D.area((52.0, -1, 61, 12.0), "lobby", "Northeast Lobby", ceil_h=0, light=lamps, opts=dict(entry=True))
    D.area((13, -1, 20.5, 6.0), "lobby", "Information Desk", ceil_h=2.9, light=lamps, wall=WHITE)
    # along Blackman Auditorium
    D.room((23.7, -1, 26.85, 7.2), "restroom", "Women's Restroom", 10, door="s.6")
    D.room((26.85, -1, 30.0, 7.2), "restroom", "Men's Restroom", 12, door="s.4")
    D.room((30.0, -1, 52.0, 7.2), "shop", "Campus Store", door="s.2 s.8", glass=True, floor="vct_beige", ceil_h=3.0, furnish=C.store, opts=dict(glass_top=2.95))
    # behind the counters
    corner = (W[2][0] - (W[2][1] - 21.6) / 4.55 * 2.6, 21.6)
    market = D.room([(28.1, 12.0), (41.0, 12.0), (41.0, 21.6), corner, W[1], W[0]], "shop", "The Market", door=[(31.0, 12.0), (38.6, 12.0), (41.0, 19.5)], glass=True,
                    floor="vct_beige", ceil_h=2.6, furnish=C.market_, opts=dict(glass_top=2.45))
    D.room([corner, (41.0, 21.6), (41.0, 42.2), (28.1, 42.2)] + W[:1:-1], "kitchen", "Food Court Kitchen", ceil_h=2.6, door=[(25.95, 25.85), (25.95, 36.55), (41.0, 30.0)])
    fl.wall(market, next(s for s in fl.spaces if s.type == "servery"))
    D.area((41.0, 12.0, 43.6, 46.6), "corridor", "Service Corridor", ceil_h=2.6, floor="vct_grey")
    gal = D.room((43.6, 12.0, 61.7, 23.7), "gallery", "Gallery 360", door=[(47.5, 12.0), (56.5, 12.0)], glass=True, ceil_h=3.2, floor="wood_floor_oak", opts=dict(glass_top=3.0))
    east = D.room((61.7, 11, 76, 25), "gallery", "Gallery 360 East Room", ceil_h=3.2, floor="wood_floor_oak")
    D.way(gal, east, (61.7, 17.8), 3.0, 2.7)
    D.room((43.6, 23.7, 63, 34.0), "mailroom", "Mail and Package Center", door="w.4")
    D.room((43.6, 34.0, 52.6, 44.2), "mech", "Mechanical Room", door="w.5")
    D.room((52.6, 34.0, 63, 44.2), "storage", "Loading Dock", door="s.4", ceil="ceiling_exposed", ceil_h=0)
    D.area((41.0, 44.2, 63, 46.6), "corridor", "Southeast Corridor", ceil_h=2.8, floor="vct_grey")
    D.area((58.3, 46.6, 63, 51.1), "corridor", "Southeast Corridor", ceil_h=2.8, floor="vct_grey")
    D.room((37.2, 46.6, 58.3, 58), "lounge", "afterHOURS", door=[(37.2, 51.7), (47.3, 46.6), (58.3, 49.0)], ceil=DARK, ceil_h=0, wall="int_wall_navy", floor="wood_dark", light=False, furnish=C.after_hours)
    D.room((28.1, 42.2, 34.8, 47.5), "kitchen", "Dish Room", door="w.5", ceil_h=2.7)
    D.room((34.8, 42.2, 41.0, 47.5), "storage", "Dry Storage", door="e.3")
    D.room((28.1, 47.5, 30.2, 50.0), "storage", "Electrical Closet", door="s.5")
    D.room((35.0, 47.5, 37.2, 50.0), "storage", "Custodial Closet", door="s.5")
    D.room((20.4, 53.4, 28.8, 58), "openoffice", "Campus Card Office", 60, door="n.8", glass=True)
    D.room((28.8, 53.4, 37.2, 58), "copy", "Print and Copy Center", 62, door="n.3", glass=True)
    D.columns([(x, z) for x in COLX for z in (12.2, *COLZ[1:4])] + [(22.5, 46.5)], 0.72, "int_concrete_white")
    D.columns(C.food_columns(), 0.66, WHITE)
    D.entries(depth=0)
    fl.inlays += [(rect(14.6, 7.35, 52, 7.65), "terrazzo_dark"), (rect(14.6, 11.55, 52, 11.85), "terrazzo_dark"), (rect(STEP1, 12.0, STEP1 + 0.3, 46.9), "terrazzo_dark")]
    Z = np.arange(13.5, 47, 2.6)                             # pattern of the dining carpet
    fl.inlays.append((multi([rect(-1, z + 0.7, STEP1, z + 0.76) for z in Z]), "int_carpet_burgundy"))
    fl.inlays.append((shapely.union_all([rect(-1, z, STEP1, z + 0.5) for z in Z] + [rect(x, 12, x + 0.12, 47) for x in (2.6, 8.4, 10.6)]), "carpet_grey"))
    for g, f, a in (((14.3, 0, 20.4, 5.9), C.info, None), ((14.4, 7.2, 52, 12), C.concourse, None), ((14.5, 12.3, 28.0, 46.8), C.counters, None), ((STEP2, 12.0, STEP1 - 0.4, 46.9), C.dining_mid, 90),
                    ((-1, 12.0, STEP2 - 0.4, 46.9), C.dining_low, None), ((11.9, 46.9, 20.4, 57.6), C.quad_lobby, None), ((20.4, 50, 37.2, 53.4), C.south_hall, None), ((52, 0.6, 60.1, 12), C.ne_lobby, None)):
        D.set(g, f, axis=a)


def rows(D, spec, x0, x1, z0, z1, door, **kw):
    """Equal rooms one behind the other along z. spec: (type, name, number)."""
    out = D.rooms(x0, x1, z0, z1, len(spec), "office", along="z", door=door, **kw)
    for s, (t, n, k) in zip(out, spec):
        s.type, s.name, s.num = t, n, str(k)
    return out


def north_rooms(D, a, b, wc, east=RX1):
    """Between the stair and the ballroom: two restrooms, two rooms. a, b: (type, name, number, keywords)."""
    for i, n in enumerate(wc):
        D.room((23.7 + 3.3 * i, -1, 27.0 + 3.3 * i, RZ0), "restroom", "All-Gender Restroom", n, door="s.5")
    m = (30.3 + east) / 2
    for (t, n, k, kw), x0, x1 in ((a, 30.3, m), (b, m, east)):
        D.room((x0, -1, x1, RZ0), t, n, k, door="s.3", **kw)


def columns(D, mid=False):
    D.columns([(x, z) for x in COLX for z in COLZ], 0.75, "int_concrete_white")
    if mid:
        D.columns(MID, 0.6, "int_concrete_white")


def first(D):
    fl = D.fl
    lamps = dict(kind="panel", step=3.1, k=5.0)
    see = dict(floor="carpet_grey", ceil=WHITE, ceil_h=0)
    D.open_floor("quad", "Indoor Quad", light=False, furnish=False, **see)
    D.area(ATRIUM, "quad", "Indoor Quad", floor="carpet_grey", shaft=True, light=False, furnish=False, loot=1.0, opts=dict(fascia=WHITE))
    D.area(PIT, "quad", "The Pit", floor="carpet_grey", base="", shaft=True, light=False, furnish=C.pit_seats, opts=dict(drop=DEEP, side=BIRCH, axis=((0, 1), (-1, 0))))
    # West Addition: dining room below, mezzanine above
    D.area((STEP2, 12.0, 14.2, 46.9), "dining", "West Addition Mezzanine", floor="int_glass_floor", ceil=WHITE, ceil_h=0, light=lamps, wall=RED, furnish=False)
    D.void((-1, 12.0, STEP2, 46.9), gates=[[(STEP2, 18.15), (STEP2, 20.05)]], shaft=False, ceil=WHITE, ceil_h=0, wall=WHITE)
    # west side
    D.area((13, -1, RX0 + 0.3, 14.4), "lounge", "Northwest Lounge", light=lamps, furnish=False, **see)
    rows(D, (("lounge", "Commuter Lounge", 112), ("conference", "Meeting Room", 114), ("openoffice", "Student Activities", 116)), 14.2, RX0, 18.0, 37.0, "e.5", glass=True)
    for z in ((14.4, 18.0), (37.0, 40.6)):
        D.area((14.2, z[0], RX0, z[1]), "corridor", "Mezzanine Passage", floor="carpet_grey", opts=dict(quiet=True), ceil_h=0)
    D.room((14.2, 40.6, RX0, 46.9), "seminar", "Meeting Room", 118, door="e.5", glass=True)
    D.room((11, 46.9, RX0, 58), "lounge", "Quiet Lounge", 120, door="e.3", glass=True)
    # along Blackman
    north_rooms(D, ("studio", "Student Radio", 104, dict(furnish=C.radio, accent=("fabric_navy", "all"), ceil_h=2.7)), ("office", "Record Label Office", 106, {}), (102, 103))
    D.room((RX1, -1, 52.6, RZ0), "office", "Student Media Office", 108, door="s.5")
    D.room((52.6, -1, 63, RZ0), "conference", "Meeting Room", 110, door="s.5")
    D.area((RX1, RZ0, 63, 9.5), "corridor", "North Corridor", floor="carpet_grey", ceil_h=2.6)
    # east side: two centres with glass walls to the quad
    D.room((RX1, 9.5, 63, 15.4), "lounge", "LGBTQA Resource Center", 101, door="w.5 n.7", glass=True, furnish=C.center)
    D.area((RX1, 15.4, 63, 17.9), "corridor", "East Corridor", floor="carpet_grey", ceil_h=2.6)
    c1 = D.room((RX1, 17.9, 63, 33.0), "lounge", "Center for Intercultural Engagement", 144, door="w.3 n.6", glass=True, furnish=C.center)
    c2 = D.room((RX1, 33.0, 63, 48.7), "lounge", "Intercultural Engagement Forum", "144B", door="w.7 s.5", glass=True, furnish=C.forum)
    fl.door(c1, c2, D.pt((57, 33.0)), w=2.0, leaf="door_glass_double")
    D.area((RX1, 48.7, 63, 51.1), "corridor", "Southeast Corridor", floor="carpet_grey", ceil_h=2.6)
    D.room((RX1, 51.1, 51.7, 58), "conference", "Meeting Room", 150, door="n.5")
    D.room((51.7, 51.1, 58.4, 58), "conference", "Meeting Room", 152, door="n.5")
    D.area((RX0, RZ1, RX1, 58), "lounge", "Laptop Lounge", light=lamps, furnish=False, **see)
    columns(D, True)
    planks(D)
    for g, f, a in (((22.7, 14.5, 30.4, 47.4), C.tables, None), ((26.0, 9.6, 42.5, 13.9), C.north_end, None), ((30.4, 38.2, 42.6, 47.4), C.south_end, None), ((14.2, 0.6, 20.5, 14.4), C.nw_lounge, None),
                    ((RX0, RZ1, RX1, 57.6), C.laptops, None), ((STEP2, 12.3, 14.2, 46.9), C.mezzanine, 90), ((AX1, 9.6, RX1, AZ1), C.walkway, None)):
        D.set(g, f, axis=a)


def upper(D, name):
    """Balcony around the atrium; its coffered ceiling and the lamps follow in `hall`."""
    D.open_floor("balcony", name, floor=OFFICE, ceil=WHITE, ceil_h=0, light=False, furnish=False)


def bays(D, west, **kw):
    """Open bays at the windows: one towards the roof terrace, one behind the lifts."""
    see = dict(floor=OFFICE, ceil=WHITE, ceil_h=0, light=dict(kind="panel", step=3.0, k=5.0))
    D.area((12, 26.4, RX0, 32.2), "lounge", west, **see, **kw)
    D.area((28.6, RZ1, 36.6, 58), "lounge", "Elevator Lounge", **see)


def second(D):
    fl = D.fl
    upper(D, "Second Floor Balcony")
    D.void(void_of(3), gates=gates_of(3), opts=dict(fascia=WHITE))
    D.void(BOX, shaft=False, ceil=WHITE, ceil_h=0)
    # ballroom, two storeys high, its wall of slats to the balcony
    b = D.room((46.0, -1, 63, 24.6), "auditorium", "Ballroom", 260, door=[(46.0, 12.6), (46.0, 21.0), (54.0, 24.6)], w=2.0, leaf="door_glass_double", shaft=True, floor="wood_floor_oak",
               wall="int_wall_navy", ceil="int_wall_navy", light=False, furnish=C.ballroom, loot=0.5, base="wood_dark")
    g = D.room((38.2, -1, 46.0, RZ0), "lounge", "Green Room", 262, door="s.4")
    fl.door(g, b, D.pt((46.0, 6.4)))
    D.room((30.3, -1, 38.2, RZ0), "kitchen", "Catering Pantry", 258, door="s.5")
    for i, n in enumerate((252, 254)):
        D.room((23.7 + 3.3 * i, -1, 27.0 + 3.3 * i, RZ0), "restroom", "All-Gender Restroom", n, door="s.5")
    D.room((13, -1, 20.5, RZ0), "conference", "Conference Room", 202, door="s.6")
    D.area((RX1, 24.6, 63, 27.2), "corridor", "Ballroom Corridor", ceil_h=2.6)
    # west and south side
    rows(D, (("openoffice", "Student Life", 206), ("office", "Fraternity and Sorority Life", 222), ("seminar", "Meeting Room", 224)), 12, RX0, RZ0, 26.4, "e.5")
    bays(D, "Terrace Lounge", furnish=C.terrace_lounge)
    rows(D, (("openoffice", "Campus Programs", "228A"), ("openoffice", "Campus Programs", "228B")), 12, RX0, 32.2, 46.9, "e.5")
    D.room((11, 46.9, RX0, 58), "studio", "Programming Lab", 240, door="e.5", ceil="acoustic_tile")
    D.room((RX0, RZ1, 28.6, 58), "office", "Student Conduct Office", 230, door="n.5")
    D.room((36.6, RZ1, RX1, 58), "office", "Off Campus Student Services", 236, door="n.5")
    # east side
    D.room((RX1, 27.2, 53.4, 38.4), "dance", "Dance Studio A", 242, door="w.5 n.7", glass=True, ceil_h=2.8)
    D.room((53.4, 27.2, 63, 38.4), "dance", "Dance Studio B", 244, door="n.4", ceil_h=2.8)
    D.room((RX1, 38.4, 53.4, 48.7), "openoffice", "Student Organizations", 246, door="w.5 s.8")
    D.room((53.4, 38.4, 63, 48.7), "storage", "Costumes and Props", 248, door="s.4")
    D.area((RX1, 48.7, 63, 51.1), "corridor", "Southeast Corridor", ceil_h=2.6)
    D.room((RX1, 51.1, 51.7, 58), "office", "Student Affairs", 250, door="n.5")
    D.room((51.7, 51.1, 58.4, 58), "office", "Student Affairs", 251, door="n.5")
    columns(D, True)
    D.set((RX0, RZ0, RX1 - 2.5, 13.7), C.balcony_north)
    D.set((AX1, 10.5, 46.0, 24.6), C.before_ballroom)


def third(D):
    fl = D.fl
    upper(D, "Third Floor Balcony")
    D.void(void_of(4), gates=gates_of(4), opts=dict(fascia=WHITE))
    up = D.void((46.0, -1, 63, 24.6), shaft=False, group="ballroom", ceil="int_wall_navy", ceil_h=0, wall="int_wall_navy")
    for z in (13.0, 20.5):
        fl.door(up, None, D.pt((46.0, z)), w=3.4, h=(0.85, 2.3), style="window")
    box(D, 330, 331)
    north_rooms(D, ("conference", "Finance Board", 338, {}), ("storage", "Furniture Storage", 339, {}), (302, 304), 46.0)
    D.room((13, -1, 20.5, RZ0), "conference", "Meeting Room", 336, door="s.6")
    rows(D, [("seminar", "Meeting Room", k) for k in (340, 342, 344)], 12, RX0, RZ0, 26.4, "e.5")
    bays(D, "Lounge 328")
    rows(D, [("seminar", "Meeting Room", k) for k in (346, 348)], 12, RX0, 32.2, 46.9, "e.5")
    D.room((11, 46.9, RX0, 58), "seminar", "Senate Chambers", 333, door="e.5", furnish=C.senate, accent=("wood_panel_oak", "outer"))
    D.room((RX0, RZ1, 28.6, 58), "openoffice", "Student Government", 332, door="n.5", glass=True)
    D.room((36.6, RZ1, RX1, 58), "conference", "Meeting Room", 334, door="n.5", glass=True)
    # McLeod Suites: one hall that divides into three
    D.area((RX1, 24.6, 63, 27.2), "corridor", "Northeast Corridor", ceil_h=2.6)
    D.area((RX1, 27.2, 50.6, 48.7), "commons", "McLeod Suites Foyer", floor=OFFICE, ceil=WHITE, ceil_h=0, furnish=C.foyer, light=dict(kind="globe", step=2.8, k=3.4))
    c = [27.2, 34.4, 41.6, 48.7]
    r = [D.room((50.6, c[i], 63, c[i + 1]), "conference", "McLeod Suite", n, door="w.3 w.75", furnish=C.suite, floor="int_carpet_navy", accent=("wood_panel_walnut", "long"),
                light=dict(kind="globe", step=2.6, k=3.0)) for i, n in enumerate((318, 320, 322))]
    for a, b in zip(r, r[1:]):
        fl.door(a, b, D.pt((57.5, b.poly.bounds[1])), w=3.0, h=2.3, style="open")
    D.area((RX1, 48.7, 63, 51.1), "corridor", "Southeast Corridor", ceil_h=2.6)
    D.room((RX1, 51.1, 51.7, 58), "conference", "Meeting Room", 350, door="n.5")
    D.room((51.7, 51.1, 58.4, 58), "study", "Group Study", 352, door="n.5")
    columns(D)


def fourth(D):
    upper(D, "Fourth Floor Balcony")
    D.void(void_of(5), gates=gates_of(5), shaft=False, ceil=WHITE, ceil_h=0)
    box(D, 430, 431)
    north_rooms(D, ("copy", "Work Room", 408, {}), ("office", "Event Management", 424, {}), (402, 406))
    D.room((13, -1, 20.5, RZ0), "conference", "Meeting Room", 410, door="s.6")
    D.room((RX1, -1, 52.6, RZ0), "office", "Event Management", 426, door="s.5")
    D.room((52.6, -1, 63, RZ0), "office", "Event Management", 428, door="s.5")
    D.area((RX1, RZ0, 63, 9.5), "corridor", "North Corridor", ceil_h=2.6)
    D.room((RX1, 9.5, 63, 24.6), "lounge", "Game Room", 420, door="w.25 w.8 s.6", w=2.0, leaf="door_glass_double", glass=True, floor="int_carpet_navy", ceil=WHITE, ceil_h=0, furnish=C.games, light=False,
           accent=("int_wall_blue", "outer"))
    D.area((RX1, 24.6, 63, 27.0), "corridor", "East Corridor", ceil_h=2.6)
    D.room((RX1, 27.0, 63, 40.2), "openoffice", "Center for Student Involvement", 434, door="w.3 w.8 n.7", glass=True)
    D.room((RX1, 40.2, 53.4, 48.7), "conference", "Meeting Room", 433, door="w.5 s.7", glass=True)
    D.room((53.4, 40.2, 63, 48.7), "conference", "Meeting Room", 435, door="s.5")
    D.area((RX1, 48.7, 63, 51.1), "corridor", "Southeast Corridor", ceil_h=2.6)
    D.room((RX1, 51.1, 51.7, 58), "office", "Leadership Programs", 436, door="n.5")
    D.room((51.7, 51.1, 58.4, 58), "office", "Leadership Programs", 438, door="n.5")
    rows(D, (("openoffice", "Student Publications", 412), ("complab", "Media Lab", 414), ("office", "Yearbook Office", 416)), 12, RX0, RZ0, 26.4, "e.5")
    bays(D, "Skyline Lounge")
    rows(D, (("openoffice", "Student Clubs", 418), ("openoffice", "Student Clubs", 419)), 12, RX0, 32.2, 46.9, "e.5")
    D.room((11, 46.9, RX0, 58), "study", "Reading Room", 440, door="e.5", glass=True)
    D.room((RX0, RZ1, 28.6, 58), "office", "Student Involvement", 442, door="n.5")
    D.room((36.6, RZ1, RX1, 58), "conference", "Meeting Room", 444, door="n.5")
    columns(D)


def box(D, a, b):
    """The two meeting rooms of one storey of the white box, with a band of windows to the atrium."""
    x0, z0, x1, z1 = BOX
    m = (z0 + z1) / 2
    for n, r, sides in ((a, (x0, z0, x1, m), "ne"), (b, (x0, m, x1, z1), "se")):
        s = D.room(r, "conference", "Atrium Meeting Room", n, door="w.3", ceil=WHITE)
        for k in sides:
            D.fl.door(s, None, D._side(s.poly, k), w=(x1 - x0 if k in "ns" else m - z0) - 0.9, h=(0.75, 2.25), style="window")


def void_of(lv):
    """Opening of the atrium on the storeys 3 to 5, without landings, piano balcony and meeting box."""
    g = ATRIUM.difference(rect(*BOX))
    if lv == 3:
        g = g.difference(NOSE)
    for k, i in ((lv, 0), (lv - 1, 2)):
        if k in RUN:
            g = g.difference(rect(FL[0] - 0.1, RUN[k][i + 1], AX1 + 0.1, RUN[k][i]))
    return max(getattr(g, "geoms", [g]), key=lambda p: p.area)


def gates_of(lv):
    out = [[(S1[0], AZ0), (S1[1], AZ0)]] if lv == 3 else []
    for k, i in ((lv, 1), (lv - 1, 2)):
        if k in RUN:
            out.append([(FL[0], RUN[k][i]), (FL[1], RUN[k][i])])
    return out


def planks(D):
    """Carpet of planks: single dark and red ones between the grey ones."""
    rnd, cells, out = D.B.rnd, set(), {}
    keep = rect(*PIT).buffer(0.3).union(TOWER)
    while len(cells) < 230:
        i, j = rnd.randrange(int((RX1 - 14.2) / 0.25)), rnd.randrange(56)
        if any((i + a, j) in cells for a in (-1, 0, 1)):
            continue
        g = rect(14.2 + i * 0.25, 1 + j + (i % 2) * 0.5, 14.45 + i * 0.25, 2 + j + (i % 2) * 0.5)
        if g.intersects(keep):
            continue
        cells.add((i, j))
        out.setdefault(rnd.choice(("int_carpet_charcoal", "int_carpet_charcoal", "int_carpet_sand", "int_carpet_burgundy")), []).append(g)
    for m, g in out.items():
        D.inlay(multi(g), m)


# ---------------------------------------------------------------- the hall: stairs, balconies, ceilings, lamps

def hall(B):
    Y = {l: B.floors[l].y for l in B.floors}
    top = Y[5] + B.floors[5].H
    xm = (S1[0] + S1[1]) / 2                                  # dark treads, glass sides
    kw = dict(tread="wood_dark", riser="wood_dark", side="metal_white", style="glass", lip=0.03, nose=0.02, edge="metal_brushed")
    K.flight(B, 2, (xm, S1[2]), (xm, AZ0), S1[1] - S1[0], Y[2], Y[3], **kw)
    for lv, (a1, a0, b1, b0) in RUN.items():
        K.flight(B, lv, (sum(FL) / 2, a0), (sum(FL) / 2, b1), FL[1] - FL[0], Y[lv], Y[lv + 1], **kw)
    box_ = rect(*BOX)
    for lv in (3, 4, 5):                                      # balcony fronts
        skip = [TOWER.buffer(0.02)] + [rect(x - 0.39, z - 0.39, x + 0.39, z + 0.39) for x in COLX for z in COLZ]
        skip += [rect(S1[0] - 0.1, AZ0 - 0.2, S1[1] + 0.1, AZ0 + 0.4)] if lv == 3 else [box_.buffer(0.12, join_style="mitre")]
        for k, z in ((lv, 1), (lv - 1, 2)):
            if k in RUN:
                skip.append(rect(FL[0] - 0.1, RUN[k][z] - 0.3, FL[1] + 0.1, RUN[k][z] + 0.3))
        v = void_of(lv)
        v = v.union(box_).buffer(0.001).buffer(-0.001) if lv == 3 else v
        g = v.difference(v.buffer(-0.1, join_style="mitre")).difference(shapely.union_all(skip))
        K.prism(B, lv, g, Y[lv] - 0.52, Y[lv] + 0.05, WHITE, WHITE, WHITE, collide=False)
        out = [rect(FL[0] - 0.1, RUN[k][i + 1], AX1, RUN[k][i]) for k, i in ((lv, 0), (lv - 1, 2)) if k in RUN] + ([NOSE.intersection(ATRIUM)] if lv == 3 else [])
        for g in out:                                         # undersides of the landings that stand out into the hall
            B.mesh(lv).flat(WHITE, g, Y[lv] - 0.4, False)
    for lv in (2, 3, 4, 5):                                   # coffered ceilings over the walks, a lamp in every coffer
        y, k = Y[lv] + B.floors[lv].H, 0
        for x0, z0, x1, z1 in ((RX0, RZ0, RX1, AZ0), (RX0, AZ1, RX1, RZ1), (RX0, AZ0, AX0, AZ1), (AX1, AZ0, RX1, AZ1)):
            a = 0.0 if x1 - x0 < 3 else math.pi / 2
            for p in K.waffle(B, lv, rect(x0, z0, x1, z1), y, 2.42, 0.2, 0.26):
                B.prop("light_panel", p[0], p[1], a, y - 0.002, lv)
                k += 1
                if k % 2:
                    B.light(p[0], y - 0.05, p[1], lv, 7.0, 9.0, None, (0.58, 1.18), yaw=a)
    roof(B, top)
    for x, z in MID:                                          # red gates under the meeting box
        K.portal(B, 2, (AX0 + 0.36, z), (x + 0.45, z), Y[2], Y[4] - 0.42, 1.0, 0.42)
    B.sign(B.mesh(3), "INDOOR QUAD", (30.0, AZ0 + 0.104), (1, 0), Y[3] - 0.24, 0.3, "int_text_dark")
    B.sign(B.mesh(3), "BALLROOM", (AX1 - 0.104, 15.4), (0, 1), Y[3] - 0.24, 0.26, "int_text_accent")
    B.sign(B.mesh(5), "GAME ROOM", (AX1 - 0.104, 15.4), (0, 1), Y[5] - 0.24, 0.26, "int_text_accent")
    K.clock(B, 2, (22.5, 38.0 + 0.38), (0, 1), Y[2] + 2.3, 0.3)
    pit_edges(B, Y[2])
    glass_stair(B)


def roof(B, top):
    """Waffle slab with skylights over the atrium, the wire sculpture under it."""
    m = B.mesh(5)
    c = K.waffle(B, 5, ATRIUM.difference(rect(*BOX)).difference(TOWER), top, 2.5, 0.62, 0.42)
    lit = [p for p in c if 25 < p[0] < 41 and 11.0 < p[1] < 47]
    for p in lit:
        m.box("int_skylight", p[0], p[1], top - 0.06, top - 0.03, 2.0, 2.0, 0, "t")
    for x in (28.5, 33.5, 38.5):
        for z in (13.0, 20.0, 27.0, 34.0, 41.0, 46.0):
            q = min(lit, key=lambda p: math.hypot(p[0] - x, p[1] - z))
            B.light(q[0], top - 0.12, q[1], 5, 34.0, 17.5, (0.92, 0.97, 1.0), (2.0, 2.0))
    K.wires(B, 5, (35.6, 24.0), top - 4.6, top - 1.3, 2.5, 6, seed=11, top=top - 0.6)


def pit_edges(B, y):
    """Bleachers, steps, guards and the wall of screens around the sunken floor."""
    x0, z0, x1, z1 = PIT
    k, m = 2, B.mesh(2)
    b = [(z0 + 6.2, z0 + 10.4), (z0 + 13.6, z0 + 17.8)]       # bleachers on both sides of the steps
    for a, c in b:
        K.steps(B, k, (x0, c), (x0, a), (1, 0), y, 3, DEEP / 3, 0.8, BIRCH, BIRCH, edge="metal_brushed", e=0.03)
        for i in range(2):                                    # red boxes with sockets
            for t in (0.3, 0.7):
                q, yy = (x0 + 0.8 * i + 0.4, a + (c - a) * (t + 0.08 * i)), y - DEEP / 3 * (i + 1)
                m.box(RED, q[0], q[1], yy, yy + 0.006, 0.24, 0.5, 0, "b")
                m.box("plastic_black", q[0], q[1], yy + 0.006, yy + 0.012, 0.08, 0.16, 0, "b")
    s0, s1 = b[0][1], b[1][0]
    for p, q, d in (((x0, s1), (x0, s0), (1, 0)), ((35.2, z1), (37.8, z1), (0, -1)), ((x1, z0 + 0.4), (x1, z0 + 2.8), (-1, 0))):
        K.steps(B, k, p, q, d, y, 6, DEEP / 6, 0.32, BIRCH, BIRCH)
    for z in (s0, s1):
        B.railing(None, (x0 + 0.02, z), (x0 + 1.55, z), "rails", m, y=y, y1=y - DEEP * 5 / 6)
    e = 0.02
    for p, q in (((x0 - e, z0), (x0 - e, b[0][0])), ((x0 - e, b[1][1]), (x0 - e, z1)), ((x0, z0 - e), (x1, z0 - e)), ((x0, z1 + e), (35.2, z1 + e)), ((37.8, z1 + e), (x1, z1 + e)), ((x1 + e, z0), (x1 + e, z0 + 0.4))):
        B.railing(None, p, q, "glass", m, y=y)
    K.prism(B, k, rect(x1 - 0.16, z0 + 2.9, x1 + 0.02, z1), y - DEEP, y + 1.42, BIRCH, WHITE)
    for z in (20.2, 26.2, 33.4):
        m.box("plastic_black", x1 - 0.18, z, y - 0.18, y + 1.24, 0.05, 2.5, 0)
        m.vrect("screen_on", (x1 - 0.207, z - 1.2), (x1 - 0.207, z + 1.2), y - 0.14, y + 1.2)
        B.light(x1 - 0.5, y + 0.5, z, k, 1.8, 6.0, (0.75, 0.85, 1.0), (2.0, 1.0), kind=0)


def glass_stair(B):
    """Stair of pale green glowing glass from the dining room to the mezzanine, in an L along the facade."""
    y0, y2 = B.floors[1].y - LOW, B.floors[2].y
    y1 = y0 + (y2 - y0) * 14 / 26
    kw = dict(tread="int_glow_green", riser="int_wall_mint", side="metal_brushed", style="glass", lip=0.0)
    K.flight(B, 1, (1.95, 23.74), (1.95, 20.1), 1.7, y0, y1, **kw)
    K.flight(B, 1, (2.92, 19.1), (STEP2, 19.1), 1.7, y1, y2, **kw)
    K.slab(B, 1, rect(1.03, 18.15, 2.92, 20.1), y1, 0.2, "int_glow_green", "metal_brushed", "metal_brushed", [((1.05, 20.1), (1.05, 18.17)), ((1.05, 18.17), (2.92, 18.17))], "glass")
    for p in ((1.2, 18.35), (2.7, 18.35), (1.2, 19.9)):
        B.mesh(1).tube("metal_brushed", (p[0], y0, p[1]), (p[0], y1 - 0.2, p[1]), 0.06, 10)
        B.col.box(p[0], p[1], y0, y1 - 0.2, 0.12, 0.12, 0, TAG["metal"])
    B.light(1.9, y1 + 0.4, 21.6, 1, 2.0, 5.0, (0.75, 1.0, 0.8), (1.2, 2.4), direction=(0, 1, 0))
    B.light(4.4, y1 + 1.4, 19.1, 1, 2.0, 5.0, (0.75, 1.0, 0.8), (2.4, 1.2), direction=(0, 1, 0))
