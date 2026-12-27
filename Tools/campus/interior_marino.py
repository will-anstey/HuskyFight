"""Marino Recreation Center: a hall three storeys high behind the entrance, the big stair up to the gymnasium with its three courts,
cardio floor and weight floor on curved balconies behind the round glass corner, and the running track above the courts.

Plan axes: x along Huntington Avenue from the Forsyth corner, z from the back of the building towards Huntington Avenue.
Sources and what is our own: docs/research/interiors.md.
"""
import math
from types import SimpleNamespace

import numpy as np
from shapely.geometry import LineString, Point, Polygon

import interior_furnish as F
import interior_kit as K
import interior_sets as S
from interior_builder import Builder
from interior_geom import TAG, fwd, rect, right, yaw_of
from interior_hero import Draw

PALETTE = dict(floor_lobby="int_slate_tile", floor_hall="int_slate_tile", carpet="rubber_floor", floor_class="vct_grey", ceil_lobby="drywall_white", ceil_open="drywall_white",
               wall_accent="drywall_white", rail="woodbars", rail_metal="metal_black", frame="metal_black", door_class="door_wood_glass", stair_floor="rubber_floor",
               light=(1.0, 0.96, 0.9), lockers=False)
C0, R0 = (4.8, 48.0), 18.1                                   # centre and radius of the curved balconies, concentric with the glass corner
ARC = K.arc(*C0, R0, -30.2, 30.2, 14)
NORTH, EAST, BACK = 38.9, 37.0, 33.6                         # edge of the gallery, edge of the east wing, wall of the gymnasium
VOID = Polygon([(20.45, NORTH)] + ARC[1:-1] + [(20.6, 57.1), (20.9, 61.5), (EAST, 61.5), (EAST, NORTH)])
S1 = (23.6, 27.0)                                            # big stair: x range; it runs from z 48.9 up to the gallery edge
S2 = (27.9, NORTH, 31.5, 44.6)                               # second stair, from the gallery to the top floor
COLS = [(18.9, 40.1), (20.95, 45.2), (20.95, 50.8), (18.9, 55.9), (11.4, 43.0), (13.4, 48.0), (11.4, 53.0), (33.4, 38.2), (37.5, 38.2), (47.2, 38.2), (57.5, 38.2)]
RED, DARK = "drywall_red", "int_wall_charcoal"
GYM = (15.7, -1.0, 65.0, BACK)
OPEN = rect(19.3, 3.9, 60.3, 30.0).buffer(-5.0).buffer(5.0, quad_segs=4)      # the air inside the running track
RAILS = "woodbars"


def draw(plan):
    B = Builder(plan, PALETTE)
    B.default_draw = 80.0
    B.section(1), B.section(2), B.section(3)
    B.section("gym", "gymnasium", 2, 110.0)
    two = K.OpenStair(B, S2, "n", [2, 3], tread="int_slate_tile", riser="drywall_white", lip=0.05, nose=0.035, side="drywall_white", floor="int_slate_tile", style=RAILS)
    ground(Draw(B, 1))
    second(Draw(B, 2))
    third(Draw(B, 3), two)
    B.later.append(lambda: hall(B))
    return B


def ang(dx, dz):
    return yaw_of(np.array([dx, dz], float))


def out(c):
    """Yaw from the centre of the balcony arcs outwards: machines face the hall."""
    return ang(c[0] - C0[0], c[1] - C0[1])


# ---------------------------------------------------------------- the three storeys

def shared(D, wc):
    """What sits at the same place on every floor."""
    D.columns(COLS, 0.65, "drywall_white", round_=True)
    if wc:
        z = 36.8 + D._shift(np.array([0, 36.8]), np.array([12.0, 36.8]), np.array([0, 1.0]))
        D.room([(-1, z), (-1, 29), (11.35, 29), (11.35, z)], "restroom", "All-Gender Restroom", wc, door="e.8")
        D.room((60.5, 37.2, 66, 45.7), "storage", "Equipment Storage", door="w.5")


def ground(D):
    fl = D.fl
    lamps = dict(kind="panel", step=3.4, k=5.6)
    D.open_floor("lobby", "Main Hall", ceil_h=3.45, light=lamps, furnish=False, opts=dict(quiet=True))
    D.area(VOID, "atrium", "Marino Atrium", shaft=True, light=False, furnish=False, loot=1.0, opts=dict(entry=True, fascia="drywall_white"))
    shared(D, None)
    # behind the round glass: cafe with its kitchen
    D.area([(-1, 60.5), (-1, 46), (3, 37.4), (13.2, 37.4), (13.2, 41.2), (19.6, 41.2), (19.6, 60.5)], "cafe", "Warm-Up Cafe", floor="int_terrazzo_warm", ceil="drywall_white", ceil_h=3.45,
           light=False, loot=0.9)
    D.room([(-1, 37.4), (-1, 29), (11.35, 29), (11.35, BACK), (13.2, BACK), (13.2, 37.4)], "kitchen", "Cafe Kitchen", door=[(4.4, 37.4), (13.2, 35.6)])
    # Forsyth Street side
    D.area((10, 7.7, 15.7, BACK), "corridor", "Forsyth Corridor", ceil_h=3.0)
    D.area((10, 12.0, 15.7, 19.5), "lobby", "Forsyth Entrance", ceil_h=3.0, opts=dict(entry=True))
    # behind the hall: glass fronts of the weight room and the cycling studio, changing rooms at the back
    D.area((15.7, 19.5, 66, 22.2), "corridor", "Locker Corridor", ceil_h=2.9, floor="int_slate_tile")
    D.room((15.7, 22.2, 22.2, BACK), "laundry", "Towel Service", door="e.4 w.4")
    D.area((22.2, 22.2, 31.0, BACK), "commons", "Locker Hall", floor="int_slate_tile", ceil_h=3.2, light=lamps)
    D.room((31.0, 22.2, 47.8, BACK), "fitness", "Weight Room", door="s.25 w.5 n.8", glass=True, ceil="ceiling_exposed", ceil_h=0, accent=(DARK, "long"), opts=dict(glass_top=3.2), furnish=strength)
    D.room((47.8, 22.2, 60.5, BACK), "fitness", "Cycling Studio", door="s.7 e.4", glass=True, ceil="int_wall_charcoal", ceil_h=3.3, wall="int_wall_charcoal", opts=dict(glass_top=3.2),
           light=dict(kind="strip", step=3.3, k=3.2, color=(1.0, 0.45, 0.4)), furnish=cycling)
    D.area((60.5, 19.5, 66, 37.2), "corridor", "East Corridor", ceil_h=3.0)
    changing(D, 15.7, 30.4, "Women's Locker Room", RED)
    changing(D, 30.4, 45.0, "Men's Locker Room", "int_wall_navy")
    D.room((45.0, 8.0, 53.6, 19.5), "locker", "All-Gender Locker Room", door="s.3")
    D.room((45.0, -1, 53.6, 8.0), "restroom", "All-Gender Restroom", door="s.6")
    D.room((53.6, -1, 66, 19.5), "mech", "Mechanical Room", door="s.4")
    # Huntington Avenue side: offices, juice bar, market, arcade
    D.room((EAST, 37.2, 47.0, 43.6), "openoffice", "Recreation Office", 140, door="n.35", opts=dict(one_door=True))
    D.room((47.0, 37.2, 57.5, 43.6), "office", "Athletic Training Room", 142, door="n.6 e.5", furnish=training)
    D.room((EAST, 43.6, 44.7, 51.4), "kitchen", "Juice Bar Kitchen", door="s.85 e.5")
    D.area((EAST, 51.4, 44.7, 61.5), "cafe", "Penalty Juice Bar", floor="int_terrazzo_warm", ceil="drywall_white", ceil_h=3.45, light=False)
    D.area((44.7, 55.9, 57.5, 61.5), "lobby", "Huntington Arcade", ceil_h=3.45, light=lamps)
    D.room((44.7, 43.6, 57.5, 55.9), "shop", "Third Period Market", door="s.2 s.8 e.75", glass=True, floor="vct_beige", ceil_h=3.2, furnish=market, opts=dict(glass_top=2.9))
    D.area((57.5, 52.6, 66, 61.5), "lobby", "Huntington Entrance", ceil_h=3.45, light=lamps, opts=dict(entry=True))
    D.room((60.5, 37.2, 66, 45.7), "storage", "Storage", door="w.5")
    D.entries(depth=0)
    # furniture
    D.set((-1, 37.4, 19.6, 60.5), cafe)
    D.set((21.0, 38.9, 37, 51.5), atrium)
    D.set((22.3, 51.5, 37, 60.5), foyer)
    D.set((22.3, 22.3, 31, 33.5), locker_hall)
    D.set((EAST, 51.4, 44.7, 61.5), juice)
    D.set((44.8, 56, 57.5, 61.5), arcade)
    D.set((38.0, BACK, 57, 37.2), hall_strip)


def changing(D, x0, x1, name, accent):
    """Locker room with showers, sauna and toilets of its own."""
    fl = D.fl
    w = x1 - x0
    main = D.room((x0, 7.4, x1, 19.5), "locker", name, door="s.75", accent=(accent, "all"), furnish=lockers)
    wc = D.room((x0, -1, x0 + w * 0.42, 7.4), "restroom", name.replace("Locker Room", "Restroom"), opts=dict(one_door=True))
    sh = D.room((x0 + w * 0.42, -1, x0 + w * 0.76, 7.4), "bath", "Showers", furnish=showers, opts=dict(one_door=True))
    sa = D.room((x0 + w * 0.76, -1, x1, 7.4), "bath", "Sauna", floor="wood_oak", wall="wood_oak", ceil="wood_oak", ceil_h=2.3, furnish=sauna, opts=dict(one_door=True),
                light=dict(kind="globe", step=3, k=1.8, color=(1.0, 0.72, 0.42)))
    fl.door(wc, main, D.pt((x0 + w * 0.2, 7.4)), leaf="door_wood")
    fl.door(sh, main, D.pt((x0 + w * 0.6, 7.4)), style="open")
    fl.door(sa, main, D.pt((x0 + w * 0.88, 7.4)), leaf="door_glass")


def second(D):
    fl = D.fl
    D.open_floor("commons", "Cardio Floor", floor="rubber_floor", ceil_h=3.45, light=dict(kind="strip", step=3.2, k=6.0), furnish=False)
    void = D.void(VOID, gates=[[(S1[0], NORTH), (S1[1], NORTH)], [(29.65, NORTH), (S2[2], NORTH)]])
    D.area((15.7, BACK, 60.5, NORTH), "commons", "Gym Gallery", floor="int_slate_tile", ceil_h=3.45, light=dict(kind="panel", step=3.4, k=5.4), furnish=False)
    shared(D, 210)
    # the courts: two storeys high, seen through glass from the gallery
    gym = D.room(GYM, "gym", "Marino Gymnasium", door=[(26.0, BACK), (41.0, BACK), (56.0, BACK)], w=2.0, leaf="door_glass_double", glass=True, shaft=True, section="gym", wall="cmu_painted",
                 furnish=courts, light=False, loot=0.35, opts=dict(glass_top=3.4))
    west = D.area((10, 7.7, 15.7, BACK), "corridor", "Team Corridor", floor="rubber_floor", ceil_h=3.0)
    D.room((10, 20.5, 13.4, BACK), "storage", "Ball Room", door="e.5", furnish=balls)
    fl.wall(gym, west)
    fl.door(gym, west, D.pt((15.7, 17.0)), leaf="door_metal")
    # studios
    a, b = D.rooms(EAST, 57.5, NORTH, 51.4, 2, "dance", "Studio", ("A", "B"), door="n.5 s.5", glass=True, accent=(RED, "long"), opts=dict(glass_top=3.2), furnish=studio)
    fl.wall(a, void)
    D.area((EAST, 51.4, 66, 61.5), "commons", "Functional Training", floor="rubber_floor", ceil_h=3.45, light=dict(kind="strip", step=3.2, k=5.6))
    D.set((-1, 36.5, 23.4, 61.5), cardio)
    D.set((15.7, BACK, 60.5, NORTH), gallery)
    D.set((EAST, 51.4, 66, 61.5), functional)
    c = [23.7, 39.6, 55.5]
    for i, x in enumerate(c):
        fl.inlays.append((K.court_lines((x, 16.9), (0, 1), 25.6, 14.0), "plastic_white"))
        fl.inlays.append((rect(x - 2.42, 4.13, x + 2.42, 9.87).union(rect(x - 2.42, 23.93, x + 2.42, 29.67)).difference(K.court_lines((x, 16.9), (0, 1), 25.6, 14.0)), "int_floor_red" if i < 2 else "int_floor_grey"))
    fl.inlays.append((rect(47.55, -1, 66, BACK), "int_floor_blue"))


def third(D, two):
    fl = D.fl
    D.open_floor("commons", "Weight Floor", floor="rubber_floor", ceil_h=3.7, light=dict(kind="strip", step=3.2, k=6.0), furnish=False)
    D.void(VOID, gates=[[(S2[0], NORTH), (S2[2], NORTH)]], shaft=False, ceil="drywall_white", ceil_h=0)
    shared(D, 310)
    track = D.room(GYM, "balcony", "Running Track", group="track", glass=True, floor="track_rubber", ceil="ceiling_exposed", ceil_h=0, section="gym", light=False, furnish=False, wall="cmu_painted", loot=0.5,
                   door=[(24.6, BACK), (42.0, BACK), (57.6, BACK)], leaf="door_glass", opts=dict(glass_top=3.4, rail=RAILS))
    D.void(OPEN, shaft=False, group="track", section="gym", ceil="ceiling_exposed", ceil_h=0, light=False, wall="cmu_painted", opts=dict(rail=RAILS))
    for k, w in ((1.12, 0.05), (2.2, 0.05)):                                   # three lanes
        o = OPEN.buffer(k, quad_segs=6)
        fl.inlays.append((o.exterior.buffer(w / 2), "plastic_white"))
    west = D.area((10, 7.7, 15.7, BACK), "corridor", "Track Corridor", floor="rubber_floor", ceil_h=3.0)
    D.room((10, 20.5, 13.4, BACK), "office", "Coaches", 312, door="e.5")
    fl.wall(track, west)
    fl.door(track, west, D.pt((15.7, 17.0)), leaf="door_metal")
    D.area((EAST, NORTH, 66, 61.5), "commons", "Free Weight Room", floor="rubber_floor", ceil_h=3.7, light=dict(kind="strip", step=3.2, k=6.0))
    D.set((-1, 36.5, 23.4, 61.5), machines)
    D.set((22, BACK, 60.5, NORTH), rowers)
    D.set((EAST, NORTH, 66, 61.5), weights)


# ---------------------------------------------------------------- the hall: stair, fascias, desk, lamps

def hall(B):
    Y = [B.floors[l].y for l in (1, 2, 3)]
    top = B.floors[3].y + B.floors[3].H
    xc, w = sum(S1) / 2, S1[1] - S1[0]
    m = (Y[0] + Y[1]) / 2
    kw = dict(tread="int_slate_tile", riser="drywall_white", side="drywall_white", style=RAILS, lip=0.05, nose=0.035)       # the steps have to be told apart from the turnstiles
    K.flight(B, 1, (xc, 48.9), (xc, 44.86), w, Y[0], m, **kw)
    K.slab(B, 1, rect(S1[0], 42.94, S1[1], 44.86), m, 0.24, "int_slate_tile", "drywall_white", "drywall_white",
           [((S1[0] - 0.02, 44.86), (S1[0] - 0.02, 42.94)), ((S1[1] + 0.02, 42.94), (S1[1] + 0.02, 44.86))], RAILS)
    K.flight(B, 1, (xc, 42.94), (xc, NORTH), w, m, Y[1], **kw)
    for x in S1:                                                              # two round piers carry the landing
        s = 0.55 if x == S1[0] else -0.55
        K.prism(B, 1, K.disc(x + s, 43.9, 0.17, 12), Y[0], m - 0.24, "drywall_white", "")
    K.prism(B, 1, K.disc((S2[0] + S2[2]) / 2, 43.75, 0.2, 14), Y[0], (Y[1] + Y[2]) / 2 - 0.22, "drywall_white", "")
    # fascias; the opening lies on the left of each line
    arc = [(20.45, NORTH)] + ARC[1:-1] + [(20.6, 57.1), (20.86, 59.4)]
    for l, segs in ((2, [[(EAST, NORTH), (S2[2], NORTH)], [(S2[0], NORTH), (S1[1], NORTH)], [(S1[0], NORTH), (20.45, NORTH)], [(EAST, 60.0), (EAST, 51.4)]]),
                    (3, [[(EAST, NORTH), (S2[2], NORTH)], [(S2[0], NORTH), (20.45, NORTH)], [(EAST, 60.0), (EAST, NORTH)]])):
        for s in segs + [arc[::1]]:
            K.lip(B, l, s, Y[l - 1])
    # climbing wall on the east side of the hall, two storeys high
    K.climbing_wall(B, 1, (EAST - 0.07, 39.3), (EAST - 0.07, 51.2), Y[0], Y[2] - 0.02, seed=4)
    K.prism(B, 1, rect(34.3, 39.3, 36.95, 51.2), Y[0], Y[0] + 0.3, "int_fabric_blue", "int_fabric_blue")
    # names
    ms = B.mesh(1)
    B.sign(ms, "MARINO CENTER", (34.3, NORTH + 0.115), (1, 0), Y[1] - 0.26, 0.42, "int_text_dark")
    B.sign(ms, "GYMNASIUM", (22.0, NORTH + 0.115), (1, 0), Y[1] - 0.24, 0.24, "int_text_accent")
    B.sign(B.mesh(2), "WEIGHTS + TRACK", (24.6, NORTH + 0.115), (1, 0), Y[2] - 0.24, 0.24, "int_text_accent")
    # lamps: drums on long cords, brighter the higher they hang
    for x, z, h in ((30.0, 47.2, 6.3), (33.2, 53.2, 6.8), (29.0, 54.6, 5.9), (24.4, 55.2, 6.6), (32.6, 57.6, 6.1), (22.6, 51.0, 6.2), (33.6, 47.4, 7.0), (28.9, 50.9, 7.4), (33.0, 41.4, 5.2)):
        K.hang(B, 1, x, z, top, Y[0] + h, 0.3, 0.42, 22.0, 13.0)
    # ceiling of the hall: long light coves between white beams
    for x in (23.5, 27.5, 31.5, 35.5):
        m3 = B.mesh(3)
        m3.box("metal_white", x, 49.5, top - 0.5, top - 0.02, 0.3, 20.8, 0, "t")
    for x in (25.5, 29.5, 33.5):
        for z in (43.0, 48.0, 53.0, 57.6):
            B.prop("light_panel", x, z, 0, top - 0.002, 3)
            B.light(x, top - 0.06, z, 3, 8.0, 9.0, None, (0.58, 1.18))


# ---------------------------------------------------------------- ground floor furniture

def cafe(R):
    """Counter at the back, tables along the round glass, sofas towards the hall."""
    B, k, y = R.B, R.key, R.y
    line = [(5.4, 41.5), (13.2, 41.5)]
    K.counter(B, k, line, y, 0.75, 1.08, "int_wood_white", "int_marble_black")
    R.reserve((9.3, 41.5), 8.0, 0.95, 0)
    R.reserve((9.3, 39.6), 7.8, 2.6, 0)                                        # staff
    back = [(6.2, 37.75), (12.6, 37.75)]
    R.reserve((9.4, 37.75), 6.7, 0.72, 0)
    K.counter(B, k, back, y, 0.6, 0.92, "int_wood_white", "int_marble_black")
    K.prism(B, k, rect(6.0, 37.42, 12.8, 37.5), y + 0.95, y + 2.9, "int_tile_teal", "int_tile_teal", collide=False)
    for x, n in ((6.6, "coffee_machine_big"), (8.6, "cereal_dispenser"), (9.7, "fruit_bowl_stand"), (10.6, "fruit_bowl_stand"), (12.0, "coffee_machine_big")):
        R.B.prop(n, x, 37.75, math.pi, y + 0.92, k)
    for x0, t in ((6.6, "COFFEE"), (9.3, "BAGELS"), (12.0, "SMOOTHIES")):
        R.mesh.box("int_wall_charcoal", x0, 40.6, y + 2.5, y + 3.1, 2.4, 0.05, 0)
        B.sign(R.mesh, t, (x0, 40.63), (1, 0), y + 2.93, 0.13, "int_text_white")
        for i in range(3):
            B.sign(R.mesh, ("SMALL 3   LARGE 4", "HOUSE SPECIAL 5", "ASK FOR TODAY'S MIX")[i], (x0, 40.63), (1, 0), y + 2.77 - i * 0.1, 0.05, "int_text_white")
        for e in (-0.9, 0.9):
            R.mesh.tube("metal_black", (x0 + e, y + 3.1, 40.6), (x0 + e, R.s.top, 40.6), 0.008, 3)
    B.sign(R.mesh, "WARM-UP CAFE", (9.3, 41.5 + 0.385), (1, 0), y + 0.62, 0.26, "int_text_dark")
    for x in (6.2, 7.75, 9.3, 10.85, 12.4):
        R.fixture((x, 41.7), "pendant", 0, 2.6)
    # high counter along the glass, then small tables, then soft seats
    S.window_bar(R, 1.4, stool="stool_bar", top="wood_oak")
    pts = [(4.4, 46.6), (7.2, 45.0), (10.2, 45.4), (5.6, 49.2), (8.6, 48.2), (16.4, 45.4), (9.2, 51.3), (12.2, 50.6), (16.2, 48.8), (12.6, 55.0), (15.4, 53.4), (16.6, 56.6), (17.8, 51.6)]
    for i, p in enumerate(pts):
        if i in (5, 8, 11):
            F.sofa_group(R, np.array(p, float), math.radians(200 + 35 * i), ("teal", "grey", "orange")[i % 3])
        else:
            F.round_table(R, np.array(p, float), "table_cafe_wood", ("chair_cafe_black", "chair_cafe_wood")[i % 2], 3 + i % 2)
    for x, z in ((3.2, 45.0), (18.7, 43.6), (18.7, 58.4)):
        R.put("plant_pot", (x, z))
    R.on_wall("fridge", n=1, near=np.array([4.6, 38.0]))
    F.bins(R, np.array([15.0, 42.0]))
    for p in ((5.0, 45.6), (8.2, 46.6), (11.4, 47.4), (15.6, 45.4), (6.6, 50.6), (9.8, 50.8), (13.2, 51.2), (16.8, 49.8), (12.0, 54.6), (15.4, 55.0), (17.6, 57.2), (17.2, 53.2), (7.6, 43.6), (12.2, 43.6), (16.6, 42.6)):
        R.fixture(p, "globe", 0, 3.4)


def atrium(R):
    """Hall behind the gates: stair, ping-pong, seats by the climbing wall."""
    R.take_poly(rect(S1[0] - 0.1, NORTH - 0.2, S1[1] + 0.1, 49.0), 4.0)
    R.clear(np.array([sum(S1) / 2, 50.2]), 3.6, 2.4)
    R.take_poly(rect(34.3, 39.3, 37, 51.3), 0.3)
    if not S.have("ping_pong"):
        return
    for p, a in (((31.6, 47.6), 0.0), ((30.0, 41.3), math.pi / 2)):
        R.put("ping_pong", np.array(p), a, pad=0.35)
    for z in (43.4, 45.6):
        R.put("bench_campus_wood", (33.6, z), -math.pi / 2)
    for x, z in ((22.4, 40.0), (33.5, 50.4), (22.0, 49.6)):
        R.put("plant_pot", (x, z))
    k = S.have("medicine_ball_rack", "shelf_low")
    R.put(k, (33.9, 41.2), -math.pi / 2)


def foyer(R):
    """Entrance: gates in front of the stair, the front desk beside them."""
    B, k, y = R.B, R.key, R.y
    K.gates(R, (21.9, 52.0), (27.5, 52.0), 5)
    c = (30.55, 47.7)
    line = K.arc(*c, 4.5, 125, 55, 9)
    K.counter(B, k, line, y, 0.8, 1.1, "drywall_red", "marble_light", 0.08)
    R.take_poly(K.path(line, 1.0), 1.1)
    K.prism(B, k, K.path(K.arc(c[0], c[1] - 0.62, 4.5, 121, 59, 9), 0.5), y + 0.72, y + 0.76, "int_wood_white", collide=False)      # work top behind the desk
    for a in (113, 90, 67):
        p = np.array([c[0] + 3.95 * math.cos(math.radians(a)), c[1] + 3.95 * math.sin(math.radians(a))])
        o = ang(*(p - np.array(c)))
        R.mesh.box("metal_black", p[0], p[1], y + 0.76, y + 1.0, 0.05, 0.04, o)
        R.mesh.box("plastic_black", p[0], p[1], y + 0.92, y + 1.26, 0.52, 0.035, o)
        q = p - fwd(o) * 0.02
        R.mesh.vrect("screen_on", q - right(o) * -0.24, q - right(o) * 0.24, y + 0.94, y + 1.24)
        R.put(("chair_task", "chair_task_red")[a % 2], np.array(c) + (p - np.array(c)) * 0.78, o + math.pi, check=False)
    r = 4.5 + 0.405
    for i, t in enumerate("MARINO CENTER"):                                # letters around the front
        a = math.radians(90 + (6 - i) * 4.6)
        if t != " ":
            p = (c[0] + r * math.cos(a), c[1] + r * math.sin(a))
            B.sign(R.mesh, t, p, (math.sin(a), -math.cos(a)), y + 0.62, 0.3, "int_text_white")
    # side gate and barrier up to the climbing wall, barrier towards the cafe
    K.gates(R, (33.75, 51.9), (34.95, 51.9), 1)
    barrier(R, (35.05, 51.9), (36.9, 51.9))
    # shelf with towels behind the desk
    R.solid_box("int_wood_white", np.array([30.55, 49.0]), 0, 1.02, 3.0, 0.42)
    for i in range(6):
        for j in range(2):
            R.mesh.box(("fabric_grey", "int_fabric_white", "drywall_red")[(i + j) % 3], 29.3 + i * 0.5, 49.0, y + 1.02 + j * 0.14, y + 1.15 + j * 0.14, 0.4, 0.3, 0, "b")
    for x, z in ((22.6, 58.0), (35.9, 58.6), (35.9, 53.6)):
        R.put("plant_pot", (x, z))
    R.put("sofa_grey", (32.8, 58.6), math.pi)
    R.put("armchair_orange", (30.6, 58.2), math.radians(130))
    R.put("table_cafe", (31.7, 57.2), 0)
    R.put("kiosk_info", (21.4, 52.85), math.pi, check=False)                    # beside the gates, its screen to the entrance


def barrier(R, p, q, h=1.05):
    """Low glass barrier."""
    R.B.railing(None, p, q, "glass", R.mesh, y=R.y)
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    R.reserve((p + q) / 2, float(np.hypot(*d)), 0.12, math.atan2(d[1], d[0]), h)


def locker_hall(R):
    """Lockers for the day along both sides, benches in the middle."""
    for e in R.walls(3):
        for a, b in e.free(0, 1.85, 0.15):
            n = int((b - a) / 0.4)
            for i in range(n):
                s = (a + b) / 2 + (i - (n - 1) / 2) * 0.4
                R.container(2, e, s) if i % 6 == 2 else R.stand(e, "locker_closed", s, 0.02)
    for z in (25.5, 29.5):
        for x in (25.2, 28.0):
            bench(R, (x, z), 2.0, math.pi / 2)
    R.put("plant_pot", (26.6, 31.6))


def bench(R, p, L, yaw, mat="wood_oak"):
    if not R.put_box(np.asarray(p, float), L, 0.42, yaw, 0.46):
        return
    R.solid_box(mat, np.asarray(p, float), 0.4, 0.46, L, 0.4, yaw, skip="", mark=False)
    for s in (-0.4, 0.4):
        R.solid_box("metal_black", np.asarray(p, float) + right(yaw) * L * s, 0, 0.4, 0.06, 0.34, yaw, mark=False)


def lockers(R):
    """Long rows of full lockers with benches between them."""
    for e in R.walls(1.6):
        for a, b in e.free(0, 1.85, 0.1):
            n = int((b - a) / 0.4)
            for i in range(n):
                s = (a + b) / 2 + (i - (n - 1) / 2) * 0.4
                R.container(2, e, s) if i % 9 == 4 else R.stand(e, "locker_closed", s, 0.02)
    u0, u1, v0, v1 = R.net.bounds[0], R.net.bounds[2], R.net.bounds[1], R.net.bounds[3]
    n = max(1, round((u1 - u0 - 3.4) / 3.3))
    for i in range(n):
        x = u0 + 1.7 + (u1 - u0 - 3.4) * (i + 0.5) / n
        L = v1 - v0 - 3.6
        for j in range(int(L / 0.4)):
            z = v0 + 1.5 + 0.2 + j * 0.4
            for s in (-1, 1):
                R.put("locker_closed", (x + s * 0.235, z), s * math.pi / 2, pad=-0.01)
    for i in range(n + 1):
        x = u0 + (1.55 if i == 0 else u1 - u0 - 1.55 if i == n else 1.7 + (u1 - u0 - 3.4) * i / n)
        bench(R, (x, (v0 + v1) / 2), 3.6, math.pi / 2)
    R.on_wall("trash_bin", near=R.door_point())


def showers(R):
    """Open row of shower stalls with half-high walls."""
    e = max(R.walls(1.5, ("outer", "wall")), key=lambda e: (not e.door) * 10 + e.L)
    x0, z0, x1, z1 = R.net.bounds
    n = max(2, int((z1 - z0 - 1.4) / 1.05))
    for s in (-1, 1):
        x = x0 if s < 0 else x1
        for i in range(n):
            z = z0 + 0.1 + 1.05 * (i + 0.5)
            R.mesh.tube("chrome", (x - s * 0.03, R.y + 2.05, z), (x - s * 0.32, R.y + 2.02, z), 0.012, 5)
            R.mesh.cylinder("chrome", x - s * 0.33, z, R.y + 1.98, R.y + 2.02, 0.08, 10)
            R.mesh.box("chrome", x - s * 0.03, z, R.y + 1.05, R.y + 1.15, 0.05, 0.12, 0)
            w = np.array([x - s * 0.55, z + 0.525])
            R.solid_box("int_tile_teal", w, 0, 1.9, 1.0, 0.06, 0)


def sauna(R):
    """Two steps of wooden benches and a heater."""
    x0, z0, x1, z1 = R.net.bounds
    w = x1 - x0
    for i, (h, d) in enumerate(((0.45, 1.3), (0.9, 0.65))):
        R.solid_box("wood_oak", np.array([(x0 + x1) / 2, z0 + d / 2]), h - 0.45 if i else 0, h, w - 0.02, d, 0, mark=i == 0)
    R.solid_box("metal_black", np.array([x1 - 0.35, z1 - 1.8]), 0, 0.75, 0.5, 0.5)
    for i in range(5):
        for j in range(3):
            R.mesh.box("granite_dark", x1 - 0.53 + i * 0.09, z1 - 1.95 + j * 0.14, R.y + 0.75, R.y + 0.84, 0.09, 0.12, i + j)


def strength(R):
    """The weight room of 2026: racks on lifting platforms, plate-loaded machines, dumbbells in front of a dark wall."""
    x0, z0, x1, z1 = R.net.bounds
    plat, sq, pl = S.have("platform_lifting"), S.have(*SQUAT), S.have(*PLATES)
    for i in range(5):
        x = x0 + 2.2 + i * 2.75
        if plat:
            R.put(plat, (x, z0 + 1.9), 0, solid=False)
        R.put(sq, (x, z0 + 1.7), math.pi)
        R.put(pl, (x + 1.38, z0 + 1.1), math.pi)
    S.line_up(R, STACK[:1] + STACK[1:2] + [CABLE] + STACK[2:], (x0 + 1.0, z0 + 6.0), (x1 - 3.4, z0 + 6.0), 6, 0)
    for e in R.walls(4):
        if e.n[0] < -0.9:                                                   # east wall: dumbbells and mirrors
            for a, b in e.free(0, 1.2, 0.2):
                R.line(e, S.have("rack_dumbbell", "rack_weights"), a, b, limit=4)
            for a, b in e.free(1.25, 2.6, 0.3):
                R.line(e, "mirror_wall", a, b, 1.42)
    S.line_up(R, ["bench_weights"], (x1 - 2.6, z0 + 2.4), (x1 - 2.6, z1 - 1.4), 4, 90)
    S.line_up(R, ["bench_weights"], (x0 + 1.4, z1 - 1.5), (x0 + 2.8, z1 - 1.5), 1, 180)
    F.bins(R)


def cycling(R):
    """Spin bikes in curved rows in front of the instructor."""
    k = S.have("bike_spin", "bike_exercise")
    x0, z0, x1, z1 = R.net.bounds
    c = np.array([(x0 + x1) / 2, z0 + 0.9])
    R.solid_box("int_wood_white", c + (0, 0.15), 0, 0.25, 2.8, 1.8)
    R.put(k, c + (0, 0.1), math.pi, y=0.25, check=False)
    o = c + np.array([0, -2.0])
    for j, r in enumerate((4.6, 6.4, 8.2, 10.0)):
        n = 6 + j
        for i in range(n):
            a = math.radians(90 + (i - (n - 1) / 2) * (66 / n) * 1.2)
            p = o + r * np.array([math.cos(a), math.sin(a)])
            R.put(k, p, ang(*(o - p)), pad=0.05)
    R.on_wall("screen_tv", n=2, near=c)
    R.on_wall("mirror_wall", n=3)
    R.on_wall("water_fountain", n=1)


def training(R):
    """Treatment benches and taping table."""
    x0, z0, x1, z1 = R.net.bounds
    for i in range(3):
        p = np.array([x0 + 1.6 + i * 2.5, z1 - 1.5])
        if R.put_box(p, 0.8, 2.0, 0, 0.8):
            R.solid_box("int_fabric_blue", p, 0.6, 0.72, 0.75, 1.95, 0, skip="", mark=False)
            for a in (-0.3, 0.3):
                for b in (-0.8, 0.8):
                    R.mesh.box("chrome", p[0] + a, p[1] + b, R.y, R.y + 0.6, 0.05, 0.05, 0, "tb")
    R.on_wall("desk_office", n=1, low=True)
    R.on_wall("shelf_lab", n=2)
    R.on_wall("cabinet_file", n=2)
    R.on_wall("sink_counter", n=1, low=True)
    F.posters(R, 2)


def market(R):
    """Shelves in rows, coolers along the back wall, check-out by the doors."""
    x0, z0, x1, z1 = R.net.bounds
    for e in R.walls(3):
        if e.n[1] > 0.9:                                                   # north wall: glass coolers
            for a, b in e.free(0, 1.9, 0.2):
                K.coolers(R, e, a, b)
    for i in range(3):
        for x in (x0 + 2.9, x0 + 5.7):
            K.gondola(R, (x, z0 + 3.1 + i * 2.15), 2.7, 0.0)
    line = [(x1 - 2.4, z1 - 4.4), (x1 - 2.4, z1 - 2.0)]
    K.counter(R.B, R.key, line, R.y, 0.7, 0.95, "drywall_red", "marble_light")
    R.reserve((x1 - 2.4, z1 - 3.2), 0.9, 2.6, 0)
    for z in (z1 - 3.9, z1 - 2.6):
        R.mesh.box("plastic_black", x1 - 2.4, z, R.y + 0.95, R.y + 1.2, 0.35, 0.3, 0.2, "b")
    R.B.sign(R.mesh, "THIRD PERIOD MARKET", ((x0 + x1) / 2, z1 + 0.16), (1, 0), R.y + 3.12, 0.26, "int_text_dark")
    F.bins(R)


def juice(R):
    """Counter with stools under a wooden canopy, high tables by the window."""
    B, k, y = R.B, R.key, R.y
    line = [(38.0, 53.3), (43.4, 53.3)]
    K.counter(B, k, line, y, 0.7, 1.08, "int_tile_yellow", "wood_oak")
    R.reserve((40.7, 53.3), 5.6, 0.9, 0)
    R.reserve((40.4, 52.2), 5.0, 1.3, 0)
    K.counter(B, k, [(38.0, 51.75), (42.4, 51.75)], y, 0.5, 0.92, "int_wood_white", "int_marble_black")
    for x in (38.5, 39.3, 40.1, 41.0, 41.8):
        R.mesh.cylinder(("plastic_red", "int_metal_orange", "int_metal_yellow", "int_wall_lime", "int_metal_teal")[int(x * 3) % 5], x, 51.75, y + 0.92, y + 1.28, 0.1, 10)
        R.mesh.disc("plastic_white", x, y + 1.281, 51.75, 0.1, 10)
    B.sign(R.mesh, "PENALTY JUICE", (40.7, 53.66), (1, 0), y + 0.6, 0.3, "int_text_dark")
    K.prism(B, k, rect(37.8, 52.0, 43.6, 54.0), y + 2.75, y + 2.9, "wood_oak", "wood_oak", "wood_oak", collide=False)
    for x in (38.6, 40.0, 41.4, 42.8):
        R.B.prop("light_pendant", x, 53.5, 0, y + 2.75, k, 1, 0.75, 1)
        R.B.light(x, y + 1.9, 53.5, k, 2.4, 7.0, (1.0, 0.86, 0.68), (0.25, 0.25), kind=0)
    for i in range(7):
        R.put("stool_bar", (38.3 + i * 0.78, 54.05), math.pi * 0 + R.rnd.uniform(-0.3, 0.3))
    for x, z in ((39.0, 57.6), (41.6, 57.9), (43.6, 56.6)):
        t = S.have("table_high")
        if t and R.put(t, (x, z), 0):
            for a in range(3):
                q = np.array([x, z]) + 0.62 * np.array([math.cos(a * 2.1), math.sin(a * 2.1)])
                R.put("stool_bar", q, R.rnd.uniform(0, 6), pad=-0.05)
        elif not t:
            F.round_table(R, np.array([x, z]), "table_cafe_wood", "chair_cafe_black", 3)
    for p in ((39, 56.4), (42.4, 56.4), (39, 59), (42.4, 59)):
        R.fixture(p, "globe", 0, 3.4)


def arcade(R):
    for i, x in enumerate((46.6, 49.4, 52.2, 55.0)):
        F.round_table(R, np.array([x, 58.8]), "table_cafe", ("chair_cafe_black", "chair_cafe_wood")[i % 2], 3)
    e = [e for e in R.walls(2) if e.n[1] > 0.9]
    for w in e[:2]:                                                        # cash machines
        for a, b in w.free(0, 1.7, 0.4):
            if b - a > 1.8:
                for s in ((a + b) / 2 - 0.5, (a + b) / 2 + 0.5):
                    p = w.at(s, 0.3)
                    if R.put_box(p, 0.7, 0.55, w.yaw, 1.6):
                        R.solid_box("int_wall_navy", p, 0, 1.55, 0.68, 0.5, w.yaw, mark=False)
                        R.mesh.box("screen_on", *w.at(s, 0.56), R.y + 1.05, R.y + 1.32, 0.36, 0.02, w.yaw)
                        R.mesh.box("metal_brushed", *w.at(s, 0.6), R.y + 0.82, R.y + 0.95, 0.5, 0.12, w.yaw)
                return


def hall_strip(R):
    for x in (39.5, 44.0, 49.5, 54.0):
        R.on_wall("notice_board" if x < 45 else "mirror_wall", n=1, near=np.array([x, 37.0]), jitter=False)
    R.on_wall("water_fountain", n=2, near=np.array([50.5, 37.0]))
    R.on_wall("vending", n=1, near=np.array([56.0, 37.0]))
    F.bins(R)


# ---------------------------------------------------------------- second floor

def ring_rows(R, rows):
    """Machines on arcs that follow the curved balcony; they face the hall."""
    for r, a0, a1, step, names in rows:
        L = math.radians(a1 - a0) * r
        n = int(L / step)
        for i in range(n):
            a = math.radians(a0) + (i + 0.5) / n * math.radians(a1 - a0)
            p = np.array([C0[0] + r * math.cos(a), C0[1] + r * math.sin(a)])
            k = names[i % len(names)]
            k = S.have(*k) if isinstance(k, tuple) else S.have(k)
            if k:
                R.put(k, p, out(p), pad=0.02)


ELL, STAIR, ROW, REC = ("elliptical", "bike_exercise"), ("stair_climber", "elliptical", "treadmill"), ("rower", "bike_exercise"), ("bike_recumbent", "bike_exercise")
CABLE, SQUAT, PLATES = ("machine_cable", "rack_weights"), ("rack_squat", "bench_weights"), ("rack_plates", "rack_weights")
STACK = [("machine_chest_press", "machine_cable", "bench_weights"), ("machine_leg_press", "machine_cable", "bench_weights"),
         ("machine_lat_pulldown", "machine_cable", "bench_weights"), ("machine_leg_extension", "machine_cable", "bench_weights")]


def cardio(R):
    R.clear(np.array([19.1, 37.6]), 5.0, 3.0)
    ring_rows(R, [(16.75, -29, 29, 1.14, ["treadmill"]), (13.7, -27, 27, 1.1, ["treadmill", "treadmill", ELL]), (10.75, -38, 34, 1.05, [ELL]), (7.95, -48, 40, 1.0, [REC, "bike_exercise"]),
                  (5.2, -60, 44, 1.2, [STAIR])])
    k = S.have("climb_machine")
    if k:
        R.put(k, (4.4, 42.4), math.radians(60))
    for a in (118, 134, 150, 166):                                          # towards the round glass
        p = np.array([C0[0] + 4.4 * math.cos(math.radians(a)), C0[1] - 1.0 + 4.6 * math.sin(math.radians(a))])
        R.put(S.have(*ROW), p, ang(-0.55, 0.83))
    screens(R, [(15.6, 41.5), (16.6, 48.0), (15.6, 54.5)])
    for x, z in ((13.4, 38.6), (3.0, 44.8), (17.0, 57.4)):
        R.put("trash_bin", (x, z))
    R.on_wall("water_fountain", n=1)


def screens(R, pts, y=2.35):
    """Televisions hanging from the ceiling, seen from the machines behind them."""
    for p in pts:
        a = out(np.array(p)) + math.pi
        f = fwd(a)
        c = np.array(p) + fwd(a + math.pi) * 0.0
        R.mesh.box("plastic_black", c[0], c[1], R.y + y, R.y + y + 0.72, 1.24, 0.06, a)
        q = c + f * 0.032
        r = right(a)
        R.mesh.vrect("screen_on", q + r * 0.59, q - r * 0.59, R.y + y + 0.03, R.y + y + 0.69)
        R.mesh.tube("metal_black", (c[0], R.y + y + 0.72, c[1]), (c[0], R.s.top, c[1]), 0.02, 5)


def gallery(R):
    """Where people watch the games: seats along the glass."""
    for x in (24.0, 31.4, 34.4, 45.2, 48.2, 51.2):
        bench(R, (x, 34.6), 1.9, 0)
    for x in (36.2, 44.0, 54.0):
        R.put("plant_pot", (x, 34.3))
    R.put("sofa_grey", (45.0, 37.9), 0)
    R.put("armchair_orange", (47.6, 37.6), math.radians(-25))
    R.put("table_cafe", (46.2, 36.7), 0)
    R.on_wall("water_fountain", n=1, near=np.array([59.0, 38.8]))
    F.bins(R, np.array([33.0, 38.0]))


def studio(R):
    """Mirrors on the back wall, ballet bar, mats and balls."""
    walls = sorted([e for e in R.walls(5) if e.kind == "wall" and not e.door], key=lambda e: e.windows)
    for e in walls[:1]:
        for a, b in e.free(0.4, 2.1, 0.2):
            R.line(e, "mirror_wall", a, b, 1.42)
        p, q = e.at(0.4, 0.36), e.at(e.L - 0.4, 0.36)
        R.mesh.tube("wood_oak", (p[0], R.y + 1.05, p[1]), (q[0], R.y + 1.05, q[1]), 0.026, 6)
        for s in np.linspace(0.5, e.L - 0.5, 5):
            a, b = e.at(s, 0.02), e.at(s, 0.36)
            R.mesh.tube("metal_black", (a[0], R.y + 1.05, a[1]), (b[0], R.y + 1.05, b[1]), 0.012, 4)
    k = S.have("mats_rolled", "shelf_low")
    R.on_wall(k, n=2, low=True)
    m = S.have("mat_exercise")
    if m:
        for p, i, j in S.cells(R, 1.9, 2.4, 2.0):
            if R.rnd.random() < 0.45:
                R.put(("mat_exercise", "mat_exercise_blue", "mat_exercise_red")[(i + j) % 3], p, math.radians(90 if R.W < R.D else 0), solid=False)
    b = S.have("stability_ball")
    for _ in range(4 if b else 0):
        R.on_wall(b, n=1, low=True)


def functional(R):
    """Open floor by the high windows: mats, kettlebells, cable towers, boxing bags."""
    S.line_up(R, [CABLE], (39.5, 52.2), (56.5, 52.2), 5, 180)
    for x in (39.6, 42.4, 45.2, 50.0, 52.8):
        R.put(S.have("mat_exercise_blue", "mat_exercise", "table_cafe") if S.have("mat_exercise") else "bench_weights", (x, 57.6), math.pi / 2, solid=bool(not S.have("mat_exercise")))
    S.line_up(R, [("rack_kettlebell", "rack_weights"), ("plyo_box", "bench_weights"), ("medicine_ball_rack", "rack_weights")], (46.8, 55.4), (56.5, 55.4), 4, 180)
    for x in (59.6, 61.4):                                                   # boxing bags
        z = 57.6
        if R.put_box(np.array([x, z]), 0.45, 0.45, 0, 1.7):
            R.mesh.cylinder("leather_black", x, z, R.y + 0.45, R.y + 1.6, 0.18, 12)
            R.mesh.disc("leather_black", x, R.y + 0.45, z, 0.18, 12, False), R.mesh.disc("drywall_red", x, R.y + 1.6, z, 0.18, 12, True)
            R.mesh.tube("chrome", (x, R.y + 1.6, z), (x, R.s.top, z), 0.012, 4)
            R.B.col.box(x, z, R.y + 0.45, R.y + 1.6, 0.34, 0.34, 0, TAG["fabric"])
    bench(R, (38.2, 58.0), 1.9, math.pi / 2)
    R.on_wall("water_fountain", n=1)
    F.bins(R)


def balls(R):
    k = S.have("ball_cage", "shelf_low")
    for e in R.walls(3):
        for a, b in e.free(0, 1.4, 0.3):
            R.line(e, k, a, b, 1.35, limit=4)
    R.on_wall("shelf_lab", n=2)


def courts(R):
    """Two maple courts and the sport court with its volleyball net, hoops on stands, wall pads, high lamps."""
    B, k, y = R.B, "gym", R.y
    L3 = B.floors[3]
    top = L3.y + L3.H
    for i, x in enumerate((23.7, 39.6, 55.5)):
        for z, s in ((4.1, -1), (29.7, 1)):
            R.put("hoop_basketball", (x, z + s * 0.75), 0.0 if s > 0 else math.pi, check=False)
        for dx in (-6.0, 6.0):                                               # benches for the teams
            bench(R, (x + dx * 0.55, 32.4), 2.6, 0)
    if S.have("net_volleyball"):
        R.put("net_volleyball", (55.5, 16.9), 0.0, check=False)
    # padded walls behind the hoops
    for x in (23.7, 39.6, 55.5):
        for j in range(-3, 3):
            for z, a in ((0.72, math.pi),):
                c = x + (j + 0.5) * 1.22
                B.mesh(k).box("int_fabric_blue" if x < 50 else "int_fabric_charcoal", c, R.net.bounds[1] + 0.035, y + 0.15, y + 2.0, 1.2, 0.07, 0, "b")
    for x in (31.6, 47.5):
        scoreboard(B, k, (x, 0.9), y + 5.6)
    # dividing curtains between the courts, drawn back to the wall
    for x in (31.65, 47.55):
        for i in range(9):
            z = 27.0 + i * 0.28
            B.mesh(k).box("fabric_navy", x + (0.12 if i % 2 else -0.12), z, y + 0.25, top - 1.4, 0.05, 0.34, 0.5 if i % 2 else -0.5, "tb")
    R.take_poly(rect(31.3, 26.8, 32.0, 29.5), 2)
    R.take_poly(rect(47.2, 26.8, 47.9, 29.5), 2)
    # steel trusses with the lamps between them
    m = B.mesh(k)
    for x in np.arange(19.6, 62.0, 8.16):
        truss(m, x, 0.9, BACK - 0.2, top)
    for x in np.arange(23.7, 60.0, 8.16):
        for z in (4.6, 10.6, 16.9, 23.2, 29.4):
            B.prop("light_panel", x, z, 0, top - 1.05, k, 1.7, 1.0, 1.7)
            m.box("metal_grey", x, z, top - 1.045, top - 0.93, 1.1, 2.1, 0, "b")
            for d in (-0.8, 0.8):
                m.tube("metal_grey", (x, top - 0.95, z + d), (x, top, z + d), 0.008, 3)
            B.light(x, top - 1.12, z, k, 42.0, 17.0, (1.0, 0.98, 0.94), (1.0, 2.0))
    B.sign(m, "NORTHEASTERN", (R.net.bounds[0] + 0.012, 17.0), (0, -1), y + 3.5, 1.05, "int_text_accent")
    # the running track: the plate below its floor, seen from the courts, and the rods that carry it
    K.slab(B, k, R.net.difference(OPEN), L3.y, 0.3, "", "metal_white", "drywall_white")
    for p in track_rods():
        m.tube("metal_grey", (p[0], L3.y - 0.3, p[1]), (p[0], top, p[1]), 0.03, 6)


def track_rods():
    inner = rect(19.3, 3.9, 60.3, 30.0).buffer(-5.0).buffer(5.12, quad_segs=4).exterior
    n = 24
    return [inner.interpolate((i + 0.5) / n, normalized=True).coords[0] for i in range(n)]


def truss(m, x, z0, z1, top, h=1.15):
    """Flat steel truss across the hall."""
    n = 12
    a, b = top - 0.12, top - h
    m.beam("metal_white", (x, a, z0), (x, a, z1), 0.16, 0.14)
    m.beam("metal_white", (x, b, z0), (x, b, z1), 0.16, 0.14)
    for i in range(n):
        u, v = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
        p, q = ((x, b, u), (x, a, v)) if i % 2 else ((x, a, u), (x, b, v))
        m.beam("metal_white", p, q, 0.08, 0.08, skip="e")


def scoreboard(B, k, p, y):
    m = B.mesh(k)
    m.box("plastic_black", p[0], p[1], y, y + 1.2, 2.6, 0.16, 0)
    s = p[1] + 0.082
    for x, t, w in ((-0.85, "HOME", 0.12), (0.85, "GUEST", 0.12), (0, "PERIOD", 0.09)):
        B.sign(m, t, (p[0] + x, s), (1, 0), y + 1.0, w, "int_text_white")
    for x, t, h in ((-0.85, "67", 0.34), (0.85, "64", 0.34), (0, "4", 0.24), (0, "0:07", 0.2)):
        B.sign(m, t, (p[0] + x, s), (1, 0), y + (0.62 if h > 0.3 else 0.72 if h > 0.22 else 0.3), h, "int_text_led_red")


# ---------------------------------------------------------------- third floor

def machines(R):
    R.clear(np.array([19.1, 37.6]), 5.0, 3.0)
    ring_rows(R, [(16.55, -29, 29, 1.62, STACK), (13.3, -26, 26, 1.7, STACK[1:] + STACK[:1]), (10.0, -38, 34, 1.75, [STACK[2], STACK[0], STACK[3]]), (6.6, -52, 40, 1.8, [CABLE, STACK[1]])])
    for a in (112, 134, 156):
        p = np.array([C0[0] + 4.2 * math.cos(math.radians(a)), C0[1] - 1.2 + 4.4 * math.sin(math.radians(a))])
        R.put(S.have(*ROW), p, ang(-0.55, 0.83))
    screens(R, [(15.2, 41.5), (15.2, 54.5)])
    R.on_wall("water_fountain", n=1)
    R.put("trash_bin", (13.4, 38.6))


def rowers(R):
    S.line_up(R, [ROW], (33.0, 36.0), (46.5, 36.0), 8, 0)
    for x in (24.6, 49.8, 52.6):
        bench(R, (x, 34.6), 1.9, 0)
    F.bins(R, np.array([33.0, 38.0]))


def weights(R):
    """Free weights: racks along the walls, benches in rows, squat racks on the platform."""
    e = [w for w in R.walls(3) if w.kind == "wall" or w.kind == "outer"]
    S.line_up(R, [("rack_dumbbell", "rack_weights")], (38.6, 40.0), (57.0, 40.0), 8, 180)
    for i, z in enumerate((42.6, 46.0)):
        S.line_up(R, ["bench_weights"], (38.8, z), (57.6, z), 7, 180 if i else 0)
    plat = S.have("platform_lifting")
    for i in range(5):
        x = 40.2 + i * 4.1
        if plat:
            R.put(plat, (x, 50.4), 0, solid=False)
        R.put(S.have(*SQUAT), (x, 50.6), math.pi)
        R.put(S.have(*PLATES), (x + 2.05, 50.9), math.pi)
    S.line_up(R, [STACK[0], STACK[2], CABLE, STACK[1], STACK[3]], (39.2, 54.6), (57.6, 54.6), 8, 180)
    S.line_up(R, ["bench_weights", ("rack_kettlebell", "rack_weights")], (40.0, 57.9), (61.5, 57.9), 8, 180)
    R.on_wall("mirror_wall", n=4, near=np.array([64.0, 44.0]))
    R.on_wall("water_fountain", n=1)
    F.bins(R)
