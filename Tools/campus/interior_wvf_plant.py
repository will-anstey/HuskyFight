"""Storey 8 of West Village F: the plant storey under the roof of the south wing. The floor plans end one storey below, so all of it is ours: a corridor from
the stair, a store round the stair, switchgear, boilers and pumps, a workshop and the room of the air handlers.

    plant(D)        draws the storey, D = interior_hero.Draw(B, 8)

Heights in here are metres above the floor. Whatever hangs from the ceiling (2.85 m) leaves 2.2 m free to walk under.
"""
import math

import numpy as np
from shapely.geometry import LineString, Polygon, box

import interior_furnish as F
import interior_kit as K
from interior_geom import TAG, right
from interior_known_halls import parcels, side
from interior_room import obb

HALL = 50.3                                                 # wall between the corridor along the north windows and the rooms, z in plan axes
STORE, POWER, HEAT, SHOP, AIR = 9.225, 11.6, 15.8, 22.4, 28.4   # west side of the rooms, x; every wall meets the facade between two windows
STEEL, WARM_WATER, COLD_WATER, FIRE = "metal_galvanized", "int_metal_orange", "int_metal_teal", "metal_red"


def plant(D):
    bare = dict(ceil="ceiling_exposed", ceil_h=0, floor="concrete_polished", wall="cmu_painted", base="")
    room = lambda g, name, num, doors, furnish, lamps, type="mech", **kw: D.room(g, type, name, num, door=doors, leaf="door_metal", furnish=furnish, light=strips(*lamps), **{**bare, **kw})
    D.open_floor("corridor", "Plant Corridor", furnish=passage, light=strips((10.3, 51.1), (13.0, 49.15), (16.7, 49.15), (20.4, 49.15), (24.1, 49.15), (27.2, 49.15), k=4.4), **bare)
    room(Polygon([(-1, 47), (5, 47.5), (6.4, 49.5), (9.1, 51.108), (STORE, 51.117), (STORE, 52.6), (POWER, 52.6), (POWER, 59), (-1, 59)]), "Plant Store", "801", [(10.4, 52.6)], store,
         [(2.6, 52.4), (3.4, 55.0), (6.6, 54.0), (9.6, 55.2)], "storage", loot=2.4)
    room(box(POWER, HALL, HEAT, 59), "Electrical Room", "802", [(13.7, HALL)], switchgear, [(13.7, 52.0), (13.7, 54.6)])
    room(box(HEAT, HALL, SHOP, 59), "Boiler and Pump Room", "803", [(18.7, HALL)], boilers, [(19.5, 51.6), (19.5, 54.0), (19.5, 56.4)])
    room(box(SHOP, HALL, AIR, 59), "Workshop", "804", [(25.4, HALL), (SHOP, 51.4)], workshop, [(24.4, 52.0), (24.4, 55.2), (27.0, 53.6)])
    D.room(box(AIR, 47, 39, 59), "mech", "Air Handling Room", "805", door=(AIR, 49.35), w=1.6, leaf="door_metal", furnish=air, light=strips((30.2, 48.8), (34.0, 48.8), (30.2, 52.6), (34.0, 52.6), (36.7, 52.6), (32.0, 56.4), (35.6, 56.4)), **bare)
    D.door(D.fl.find("805")[0], (AIR, 53.0), leaf="door_metal")
    D.door("Stair C", (9.332, 49.202), "Plant Corridor", hinge=D.pt((9.366, 48.703)))   # like the doors of this stair on the storeys below


# ---------------------------------------------------------------- pieces

def strips(*pts, k=4.8, drop=0.12):
    """Lamps along x at these places, each on two white rods a little below the ceiling."""
    def f(R):
        for p in pts:
            R.fixture(p, "strip", 0.0, k, F.COOL, R.s.top - drop)
            for x in (p[0] - 0.6, p[0] + 0.6):                           # around its wires, which nobody can see before the ribs of the deck
                block(R, "metal_white", x - 0.015, p[1] - 0.015, x + 0.015, p[1] + 0.015, R.h - drop - 0.01, R.h, "tb")
    return f


def block(R, mat, x0, z0, x1, z1, y0, y1, skip="b", solid=False):
    """Box square to the plan between two corners."""
    x, z, w, d = (x0 + x1) / 2, (z0 + z1) / 2, x1 - x0, z1 - z0
    R.mesh.box(mat, x, z, R.y + y0, R.y + y1, w, d, 0.0, skip)
    if solid:
        R.B.col.box(x, z, R.y + y0, R.y + y1, w, d, 0.0, TAG["metal"])


def pipe(R, mat, r, *pts, n=8, rings=0.0):
    """Pipe along points (x, z, height). rings: distance of the couplings."""
    P = [np.array((x, R.y + h, z)) for x, z, h in pts]
    for i, (a, b) in enumerate(zip(P, P[1:])):
        d = (b - a) / np.linalg.norm(b - a)
        R.mesh.tube(mat, a - d * (r if i else 0), b + d * (r if i < len(P) - 2 else 0), r, n, True)
        L = float(np.linalg.norm(b - a))
        for k in range(1, int(L / rings) if rings else 0):
            c = a + d * L * k / int(L / rings)
            R.mesh.tube(STEEL, c - d * 0.03, c + d * 0.03, r * 1.3, n, True)


def reach(R, x, z, dx, dz):
    """How far it is from a point to the wall in this direction, and 5 cm into it: there pipes end that leave the room."""
    return F.sight(R, np.array((x, z)), np.array((dx, dz), float)) + 0.05


def rack(R, x0, z0, x1, z1, h):
    """Channel under a bundle of pipes, hung from the ceiling by two rods."""
    m, y = R.mesh, R.y
    m.beam("metal_grey", (x0, y + h - 0.02, z0), (x1, y + h - 0.02, z1), 0.04, 0.04)
    for x, z in ((x0, z0), (x1, z1)):
        m.box("metal_grey", x, z, y + h, y + R.h, 0.014, 0.014, 0.0, "tb")


def duct(R, a, b, w, h=0.34, gap=0.05):
    """Air duct of sheet metal close under the ceiling, with a flange at every joint."""
    a, b, top = np.asarray(a, float), np.asarray(b, float), R.y + R.h - gap
    L = float(np.hypot(*(b - a)))
    d, c, n = (b - a) / L, (a + b) / 2, max(1, round(L / 1.6))
    t = math.atan2(d[1], d[0])
    R.mesh.box(STEEL, c[0], c[1], top - h, top, L, w, t)
    for i in range(1, n):
        p = a + d * L * i / n
        R.mesh.box("metal_grey", p[0], p[1], top - h - 0.022, top + 0.022, 0.035, w + 0.044, t)


def up(R, p, h):
    """Plan point and height above the floor as a point in space."""
    return float(p[0]), R.y + h, float(p[1])


def lamp(R, p, yaw, h, mats=("int_glow_green",), step=0.07):
    """Small signal lamps on the front of a machine."""
    r = right(yaw)
    for i, mat in enumerate(mats):
        q = np.asarray(p, float) + r * step * (i - (len(mats) - 1) / 2)
        R.mesh.box(mat, q[0], q[1], R.y + h, R.y + h + 0.035, 0.035, 0.012, yaw, "k")


def lines(R, *paths, w=0.07):
    """Yellow lines on the floor."""
    for p in paths:
        R.mesh.flat("road_marking_yellow", LineString(p).buffer(w / 2, cap_style="flat", join_style="mitre").intersection(R.net), R.y + 0.005)


# ---------------------------------------------------------------- the rooms

def passage(R):
    """Pipes over the windows, the main air duct along the other wall, the lamps between them, yellow lines on the floor."""
    north = lambda x, o: float(np.interp(x, (10.464, 18.185, 20.885, 29.924), (48.223, 48.34, 48.397, 48.404))) + o
    for o, mat, r in ((0.12, FIRE, 0.045), (0.27, COLD_WATER, 0.065), (0.44, WARM_WATER, 0.065)):
        pipe(R, mat, r, *[(x, north(x, o), 2.66) for x in (9.75, 18.185, 20.885, AIR)], rings=3.0)
    for x in np.arange(11.0, AIR, 2.4):
        rack(R, x, north(x, 0.07), x, north(x, 0.55), 2.58)
    duct(R, (POWER + 0.3, 49.93), (AIR, 49.93), 0.52, 0.32)
    block(R, "metal_grey", POWER + 0.27, 49.65, POWER + 0.31, 50.21, 2.46, 2.82, "")                    # end of the duct
    for x in (17.3, 23.5):                                                                               # grilles in it
        block(R, "metal_black", x - 0.3, 49.8, x + 0.3, 50.06, 2.474, 2.482, "t")
        for i in range(5):
            block(R, "metal_white", x - 0.3, 49.815 + 0.055 * i, x + 0.3, 49.835 + 0.055 * i, 2.466, 2.48, "t")
    lines(R, [(11.9, 50.02), (AIR, 50.02)], [(11.9, north(11.9, 0.3)), (18.2, 48.64), (AIR, 48.7)])
    south = [e for e in R.walls(1.2) if e.n[1] < -0.9]
    R.on_wall("extinguisher", south, near=np.array((16.6, HALL)))
    R.on_wall("notice_board", south, near=np.array((21.0, HALL)))
    e = max((e for e in R.walls(2.0) if e.n[0] < -0.9), key=lambda e: e.L, default=None)
    if e:                                                                                                # where the corridor starts, beside the stair
        R.stand(e, "shelf_lab", e.L / 2)
    F.bins(R, np.array((11.2, 51.0)))
    ladder(R, south, np.array((26.9, HALL)))


def ladder(R, walls, near):
    """Ladder hung lengthwise on a wall."""
    m, y = R.mesh, R.y
    for e, a, b in sorted(((e, a, b) for e in walls for a, b in e.free(0.7, 1.7, 0.1) if b - a > 1.7), key=lambda t: float(np.hypot(*(t[0].at((t[1] + t[2]) / 2) - near)))):
        L = min(b - a - 0.2, 2.6)
        p = e.at((a + b) / 2, 0.06)
        if not R.free(obb(p[0], p[1], L / 2, 0.06, e.yaw, 0.9, 1.5)):
            continue
        for h in (0.98, 1.36):
            m.box("int_metal_yellow", p[0], p[1], y + h, y + h + 0.06, L, 0.03, e.yaw, "")
        for i in range(int(L / 0.28)):
            q = e.at((a + b) / 2 - L / 2 + 0.16 + 0.28 * i, 0.06)
            m.box("metal_brushed", q[0], q[1], y + 1.04, y + 1.36, 0.03, 0.022, e.yaw, "tb")
        return R.take(obb(p[0], p[1], L / 2, 0.06, e.yaw, 0.9, 1.5))


def store(R):
    """Shelves with spare parts, filters for the air handlers, pipes on brackets, cartons, lockers."""
    m, y = R.mesh, R.y
    n = side(R, "n", 0.0, 2.0, 3.0)
    if n:                                                                                                # along the wall of the stair
        parcels(R, n[0], n[1], n[2] - 0.2)
    e = side(R, "e", 0.0, 2.0, 2.0)
    if e:                                                                                                # pipes on brackets
        w, a, b = e
        L = min(b - a - 1.1, 3.4)
        c = a + 0.25 + L / 2                                                                             # the south end of the wall stays free, there is a window beside it
        if R.put_box(w.at(c, 0.24), L, 0.46, w.yaw, 2.0):
            for s in (-L * 0.36, 0.0, L * 0.36):
                q = w.at(c + s, 0.04)
                m.box("metal_grey", q[0], q[1], y, y + 2.0, 0.06, 0.06, w.yaw, "b")
                for h in (0.4, 0.85, 1.3, 1.75):
                    q = w.at(c + s, 0.24)
                    m.box("metal_grey", q[0], q[1], y + h - 0.05, y + h, 0.05, 0.42, w.yaw, "")
            for j, h in enumerate((0.4, 0.85, 1.3, 1.75)):
                for k in range(3 + j % 2):
                    r, l = (0.055, 0.04, 0.05, 0.032)[j], L - R.rnd.uniform(0.0, 0.5)
                    p, q = w.at(c - l / 2, 0.12 + 0.1 * k), w.at(c + l / 2, 0.12 + 0.1 * k)
                    m.tube((STEEL, "metal_white", WARM_WATER, "metal_brushed")[(j + k // 2) % 4], (p[0], y + h + r, p[1]), (q[0], y + h + r, q[1]), r, 8, True)
            q = w.at(c, 0.24)
            R.B.col.box(q[0], q[1], y, y + 1.9, L, 0.44, w.yaw, TAG["metal"])
    for i, (x, z) in enumerate(((4.1, 53.6), (5.0, 53.6), (7.0, 54.1))):                                 # filters in stacks on pallets
        if R.put_box((x, z), 0.7, 0.7, 0.0, 1.0, 0.03):
            for o in (-0.27, 0.0, 0.27):
                m.box("wood_ply", x + o, z, y, y + 0.1, 0.09, 0.66, 0.0, "b")
            m.box("wood_ply", x, z, y + 0.1, y + 0.125, 0.68, 0.68, 0.0, "")
            for k in range(6 + 2 * i):
                t = R.rnd.uniform(-0.05, 0.05)
                m.box("cardboard", x, z, y + 0.13 + 0.09 * k, y + 0.212 + 0.09 * k, 0.6, 0.6, t, "")
                m.box("paper_white", x, z, y + 0.212 + 0.09 * k, y + 0.216 + 0.09 * k, 0.52, 0.52, t, "b")
            R.B.col.box(x, z, y, y + 0.13 + 0.09 * (6 + 2 * i), 0.66, 0.66, 0.0, TAG["wood"])
    R.containers(2, 4, near=np.array((10.4, 52.6)))
    R.on_wall("shelf_lab", n=2)
    F.cartons(R, 7)
    R.on_wall("extinguisher", near=np.array((10.4, 52.6)))
    R.containers(1, 1)


def cabinets(R, e, name, skip=(), depth=0.55, w=0.8):
    """Row of switch cabinets along the wall e: doors with handles, meters and lamps, a cable tray above them."""
    B, m, y, r = R.B, R.mesh, R.y, right(e.yaw)
    n = int((e.L - 0.7) / w)
    got = []
    for i in range(n):
        s = e.L / 2 + (i - (n - 1) / 2) * w
        q = e.at(s, depth / 2 + 0.03)
        if i in skip or not R.put_box(q, w - 0.01, depth, e.yaw, 2.1):
            continue
        got.append(s)
        R.solid_box("rubber_black", q, 0.0, 0.1, w - 0.03, depth - 0.06, e.yaw, collide=False, mark=False)
        R.solid_box("metal_grey", q, 0.1, 2.06, w, depth, e.yaw, TAG["metal"], mark=False)
        f = e.at(s, depth + 0.036)
        m.box("bld_panel_silver", f[0], f[1], y + 0.16, y + 2.0, w - 0.05, 0.012, e.yaw, "k")
        h = f + r * (w / 2 - 0.12) + e.n * 0.02
        m.box("metal_black", h[0], h[1], y + 1.0, y + 1.22, 0.03, 0.03, e.yaw, "")
        top = e.at(s, depth + 0.046)
        if i % 3 == 1:                                                                                   # two meters
            for k in (-0.13, 0.13):
                g = top + r * k
                m.box("metal_black", g[0], g[1], y + 1.52, y + 1.74, 0.2, 0.012, e.yaw, "k")
                m.box("paper_white", *(g + e.n * 0.008), y + 1.545, y + 1.715, 0.16, 0.004, e.yaw, "k")
                m.beam("metal_red", up(R, g + e.n * 0.012 - r * 0.02, 1.56), up(R, g + e.n * 0.012 + r * 0.045, 1.68), 0.004, 0.008)
        elif i % 3 == 2:                                                                                 # rows of switches
            for a in range(3):
                for b in range(5):
                    g = top + r * (b - 2) * 0.09
                    m.box("metal_black", g[0], g[1], y + 1.42 + 0.12 * a, y + 1.49 + 0.12 * a, 0.045, 0.016, e.yaw, "k")
        lamp(R, e.at(s, depth + 0.045), e.yaw, 1.86, ("int_glow_green", "int_glow_amber", "int_glow_red") if i % 3 else ("int_glow_green",))
        B.sign(m, f"{name}-{len(got)}", e.at(s, depth + 0.046), -r, y + 0.42, 0.05, "int_text_dark")
        t = e.at(s, depth + 0.044)
        m.box("int_metal_yellow", t[0], t[1], y + 1.28, y + 1.36, 0.1, 0.005, e.yaw, "k")
    if got:
        a, b = (0.5 + k * reach(R, *e.at(0.5, 0.3), *(e.d * k)) for k in (-1, 1))                        # from wall to wall, also where the one behind the cabinets is shorter
        for k in (0.1, 0.5):                                                                             # tray: two rails, rungs, cables
            m.beam(STEEL, up(R, e.at(a, k), 2.46), up(R, e.at(b, k), 2.46), 0.03, 0.07)
        for s in np.arange(a + 0.25, b - 0.1, 0.4):
            q = e.at(s, 0.3)
            m.box(STEEL, q[0], q[1], y + 2.43, y + 2.45, 0.03, 0.4, e.yaw, "")
        for k, mat, rr in ((0.19, "rubber_black", 0.028), (0.27, "rubber_black", 0.034), (0.36, "metal_red", 0.022), (0.42, "rubber_black", 0.026)):
            m.tube(mat, up(R, e.at(a, k), 2.48), up(R, e.at(b, k), 2.48), rr, 6)
        for s in got:                                                                                    # down into every cabinet
            m.tube("metal_grey", up(R, e.at(s, 0.3), 2.05), up(R, e.at(s, 0.3), 2.46), 0.045, 8)
        c = e.at(e.L / 2, depth + 0.55)
        m.box("rubber_black", c[0], c[1], y, y + 0.012, n * w, 0.85, e.yaw, "b")


def switchgear(R):
    """Two rows of cabinets that face each other, the transformer behind a yellow line at the end of the room."""
    B, m, y = R.B, R.mesh, R.y
    x, z = (POWER + HEAT) / 2, R.net.bounds[3] - 0.72
    if R.put_box((x, z), 1.7, 1.0, 0.0, 1.8):
        block(R, "metal_black", x - 0.8, z - 0.45, x + 0.8, z + 0.45, 0.0, 0.12)
        block(R, "metal_grey", x - 0.85, z - 0.5, x + 0.85, z + 0.5, 0.12, 1.75, solid=True)
        for k in (-0.42, 0.42):
            for i in range(9):                                                                           # louvres
                m.box("metal_black", x + k, z - 0.506, y + 0.32 + 0.09 * i, y + 0.36 + 0.09 * i, 0.66, 0.012, 0.0, "k")
        B.sign(m, "TRANSFORMER", (x, z - 0.51), (-1.0, 0.0), y + 1.5, 0.09, "int_text_dark")
        m.box("int_metal_yellow", x, z - 0.508, y + 1.2, y + 1.34, 0.46, 0.012, 0.0, "k")
        B.sign(m, "DANGER", (x, z - 0.518), (-1.0, 0.0), y + 1.27, 0.07, "int_text_dark")
        for k in (-0.4, 0.0, 0.4):
            pipe(R, "metal_grey", 0.05, (x + k, z, 1.75), (x + k, z, R.h))
        lines(R, [(x - 1.35, z - 0.95), (x + 1.35, z - 0.95)])
    for e in R.walls(4.0):
        if abs(e.n[0]) > 0.9:
            cabinets(R, e, "MP" if e.n[0] > 0 else "EP", skip=(0,) if e.n[0] > 0 else (0, 1, 7))
    R.on_wall("extinguisher", near=np.array((13.0, HALL)))
    R.containers(2, 1)


def boiler(R, x, z, name):
    """Tall boiler that faces east: white case, dark foot, a screen, its flue and two pipes."""
    B, m, y = R.B, R.mesh, R.y
    w, d, h = 0.95, 1.05, 1.82
    block(R, "metal_white", x - d / 2, z - w / 2, x + d / 2, z + w / 2, 0.12, h, "b", True)
    f = x + d / 2
    block(R, "bld_panel_slate", f, z - w / 2 + 0.03, f + 0.016, z + w / 2 - 0.03, 0.15, 0.95, "l")
    block(R, "metal_black", f, z - 0.2, f + 0.02, z + 0.2, 1.3, 1.56, "l")
    block(R, "led_blue", f + 0.02, z - 0.16, f + 0.024, z + 0.02, 1.36, 1.5, "l")
    lamp(R, (f + 0.024, z + 0.11), math.pi / 2, 1.42, ("int_glow_green", "int_glow_amber"), 0.06)
    B.sign(m, name, (f + 0.006, z), (0.0, -1.0), y + 1.12, 0.075, "int_text_dark")
    pipe(R, STEEL, 0.1, (x - 0.2, z, h), (x - 0.2, z, 2.62), n=12)
    for o, mat, t in ((-0.22, WARM_WATER, 2.48), (0.22, COLD_WATER, 2.34)):
        pipe(R, mat, 0.045, (x + 0.25, z + o, h), (x + 0.25, z + o, t), (f + (0.22 if o < 0 else 0.42), z + o, t))
        m.tube("metal_black", (x + 0.25, y + h, z + o), (x + 0.25, y + h + 0.05, z + o), 0.075, 10, True)


def pump(R, x, z, mat):
    """Pump on its plinth: a motor lying along x, the round case, a pipe up from it with a hand wheel."""
    m, y = R.mesh, R.y
    m.box("metal_grey", x, z, y + 0.14, y + 0.24, 0.66, 0.24, 0.0, "b")
    m.tube("bld_panel_slate", (x - 0.3, y + 0.42, z), (x + 0.12, y + 0.42, z), 0.13, 12, True)
    for i in range(5):                                                                                   # cooling ribs
        m.tube("metal_black", (x - 0.24 + 0.07 * i, y + 0.42, z), (x - 0.225 + 0.07 * i, y + 0.42, z), 0.142, 12, True)
    m.tube(mat, (x + 0.12, y + 0.42, z), (x + 0.3, y + 0.42, z), 0.17, 14, True)
    pipe(R, mat, 0.05, (x + 0.22, z, 0.5), (x + 0.22, z, 2.46 if mat == COLD_WATER else 2.62), n=8)
    R.B.col.box(x + 0.22, z, y + 0.6, y + 2.3, 0.12, 0.12, 0.0, TAG["metal"])
    m.tube("metal_black", (x + 0.22, y + 1.0, z), (x + 0.22, y + 1.12, z), 0.085, 10, True)
    m.tube("metal_black", (x + 0.22, y + 1.06, z), (x + 0.02, y + 1.06, z), 0.018, 6)
    m.tube("metal_red", (x + 0.03, y + 1.06, z), (x + 0.005, y + 1.06, z), 0.1, 12, True)


def boilers(R):
    """Three boilers with a common flue on the west side, pumps on a plinth and tanks across from them, orange pipes for the hot and teal ones for the cold water.
    Every pipe leads from one machine to the next, into a wall or into the ceiling."""
    B, m, y = R.B, R.mesh, R.y
    x = HEAT + 0.75
    if R.put_box((x, 53.45), 1.25, 3.9, 0.0, 2.2):
        block(R, "concrete_smooth", x - 0.62, 51.5, x + 0.66, 55.4, 0.0, 0.12, solid=True)
        for i, z in enumerate((52.15, 53.45, 54.75)):
            boiler(R, x, z, f"BOILER {i + 1}")
        pipe(R, STEEL, 0.15, (x - 0.2, 51.98, 2.64), (x - 0.2, 53.0 + reach(R, x - 0.2, 53.0, 0, 1), 2.64), n=12, rings=1.4)      # flue to the south wall
        for dx, mat, h, end in ((0.745, WARM_WATER, 2.48, 54.59), (0.945, COLD_WATER, 2.34, 55.2)):       # the hot one ends with the elbow to the last boiler, the cold one comes from the tank
            pipe(R, mat, 0.06, (x + dx, HALL - 0.05, h), (x + dx, end, h), rings=1.6)
        rack(R, x + 0.62, 51.2, x + 1.06, 51.2, 2.27)
        rack(R, x + 0.62, 54.1, x + 1.06, 54.1, 2.27)
    px = SHOP - 0.75
    if R.put_box((px, 54.12), 0.95, 3.2, 0.0, 1.2):
        block(R, "concrete_smooth", px - 0.48, 52.55, px + 0.48, 55.7, 0.0, 0.14, solid=True)
        for i, z in enumerate((53.0, 53.75, 54.5, 55.25)):
            pump(R, px, z, (COLD_WATER, WARM_WATER)[i // 2])
        B.col.box(px, 54.12, y + 0.14, y + 0.65, 0.7, 2.6, 0.0, TAG["metal"])
        for i, (mat, h, z) in enumerate(((COLD_WATER, 2.46, 53.81), (WARM_WATER, 2.62, 55.31))):         # headers from the last pump of each kind on, and the way across to the boilers
            q = x + 0.945 - 0.2 * i, 51.0 - 0.2 * i
            pipe(R, mat, 0.06, (px + 0.22, z, h), (px + 0.22, q[1], h), (*q, h), (*q, h - 0.13), rings=1.5)
    for tx, tz, r, h, mat in ((SHOP - 0.55, 56.75, 0.4, 1.95, COLD_WATER), (HEAT + 0.55, 56.1, 0.34, 1.5, "metal_white")):       # tanks
        if R.put_box((tx, tz), 2 * r, 2 * r, 0.0, h):
            m.cylinder("metal_black", tx, tz, y, y + 0.12, r * 0.8, 14)
            K.turned(B, R.key, (tx, tz), y, ((r, 0.12), (r, h - 0.16), (r * 0.8, h - 0.04), (0.02, h)), mat, 18)
            B.col.box(tx, tz, y, y + h, 1.7 * r, 1.7 * r, 0.0, TAG["metal"])
            pipe(R, COLD_WATER, 0.04, *([(tx, tz, h - 0.02), (tx, tz, R.h)] if tx > 20 else [(tx, tz, h - 0.02), (tx, tz, 2.34), (x + 0.945, tz, 2.34), (x + 0.945, 55.2, 2.34)]))
            for k in (0.55, 1.15):
                m.tube("metal_brushed", (tx, y + k, tz), (tx, y + k + 0.03, tz), r + 0.008, 18, True)
    if R.put_box((21.95, 51.9), 0.6, 0.6, 0.0, 1.3):                                                     # expansion vessel
        K.turned(B, R.key, (21.95, 51.9), y, ((0.2, 0.0), (0.2, 0.12), (0.28, 0.24), (0.3, 0.5), (0.3, 0.8), (0.22, 1.0), (0.02, 1.08)), FIRE, 16)
        B.col.box(21.95, 51.9, y, y + 1.08, 0.52, 0.52, 0.0, TAG["metal"])
        pipe(R, STEEL, 0.02, (21.95, 51.9, 1.06), (21.95, 51.9, 2.25), (px + 0.22, 51.9, 2.25), (px + 0.22, 51.9, 2.42), n=6)
    e = next((e for e in R.walls(3.0) if e.n[1] < -0.9), None)
    if e:                                                                                                # control panel between the windows
        for a, b in e.free(0.6, 2.0, 0.2):
            if b - a > 1.0 and R.put_box(e.at((a + b) / 2, 0.13), 0.9, 0.26, e.yaw, 2.0):
                p = e.at((a + b) / 2, 0.13)
                R.solid_box("metal_grey", p, 0.75, 1.85, 0.86, 0.24, e.yaw, TAG["metal"], mark=False, skip="")
                q = e.at((a + b) / 2, 0.258)
                m.box("led_blue", q[0], q[1], y + 1.4, y + 1.66, 0.4, 0.01, e.yaw, "k")
                lamp(R, e.at((a + b) / 2, 0.258), e.yaw, 1.22, ("int_glow_green", "int_glow_green", "int_glow_amber", "int_glow_red"), 0.11)
                break
    m.flat("metal_black", box(18.85, 54.0, 19.15, 54.3), y + 0.004)                                      # drain
    lines(R, [(17.5, 51.3), (17.5, 55.65), (HEAT, 55.65)], [(SHOP, 52.3), (20.95, 52.3), (20.95, 55.95), (SHOP, 55.95)])
    R.on_wall("extinguisher", near=np.array((19.6, HALL)))
    R.on_wall("workbench", [e for e in R.walls(1.5) if e.n[1] > 0.9], low=True)
    R.containers(1, 1)
    F.cartons(R, 2)


def workshop(R):
    """Benches with tools on the wall, a motor taken apart in the middle, shelves, lockers and a desk."""
    B, m, y, rnd = R.B, R.mesh, R.y, R.rnd
    w = side(R, "w", 0.0, 2.1, 3.0)
    if w:
        e, a, b = w
        n = int((b - a) / 1.86)
        for i in range(n):
            s = (a + b) / 2 + (i - (n - 1) / 2) * 1.86
            if not R.stand(e, "workbench", s):
                continue
            p = e.at(s, 0.012)
            m.box("wood_ply", p[0], p[1], y + 1.2, y + 2.05, 1.7, 0.02, e.yaw, "k")                       # board with tools
            for j in range(9):
                q = e.at(s - 0.72 + 0.18 * j, 0.034)
                l, k = rnd.uniform(0.18, 0.42), 1.96
                m.box(("metal_brushed", "metal_black", "metal_brushed")[j % 3], q[0], q[1], y + k - l, y + k, 0.03, 0.014, e.yaw, "k")
                if j % 3 != 2:
                    m.box(("plastic_red", "int_metal_yellow")[(i + j) % 2], q[0], q[1], y + k - l - 0.13, y + k - l, 0.04, 0.024, e.yaw, "k")
                else:
                    m.box("metal_black", q[0], q[1], y + k - 0.05, y + k + 0.01, 0.13, 0.024, e.yaw, "k")
                for h, o in ((k - 0.062, -0.026), (k - 0.062, 0.026)) if j % 3 == 2 else ((k - 0.03, 0.0),):       # pegs that carry it: under the head of a hammer, through the end of the others
                    q = e.at(s - 0.72 + 0.18 * j + o, 0.022)
                    m.tube("metal_grey", up(R, q, h), up(R, q + e.n * 0.036, h), 0.008, 6, True)
    c = np.array((25.7, 53.9))
    if R.put_box(c, 1.9, 1.0, 0.0, 0.9, 0.1):                                                            # steel table with a fan motor on it
        m.box("metal_brushed", c[0], c[1], y + 0.84, y + 0.89, 1.9, 1.0, 0.0, "")
        for i in (-0.86, 0.86):
            for k in (-0.42, 0.42):
                m.box("metal_grey", c[0] + i, c[1] + k, y, y + 0.84, 0.06, 0.06, 0.0, "tb")
        m.box("metal_grey", c[0], c[1], y + 0.22, y + 0.25, 1.7, 0.84, 0.0, "")
        B.col.box(c[0], c[1], y, y + 0.89, 1.9, 1.0, 0.0, TAG["metal"])
        m.box("wood_ply", c[0] - 0.35, c[1], y + 0.89, y + 0.94, 0.6, 0.3, 0.1, "b")
        m.tube("bld_panel_slate", (c[0] - 0.62, y + 1.09, c[1]), (c[0] - 0.14, y + 1.09, c[1]), 0.15, 14, True)
        m.tube("metal_brushed", (c[0] - 0.14, y + 1.09, c[1]), (c[0] + 0.04, y + 1.09, c[1]), 0.025, 8, True)
        for i, (dx, dz) in enumerate(((0.2, -0.2), (0.34, 0.1), (0.62, -0.05))):
            m.tube(("metal_brushed", "brass", "metal_black")[i], (c[0] + dx, y + 0.89, c[1] + dz), (c[0] + dx, y + 0.93 + 0.02 * i, c[1] + dz), 0.09 - 0.015 * i, 12, True)
        m.box("plastic_red", c[0] + 0.62, c[1] + 0.28, y + 0.89, y + 1.08, 0.42, 0.2, 0.2, "b")
        m.box("metal_black", c[0] + 0.62, c[1] + 0.28, y + 1.08, y + 1.12, 0.2, 0.03, 0.2, "b")
        for k in (-0.5, 0.55):
            R.put("stool_lab", c + (k, 0.85 if k < 0 else -0.85), 0.3 * k, pad=-0.02)
    outer = R.walls(2.0, ("outer",))
    R.on_wall("desk_computer", outer, low=True)
    R.on_wall("shelf_lab", [e for e in R.walls(2.0) if e.n[0] < -0.9], n=2)
    R.on_wall("cabinet_file", n=1)
    R.containers(2, 3)
    R.on_wall("notice_board")
    R.on_wall("extinguisher", near=np.array((25.4, HALL)))
    F.cartons(R, 3)
    F.bins(R, np.array((25.4, HALL)))


def handler(R, x, z, name, w=5.6, d=1.9, h=1.95):
    """Air handler: a row of steel cells on a dark base with doors on both sides, a grille at the east end, two necks up to the duct."""
    B, m, y = R.B, R.mesh, R.y
    if not R.put_box((x, z), w, d, 0.0, 2.2):
        return
    block(R, "rubber_black", x - w / 2 + 0.08, z - d / 2 + 0.08, x + w / 2 - 0.08, z + d / 2 - 0.08, 0.0, 0.14)
    block(R, "metal_white", x - w / 2, z - d / 2, x + w / 2, z + d / 2, 0.14, h, "", True)
    cells = np.linspace(x - w / 2, x + w / 2, 6)
    for s in (-1, 1):
        f, a = z + s * d / 2, 0.0 if s < 0 else math.pi
        for c in cells:
            m.box("metal_grey", c, f + s * 0.006, y + 0.14, y + h, 0.05, 0.02, 0.0, "tb")
        for a0, a1 in ((0.138, 0.19), (h - 0.05, h + 0.002)):
            m.box("metal_grey", x, f + s * 0.006, y + a0, y + a1, w, 0.02, 0.0, "")
        for i in range(5):
            c = (cells[i] + cells[i + 1]) / 2
            if i == 2:                                                                                   # cell of the coil: two pipes and their valves
                for o, mat in ((-0.2, WARM_WATER), (0.2, COLD_WATER)):
                    pipe(R, mat, 0.035, (c + o, f, 1.2), (c + o, f + s * 0.14, 1.2), (c + o, f + s * 0.14, R.h))
                    m.tube("metal_grey", (c + o, y + 1.2, f), (c + o, y + 1.2, f + s * 0.02), 0.06, 12, True)
                    m.tube("metal_red", (c + o, y + 1.5, f + s * 0.14), (c + o, y + 1.53, f + s * 0.14), 0.07, 10, True)
                    B.col.box(c + o, f + s * 0.1, y + 1.15, y + 2.4, 0.08, 0.16, 0.0, TAG["metal"])
                continue
            m.box("bld_panel_silver", c, f + s * 0.01, y + 0.3, y + h - 0.16, 0.78, 0.03, 0.0, "")
            for k in (0.62, 1.42):
                m.box("metal_black", c + 0.3, f + s * 0.04, y + k, y + k + 0.13, 0.04, 0.04, 0.0, "")
            if i in (1, 3):                                                                              # window of the cell
                m.tube("metal_black", (c - 0.08, y + 1.36, f + s * 0.02), (c - 0.08, y + 1.36, f + s * 0.034), 0.12, 14, True)
                m.tube("int_glow_white", (c - 0.08, y + 1.36, f + s * 0.03), (c - 0.08, y + 1.36, f + s * 0.037), 0.09, 14, True)
        B.sign(m, name, (cells[0] + 0.56, f + s * 0.027), (float(s), 0.0), y + 1.1, 0.12, "int_text_dark")        # on the plain sheet between the handles
        lamp(R, (cells[4] + 0.56, f + s * 0.03), a, 1.62, ("int_glow_green", "int_glow_green", "int_glow_amber"))
    e = x + w / 2
    block(R, "metal_black", e, z - d / 2 + 0.2, e + 0.02, z + d / 2 - 0.2, 0.4, h - 0.25, "l")
    for i in range(11):
        block(R, STEEL, e + 0.01, z - d / 2 + 0.2, e + 0.05, z + d / 2 - 0.2, 0.44 + 0.12 * i, 0.49 + 0.12 * i, "l")
    w0, q = x - w / 2, z + 0.42                                                                          # west end: control box with its cable, a gauge for the filters
    block(R, "metal_grey", w0 - 0.16, q - 0.24, w0, q + 0.24, 1.0, 1.7, "r", True)
    block(R, "led_blue", w0 - 0.164, q - 0.12, w0 - 0.16, q + 0.12, 1.42, 1.56, "r")
    lamp(R, (w0 - 0.166, q), -math.pi / 2, 1.26, ("int_glow_green", "int_glow_amber", "int_glow_red"), 0.1)
    pipe(R, "metal_grey", 0.022, (w0 - 0.08, q, 1.7), (w0 - 0.08, q, R.h), n=6)
    B.sign(m, name, (w0 - 0.006, z - 0.36), (0.0, 1.0), y + 1.5, 0.17, "int_text_dark")
    m.tube("metal_black", (w0, y + 1.1, z - 0.36), (w0 - 0.03, y + 1.1, z - 0.36), 0.1, 14, True)
    m.tube("paper_white", (w0 - 0.03, y + 1.1, z - 0.36), (w0 - 0.034, y + 1.1, z - 0.36), 0.082, 14, True)
    for c in (cells[0] + 0.56, cells[4]):
        block(R, STEEL, c - 0.35, z - 0.36, c + 0.35, z + 0.36, h, R.h - 0.39, "tb")
        block(R, "rubber_black", c - 0.36, z - 0.37, c + 0.36, z + 0.37, h + 0.06, h + 0.18, "")
    lines(R, [(x - w / 2 - 0.25, z - d / 2 - 0.25), (x + w / 2 + 0.25, z - d / 2 - 0.25), (x + w / 2 + 0.25, z + d / 2 + 0.25), (x - w / 2 - 0.25, z + d / 2 + 0.25), (x - w / 2 - 0.25, z - d / 2 - 0.29)])


def air(R):
    """Two air handlers side by side, their ducts joined at the west end and led into the corridor."""
    x, units = 34.1, (50.65, 54.6)
    for i, z in enumerate(units):
        handler(R, x, z, f"AHU-{i + 1}")
        duct(R, (29.75, z), (x + 2.6, z), 0.72)
    duct(R, (29.4, 48.4), (29.4, units[1] + 0.36), 0.7)
    duct(R, (AIR - 0.06, 49.93), (29.05, 49.93), 0.52, 0.32)
    for mat, r, x, z in ((WARM_WATER, 0.06, 37.75, 48.84), (COLD_WATER, 0.06, 37.58, 48.67), (FIRE, 0.045, 37.95, 48.52)):          # along the corridor's wall and the east side into the south wall
        pipe(R, mat, r, (AIR - 0.05, z, 2.66), (x, z, 2.66), (x, 50.0 + reach(R, x, 50.0, 0, 1), 2.66), rings=2.2)
    R.on_wall("workbench", [e for e in R.walls(2.0) if e.n[1] < -0.9], low=True)
    R.on_wall("shelf_lab", [e for e in R.walls(2.0) if e.n[0] > 0.9], n=2)
    R.on_wall("extinguisher", near=np.array((AIR, 49.35)))
    R.containers(2, 2)
    R.containers(1, 1)
    F.cartons(R, 4)
