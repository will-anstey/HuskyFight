"""EXP: two storeys for the public (robotics high bay, makerspace, cafe), five storeys of laboratories round a hung stair, the faculty club on top.

Plan axes: x along Columbus Avenue from the north-west corner, z from the footbridge side to the avenue. Three directions meet at the
oval of the hung stair: the south block follows the axes, the north-west wing NW and the north-east wing NE have axes of their own,
a along the front and b away from it. Measured on the architects' published plans of levels 1, 2, 6 and 8.
Sources and what is our own: docs/research/interiors.md.
"""
import math

import numpy as np
import shapely
import shapely.affinity
import shapely.ops
from shapely.geometry import LineString, Point, Polygon

import interior_furnish as F
import interior_kit as K
import interior_sets as S
from interior_builder import Builder
from interior_geom import TAG, fwd, polygons, rect, right, yaw_of
from interior_hero import Draw

WHITE, DARK, PANEL, OPEN, CONC, TERR = "drywall_white", "int_wall_charcoal", "bld_panel_charcoal", "ceiling_exposed", "concrete_polished", "terrazzo_light"
PALETTE = dict(floor_lobby=TERR, floor_hall=CONC, floor_class="int_carpet_charcoal", carpet="int_carpet_charcoal", floor_lab="resin_floor", ceil_lobby=WHITE, ceil_open=OPEN, door="door_wood",
               door_class="door_wood_glass", rail="glass", rail_metal="metal_white", frame="metal_black", glass_frame="metal_black", wall_hall=DARK, wall_lobby=DARK, lockers=False,
               floor_dining=TERR, light=(1.0, 0.95, 0.88))
SEATS = ("chair_shell_yellow", "chair_cafe_white", "chair_shell_yellow", "chair_shell_black")


class Wing:
    """Axes of a wing: a along its front, b inwards."""

    def __init__(self, o, u, v):
        self.o, self.u, self.v = np.array(o, float), np.array(u, float), np.array(v, float)
        self.ax = (tuple(self.u), tuple(self.v))

    def __call__(self, a, b):
        return self.o + self.u * a + self.v * b

    def poly(self, *ab):
        return Polygon([self(*p) for p in ab])

    def quad(self, a0, b0, a1, b1):
        return self.poly((a0, b0), (a1, b0), (a1, b1), (a0, b1))

    def cut(self, D, a, b0, b1):
        """a of a cross wall, moved so that it meets the facade beside the windows."""
        return a + D._shift(self(a, b0), self(a, b1), self.u)

    def cutb(self, D, b, a0, a1):
        return b + D._shift(self(a0, b), self(a1, b), self.v)


NW = Wing((6.79, 18.68), (0.91420, -0.40533), (0.40533, 0.91420))
NE = Wing((64.64, 2.74), (0.15810, 0.98742), (-0.98742, 0.15810))
XZ = Wing((0, 0), (1, 0), (0, 1))

# the hung stair: flight A up along the north side, half landing round the east end, flight B back along the south side
AD, AN, RUN, HW = np.array((0.92784, -0.37299)), np.array((0.37299, 0.92784)), 3.9, 0.75
A0 = np.array((27.9, 36.9))
A1 = A0 + AD * RUN
CC = A1 + AN * 2.0
B0 = np.array((CC[0], CC[1] + 2.0))
B1 = B0 - (RUN, 0)
WELL = ([tuple(A0 - AN * 1.2)], K.arc(CC[0], CC[1], 3.2, -111.9, 90, 18), [(B1[0], B0[1] + 1.2)], [(B1[0], B0[1] - HW)], [tuple(A0 + AN * HW)], [tuple(A0 - AN * HW)])
HOLE = Polygon(sum(WELL, []))
RIM = sum(WELL[:3], [])                                        # edge of the opening without the places where the flights begin and end
GATE_A = (tuple(A0 - AN * HW), tuple(A0 + AN * HW))
GATE_B = ((B1[0], B0[1] - HW), (B1[0], B0[1] + HW))
EGG = shapely.union_all([HOLE.buffer(0.5), K.disc(28.5, 38.2, 2.75, 40)]).convex_hull     # pale terrazzo round it
ORBIT = (41.8, 35.6)                                            # middle of the second round recess in the ceiling of level 8
LOW = 3.9                                                       # height of the dark ceiling there
RECESS = [HOLE.buffer(0.35).convex_hull.simplify(0.01), shapely.affinity.rotate(shapely.affinity.scale(K.disc(*ORBIT, 3.0, 48), 1.18, 0.86), -20)]
RING = EGG.buffer(1.7).simplify(0.012)                          # floor in front of it; pieces of a few centimetres would become posts

BAY = [(27.6, 49.3), (76, 49.3), (76, 67), (27.6, 67)]         # the robotics high bay, two storeys high
CREST = [(22.9, 44.8), (27.5, 44.8), (27.5, 66), (21.6, 66), (21.6, 58.6), (22.9, 58.6)]    # opening over the Columbus Avenue lobby
FLIGHT = (23.15, 25.15, 44.8, 53.6)                            # stair in it: x0, x1, head, foot
CARPET = {1: "carpet_blue", 2: "carpet_blue", 3: "int_carpet_teal", 4: "carpet_blue", 5: "int_carpet_navy", 6: "carpet_blue", 7: "int_carpet_charcoal", 8: "int_carpet_taupe"}


def strip(step=3.3, k=5.2, **kw):
    return dict(kind="strip", step=step, k=k, **kw)


def lab(ax=None, top=3.5, **k):
    """Open lab behind glass: pale floor, white ducts under an open ceiling."""
    return {**dict(glass=True, floor="resin_floor", wall=WHITE, ceil=OPEN, ceil_h=0, light=strip(3.0, 5.6), loot=1.0, opts={"glass_top": top, **({"axis": ax} if ax else {}), **k.pop("opts", {})}), **k}


def small(ax=None, **k):
    """Meeting rooms, offices: carpet and a white ceiling."""
    return {**dict(glass=True, floor="int_carpet_charcoal", wall=WHITE, ceil="acoustic_tile", ceil_h=2.95, loot=0.9, opts={"glass_top": 2.8, **({"axis": ax} if ax else {}), **k.pop("opts", {})}), **k}


def back(ax=None, **k):
    """Rooms for technical things."""
    return {**dict(wall=WHITE, opts={**({"axis": ax} if ax else {}), **k.pop("opts", {})}), **k}


def draw(plan):
    B = Builder(plan, PALETTE)
    for lv in B.floors:
        B.section(lv, draw=80.0)
    for lv in B.floors:
        D = Draw(B, lv)
        {1: ground, 2: bridge, 8: club}.get(lv, typical)(D)
        D.fl.fittings.append(signs)
    B.later += [lambda: hung_stair(B), lambda: columbus_stair(B), lambda: high_bay_parts(B)]
    return B


# ================================================================ parts that all storeys share

def core(D):
    """Lift lobby, washrooms, service rooms: the same place on every storey."""
    lv = D.lv
    if lv > 1:
        D.room([(9.5, 28.0), (16.9, 28.0), (16.9, 33.4), (9.5, 33.4)], "restroom", "Women's Restroom", f"{lv}84", door="w.3")
        D.room([(9.5, 33.4), (16.9, 33.4), (16.9, 38.8), (9.5, 38.8)], "restroom", "Men's Restroom", f"{lv}82", door="w.7")
        D.room([(9.5, 25.2), (16.9, 25.2), (16.9, 28.0), (9.5, 28.0)], "copy", "Office Support", f"{lv}70H", door="n.3")
    D.room([(9.4, 42.6), (11.6, 42.6), (11.6, 45.9), (9.4, 45.9)], "storage", "Housekeeping", "", door="n", opts=dict(closet=True))
    D.room([(11.6, 42.6), (14.2, 42.6), (14.2, 45.9), (11.6, 45.9)], "restroom", "All-Gender Restroom", f"{lv}04", door="n")
    if lv > 1:
        D.room([(14.2, 42.6), (17.2, 42.6), (17.2, 45.9), (14.2, 45.9)], "lounge", "Wellness Room", f"{lv}08", door="n.4", wall="int_wall_petrol", floor="int_carpet_teal", light=dict(kind="globe", step=2.2, k=2.6), furnish=wellness)
        D.room([(16.9, 30.6), (23.3, 30.6), (24.9, 34.3), (24.2, 36.3), (16.9, 36.3)], "server", "Tel/Data", f"{lv}86", door=(23.2, 36.3))
    # service block between the lifts and the avenue side
    D.room([(6.9, 45.9), (11.6, 45.9), (11.6, 53.2), (6.9, 53.2)], "mech", "Electrical Room", f"{lv}90", door="w.3", ceil_h=0)
    D.room([(11.6, 45.9), (16.4, 45.9), (16.4, 53.2), (11.6, 53.2)], "mech", "Air Handling", f"{lv}92", door="s.5", ceil_h=0)
    if lv != 2:
        D.room([(16.4, 46.1), (22.3, 46.1), (22.3, 53.2), (16.4, 53.2)], "lab", ("Water Service", "", "Autoclave Room", "Cold Room", "Autoclave Room", "Media Kitchen", "Hardware Store", "Pantry")[lv - 1], f"{lv}94", door="s.6", wall=WHITE, opts=dict(small=True))
    else:
        D.room([(16.4, 46.1), (22.3, 46.1), (22.3, 53.2), (16.4, 53.2)], "lab", "Media Preparation", "294", door="s.6", wall=WHITE, opts=dict(small=True))
    D.area((16.6, 38.9, 23.4, 43.5), "lobby", "Elevator Lobby", floor=TERR, ceil=WHITE, ceil_h=3.1 if lv > 1 else 2.95, light=dict(kind="panel", step=2.6, k=4.6), furnish=False, wall=PANEL)
    if lv > 1:
        D.room([(56.5, 43), (59.5, 43), (59.5, 48.7), (56.5, 48.7)], "solid", "Shaft", solid=True)
    else:
        D.shaft([(56.5, 43), (59.5, 43), (59.5, 48.7), (56.5, 48.7)])


def oval(D, floor=CONC):
    """The opening of the hung stair with its pale floor in front; the guards are drawn by hung_stair."""
    lv = D.lv
    top = dict(ceil="metal_panel_dark", ceil_h=LOW, ceil_poly=RING.difference(RECESS[0])) if lv == 8 else dict(ceil=OPEN, ceil_h=0)
    D.area(RING, "atrium", "EXP Atrium", floor=floor, light=False, furnish=False, wall=DARK, opts=dict(no_rail=True, no_ducts=True), **top)
    if lv == 2:
        D.area(HOLE, "atrium", "EXP Atrium", floor=floor, shaft=True, light=False, furnish=False, opts=dict(no_rail=True))
        D.set(K.disc(CC[0], CC[1], 3.1, 24), soft_blue)
    elif lv > 2:
        D.void(HOLE, shaft=lv < 8, opts=dict(fascia="metal_white"), **(dict(ceil=WHITE, ceil_h=LOW, ceil_poly=Polygon()) if lv == 8 else {}))
    D.inlay(EGG, TERR)


def pier(fl, x, z, w=1.7, yaw=0.0):
    """Charcoal pier with the number of the storey."""
    B, y = fl.b, fl.y
    m, r, f = B.mesh(fl.level), right(yaw), fwd(yaw)
    m.box(PANEL, x, z, y, y + 3.0, w, 0.34, yaw, "b")
    B.col.box(x, z, y, y + 3.0, w, 0.34, yaw, TAG["metal"])
    for sg in (-1, 1):
        n = -f * sg                                                     # the side that is read
        q, d = np.array((x, z)) + n * 0.173, r * sg
        B.sign(m, str(fl.level), q + d * 0.36, d, y + 2.0, 0.78, "int_text_white")
        B.sign(m, "FLOOR", q - d * 0.42, d, y + 2.3, 0.17, "int_text_white")
        for i, t in enumerate(GUIDE[fl.level]):
            B.sign(m, t, q, d, y + 1.35 - i * 0.2, 0.1, "int_text_white")


GUIDE = {1: ("ROBOTICS HIGH BAY", "MACHINE SHOPS", "BICYCLES"), 2: ("MAKERSPACE", "CLASSROOMS 201-204", "CAFE"), 3: ("CHEMISTRY LABS", "CLASSROOMS 310-311", "COAT ROOM"), 4: ("BIO LABS", "CLASSROOMS 440-442", "LAB FIT-OUT 422"),
         5: ("MATERIALS LABS", "ENERGY LABS", "SEMINAR 510"), 6: ("ROBOTICS LABS", "SENSING LABS", "SEMINAR 610"), 7: ("COMPUTATION", "DATA THEATER", "SEMINAR 710"), 8: ("EXP SPACE", "FACULTY CLUB", "ROOF TERRACE")}


def signs(fl):
    lv = fl.level
    B, m = fl.b, fl.b.mesh(lv)
    pier(fl, 25.0, 41.15 if lv > 1 else 41.9, yaw=math.radians(90))


def halls(R):
    """Small things along the walls of the open floor."""
    k = max(1, int(R.area / 170))
    S.things(R, "trash_bin", "recycling_bin", "plant_pot", n=k)
    S.things(R, "notice_board", "extinguisher", "water_fountain", n=max(1, k // 2))
    R.containers(1, k)
    R.containers(3, 1)
    F.posters(R, k)


def wellness(R):
    S.things(R, "armchair_teal", "sink_counter", "plant_pot", n=1)


# ================================================================ furniture

def desks(R, chair=("chair_task", "chair_task", "chair_task_orange"), soft=True):
    """Work places behind the facade: rows of computer desks, a few things along the walls."""
    S.pcs(R, pitch=1.5, row=3.15, margin=0.7, chair=chair)
    S.things(R, "plant_pot", "cabinet_file", "whiteboard_wall_notes", "printer", "trash_bin", n=max(1, int(R.area / 110)))
    R.containers(1, 1)


def lounge(R):
    """Gathering space at the end of a spoke: yellow tables, grey chairs, globes of light."""
    S.window_bar(R, top="int_wood_white")
    k = 0
    for p, i, j in S.cells(R, 2.75, 2.6, 0.35, True):
        k += 1
        if k % 3 == 2:
            for sg in (-1, 1):
                R.put("armchair_yellow" if k % 2 else "armchair_grey", p + (sg * 0.75, 0), sg * -1.2)
            R.put("table_cafe", p + (0, -0.9), 0.0, pad=-0.05)
        elif K.table(R, p, 0.3 * i, 1.05, 1.05, 0.74, "drywall_yellow", "metal_black", round_=True):
            for a in range(4):
                b = a * math.pi / 2 + 0.4
                R.put(SEATS[(a + k) % 4], p + (math.cos(b) * 0.86, math.sin(b) * 0.86), math.atan2(-math.cos(b), math.sin(b)), pad=-0.05)
    S.things(R, "plant_pot", "trash_bin", "recycling_bin", n=1)


def rug_lounge(R, mat="int_carpet_mustard"):
    c = np.array(R.net.centroid.coords[0])
    K.prism(R.B, R.key, K.disc(c[0], c[1], min(2.6, R.net.distance(Point(c)) + 2.4), 28).intersection(R.net.buffer(-0.35)), R.y + 0.002, R.y + 0.012, mat, collide=False)
    lounge(R)


def chem(R, wall="int_wall_orange"):
    """Teaching lab: white hoods in rows along the inner walls, long benches with stools."""
    inner = sorted([e for e in R.walls(2.0) if e.kind == "wall" and not e.windows], key=lambda e: -e.L)
    n = 0
    for e in inner:
        if any(h[4] == "glass" for h in e.holes) or n >= 2:
            continue
        for a, b in e.free(0, 2.3, 0.35):
            if b - a > 1.7:
                R.line(e, "fume_hood", a, b, 1.55)
        n += 1
    F.lab(R)


def tables_oak(R, h=0.92, w=2.2, d=1.05, seats=("chair_shell_orange", "stool_lab", "int")):
    """Wooden work tables on white legs, stools round them."""
    a = math.atan2(R.d[1], R.d[0])
    for p, i, j in S.cells(R, 3.5, 2.9, 0.9):
        if not K.table(R, p, a, w, d, h, "wood_oak", "metal_white", edge="wood_oak"):
            continue
        r, f = right(a), fwd(a)
        clutter(R, p, a, w, d, h)
        for sg in (-1, 1):
            for s in (-0.6, 0.6):
                R.put("stool_bar_red" if (i + j) % 3 == 0 else "stool_bar", p + r * s + f * sg * (d / 2 + 0.28), R.rnd.uniform(0, 6), pad=-0.03)


def clutter(R, p, a, w, d, h):
    """Cutting mats, laptops, tool boxes, spools and models on a work table."""
    m, y, r, f = R.mesh, R.y + h, right(a), fwd(a)
    for s in (-0.34, 0.0, 0.34):
        k = R.rnd.randrange(8)
        q = p + r * w * s + f * R.rnd.uniform(-0.2, 0.2)
        t = a + R.rnd.uniform(-0.3, 0.3)
        if k == 0:
            m.box("int_metal_teal", *q, y, y + 0.004, 0.6, 0.42, t, "b")
            m.box("drywall_yellow", *(q + r * 0.12), y + 0.004, y + 0.05, 0.05, 0.16, t + 0.5, "b")
        elif k == 1:
            m.box("metal_brushed", *q, y, y + 0.018, 0.34, 0.24, t, "b")
            c = q + fwd(t) * 0.125
            m.box("metal_brushed", *c, y + 0.018, y + 0.24, 0.34, 0.012, t, "b")
            m.box("screen_on", *(c - fwd(t) * 0.0075), y + 0.03, y + 0.228, 0.32, 0.003, t, "")
        elif k == 2:
            m.box("drywall_red", *q, y, y + 0.17, 0.42, 0.2, t, "b")
            m.box("plastic_black", *q, y + 0.17, y + 0.22, 0.2, 0.03, t, "b")
        elif k == 3:
            for i, c in enumerate(("int_metal_orange", "int_metal_teal", "drywall_yellow")):
                u = q + r * (i - 1) * 0.17
                m.cylinder(c, u[0], u[1], y, y + 0.07 * (1 + i % 2), 0.075, 10)
                m.disc(c, u[0], y + 0.07 * (1 + i % 2), u[1], 0.075, 10, True)
        elif k == 4:
            m.box("cardboard", *q, y, y + 0.22, 0.36, 0.28, t, "b")
        elif k == 5:                                                     # model of a truss
            for i in range(4):
                u, v = q + right(t) * (i * 0.14 - 0.28), q + right(t) * (i * 0.14 - 0.14)
                m.beam("wood_ply", (u[0], y + 0.01, u[1]), (v[0], y + 0.18, v[1]), 0.014, 0.014)
                m.beam("wood_ply", (v[0], y + 0.18, v[1]), (v[0] + v[0] - u[0], y + 0.01, v[1] + v[1] - u[1]), 0.014, 0.014)
            m.box("wood_ply", *q, y, y + 0.012, 0.75, 0.05, t, "b")


def tool_board(R, p, yaw, text):
    """Board of plywood on wheels: tools on hooks and two shelves with boxes on both sides, a name on top."""
    if not R.put_box(p, 1.9, 0.6, yaw, 2.0):
        return
    m, y, r, f, rnd = R.mesh, R.y, right(yaw), fwd(yaw), R.rnd
    p = np.asarray(p, float)
    m.box("wood_ply", p[0], p[1], y + 0.16, y + 2.0, 1.8, 0.05, yaw, "")
    for s in (-0.8, 0.8):
        q = p + r * s
        m.box("metal_black", q[0], q[1], y + 0.05, y + 0.12, 0.06, 0.56, yaw, "")
    R.B.col.box(p[0], p[1], y, y + 2.0, 1.8, 0.12, yaw, TAG["wood"])
    for sg in (-1, 1):
        n = f * sg
        d = np.array((n[1], -n[0]))
        R.B.sign(m, text, p + n * 0.028, d, y + 1.86, 0.1, "int_text_dark")
        for z in (0.42, 0.82):
            c, s = p + n * 0.095, -0.8
            m.box("metal_black", c[0], c[1], y + z, y + z + 0.015, 1.7, 0.14, yaw, "")
            while s < 0.62:
                w = rnd.choice((0.13, 0.19, 0.26))
                if rnd.random() < 0.8:
                    q = p + d * (s + w / 2) + n * 0.095
                    m.box(rnd.choice(("plastic_red", "int_metal_teal", "cardboard", "int_metal_orange", "plastic_black", "drywall_yellow", "metal_white")), q[0], q[1], y + z + 0.015, y + z + 0.015 + rnd.choice((0.09, 0.13, 0.2)), w - 0.02, 0.12, yaw, "b")
                s += w + 0.01
        s, z = -0.76, y + 1.7
        while s < 0.78:
            c, k = p + d * s + n * 0.045, rnd.randrange(5)
            if k == 0:                                                   # hammer
                m.box("wood_oak", c[0], c[1], z - 0.3, z - 0.05, 0.03, 0.025, yaw, "")
                m.box("metal_black", c[0], c[1], z - 0.05, z, 0.12, 0.035, yaw, "")
            elif k == 1:                                                 # screwdriver
                m.box("plastic_red", c[0], c[1], z - 0.12, z, 0.034, 0.03, yaw, "")
                m.box("metal_brushed", c[0], c[1], z - 0.28, z - 0.12, 0.01, 0.01, yaw, "tb")
            elif k == 2:                                                 # wrench
                m.box("metal_brushed", c[0], c[1], z - 0.26, z - 0.03, 0.022, 0.012, yaw, "")
                m.box("metal_brushed", c[0], c[1], z - 0.03, z + 0.01, 0.06, 0.014, yaw, "")
            elif k == 3:                                                 # roll of tape
                a, b = p + d * s + n * 0.027, p + d * s + n * 0.07
                m.tube("drywall_yellow", (a[0], z - 0.08, a[1]), (b[0], z - 0.08, b[1]), 0.065, 12, True)
            else:                                                        # hand saw
                m.box("int_metal_orange", c[0], c[1], z - 0.1, z, 0.1, 0.025, yaw, "")
                m.box("metal_brushed", c[0], c[1], z - 0.38, z - 0.1, 0.06, 0.006, yaw, "t")
            s += rnd.uniform(0.13, 0.2)


def grid_ceiling(R, y, pitch=2.4, reels=True):
    """Aluminium frame under the open ceiling with cable reels."""
    g = R.net.buffer(-0.1)
    ax = math.degrees(math.atan2(R.d[1], R.d[0]))
    K.baffles(R, g, y, 0.09, pitch, ax, "metal_brushed", 0.05)
    K.baffles(R, g, y + 0.09, 0.09, pitch, ax + 90, "metal_brushed", 0.05)
    if reels:
        for p, i, j in S.cells(R, 4.8, 4.8, 0.6):
            if R.net.contains(Point(p).buffer(0.4)):
                K.turned(R.B, R.key, tuple(p), y - 0.32, [(0.02, 0), (0.17, 0.0), (0.17, 0.12), (0.05, 0.14), (0.05, 0.32), (0.0, 0.32)], "drywall_yellow" if (i + j) % 2 else "int_metal_teal", 10)
                R.mesh.tube("rubber_black", (p[0], y - 0.32, p[1]), (p[0], y - 1.1, p[1]), 0.012, 4)


def makerspace(R):
    """The workshop on level 2: oak tables, boards of tools on wheels, printers and sewing machines along the walls."""
    y, m = R.y, R.mesh
    grid_ceiling(R, y + 3.75)
    for (a, b), t in zip(((13.0, 14.6), (17.5, 9.0), (22.5, 15.0), (24.8, 7.4), (14.0, 6.4)), ("WOOD", "ELECTRONICS", "TEXTILES", "HAND TOOLS", "PAPER")):
        tool_board(R, NW(a, b), math.atan2(NW.v[0], -NW.v[1]) + (0.0 if a > 15 else 0.35), t)
    S.things(R, "printer_3d", "workbench", "shelf_lab", "whiteboard_wall_notes", n=4)
    S.things(R, "sink_counter", "fridge", "lab_equipment", n=2)
    crates(R, 2)
    S.window_bar(R, top="wood_oak")
    tables_oak(R)
    S.things(R, "trash_bin", "recycling_bin", "extinguisher", n=2)
    F.posters(R, 4)


def shop(R):
    """Machine shop: heavy machines in rows with yellow lines round them, benches, racks of stock."""
    a = math.atan2(R.d[1], R.d[0])
    S.things(R, "workbench", "shelf_lab", "cabinet_file", n=2)
    crates(R, 2)
    k = 0
    for p, i, j in S.cells(R, 3.1, 2.9, 0.9):
        k += 1
        machine(R, p, a + (math.pi if j % 2 else 0), k)
    S.things(R, "extinguisher", "whiteboard_wall_notes", "trash_bin", "server_rack", n=1)
    F.posters(R, 1)


def machine(R, p, yaw, k):
    """Milling machine, lathe, band saw, pillar drill or enclosed mill, built from plain shapes. The worker stands at -fwd(yaw)."""
    m, y = R.mesh, R.y
    p = np.asarray(p, float)
    r, f = right(yaw), fwd(yaw)
    kind = ("mill", "lathe", "saw", "drill", "cnc")[k % 5]
    w, d, h = dict(mill=(1.6, 1.3, 2.2), lathe=(2.2, 0.8, 1.45), saw=(0.9, 0.9, 2.02), drill=(0.7, 0.9, 1.9), cnc=(2.4, 1.8, 2.3))[kind]
    if not R.put_box(p, w + 0.3, d + 0.3, yaw, h, 0.1):
        return
    q = lambda a, b: p + r * a + f * b
    at = lambda a, b, z: (*(p + r * a + f * b)[:1], y + z, (p + r * a + f * b)[1])
    bx = lambda mat, a, b, y0, y1, ww, dd, skip="b": m.box(mat, *q(a, b), y + y0, y + y1, ww, dd, yaw, skip)
    tb = lambda mat, u, v, rr, n=12: m.tube(mat, at(*u), at(*v), rr, n, True)
    col = lambda a, b, y0, y1, ww, dd: R.B.col.box(*q(a, b), y + y0, y + y1, ww, dd, yaw, TAG["metal"])
    body = ("int_metal_teal", "metal_grey", "metal_white")[k % 3]
    if kind == "mill":
        bx("metal_black", 0, 0.05, 0, 0.14, 0.75, 1.15), bx(body, 0, 0.38, 0.14, 1.75, 0.42, 0.42), bx(body, 0, -0.12, 0.45, 0.84, 0.36, 0.58, "")
        bx("metal_grey", 0, -0.18, 0.84, 0.9, 0.5, 0.4, ""), bx("metal_brushed", 0, -0.18, 0.9, 0.99, 1.4, 0.32, ""), bx("metal_black", 0.1, -0.18, 0.99, 1.08, 0.2, 0.26)
        bx(body, 0, 0.12, 1.75, 1.97, 0.34, 1.05, ""), bx(body, 0, -0.34, 1.32, 1.75, 0.28, 0.3, ""), bx("metal_grey", 0, 0.606, 0.4, 1.3, 0.3, 0.02, "")
        tb("metal_black", (0, -0.3, 1.97), (0, -0.3, 2.2), 0.11), tb("metal_brushed", (0, -0.34, 1.12), (0, -0.34, 1.32), 0.045, 10)
        for a in (-1, 1):
            tb("metal_brushed", (a * 0.7, -0.18, 0.94), (a * 0.77, -0.18, 0.94), 0.02, 6), tb("metal_black", (a * 0.75, -0.18, 0.94), (a * 0.78, -0.18, 0.94), 0.1)
        tb("metal_brushed", (0.2, 0.3, 1.7), (0.56, -0.26, 1.7), 0.018, 6), bx("metal_black", 0.56, -0.3, 1.36, 1.72, 0.34, 0.07, ""), bx("screen_on", 0.56, -0.3375, 1.42, 1.68, 0.27, 0.004, "")
        col(0, 0.3, 0, 1.97, 0.5, 0.75), col(0, -0.15, 0.45, 1.0, 1.5, 0.5), col(0, -0.3, 1.3, 2.0, 0.3, 0.4)
    elif kind == "lathe":
        bx(body, -0.75, 0, 0, 0.66, 0.6, 0.58, "bt"), bx(body, 0.78, 0, 0, 0.66, 0.46, 0.55, "bt"), bx("metal_black", 0, 0, 0.66, 0.74, 2.14, 0.68, "")
        bx("metal_brushed", 0.3, 0, 0.74, 0.88, 1.5, 0.3), bx(body, -0.75, 0, 0.74, 1.32, 0.62, 0.52), bx("plastic_black", -0.75, -0.264, 1.02, 1.26, 0.44, 0.012, "")
        for i, c in enumerate(("drywall_red", "drywall_yellow", "int_metal_teal")):
            tb(c, (-0.88 + i * 0.13, -0.265, 1.14), (-0.88 + i * 0.13, -0.29, 1.14), 0.028, 8)
        tb("metal_brushed", (-0.44, 0, 1.08), (-0.28, 0, 1.08), 0.15, 14), tb("metal_white", (-0.28, 0, 1.08), (0.56, 0, 1.08), 0.034, 8)
        bx(body, 0.78, 0, 0.88, 1.2, 0.26, 0.24), tb("metal_brushed", (0.56, 0, 1.08), (0.65, 0, 1.08), 0.045, 8), tb("metal_black", (0.91, 0, 1.08), (0.95, 0, 1.08), 0.09)
        bx("metal_grey", 0.12, -0.05, 0.88, 0.98, 0.3, 0.5, ""), tb("metal_black", (0.12, -0.3, 0.84), (0.12, -0.34, 0.84), 0.09), bx(body, 0.2, 0.33, 0.74, 1.45, 1.7, 0.02)
        col(0, 0, 0, 0.88, 2.14, 0.68), col(-0.75, 0, 0.88, 1.32, 0.62, 0.55), col(0.2, 0.33, 0.88, 1.45, 1.7, 0.05)
    elif kind == "saw":
        bx(body, 0, 0.1, 0, 0.86, 0.58, 0.5), bx("metal_black", 0, -0.153, 0.3, 0.7, 0.36, 0.006, ""), bx("metal_grey", 0, 0, 0.86, 0.95, 0.3, 0.3, "bt"), bx("metal_brushed", 0.06, -0.04, 0.95, 0.99, 0.78, 0.76, "")
        bx(body, -0.33, 0.14, 0.86, 1.72, 0.13, 0.22), tb(body, (0, 0.02, 1.7), (0, 0.26, 1.7), 0.31, 20), tb("metal_black", (0, 0.0, 1.7), (0, 0.02, 1.7), 0.12)
        bx("metal_brushed", 0.27, 0.12, 0.99, 1.6, 0.006, 0.025, "tb"), bx("metal_black", 0.27, 0.1, 1.24, 1.56, 0.07, 0.07, ""), bx("drywall_red", -0.2, -0.155, 0.76, 0.82, 0.06, 0.03, "")
        col(0, 0.05, 0, 0.99, 0.78, 0.76), col(-0.05, 0.14, 0.99, 2.0, 0.66, 0.3)
    elif kind == "drill":
        bx("metal_grey", 0, 0, 0, 0.09, 0.48, 0.7), tb("metal_brushed", (0, 0.2, 0.09), (0, 0.2, 1.4), 0.05, 10), tb("metal_brushed", (0, -0.1, 0.9), (0, -0.1, 0.94), 0.23, 16), bx("metal_grey", 0, 0.1, 0.82, 0.9, 0.12, 0.3, "")
        bx(body, 0, 0.0, 1.38, 1.72, 0.26, 0.6, ""), bx("metal_black", 0, 0.02, 1.72, 1.84, 0.3, 0.74), tb("metal_grey", (0, 0.4, 1.34), (0, 0.4, 1.7), 0.1), tb("metal_brushed", (0, -0.18, 1.1), (0, -0.18, 1.38), 0.028, 8)
        tb("metal_black", (0.13, -0.12, 1.5), (0.2, -0.12, 1.5), 0.045, 10)
        for a in (0.5, 2.6, 4.7):
            tb("metal_brushed", (0.18, -0.12, 1.5), (0.18, -0.12 + 0.2 * math.cos(a), 1.5 + 0.2 * math.sin(a)), 0.012, 6)
        bx("drywall_red", -0.08, -0.306, 1.58, 1.64, 0.05, 0.014, ""), col(0, 0, 0, 1.84, 0.48, 0.7)
    else:
        bx("metal_black", 0, 0, 0, 0.1, 2.2, 1.5), bx("metal_white", 0, 0, 0.1, 1.76, 2.3, 1.6, "bt"), bx(body if body != "metal_white" else "int_metal_teal", 0, 0, 1.76, 2.0, 2.3, 1.6)
        bx("metal_black", -0.35, -0.8025, 0.82, 1.7, 1.3, 0.005, ""), bx("glass_tinted", -0.35, -0.8075, 0.88, 1.64, 1.18, 0.005, ""), tb("metal_brushed", (0.22, -0.85, 1.0), (0.22, -0.85, 1.5), 0.016, 6)
        bx("metal_grey", 0.82, -0.86, 0.95, 1.74, 0.5, 0.12, ""), bx("screen_on", 0.82, -0.9225, 1.4, 1.68, 0.4, 0.005, "")
        for i in range(8):
            bx(("drywall_red", "metal_white", "metal_white", "drywall_yellow")[i % 4], 0.68 + 0.095 * (i % 4), -0.9225, 1.06 + 0.12 * (i // 4), 1.12 + 0.12 * (i // 4), 0.06, 0.008, "")
        bx("metal_grey", 0.35, 0.805, 0.3, 1.66, 1.2, 0.01, ""), bx("metal_black", -0.7, 0.803, 0.4, 0.9, 0.5, 0.006, ""), bx("metal_black", 1.153, 0.2, 0.35, 0.9, 0.006, 0.7, ""), bx("metal_black", -1.153, 0.2, 0.35, 0.9, 0.006, 0.7, "")
        for i, c in enumerate(("int_metal_teal", "drywall_yellow", "drywall_red")):
            tb(c, (1.0, -0.6, 2.0 + 0.09 * i), (1.0, -0.6, 2.085 + 0.09 * i), 0.035, 8)
        R.B.sign(m, f"MILL {k // 5 + 1}", q(-0.2, -0.8035), np.array((-f[1], f[0])), y + 1.88, 0.12, "int_text_white")
        col(0, 0, 0, 2.0, 2.3, 1.6), col(0.82, -0.86, 0.95, 1.74, 0.5, 0.12)
    for a, b, ww, dd in ((0, d / 2 + 0.22, w + 0.5, 0.06), (0, -d / 2 - 0.22, w + 0.5, 0.06), (w / 2 + 0.22, 0, 0.06, d + 0.38), (-w / 2 - 0.22, 0, 0.06, d + 0.38)):
        m.box("drywall_yellow", *q(a, b), y + 0.001, y + 0.004, ww, dd, yaw, "b")


def classroom(R):
    """Tables for two in rows towards the screens."""
    F.classroom(R)
    S.things(R, "screen_tv", "plant_pot", n=1)


def bikes(R):
    """Bicycle room: racks in rows, a repair stand and a pump by the door."""
    a = math.atan2(R.d[1], R.d[0])
    cols = ("bike", "bike_green", "bike_red", "bike_silver", "bike_yellow")
    for p, i, j in S.cells(R, 2.0, 3.3, 0.5):
        if R.put("bike_rack", p, a, pad=0.05):
            for s in (-0.55, 0.15, 0.7):
                if R.rnd.random() < 0.72:
                    R.put(R.rnd.choice(cols), p + right(a) * s, a + R.rnd.uniform(-0.05, 0.05), check=False, solid=True)
    S.things(R, "workbench", "shelf_lab", "trash_bin", "recycling_bin", "whiteboard_wall", n=1)
    R.containers(2, 3)


def soft_blue(R):
    """The curved sofas under the hung stair."""
    m = ("int_fabric_teal", "int_fabric_blue")
    K.curved_sofa(R, (CC[0] + 0.15, CC[1]), 1.95, -70, 75, m)
    K.curved_sofa(R, (CC[0] - 0.3, CC[1] + 0.1), 0.95, 110, 250, m, 0.7, False)
    for a in (-35, 45):
        R.put("table_cafe", CC + 1.05 * np.array((math.cos(math.radians(a)), math.sin(math.radians(a)))), 0.2, pad=-0.1)


def ground(D):
    fl = D.fl
    D.open_floor("corridor", "Main Corridor", floor=CONC, ceil=OPEN, ceil_h=0, wall=DARK, light=strip(3.4, 5.2), furnish=halls)
    core(D)
    # ---- west: bicycles, showers, the rooms of the building staff
    D.room([NW(-9, -5), NW(9.6, -5), NW(9.6, 14.0), (21.0, 27.4), (0, 27.4)], "lobby", "Bicycle Room", "110", door=[(8.6, 27.4), (18.4, 27.4)], w=1.8, floor=CONC, ceil=OPEN, ceil_h=0, wall=WHITE, accent=("int_wall_mustard", "long"),
           light=strip(3.4, 5.2), furnish=bikes, opts=dict(axis=NW.ax))
    z = XZ.cutb(D, 33.0, 0, 7.4)
    D.room([(0, 27.4), (7.4, 27.4), (7.4, z), (0, z)], "office", "Facilities Office", "112", door=(7.4, 31.6), glass=True)
    D.room([(0, z), (7.4, z), (7.4, 38.6), (0, 38.6)], "openoffice", "Fire Command Center", "114", door=(7.4, 36.6), glass=True, furnish=command)
    D.room([(9.6, 29.8), (16.9, 29.8), (16.9, 34.3), (9.6, 34.3)], "restroom", "Showers", "116", door="w.3")
    D.room([(9.6, 34.3), (16.9, 34.3), (16.9, 38.8), (9.6, 38.8)], "restroom", "Showers", "118", door="w.7")
    D.room([(14.2, 42.6), (17.2, 42.6), (17.2, 45.9), (14.2, 45.9)], "restroom", "Shower Room", "108", door="n.4")
    # ---- north-west wing: vehicles along the glass, behind them the kitchen that serves events
    cut = [9.6, NW.cut(D, 19.4, -1, 4), 28.6]
    D.room(NW.quad(9.6, -4, cut[1], 8.8), "makerspace", "Student Vehicle Shop", "120", door=[tuple(NW(18.2, 8.8))], **lab(NW.ax, floor=CONC, furnish=vehicles))
    D.room(NW.quad(cut[1], -4, 28.6, 8.8), "makerspace", "Outreach Workshop", "122", door=[tuple(NW(20.8, 8.8)), tuple(NW(27.4, 8.8))], **lab(NW.ax, floor=CONC, furnish=lambda R: (tables_oak(R), S.things(R, "printer_3d", "shelf_lab", "whiteboard_wall_notes", "workbench", n=2), F.posters(R, 2))))
    D.room(NW.quad(9.6, 11.0, 18.0, 15.2), "kitchen", "Warming Kitchen", "124", door=[tuple(NW(16.8, 15.2))], **back(NW.ax))
    D.room(NW.quad(18.0, 11.0, 23.4, 15.2), "lab", "Lab Stockroom", "126", door=tuple(NW(19.2, 15.2)), **back(NW.ax, opts=dict(small=True)))
    D.room(NW.quad(23.4, 11.0, 28.6, 15.2), "storage", "Lab Coats", "128", door=tuple(NW(24.6, 15.2)), **back(NW.ax))
    # ---- middle: machine shops of the makerspace, dock office, security
    D.room([(16.9, 32.0), (22.6, 32.0), (22.6, 36.4), (16.9, 36.4)], "server", "Tel/Data", "186", door=(20, 32.0))
    D.room([(22.6, 32.0), tuple(NW(10.6, 17.4)), tuple(NW(13.6, 17.4)), (26.8, 34.9), (22.6, 34.9)], "office", "Dock Manager", "130", door=tuple(NW(12.2, 17.4)), glass=True)
    D.room([(22.6, 34.9), (26.8, 34.9), (26.8, 40.2), (24.2, 40.2), (22.6, 38.6)], "office", "Security Office", "132", door=(25.8, 40.2), glass=True)
    D.room([(26.8, 40.2), (26.8, 34.9), tuple(NW(13.6, 17.4)), tuple(NW(24.0, 17.4)), (36.7, 40.2)], "makerspace", "Machine Shop", "134", door=[(28.4, 40.2), (35.4, 40.2)], w=1.4, **lab(floor=CONC, top=2.9, furnish=shop))
    D.room([(36.7, 40.2), tuple(NW(24.0, 17.4)), tuple(NW(31.2, 17.4)), tuple(NE(18.4, 23.5)), tuple(NE(34.2, 23.5)), (46.4, 40.2)], "makerspace", "CNC Shop", "136", door=[(38.2, 40.2), tuple(NE(30.6, 23.5))], w=1.4,
           **lab(floor=CONC, top=2.9, furnish=shop))
    # ---- north: loading hall, and the finishing room between the stair and the corridor
    D.area([tuple(NW(28.7, -4)), (72, -3), tuple(NE(7.8, -3)), tuple(NE(7.8, 23.6)), tuple(NW(31.9, 7.4)), tuple(NW(28.7, 7.4))], "lobby", "Loading Hall", floor=CONC, ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.4, 5.4), furnish=dock)
    D.room([tuple(NW(31.95, 7.4)), tuple(NE(7.8, 23.5)), tuple(NE(11.4, 23.5)), tuple(NW(31.95, 13.0))], "makerspace", "Finishing Room", "138", door=tuple(NE(10.0, 23.5)), **back(NE.ax, floor=CONC, furnish=lambda R: S.things(R, "workbench", "shelf_lab", "fume_hood", n=1)))
    for i, (a, b, t, n) in enumerate(((20.7, 15.4, "storage", "Recycling"), (15.4, 10.2, "storage", "Cylinder Store"), (10.2, 4.4, "lab", "Sample Receiving"))):
        D.room(NE.quad(10.2, a, 15.8, b), t, n, f"14{i * 2}", door=tuple(NE(10.2, (a + b) / 2)), **back(NE.ax, furnish=recycling if i == 0 else cylinders if i == 1 else True, opts=dict(small=True)))
    # ---- north-east: the shops of the robotics groups
    D.room(NE.quad(15.8, 20.7, 24.8, 12.4), "makerspace", "Robot Assembly", "150", door=[tuple(NE(17.4, 20.7)), tuple(NE(23.4, 20.7))], **lab(NE.ax, floor=CONC, top=2.9, furnish=assembly))
    D.room(NE.quad(15.8, 12.4, 24.8, 4.4), "makerspace", "Robotics Machine Shop", "152", door=[tuple(NE(17.4, 4.4)), tuple(NE(23.4, 4.4))], **lab(NE.ax, floor=CONC, top=2.9, furnish=shop))
    D.room(NE.quad(24.8, 20.7, 34.2, 12.4), "makerspace", "Laser Cutter Shop", "154", door=[tuple(NE(34.2, 19.0)), tuple(NE(34.2, 13.8))], **lab(NE.ax, floor=CONC, top=2.9, furnish=shop))
    D.room(NE.quad(24.8, 12.4, 34.2, 4.4), "makerspace", "Robotics 3D Printing", "156", door=[tuple(NE(34.2, 11.0)), tuple(NE(26.2, 4.4))], **lab(NE.ax, floor=CONC, top=2.9, furnish=printing))
    D.area(NE.quad(7.8, 4.4, 34.2, -3), "lobby", "East Gallery", floor=CONC, ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.4, 5.4), furnish=lambda R: (S.window_bar(R), halls(R)))
    # ---- between the corridor and the bay
    rooms = []
    for a, b, t, n, k in ((30.6, 34.4, "lab", "Wet Lab", "160"), (34.4, 40.6, "lab", "Enclosed Experiments", "162"), (40.6, 46.9, "lab", "Enclosed Experiments", "164"), (50.3, 56.5, "lab", "Dry Lab and Electronics", "166")):
        rooms.append(D.room([(a, 43.0), (b, 43.0), (b, 49.3), (a, 49.3)], t, n, k, door=[(a + 1.0, 43.0)], **lab(top=2.9, opts=dict(small=k == "160"))))
    bay = D.room(BAY, "makerspace", "Robotics High Bay", "170", glass=True, floor=CONC, wall=DARK, shaft=True, light=False, loot=0.5, furnish=bay_floor, opts=dict(glass_top=3.4, no_ducts=True))
    for s in rooms:
        fl.glass(bay, s)
    fl.door(bay, rooms[1], (35.6, 49.3))                       # between two columns of the bay
    fl.door(bay, rooms[3], (53.0, 49.3))
    for x in (29.1, 48.6, 65.5):
        fl.door(bay, None, np.array((x, 49.3)), w=2.0)
    fl.door(bay, None, np.array((27.6, 55.4)), w=2.0)
    D.area([(62.8, 41.2), (76, 41.2), (76, 49.3), (56.5, 49.3), (56.5, 48.7), (62.8, 48.7)], "lobby", "Safety Lobby", floor=CONC, ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=ppe)
    # ---- lobby towards Columbus Avenue
    D.area([(22.9, 43.5), (27.6, 43.5), (27.6, 58.6), (22.3, 58.6), (22.3, 46.0), (22.9, 46)], "lobby", "Columbus Avenue Lobby", floor=TERR, ceil=OPEN, ceil_h=0, wall=PANEL, light=strip(3.4, 5.2), furnish=columbus)
    D.area([(CREST[0][0], CREST[0][1]), (27.5, 44.8), (27.5, 58.6), (22.9, 58.6)], "lobby", "Columbus Avenue Lobby", floor=TERR, shaft=True, wall=PANEL, light=False, furnish=False)
    D.room([(21.6, 58.6), (27.6, 58.6), (27.6, 66), (21.6, 66)], "vestibule", "Columbus Avenue Entrance", door=[(23.98, 58.6), (26.0, 58.6)], w=1.7, glass=True, floor=TERR, ceil=WHITE, ceil_h=0, wall=PANEL, light=False, furnish=False, shaft=True, opts=dict(glass_top=3.9))
    # ---- south-west: robotics dry lab with two hoteling offices
    dry = D.room([(-2, 55.4), (21.6, 55.4), (21.6, 67), (-2, 67)], "makerspace", "Robotics Dry Research Lab", "172", door=[(20.2, 55.4), (12.0, 55.4)], **lab(top=2.9, floor="int_floor_grey", furnish=dry_lab))
    z = XZ.cutb(D, 59.0, -2, 5)
    for i, (a, b) in enumerate(((55.4, z), (z, 62.4))):
        s = D.room([(-2, a), (4.9, a), (4.9, b), (-2, b)], "office", "Hoteling Office", "172" + "AB"[i], door=(4.9, a + 1.0), **small())
        fl.glass(dry, s)
    D.entries(depth=0)
    D.inlay([(4.6, 39.4), (16.6, 39.4), (16.6, 42.0), (4.6, 42.0)], TERR)


def ppe(R):
    """Where one puts on boots and glasses before one goes into the bay: lockers, benches, shelves with helmets, a boat on its trolley."""
    boat(R, (70.4, 45.0), math.radians(8))
    if K.table(R, (65.0, 46.6), math.pi / 2, 2.2, 0.8, 0.92, "wood_oak", "metal_black"):
        m, y = R.mesh, R.y + 0.92
        for i, c in enumerate(("drywall_yellow", "metal_white", "int_metal_orange", "drywall_yellow", "metal_white")):      # helmets
            K.turned(R.B, R.key, (64.9 + 0.2 * (i % 2), 45.75 + 0.4 * i), y, [(0.15, 0.0), (0.15, 0.015), (0.115, 0.02), (0.11, 0.08), (0.07, 0.125), (0.0, 0.14)], c, 12)
    S.lockers(R, 1, 14)
    S.things(R, "shelf_lab", "whiteboard_wall_notes", "sink_counter", "extinguisher", "trash_bin", n=1)
    for z in (44.6, 47.6):
        R.put("bench_campus_wood", (67.6, z), 0.0)


def command(R):
    e = max(R.walls(2.0), key=lambda e: e.L if e.kind == "wall" and not e.door else 0)
    for a, b in e.free(0, 1.9, 0.2):
        R.line(e, "server_rack", a, min(b, a + 2.6), 0.62)
    S.pcs(R, chair=("chair_task",))
    S.things(R, "screen_tv", "whiteboard_wall", "cabinet_file", "extinguisher", "trash_bin", n=1)


def crate(R, p, yaw, w=1.2, d=0.8, h=0.8, y0=0.0, check=True):
    """Transport box of plywood on a pallet."""
    p = np.asarray(p, float)
    if check and not R.put_box(p, w + 0.04, d + 0.04, yaw, h + 0.12, 0.03):
        return False
    m, y, r, f = R.mesh, R.y + y0, right(yaw), fwd(yaw)
    for b in (-d / 2 + 0.06, 0.0, d / 2 - 0.06):
        m.box("wood_ply", *(p + f * b), y, y + 0.1, w, 0.1, yaw, "b")
    m.box("wood_ply", *p, y + 0.1, y + h + 0.12, w - 0.04, d - 0.04, yaw, "")
    for sg in (-1, 1):
        q = p + f * sg * (d / 2 - 0.01)
        for k in (0.14, h + 0.02):
            m.box("wood_oak", *q, y + k, y + k + 0.09, w, 0.022, yaw, "")
        for a in (-w / 2 + 0.05, w / 2 - 0.05):
            m.box("wood_oak", *(q + r * a), y + 0.23, y + h + 0.02, 0.09, 0.022, yaw, "tb")
    R.B.col.box(*p, y, y + h + 0.12, w, d, yaw, TAG["wood"])
    return True


def crates(R, n=2):
    """Transport boxes along the walls."""
    spots = [x for x in R.spots(1.35, 0, 1.2, 0.15, None, True) if x[0].kind != "open"]
    R.rnd.shuffle(spots)
    for e, a, b in spots:
        if n <= 0:
            break
        w, d, h = R.rnd.choice(((1.2, 0.8, 0.75), (0.95, 0.8, 0.95), (1.2, 1.0, 1.05)))
        n -= crate(R, e.at(R.rnd.uniform(a + w / 2, b - w / 2), d / 2 + 0.1), e.yaw + R.rnd.uniform(-0.06, 0.06), w, d, h)


def vehicles(R):
    """A student-built electric racer on stands, tyres, engine benches."""
    racer(R, NW(14.0, 3.6), math.atan2(NW.u[0], -NW.u[1]))
    S.things(R, "workbench", "shelf_lab", "cabinet_file", "printer_3d", n=2)
    crates(R, 2)
    S.things(R, "whiteboard_wall_notes", "extinguisher", "trash_bin", n=1)
    for p in (NW(17.6, 2.0), NW(17.6, 5.4)):
        machine(R, p, 0.4, 3)
    for i in range(3):
        p = NW(10.6 + i * 0.75, 7.6)
        if R.put_box(p, 0.62, 0.62, 0, 0.9):
            for k in range(4):
                R.mesh.cylinder("rubber_black", p[0], p[1], R.y + k * 0.22, R.y + k * 0.22 + 0.2, 0.29, 14)
                R.mesh.disc("rubber_black", p[0], R.y + k * 0.22 + 0.2, p[1], 0.29, 14, True)
            R.B.col.box(p[0], p[1], R.y, R.y + 0.86, 0.52, 0.52, 0, TAG["rubber"] if "rubber" in TAG else 0)


def wheel(m, c, n, r, w, y, mat="rubber_black", hub="metal_brushed"):
    a, b = np.asarray(c) - np.asarray(n) * w / 2, np.asarray(c) + np.asarray(n) * w / 2
    m.tube(mat, (a[0], y, a[1]), (b[0], y, b[1]), r, 16, True)
    a, b = np.asarray(c) - np.asarray(n) * (w / 2 + 0.008), np.asarray(c) + np.asarray(n) * (w / 2 + 0.008)
    m.tube(hub, (a[0], y, a[1]), (b[0], y, b[1]), r * 0.55, 10, True)


def racer(R, p, yaw):
    """Open single-seater, 3 m long."""
    if not R.put_box(p, 1.6, 3.2, yaw, 1.15, 0.2):
        return
    B, m, y, r, f = R.B, R.mesh, R.y, right(yaw), fwd(yaw)
    p = np.asarray(p, float)
    q = lambda a, b: p + r * a + f * b
    hull = lambda P: Polygon([q(a, b) for a, b in P] + [q(-a, b) for a, b in P[::-1]])
    K.prism(B, R.key, hull(((0.24, -1.3), (0.33, -0.9), (0.34, 0.1), (0.26, 0.6), (0.13, 1.35), (0.08, 1.52))), y + 0.13, y + 0.42, "drywall_red", "drywall_red", "metal_black", collide=False)
    K.prism(B, R.key, hull(((0.2, -1.25), (0.27, -0.85), (0.27, -0.5))), y + 0.42, y + 0.72, "drywall_red", "drywall_red", None, collide=False)
    K.prism(B, R.key, hull(((0.3, 0.12), (0.26, 0.5), (0.2, 0.8))), y + 0.42, y + 0.55, "drywall_red", "drywall_red", None, collide=False)
    m.box("metal_white", *q(0, 1.0), y + 0.42, y + 0.424, 0.12, 0.9, yaw, "b")
    for s in (-1, 1):
        K.prism(B, R.key, Polygon([q(s * a, b) for a, b in ((0.34, -0.75), (0.62, -0.7), (0.62, 0.05), (0.34, 0.3))]), y + 0.13, y + 0.38, "metal_black", "drywall_red", None, collide=False)
        for b, w in ((-1.0, 0.24), (0.95, 0.19)):
            wheel(m, q(s * 0.68, b), r, 0.265, w, y + 0.265)
            for z in (0.2, 0.34):
                u, v = q(s * 0.2, b), q(s * 0.6, b)
                m.tube("metal_brushed", (u[0], y + z, u[1]), (v[0], y + z, v[1]), 0.012, 5)
        m.box("metal_black", *q(s * 0.56, -1.45), y + 0.62, y + 1.02, 0.02, 0.42, yaw, "")
        m.box("metal_black", *q(s * 0.7, 1.5), y + 0.06, y + 0.26, 0.02, 0.36, yaw, "")
        u, v = q(s * 0.2, -0.52), q(s * 0.13, -0.52)
        m.tube("metal_white", (u[0], y + 0.6, u[1]), (v[0], y + 1.1, v[1]), 0.02, 6)
    m.box("metal_black", *q(0, -1.45), y + 0.93, y + 0.97, 1.1, 0.34, yaw, "")
    m.box("drywall_yellow", *q(0, 1.5), y + 0.1, y + 0.135, 1.38, 0.3, yaw, "")
    a, b = q(-0.13, -0.52), q(0.13, -0.52)
    m.tube("metal_white", (a[0], y + 1.1, a[1]), (b[0], y + 1.1, b[1]), 0.02, 6)
    m.box("plastic_black", *q(0, -0.42), y + 0.42, y + 0.86, 0.36, 0.1, yaw, "b")
    a, b = q(0, 0.02), q(0, 0.0)
    m.tube("plastic_black", (a[0], y + 0.6, a[1]), (b[0], y + 0.612, b[1]), 0.125, 14, True)
    for sg in (-1, 1):
        B.sign(m, "7", q(sg * 0.6225, -0.32), np.array((r[1], -r[0])) * sg, y + 0.26, 0.18, "int_text_white")
    B.col.box(*p, y, y + 0.7, 1.2, 2.9, yaw, TAG["metal"])


def dock(R):
    """Loading hall: a raised dock with steps, a van at its edge, pallets and containers for waste."""
    B, y, m = R.B, R.y, R.mesh
    g = Polygon([NE(3.4, 19.4), NE(3.4, 7.4), NE(6.6, 7.4), NE(6.6, 19.4)])
    K.prism(B, R.key, g, y, y + 0.95, "concrete_smooth", CONC, tag=TAG.get("concrete", 0))
    R.take_poly(g, 0.95)
    m.box("drywall_yellow", *NE(3.39, 13.4), y + 0.87, y + 0.95, 12.0, 0.03, math.atan2(NE.v[1], NE.v[0]), "")
    for t0, sg in ((19.4, 1), (7.4, -1)):
        ramp_steps(B, R, t0, sg)
    for t, o, k in ((9.0, 5.7, 0), (10.6, 5.5, 1), (14.8, 5.6, 2), (16.2, 5.7, 1), (17.6, 5.2, 3)):
        if k == 3:
            B.prop("carton_stack_a", *NE(o, t), 0.7, y + 0.95, R.key)
            B.col.box(*NE(o, t), y + 0.95, y + 1.84, 0.47, 0.43, 0.7, TAG["fabric"])
        else:
            crate(R, NE(o, t), -0.16 + 0.1 * k, *((1.2, 0.8, 0.75), (0.95, 0.8, 0.95), (1.2, 1.0, 1.05))[k], y0=0.95, check=False)
    R.put("van", NE(0.5, 14.2), math.atan2(NE.v[0], -NE.v[1]), pad=0.1)
    R.put("dumpster", NE(-0.9, 8.6), math.atan2(NE.v[0], -NE.v[1]), pad=0.1)
    for p in (NW(30.6, 1.5), NW(31.6, 4.6), NW(30.0, 5.2)):
        crate(R, p, 0.4, 1.2, 1.0, 1.0)
    crates(R, 3)
    S.things(R, "dumpster", "shelf_lab", "recycling_bin", "barrier_steel", "cone", n=2)
    S.things(R, "workbench", "extinguisher", "whiteboard_wall", n=1)
    R.containers(1, 2)


def ramp_steps(B, R, t0, sg):
    y = R.y
    for i in range(5):
        a, b = t0 + sg * (0.32 * i), t0 + sg * (0.32 * (i + 1))
        g = NE.quad(4.1, a, 5.7, b)
        K.prism(B, R.key, g, y, y + 0.95 * (5 - i) / 6, "concrete_smooth", CONC, collide=False)
    p, q = NE(4.9, t0 + sg * 1.6), NE(4.9, t0)
    d = (q - p) / np.hypot(*(q - p))
    B.col.steps((p[0], y, p[1]), d, 0.8, 0.95 / 6, 0.32, 6, TAG.get("concrete", 0), 0.03)
    R.take_poly(NE.quad(4.1, t0, 5.7, t0 + sg * 1.6), 0.8)
    R.clear(NE(4.9, t0 + sg * 2.3), 1.6, 1.3, math.atan2(NE.v[0], -NE.v[1]))


def recycling(R):
    R.on_wall("dumpster", n=2)
    S.things(R, "recycling_bin", "trash_bin", n=3)
    F.cartons(R, 3)


def cylinders(R):
    """Gas bottles in racks along the walls."""
    m, y = R.mesh, R.y
    k = 0
    for e in R.walls(1.4):
        for a, b in e.free(0, 1.7, 0.2):
            for s in np.arange(a + 0.2, b - 0.1, 0.3):
                p = e.at(s, 0.2)
                if k < 34 and R.put_box(p, 0.27, 0.27, e.yaw, 1.55):
                    m.cylinder(("int_metal_teal", "drywall_grey", "int_metal_orange", "metal_white")[k // 5 % 4], p[0], p[1], y, y + 1.38, 0.11, 10)
                    m.cylinder("metal_brushed", p[0], p[1], y + 1.38, y + 1.52, 0.05, 8)
                    m.disc("metal_brushed", p[0], y + 1.38, p[1], 0.11, 10, True)
                    B = R.B
                    B.col.box(p[0], p[1], y, y + 1.5, 0.22, 0.22, e.yaw, TAG["metal"])
                    k += 1
    S.things(R, "extinguisher", "whiteboard_wall", n=1)


def robot_arm(R, p, yaw, s=1.0, mat="int_metal_orange", pose=(35, -70, 20), foot=0.35):
    """Industrial arm on a pedestal: turntable, two links and a gripper. pose: angles of shoulder, elbow and wrist in degrees."""
    m, y, f, r = R.mesh, R.y, fwd(yaw), right(yaw)
    p = np.asarray(p, float)
    m.box("metal_black", p[0], p[1], y, y + foot, 0.7 * s, 0.7 * s, yaw, "b")
    K.turned(R.B, R.key, tuple(p), y + foot, [(0.3 * s, 0), (0.3 * s, 0.12 * s), (0.22 * s, 0.2 * s), (0.22 * s, 0.42 * s), (0.0, 0.42 * s)], mat, 14)
    R.B.col.box(p[0], p[1], y, y + foot + 0.42 * s, 0.6 * s, 0.6 * s, yaw, TAG["metal"])
    q, h, a = p.copy(), y + foot + 0.5 * s, 90.0
    side = 1
    for L, t, ang in ((1.0 * s, 0.2 * s, pose[0]), (0.85 * s, 0.15 * s, pose[1]), (0.28 * s, 0.1 * s, pose[2])):
        a += ang
        d = np.array((f[0] * math.cos(math.radians(a)), math.sin(math.radians(a)), f[1] * math.cos(math.radians(a))))
        e = q + (d[0] * L, d[2] * L)
        m.beam(mat, (q[0], h, q[1]), (e[0], h + d[1] * L, e[1]), t * 0.8, t)
        u, v = q - r * t * 0.75, q + r * t * 0.75
        m.tube("metal_black", (u[0], h, u[1]), (v[0], h, v[1]), t * 0.72, 12, True)
        q, h = e, h + d[1] * L
    for sg in (-1, 1):
        u = q + r * sg * 0.05 * s
        m.beam("metal_brushed", (u[0], h, u[1]), (u[0] + d[0] * 0.16 * s, h + d[1] * 0.16 * s, u[1] + d[2] * 0.16 * s), 0.02, 0.04)


def drone(m, p, y, yaw=0.3, s=0.34, mat="metal_white"):
    r, f = right(yaw), fwd(yaw)
    m.box("plastic_black", p[0], p[1], y - 0.05, y + 0.05, 0.2 * s / 0.34, 0.2 * s / 0.34, yaw, "")
    m.box(mat, p[0], p[1], y + 0.05, y + 0.09, 0.14 * s / 0.34, 0.14 * s / 0.34, yaw, "b")
    for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        q = np.asarray(p) + r * a * s * 0.72 + f * b * s * 0.72
        m.beam("metal_black", (p[0], y, p[1]), (q[0], y, q[1]), 0.022, 0.02)
        m.cylinder("plastic_black", q[0], q[1], y - 0.03, y + 0.05, 0.022, 8)
        m.disc("metal_grey", q[0], y + 0.052, q[1], s * 0.42, 12, True)
        m.disc("metal_grey", q[0], y + 0.05, q[1], s * 0.42, 12, False)


def rover(R, p, yaw):
    """Six-wheeled rover with a mast."""
    if not R.put_box(p, 1.5, 1.9, yaw, 1.5, 0.15):
        return
    m, y, r, f = R.mesh, R.y, right(yaw), fwd(yaw)
    q = lambda a, b: np.asarray(p) + r * a + f * b
    m.box("metal_white", *q(0, 0), y + 0.48, y + 0.74, 0.9, 1.3, yaw, "")
    m.box("int_metal_orange", *q(0, 0), y + 0.74, y + 0.78, 0.7, 1.0, yaw, "b")
    for s in (-1, 1):
        for b in (-0.68, 0.0, 0.68):
            wheel(m, q(s * 0.62, b), r, 0.23, 0.22, y + 0.23)
            u, v = q(s * 0.62, b), q(s * 0.44, b * 0.6)
            m.tube("metal_black", (u[0], y + 0.24, u[1]), (v[0], y + 0.6, v[1]), 0.03, 6)
    t = q(0.25, 0.45)
    m.tube("metal_brushed", (t[0], y + 0.78, t[1]), (t[0], y + 1.4, t[1]), 0.03, 8)
    m.box("metal_black", *t, y + 1.4, y + 1.52, 0.3, 0.14, yaw, "")
    R.B.col.box(*np.asarray(p), y, y + 0.78, 1.45, 1.8, yaw, TAG["metal"])


def walker(R, p, yaw, mat="drywall_yellow"):
    """Four-legged robot."""
    if not R.put_box(p, 0.7, 1.1, yaw, 0.8):
        return
    m, y, r, f = R.mesh, R.y, right(yaw), fwd(yaw)
    q = lambda a, b: np.asarray(p) + r * a + f * b
    m.box(mat, *q(0, 0), y + 0.48, y + 0.68, 0.28, 0.9, yaw, "")
    m.box("plastic_black", *q(0, 0.5), y + 0.5, y + 0.66, 0.24, 0.12, yaw, "")
    for a in (-1, 1):
        for b in (-0.36, 0.36):
            u, v, w = q(a * 0.19, b), q(a * 0.21, b - 0.16), q(a * 0.21, b)
            m.beam(mat, (u[0], y + 0.56, u[1]), (v[0], y + 0.28, v[1]), 0.07, 0.09)
            m.beam("plastic_black", (v[0], y + 0.28, v[1]), (w[0], y + 0.02, w[1]), 0.045, 0.05)
    R.B.col.box(*np.asarray(p), y, y + 0.68, 0.45, 0.95, yaw, TAG["metal"])


def torpedo(R, p, yaw, L=2.2, mat="drywall_yellow"):
    """Underwater vehicle on a cart."""
    if not R.put_box(p, 0.75, L + 0.2, yaw, 1.15, 0.1):
        return
    m, y, r, f = R.mesh, R.y, right(yaw), fwd(yaw)
    p = np.asarray(p, float)
    q = lambda a, b: p + r * a + f * b
    for t, r0, mt in ((-0.5, 0.0, mat),):
        a, b = q(0, -L / 2 + 0.2), q(0, L / 2 - 0.2)
        m.tube(mt, (a[0], y + 0.92, a[1]), (b[0], y + 0.92, b[1]), 0.17, 16, True)
        c, d = q(0, L / 2 - 0.2), q(0, L / 2)
        m.tube("metal_black", (c[0], y + 0.92, c[1]), (d[0], y + 0.92, d[1]), 0.13, 14, True)
        c, d = q(0, -L / 2 + 0.2), q(0, -L / 2)
        m.tube("metal_black", (c[0], y + 0.92, c[1]), (d[0], y + 0.92, d[1]), 0.07, 10, True)
    for w, h in ((0.52, 0.02), (0.02, 0.52)):
        m.box("int_metal_orange", *q(0, -L / 2 + 0.3), y + 0.92 - h / 2, y + 0.92 + h / 2, w, 0.16, yaw, "")
    for b in (-L * 0.28, L * 0.28):
        m.box("metal_brushed", *q(0, b), y + 0.5, y + 0.76, 0.42, 0.06, yaw, "")
    m.box("drywall_red", *p, y + 0.42, y + 0.5, 0.6, L * 0.8, yaw, "")
    for a in (-0.24, 0.24):
        for b in (-L * 0.33, L * 0.33):
            u = q(a, b)
            m.tube("metal_black", (u[0], y + 0.1, u[1]), (u[0], y + 0.44, u[1]), 0.02, 6)
            wheel(m, u, r, 0.07, 0.04, y + 0.07)
    R.B.col.box(p[0], p[1], y, y + 1.08, 0.6, L, yaw, TAG["metal"])


def bay_floor(R):
    """What stands on the floor of the high bay."""
    B, m, y = R.B, R.mesh, R.y
    # flying cage of black netting
    x0, z0, x1, z1, h = CAGE
    for x in (x0, (x0 + x1) / 2, x1):
        for z in (z0, z1):
            R.put_box((x, z), 0.14, 0.14, 0, h)
    for a, b in (((x0, z0), (x0, z1 - 2.0)), ((x0, z1), (x1, z1)), ((x1, z1), (x1, z0)), ((x1, z0), (x0, z0))):
        c, L = (np.array(a) + b) / 2, math.dist(a, b)
        R.put_box(c, L, 0.12, math.atan2(b[1] - a[1], b[0] - a[0]), h)
    K.prism(B, R.key, rect(x0 + 0.15, z0 + 0.15, x1 - 0.15, z1 - 0.15), y + 0.002, y + 0.014, "rubber_black", "int_carpet_charcoal", collide=False)
    for i, (x, z) in enumerate(((x0 + 1.6, z0 + 1.6), (x0 + 4.6, z0 + 2.4), (x0 + 2.8, z0 + 4.6))):
        m.disc("drywall_yellow", x, y + 0.017, z, 0.5, 20, True, 0.42)
        drone(m, (x, z), y + (0.1 if i else 2.3), 0.5 * i, 0.3 + 0.06 * i)
    # arms behind a fence, rover, walkers, vehicles for water
    for x, mat, pose in ((40.2, "int_metal_orange", (-38, -80, -20)), (44.6, "drywall_yellow", (-20, -95, 10))):
        if R.put_box((x, 53.2), 1.0, 1.0, 0, 2.2, 0.5):
            robot_arm(R, (x, 53.2), math.radians(180 if x < 42 else 200), 1.25, mat, pose)
    for a, b in (((38.4, 51.4), (46.4, 51.4)), ((38.4, 51.4), (38.4, 55.4)), ((46.4, 51.4), (46.4, 55.4))):
        for t in np.arange(0, 1, 0.5):
            u, v = np.array(a) + (np.array(b) - a) * t, np.array(a) + (np.array(b) - a) * (t + 0.48)
            fence(R, u, v)
    m.box("drywall_yellow", 42.4, 55.4, y + 0.001, y + 0.005, 8.0, 0.1, 0, "b")
    rover(R, (52.0, 54.0), math.radians(-60))
    walker(R, (49.2, 52.4), math.radians(140))
    walker(R, (50.2, 57.2), math.radians(20), "drywall_grey")
    torpedo(R, (35.2, 56.2), math.radians(75))
    torpedo(R, (35.6, 53.9), math.radians(88), 1.7, "int_metal_orange")
    boat(R, (32.2, 60.9), math.radians(84))
    # work benches with oak tops in the middle, carts, racks along the walls
    for x, z in ((31.2, 52.2), (31.2, 54.6), (40.4, 58.4), (43.6, 58.4), (47.6, 60.6), (51.0, 60.6), (54.4, 60.6)):
        if K.table(R, (x, z), 0, 2.4, 1.0, 0.92, "wood_oak", "metal_black"):
            for s in (-0.7, 0.5):
                R.put("stool_lab", (x + s, z + 0.85), 0.3, pad=-0.03)
    for x, z, a in ((36.6, 60.8, 0), (57.0, 61.6, 90), (39.0, 61.8, 0)):
        cart(R, (x, z), math.radians(a))
    S.things(R, "workbench", "shelf_lab", "cabinet_file", n=4)
    S.things(R, "printer_3d", "whiteboard_wall_notes", "server_rack", "extinguisher", "trash_bin", n=2)
    crates(R, 4)
    # lane for tests
    for z in (56.35,):
        m.box("road_marking_white", 53.5, z, y + 0.001, y + 0.004, 7.0, 0.06, 0, "b")


CAGE = (58.6, 51.4, 66.2, 58.0, 5.6)


def fence(R, a, b, h=1.9):
    """Panel of a machine guard: yellow posts, black mesh."""
    m, y = R.mesh, R.y
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = math.dist(a, b)
    yaw = math.atan2(b[1] - a[1], b[0] - a[0])
    c = (a + b) / 2
    if not R.put_box(c, L, 0.08, yaw, h):
        return
    for p in (a, b):
        m.box("bld_crane_yellow", p[0], p[1], y, y + h, 0.06, 0.06, yaw, "b")
    for k in (0.12, h - 0.05):
        m.box("bld_crane_yellow", c[0], c[1], y + k, y + k + 0.04, L, 0.03, yaw, "lr")
    net(m, a, b, y + 0.16, y + h - 0.05, 0.2, 0.008)
    R.B.col.box(c[0], c[1], y, y + h, L, 0.06, yaw, TAG["metal"])


def net(m, a, b, y0, y1, cell=0.3, w=0.012, mat="prop_net_dark"):
    """Netting between two posts: flat strips, seen from both sides."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = math.dist(a, b)
    d = (b - a) / L
    for s in np.linspace(0, L, max(2, round(L / cell)) + 1)[1:-1]:
        p, q = a + d * (s - w / 2), a + d * (s + w / 2)
        m.vrect(mat, p, q, y0, y1)
    for h in np.linspace(y0, y1, max(2, round((y1 - y0) / cell)) + 1):
        m.vrect(mat, a, b, h - w / 2, h + w / 2)


def boat(R, p, yaw, L=3.4):
    """Slim unmanned boat on a trolley."""
    if not R.put_box(p, 0.9, L, yaw, 1.2, 0.1):
        return
    m, y, r, f = R.mesh, R.y, right(yaw), fwd(yaw)
    p = np.asarray(p, float)
    q = lambda a, b: p + r * a + f * b
    g = Polygon([q(0, L / 2), q(0.24, L * 0.3), q(0.32, 0), q(0.28, -L / 2), q(-0.28, -L / 2), q(-0.32, 0), q(-0.24, L * 0.3)])
    K.prism(R.B, R.key, g, y + 0.66, y + 0.94, "drywall_red", "metal_white", "drywall_red", collide=False)
    m.box("metal_black", *q(0, -0.3), y + 0.94, y + 1.06, 0.3, 0.8, yaw, "b")
    t = q(0, 0.3)
    m.tube("metal_brushed", (t[0], y + 0.94, t[1]), (t[0], y + 1.6, t[1]), 0.02, 6)
    for b in (-0.9, 0.9):
        m.box("metal_brushed", *q(0, b), y + 0.5, y + 0.66, 0.6, 0.06, yaw, "")
        for a in (-0.3, 0.3):
            u = q(a, b)
            m.tube("metal_brushed", (u[0], y + 0.16, u[1]), (u[0], y + 0.52, u[1]), 0.02, 6)
            wheel(m, u, r, 0.16, 0.06, y + 0.16)
    m.box("metal_brushed", *p, y + 0.44, y + 0.5, 0.08, 2.0, yaw, "")
    R.B.col.box(p[0], p[1], y, y + 0.95, 0.62, L * 0.9, yaw, TAG["metal"])


def cart(R, p, yaw):
    """Red tool cart."""
    if not R.put_box(p, 0.85, 0.5, yaw, 1.0, 0.05):
        return
    m, y = R.mesh, R.y
    m.box("drywall_red", p[0], p[1], y + 0.12, y + 0.92, 0.75, 0.42, yaw, "")
    f = fwd(yaw)
    for i in range(4):
        q = np.asarray(p) - f * 0.214
        m.box("metal_brushed", q[0], q[1], y + 0.24 + i * 0.17, y + 0.265 + i * 0.17, 0.6, 0.012, yaw, "")
    m.box("rubber_black", p[0], p[1], y, y + 0.12, 0.6, 0.3, yaw, "b")
    R.B.col.box(p[0], p[1], y, y + 0.92, 0.75, 0.42, yaw, TAG["metal"])


def dry_lab(R):
    S.pcs(R.sub(rect(13.0, 56.2, 21.0, 63.6)))
    for x, z in ((7.2, 58.4), (10.2, 61.4)):
        if R.put_box((x, z), 1.0, 1.0, 0, 1.8, 0.3):
            robot_arm(R, (x, z), math.radians(120), 0.85, "metal_white", (-40, -70, -30))
    walker(R, (7.6, 61.6), 0.7)
    rover(R, (10.8, 58.0), 1.2)
    S.things(R, "workbench", "shelf_lab", "whiteboard_wall_notes", "printer_3d", "cabinet_file", n=2)
    S.things(R, "trash_bin", "extinguisher", "screen_tv", n=1)


def assembly(R):
    for t in (18.2, 15.0):
        if R.put_box(NE(20.2, t), 1.0, 1.0, 0, 1.8, 0.3):
            robot_arm(R, NE(20.2, t), math.radians(200), 0.9, "drywall_yellow" if t > 16 else "metal_white", (-30, -85, 0))
    walker(R, NE(18.0, 14.2), 0.4)
    tables_oak(R)
    S.things(R, "workbench", "shelf_lab", "cabinet_file", "whiteboard_wall_notes", n=2)
    crates(R, 2)
    S.things(R, "trash_bin", "extinguisher", "server_rack", n=1)


def printing(R):
    for e in sorted(R.walls(2.0), key=lambda e: -e.L)[:3]:
        for a, b in e.free(0, 1.4, 0.3):
            R.line(e, "printer_3d", a, min(b, a + 5.2), 0.95)
    tables_oak(R)
    S.things(R, "desk_computer", "shelf_lab", "whiteboard_wall_notes", "trash_bin", n=1)


def columbus(R):
    """Lobby towards the avenue: a bench under the stair, a screen that tells what is going on."""
    R.put("kiosk_info", (27.15, 46.4), math.radians(-90))
    R.put("plant_pot", (22.95, 57.6), 0.4)
    R.put("bench_campus_wood", (27.1, 50.6), math.radians(-90))
    R.put("bench_campus_wood", (27.1, 53.0), math.radians(-90))
    R.put("trash_bin", (27.2, 48.6), math.radians(-90))


# ================================================================ level 2: the floor that the footbridge arrives on

def bridge(D):
    fl = D.fl
    D.open_floor("lobby", "EXP Forum", floor=TERR, ceil=OPEN, ceil_h=0, wall=DARK, light=strip(3.3, 5.4), furnish=halls, opts=dict(no_ducts=True))
    core(D)
    oval(D, TERR)
    # ---- working rooms along the west and north-west fronts
    a = [-9] + [NW.cut(D, x, -1, 4) for x in (3.4, 6.5)] + [9.5]
    for i in range(3):
        D.room(NW.quad(a[i], -5, a[i + 1], 4.6) if i else Polygon([NW(-9, -5), NW(a[1], -5), NW(a[1], 4.6), (6.6, 23.6), (0, 23.6)]), "conference", "Working Room", "209" + "GFE"[i], door=tuple(NW(a[i + 1] - 0.9, 4.6)) if i else (7.6, 23.0), **small(NW.ax))
    z = [23.6] + [XZ.cutb(D, v, 0, 7.4) for v in (27.2, 30.8, 34.4)] + [38.0]
    for i in range(4):
        D.room([(0, z[i]), (7.4, z[i]), (7.4, z[i + 1]), (0, z[i + 1])], "study" if i % 2 else "conference", "Working Room", "209" + "JKLM"[i], door=(7.4, z[i] + 0.9), **small())
    D.area([(0, 38.0), (9.4, 38.0), (9.4, 45.2), (0, 45.2)], "commons", "West Gathering", floor=CONC, ceil=OPEN, ceil_h=0, wall=WHITE, light=dict(kind="globe", step=2.7, k=3.6), furnish=rug_lounge)
    # ---- makerspace
    white = [tuple(NW(9.5, 14.4)), (23.3, 36.3), (24.2, 36.3), (25.0, 35.3), (26.3, 34.2), (28.1, 33.1), (30.0, 32.2), (31.9, 31.35)]
    mk = D.room([tuple(NW(9.5, -5)), tuple(NW(28.6, -5)), tuple(NW(28.6, 21.6)), tuple(NW(18.6, 21.6)), *white[::-1]], "makerspace", "Makerspace", "209", door=[tuple(NW(9.5, 6.2)), tuple(NW(20.4, 21.6)), tuple(NW(27.4, 21.6))], w=1.6,
                **lab(NW.ax, floor=CONC, top=3.6, furnish=makerspace, wall=WHITE, ceil_h=0))
    ls = D.room([tuple(NW(28.6, -6)), (44.6, -1), tuple(NE(4.4, 20.9)), tuple(NE(4.4, 24.2)), tuple(NW(31.9, 7.5)), tuple(NW(28.6, 7.5))], "makerspace", "Laser Cutting", "209D", door=[tuple(NW(28.6, 5.6)), tuple(NE(4.4, 22.6))], **lab(NW.ax, floor=CONC, furnish=shop))
    fl.glass(mk, ls)
    st = D.room([tuple(NW(31.95, 7.5)), tuple(NE(4.4, 23.4)), tuple(NE(11.4, 23.4)), tuple(NW(31.95, 13.0))], "makerspace", "Material Library", "209C1", door=tuple(NE(9.8, 23.4)), **lab(NE.ax, floor=CONC, furnish=lambda R: (S.things(R, "shelf_lab", "carton_stack_a", n=3), crates(R, 1))))
    pf = D.room([tuple(NW(28.6, 17.4)), tuple(NW(32.4, 17.4)), tuple(NE(18.0, 23.4)), tuple(NE(26.8, 23.4)), tuple(NW(28.6, 21.6))], "makerspace", "3D Printer Farm", "209C", door=[tuple(NE(20.0, 23.4))], **lab(NE.ax, floor=CONC, furnish=printing))
    fl.glass(mk, pf)
    # ideation room behind the curved glass, in front of the makerspace
    curve = smooth([(32.6, 32.4), (35.3, 33.2), (37.3, 34.6), (38.8, 36.4), (41.0, 37.8), (43.6, 38.9), (46.7, 39.4)], 13)
    idea = D.room([*curve, tuple(NE(26.8, 23.4)), tuple(NW(28.6, 21.6)), tuple(NW(18.6, 21.6)), (31.9, 31.35)], "makerspace", "Ideation Studio", "209A", door=[(40.0, 37.2), (34.2, 32.8)], w=1.6, **lab(floor=TERR, top=3.3, ceil="int_wood_amber", ceil_h=3.55, furnish=ideation, light=dict(kind="strip", step=3.0, k=5.4)))
    fl.glass(mk, idea)
    fl.glass(pf, idea)
    # ---- classrooms in the north-east
    t0, t1 = 20.8, 6.8
    c1 = D.room([tuple(NE(-6, t0)), tuple(NE(4.6, t0)), tuple(NE(4.6, t1)), tuple(NE(-6, t1))], "classroom", "Classroom", "201", door=[tuple(NE(4.6, 8.4)), tuple(NE(4.6, 19.2))], **small(NE.ax, ceil_h=3.2, wall=WHITE, accent=("int_wall_petrol", "long")))
    rooms = []
    for i, (s0, s1, n) in enumerate(((6.8, 15.2, "202"), (15.2, 24.2, "203"), (24.2, 34.0, "204"))):
        t = t1 + (1.4 if i else 0)
        rooms.append(D.room([tuple(NE(s0, t0)), tuple(NE(s1, t0)), tuple(NE(s1, t)), tuple(NE(s0, t))], "classroom", "Classroom", n, door=[tuple(NE(s0 + 1.6, t0 if i == 1 else t)), tuple(NE(s1 - 1.6, t0))],
                            **small(NE.ax, ceil_h=3.2, accent=(("int_wall_orange", "int_wall_mustard", "int_wall_teal")[i], "long"))))
    # ---- entrance from the footbridge, soft seats, cafe
    D.area([tuple(NE(-6, t1)), tuple(NE(9.8, t1)), tuple(NE(9.8, -3)), tuple(NE(-6, -3))], "commons", "North Lounge", floor="int_carpet_mustard", ceil=OPEN, ceil_h=0, wall=WHITE, light=dict(kind="globe", step=2.8, k=3.8), furnish=north_lounge)
    D.area(NE.quad(9.8, t1, 16.4, -3), "lobby", "Footbridge Entrance", floor=TERR, ceil=OPEN, ceil_h=0, wall=PANEL, light=strip(3.0, 5.4), furnish=gate, opts=dict(no_ducts=True))
    bar_ = D.area(NE.quad(16.4, t1 + 1.4, 34.0, -3), "commons", "EXP Cafe", floor=TERR, ceil=OPEN, ceil_h=0, wall=PANEL, light=dict(kind="globe", step=2.7, k=4.0), furnish=cafe)
    fl.wall(rooms[1], bar_)
    # ---- towards the bay: ideation tables at the glass, a room with a curved front, the look-out in the corner
    D.area([(27.5, 43.6), (43.2, 43.6), (43.2, 49.3), (27.5, 49.3)], "commons", "High Bay Gallery", floor=TERR, ceil=OPEN, ceil_h=0, wall=DARK, light=strip(3.0, 5.0), furnish=gallery)
    round_ = Polygon([(44.6, 42.9), (56.5, 42.9), (56.5, 49.3), (43.2, 49.3), (43.2, 46.2), (43.3, 44.9), (43.8, 43.6)])
    team = D.room(round_, "seminar", "Team Studio", "207", door=[(46.4, 42.9), (54.8, 42.9)], **small(ceil_h=3.2, wall=WHITE, floor="carpet_blue", furnish=team_room))
    D.area([(62.8, 41.2), (76, 41.2), (76, 49.3), (56.5, 49.3), (56.5, 48.7), (62.8, 48.7)], "commons", "Bay Look-out", floor=TERR, ceil=OPEN, ceil_h=0, wall=DARK, light=dict(kind="globe", step=2.6, k=3.8), furnish=lounge)
    bay = D.void(BAY, shaft=False, group="bay", style="glass", ceil=OPEN, ceil_h=0, wall=DARK, opts=dict(glass_top=3.7))
    fl.glass(bay, team)
    D.void(CREST, shaft=False, ceil=OPEN, ceil_h=0, wall=PANEL, gates=[((FLIGHT[0] - 0.05, FLIGHT[2]), (FLIGHT[1] + 0.05, FLIGHT[2]))], opts=dict(fascia="metal_white"))
    # ---- south-west: the bio-makerspace
    lab_row = [("Tissue Culture", "222C"), ("Microscopy", "223B"), ("Cell Printing", "224B"), ("Protein Lab", "225B")]
    x = [4.7, 9.1, 13.5, 17.9, 21.6]
    eq = D.room([(-2, 59.6), (21.6, 59.6), (21.6, 67), (-2, 67)], "lab", "Bio-Makerspace", "220", door=(21.6, 60.8), **lab())
    for i, (n, k) in enumerate(lab_row):
        s = D.room([(x[i], 55.4), (x[i + 1], 55.4), (x[i + 1], 59.6), (x[i], 59.6)], "lab", n, k, door=[(x[i] + 0.9, 55.4), (x[i + 1] - 0.9, 59.6)], **lab(opts=dict(small=True)))
        fl.glass(eq, s)
    s = D.room([(-2, 55.4), (4.7, 55.4), (4.7, 59.6), (-2, 59.6)], "lab", "Tissue Printing", "220A", door=[(3.6, 55.4), (3.4, 59.6)], **lab(opts=dict(small=True)))
    fl.glass(eq, s)
    D.entries(depth=0)
    for r0, r1, a0, a1, c in ((7.0, 8.1, 20, 150, (36, 36)), (11.0, 11.7, 25, 120, (36, 36)), (15.5, 17.2, 60, 125, (36, 36)), (6.0, 6.8, 180, 330, (62, 34)), (9.6, 10.6, 175, 330, (62, 34)), (3.6, 4.3, 0, 360, (31.4, 37.5))):
        D.inlay(K.ring(c[0], c[1], r0, r1, a0, a1, 40), "int_floor_grey")
    fl.fittings.append(slat_ceiling)


def smooth(P, n):
    """Points on a smooth curve through P."""
    P = np.array(P, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    t = np.linspace(0, s[-1], n)
    k = len(P)
    m = np.gradient(P, s, axis=0)
    out = []
    for x in t:
        i = min(max(int(np.searchsorted(s, x) - 1), 0), k - 2)
        h = s[i + 1] - s[i]
        u = (x - s[i]) / h
        out.append(tuple((2 * u ** 3 - 3 * u ** 2 + 1) * P[i] + (u ** 3 - 2 * u ** 2 + u) * h * m[i] + (-2 * u ** 3 + 3 * u ** 2) * P[i + 1] + (u ** 3 - u ** 2) * h * m[i + 1]))
    return out


class Slats:
    """What K.baffles needs of a room."""

    def __init__(self, B, key):
        self.B, self.key, self.mesh = B, key, B.mesh(key)


def slat_ceiling(fl):
    """Golden slats below the dark ceiling of level 2, from the footbridge to the stair of the Columbus lobby."""
    along = math.degrees(math.atan2(NE.u[1], NE.u[0]))
    for x in fl.spaces:
        if x.void or x.solid or x.net is None or x.name not in ("EXP Forum", "High Bay Gallery", "EXP Cafe", "Bay Look-out", "EXP Atrium", "Footbridge Entrance"):
            continue
        for g in x.parts:
            g = g.buffer(-0.04, join_style="mitre").difference(HOLE.buffer(0.45))
            for q in polygons(g):
                if q.area > 2:
                    K.baffles(Slats(fl.b, fl.level), q, fl.y + 3.75, 0.14, 0.24, along if x.name in ("EXP Cafe", "Footbridge Entrance") else 0.0, "int_wood_amber", 0.09)


def north_lounge(R):
    lounge(R)


def gate(R):
    """Behind the doors of the footbridge: a screen, the way to the stair, planters."""
    R.put("totem_screen", NE(10.6, 5.6), math.atan2(NE.v[0], -NE.v[1]))
    R.put("kiosk_info", NE(15.7, 5.6), math.atan2(NE.v[0], -NE.v[1]))
    for s in (10.3, 15.9):
        R.put("planter_tall_a", NE(s, 0.7), 0.2)


def cafe(R):
    """Counter against the wall of the classrooms, small tables along the glass."""
    B, m, y = R.B, R.mesh, R.y
    at = lambda s, o: NE(s, 8.1 - o)                                    # o: distance from the wall of classroom 203
    face, along = yaw_of(-NE.v), math.atan2(NE.u[1], NE.u[0])
    for i, n in enumerate(("pantry_a", "kitchen_line_a", "pantry_a")):
        R.put(n, at(18.3 + i * 2.15, 0.36), face, check=False)
    g = K.counter(B, R.key, [tuple(at(17.0, 2.15)), tuple(at(23.6, 2.15))], y, 0.7, 1.06, "int_wood_birch", "marble_light")
    R.take_poly(g, 1.1)
    for s, n in ((18.2, "coffee_machine_big"), (20.4, "register_top"), (22.4, "coffee_machine_big")):
        B.prop(n, *at(s, 2.15), face, y + 1.06, R.key)
    for i, s in enumerate((18.0, 20.3, 22.6)):
        m.box("metal_black", *at(s, 0.03), y + 2.3, y + 3.0, 2.2, 0.05, along, "")
        w = at(s, 0.06)
        B.sign(m, ("COFFEE", "BREAKFAST", "SANDWICHES")[i], w, -NE.u, y + 2.88, 0.15, "int_text_white")
        for j, t in enumerate((("ESPRESSO 3.25", "LATTE 4.50", "COLD BREW 4.25"), ("BAGEL 3.50", "OATMEAL 4.75", "EGG WRAP 6.50"), ("TURKEY 8.95", "VEGGIE 8.25", "TUNA 8.75"))[i]):
            B.sign(m, t, w, -NE.u, y + 2.69 - 0.135 * j, 0.095, "int_text_white")
    B.sign(m, "EXP CAFE", at(20.3, 0.006), -NE.u, y + 3.33, 0.36, "int_text_white")
    S.window_bar(R, top="wood_oak")
    a = R.sub(NE.quad(17.0, 4.6, 33.2, 1.1))
    S.rounds(a, table="table_cafe_wood", chair=("chair_shell_yellow", "chair_cafe_white", "chair_cafe_wood"), n=3, pitch=2.2)
    b = R.sub(NE.quad(26.6, 8.0, 33.4, 4.6))
    S.soft(b, colors=("teal", "navy"))
    S.things(R, "trash_bin", "recycling_bin", "plant_pot", "fridge", n=2)
    R.containers(3, 1)


def ideation(R):
    """Two long tables, the pebble bench, notes on rolling boards."""
    y, m = R.y, R.mesh
    for c, a in (((38.2, 33.0), -18), ((42.4, 34.6), -18)):
        a = math.radians(a)
        if K.table(R, c, a, 3.6, 1.1, 0.74, "int_wood_birch", "metal_white"):
            for s in np.arange(-1.35, 1.4, 0.9):
                for sg in (-1, 1):
                    R.put(SEATS[int(s * 7) % 4], np.array(c) + right(a) * s + fwd(a) * sg * 0.85, a + (math.pi if sg > 0 else 0), pad=-0.04)
    for c, r in (((36.0, 31.2), 0.75), ((37.6, 30.6), 0.55), ((40.4, 30.0), 0.7)):
        if R.put_box(c, r * 1.8, r * 1.4, 0.3, 0.45, 0.05):
            g = shapely.affinity.scale(K.disc(c[0], c[1], r, 20), 1.0, 0.75)
            K.prism(R.B, R.key, g, y + 0.03, y + 0.42, "int_felt_white")
    for p, a in (((41.0, 31.6), 60), ((44.6, 31.0), 100)):
        rolling_board(R, p, math.radians(a))
    S.things(R, "plant_pot", "whiteboard_wall_notes", "screen_tv", "trash_bin", n=1)


def rolling_board(R, p, yaw):
    if not R.put_box(p, 1.7, 0.6, yaw, 1.9):
        return
    m, y, r = R.mesh, R.y, right(yaw)
    m.box("whiteboard", p[0], p[1], y + 0.65, y + 1.9, 1.6, 0.04, yaw, "")
    for s in (-0.78, 0.78):
        q = np.asarray(p) + r * s
        m.box("metal_brushed", q[0], q[1], y + 0.06, y + 1.94, 0.04, 0.05, yaw, "")
        m.box("metal_black", q[0], q[1], y, y + 0.06, 0.05, 0.56, yaw, "b")
    R.B.col.box(p[0], p[1], y, y + 1.9, 1.64, 0.08, yaw, TAG["metal"])


def gallery(R):
    """Tables at the glass wall over the bay: a long one for sixteen, round groups, stools at a bar."""
    y = R.y
    S.bar(R, ((28.4, 48.6), (42.6, 48.6)), side=-1, top="wood_oak")
    for x in np.arange(29.0, 42.4, 0.86):
        if R.rnd.random() < 0.85:
            R.put("stool_bar", (x, 48.1), math.pi, pad=-0.03)
    if K.table(R, (33.4, 45.6), 0, 5.2, 1.1, 0.74, "int_wood_birch", "metal_black"):
        for s in np.arange(-2.2, 2.3, 0.88):
            for sg in (-1, 1):
                R.put(SEATS[int(s * 5) % 4], (33.4 + s, 45.6 + sg * 0.86), 0 if sg > 0 else math.pi, pad=-0.04)
    for x in (38.4, 41.2):
        F.round_table(R, np.array((x, 45.6)), "table_round", "chair_shell_yellow", 4)
    R.put("sofa_teal", (29.2, 45.4), math.radians(90))
    S.things(R, "trash_bin", "plant_pot", n=1)


def team_room(R):
    S.tables(R.sub(rect(44.6, 43.6, 56.0, 48.4)), "table_seminar", ("chair_task", "chair_task_orange"), per=2, pu=2.7, pv=2.4)
    S.things(R, "screen_tv", "whiteboard_wall_notes", "plant_pot", "trash_bin", "cabinet_file", n=1)


# ================================================================ levels 3 to 7

def typical(D):
    lv, fl = D.lv, D.fl
    c = str(lv)
    D.open_floor("corridor", "Research Floor", floor=CONC, ceil=OPEN, ceil_h=0, wall=DARK, light=strip(3.4, 5.4), furnish=halls)
    core(D)
    oval(D)
    west(D, c)
    south_west(D, c)
    {3: nw_chem, 4: nw_bio, 5: nw_labs, 6: nw_labs, 7: nw_code}[lv](D, c)
    {3: ne_class, 4: ne_class, 5: ne_labs, 6: ne_labs, 7: ne_code}[lv](D, c)
    {3: s_chem, 4: s_fitout, 5: s_labs, 6: s_labs, 7: s_code}[lv](D, c)
    centre(D, c)
    fl.fittings.append(oval_lamps)
    pts = [(37.4, 59.6), (47.0, 59.6), (56.6, 59.6)]
    D.columns(pts, 0.5, WHITE, True)


def west(D, c):
    """Open offices in the west corner, hoteling offices and a meeting room along the west front."""
    lv = D.lv
    D.area([tuple(NW(-9, -5)), tuple(NW(9.8, -5)), tuple(NW(9.8, 8.0)), (17.2, 25.2), (0, 25.2)], "commons", ("Student Commons", "Open Offices", "Open Offices", "Open Offices", "Student Desks")[lv - 3], floor=CARPET[lv], ceil=OPEN, ceil_h=0, wall=WHITE,
           light=strip(3.2, 5.2), furnish=lounge if lv == 3 else desks, opts=dict(axis=NW.ax))
    z = [25.2] + [XZ.cutb(D, v, 0, 7.4) for v in (28.4, 31.6, 34.7)] + [38.2]
    for i in range(4):
        conf = i == 3 or (lv == 7 and i % 2 == 0)
        D.room([(0, z[i]), (7.4, z[i]), (7.4, z[i + 1]), (0, z[i + 1])], "conference" if conf else "office", "Meeting Room" if conf else "Hoteling Office", c + "70" + "ABCD"[i], door=(7.4, z[i] + 0.9), **small())
    D.area([(0, 38.2), (9.3, 38.2), (9.3, 45.2), (0, 45.2)], "commons", "West Gathering", floor=CONC, ceil=OPEN, ceil_h=0, wall=WHITE, light=dict(kind="globe", step=2.7, k=3.6), furnish=rug_lounge)


SUITE = {3: ("classroom", "Classroom", "classroom", "Classroom"), 4: ("complab", "Computational Suite", "seminar", "Seminar Room"), 5: ("complab", "Computational Suite", "seminar", "Seminar Room"),
         6: ("complab", "Computational Suite", "seminar", "Seminar Room"), 7: ("lab", "Hardware Lab", "seminar", "Seminar Room")}


def south_west(D, c):
    lv = D.lv
    a, an, b, bn = SUITE[lv]
    x = XZ.cut(D, {3: 11.2, 4: 13.4, 5: 11.2, 6: 11.2, 7: 9.4}[lv], 60, 67)
    D.room([(-2, 55.4), (x, 55.4), (x, 67), (-2, 67)], a, an, c + ("10" if lv == 3 else "11"), door=[(x - 1.4, 55.4), (6.0, 55.4)], **(lab() if a == "lab" else small(ceil_h=3.1)))
    D.room([(x, 55.4), (22.4, 55.4), (22.4, 67), (x, 67)], b, bn, c + ("11" if lv == 3 else "10"), door=[(21.0, 55.4), (x + 1.4, 55.4)], **small(ceil_h=3.1, accent=(("int_wall_teal", "int_wall_petrol", "int_wall_mustard", "int_wall_navy", "int_wall_slate")[lv - 3], "long")))
    D.area([(22.4, 43.6), (27.5, 43.6), (27.5, 67), (22.4, 67)], "commons", "Columbus Gathering", floor=CONC, ceil=OPEN, ceil_h=0, wall=WHITE, light=dict(kind="globe", step=2.7, k=3.8), furnish=rug_lounge)


def nw_desks(D, c, a0=9.8, name="Research Desks"):
    D.area(NW.quad(a0, -5, 28.6, 7.2), "commons", name, floor=CARPET[D.lv], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=desks, opts=dict(axis=NW.ax))
    huddle_nw(D, c)


def huddle_nw(D, c):
    """Meeting room between the two fronts, gathering space at the north glass."""
    n = (0.262, 0.965)
    D.room([tuple(NW(28.6, -5)), (35.6, 0.9), (38.75, 12.5), tuple(NW(31.8, 5.4)), tuple(NW(28.6, 5.4))], "conference", "Conference Room", c + "59", door=tuple(NW(30.0, 5.4)), **small(NW.ax))
    D.area([(35.6, 0.9), (44.4, -1), tuple(NE(2.0, 20.7)), tuple(NE(4.0, 20.7)), tuple(NE(4.0, 24.2)), (38.75, 12.5)], "commons", "North Gathering", floor=CONC, ceil=OPEN, ceil_h=0, wall=WHITE, light=dict(kind="globe", step=2.6, k=3.8), furnish=lounge)


def nw_labs(D, c):
    lv = D.lv
    nw_desks(D, c)
    names = (("Thin Film Lab", "Glove Boxes", "Furnace Room"), ("Sensing Lab", "Optics", "Assembly"))[lv - 5]
    D.room(NW.quad(9.8, 14.2, 28.6, 21.5), "lab", names[0], c + "60", door=[tuple(NW(11.4, 21.5)), tuple(NW(27.2, 21.5)), tuple(NW(19.4, 14.2))], **lab(NW.ax))
    w = 14.0 if lv == 6 else 17.2
    D.room(NW.quad(9.8, 7.2, w, 14.2), "lab", names[1], c + "65", door=tuple(NW(w, 12.9)), **lab(NW.ax, opts=dict(small=True)))
    D.room(NW.quad(24.4, 7.2, 28.6, 14.2), "lab", names[2], c + "60B", door=tuple(NW(24.4, 12.9)), **lab(NW.ax, opts=dict(small=True)))
    D.area(NW.quad(w, 7.2, 24.4, 14.2), "commons", "Research Desks", floor=CARPET[lv], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=desks, opts=dict(axis=NW.ax))


def nw_chem(D, c):
    """Three teaching labs side by side, a glazed hall in front of them."""
    cut = [9.8, NW.cut(D, 19.2, -1, 14), 28.6]
    for i in range(2):
        D.room(NW.quad(cut[i], -5, cut[i + 1], 10.4), "lab", "Chemistry Lab", c + ("50", "52")[i], door=[tuple(NW(cut[i] + 1.5, 10.4)), tuple(NW(cut[i + 1] - 1.5, 10.4))], **lab(NW.ax, accent=("int_wall_orange", "long"), furnish=chem))
    D.room(NW.quad(9.8, 12.6, 21.4, 21.5), "lab", "Chemistry Lab", c + "54", door=[tuple(NW(11.2, 21.5)), tuple(NW(20.0, 12.6))], **lab(NW.ax, accent=("int_wall_orange", "long"), furnish=chem))
    D.room(NW.quad(21.4, 12.6, 28.6, 21.5), "lab", "Instrument Room", c + "56", door=[tuple(NW(22.6, 12.6)), tuple(NW(27.4, 21.5))], **lab(NW.ax))
    huddle_nw(D, c)


def nw_bio(D, c):
    nw_desks(D, c)
    D.room(NW.quad(9.9, 11.6, 20.4, 21.5), "lab", "Bioengineering Lab", c + "60", door=[tuple(NW(11.4, 21.5)), tuple(NW(19.0, 11.6))], **lab(NW.ax))
    D.room(NW.quad(20.4, 11.6, 28.6, 21.5), "lab", "Imaging Lab", c + "62", door=[tuple(NW(27.2, 21.5)), tuple(NW(21.8, 11.6))], **lab(NW.ax))
    cut = np.linspace(11.6, 26.8, 5)
    for i in range(4):
        D.room(NW.quad(cut[i], 7.2, cut[i + 1], 9.6), "study", "Phone Room" if i % 2 else "Focus Room", c + "61" + "ABCD"[i], door=tuple(NW((cut[i] + cut[i + 1]) / 2, 9.6)), **small(NW.ax, opts=dict(one_door=True)))


def nw_code(D, c):
    D.area(NW.quad(9.8, -5, 28.6, 14.6), "commons", "Computation Commons", floor=CARPET[7], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=code_commons, opts=dict(axis=NW.ax))
    huddle_nw(D, c)
    cut = np.linspace(9.9, 28.6, 5)
    for i in range(4):
        D.room(NW.quad(cut[i], 14.6, cut[i + 1], 21.5), ("complab", "conference", "studio", "complab")[i], ("Modeling Lab", "Project Room", "Visualization Lab", "Simulation Lab")[i], c + "6" + "0246"[i], door=[tuple(NW(cut[i] + 1.2, 21.5)), tuple(NW(cut[i + 1] - 1.2, 14.6))], **small(NW.ax, ceil=OPEN, ceil_h=0))


def ne_front(D, c, s0=-6, s1=34.0, t=6.4, name="Research Desks", **kw):
    D.area(NE.quad(s0, t, s1, -3), "commons", name, floor=CARPET[D.lv], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=desks, opts=dict(axis=NE.ax), **kw)


BAYS = {3: (3, 3, 3), 4: (3, 2, 2, 2), 5: (2, 2, 3, 2), 6: (2, 2, 2, 3), 7: (2, 3, 2, 2)}      # width of the rooms at the north front in window bays


def ne_offices(D, c):
    n = BAYS[D.lv]
    cut = [20.7] + [NE.cutb(D, 20.7 - 14.3 * k / 9, -4, 2.0) for k in np.cumsum(n)]
    for i, k in enumerate(n):
        meet = k == 3 and D.lv != 6
        D.room(NE.quad(-6, cut[i], 2.0, cut[i + 1]), "conference" if meet else "office", "Tutoring Room" if D.lv == 3 else "Meeting Room" if meet else "Hoteling Office", c + "50" + "ABCDE"[i], door=tuple(NE(2.0, cut[i] - 0.95)), **small(NE.ax))


def ne_labs(D, c):
    lv = D.lv
    ne_front(D, c)
    ne_offices(D, c)
    names = (("Energy Storage Lab", "Battery Test", "Dry Room", "Electrochemistry", "X-Ray Room", "Sample Store"), ("Robot Learning Lab", "Motion Capture", "Electronics", "Acoustics", "Laser Lab", "Server Room"))[lv - 5]
    t = (20.7, 15.6, 11.0, 6.4) if lv == 6 else (20.7, 16.8, 10.6, 6.4)
    for i in range(3):
        D.room(NE.quad(4.0, t[i], 9.6, t[i + 1]), "lab", names[1 + i], c + "48" + "ABC"[i], door=tuple(NE(4.0, t[i] - 1.0)), **lab(NE.ax, top=2.9, opts=dict(small=i != 0)))
    D.room(NE.quad(9.6, 20.7, 15.2, 13.4), "lab", names[4], c + "46A", door=tuple(NE(11.0, 20.7)), **lab(NE.ax))
    D.room(NE.quad(9.6, 13.4, 15.2, 6.4), "server" if lv == 6 else "lab", names[5], c + "46B", door=tuple(NE(11.0, 6.4)), **lab(NE.ax, opts=dict(small=True)))
    D.room(NE.quad(15.2, 20.7, 34.0, 13.3), "lab", names[0], c + "40", door=[tuple(NE(16.8, 20.7)), tuple(NE(34.0, 19.2)), tuple(NE(32.4, 13.3)), tuple(NE(24.0, 13.3))], **lab(NE.ax))
    D.area(NE.quad(15.2, 13.3, 34.0, 6.4), "commons", "Research Desks", floor=CARPET[lv], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=desks if lv == 6 else team_tables, opts=dict(axis=NE.ax))


def ne_class(D, c):
    lv = D.lv
    if lv == 3:
        D.area(NE.quad(-6, 6.4, 34.0, -3), "commons", "East Study Gallery", floor=CARPET[3], ceil=OPEN, ceil_h=0, wall=WHITE, light=dict(kind="globe", step=2.9, k=4.0), furnish=study_gallery, opts=dict(axis=NE.ax))
        ne_offices(D, c)
        D.room(NE.quad(4.0, 20.7, 12.4, 6.4), "lab", "Chemistry Lab", c + "40", door=[tuple(NE(4.0, 19.0)), tuple(NE(4.0, 8.0))], **lab(NE.ax, accent=("int_wall_orange", "long"), furnish=chem))
        D.room(NE.quad(12.4, 20.7, 16.2, 13.4), "lab", "Balance Room", c + "42", door=tuple(NE(14.6, 20.7)), **lab(NE.ax, opts=dict(small=True)))
        D.room(NE.quad(12.4, 13.4, 16.2, 6.4), "storage", "Glassware", c + "44", door=tuple(NE(14.6, 6.4)), **back(NE.ax))
        for i, (a, b) in enumerate(((16.2, 25.1), (25.1, 34.0))):
            D.room(NE.quad(a, 20.7, b, 6.4), "lab", "Chemistry Lab", c + "4" + "68"[i], door=[tuple(NE(a + 1.5, 20.7)), tuple(NE(b - 1.5, 6.4))], **lab(NE.ax, accent=("int_wall_orange", "long"), furnish=chem))
    else:
        ne_front(D, c, 15.2, name="Teaching Assistants")
        D.area(NE.quad(-6, 6.4, 15.2, -3), "commons", "North-East Lounge", floor=CARPET[4], ceil=OPEN, ceil_h=0, wall=WHITE, light=dict(kind="globe", step=2.8, k=4.0), furnish=lounge, opts=dict(axis=NE.ax))
        ne_offices(D, c)
        for i, (a, b) in enumerate(((4.0, 13.8), (13.8, 23.6))):
            D.room(NE.quad(a, 20.7, b, 6.4), "classroom", "Classroom", c + "4" + "02"[i], door=[tuple(NE(a + 1.5, 20.7)), tuple(NE(b - 1.5, 6.4))], **small(NE.ax, ceil_h=3.2, accent=(("int_wall_teal", "int_wall_orange")[i], "long"), furnish=classroom))
        D.room(NE.quad(23.6, 20.7, 34.0, 6.4), "makerspace", "Prototyping Lab", c + "44", door=[tuple(NE(25.0, 20.7)), tuple(NE(34.0, 18.0)), tuple(NE(32.6, 6.4))], **lab(NE.ax, floor=CONC, furnish=lambda R: (tables_oak(R), S.things(R, "workbench", "shelf_lab", "printer_3d", "whiteboard_wall_notes", n=2))))


def ne_code(D, c):
    ne_front(D, c, name="Open Workspace")
    ne_offices(D, c)
    D.room(NE.quad(4.0, 20.7, 15.0, 6.4), "studio", "Digital Twin Studio", c + "40", door=[tuple(NE(4.0, 19.0)), tuple(NE(13.6, 20.7)), tuple(NE(13.4, 6.4))], **lab(NE.ax, floor="int_carpet_charcoal", wall=DARK, furnish=video_room))
    for i, (a, b) in enumerate(((20.7, 13.4), (13.4, 6.4))):
        D.room(NE.quad(15.0, a, 21.0, b), "server" if i == 0 else "conference", ("Compute Cluster", "War Room")[i], c + "4" + "24"[i], door=tuple(NE(16.4, a if i == 0 else b)), **lab(NE.ax, top=2.9))
    D.area(NE.quad(21.0, 20.7, 34.0, 6.4), "commons", "Pair Programming Hall", floor=CARPET[7], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=code_commons, opts=dict(axis=NE.ax))


def office_suite(D, c, open_=True):
    """East end of the south block: offices round the corner of the building, open offices on the avenue."""
    lv = D.lv
    z = [47.7] + [XZ.cutb(D, v, 66, 74) for v in (50.6, 53.6, 56.6)] + [59.6]
    D.room([(65.8, 43.2), (76, 43.2), (76, 47.7), (65.8, 47.7)], "conference", "Conference Room", c + "39", door=(65.8, 45.0), **small())
    for i in range(4):
        D.room([(66.2, z[i]), (76, z[i]), (76, z[i + 1]), (66.2, z[i + 1])], "office", "Hoteling Office", c + "30" + "ABCD"[i], door=(66.2, z[i] + 0.95), **small())
    D.room([(59.5, 48.7), (63.8, 48.7), (63.8, 52.6), (59.5, 52.6)], "copy", "Office Support", c + "36", door=(63.8, 51.4))
    D.room([(59.5, 52.6), (63.8, 52.6), (63.8, 56.6), (59.5, 56.6)], "server", "Tel/Data", c + "38", door=(63.8, 53.8))
    if open_:
        D.area([(56.5, 56.6), (66.2, 56.6), (66.2, 59.6), (76, 59.6), (76, 67), (56.5, 67)], "commons", "Open Offices", floor=CARPET[lv], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=desks)


def s_labs(D, c):
    """As published for level 6; level 5 has the support rooms at the other end."""
    lv = D.lv
    office_suite(D, c)
    n = (("Materials Lab", "Hot Lab", "Characterization", "Specimen Prep"), ("Robotics Dry Lab", "Wet Lab", "Clean Assembly", "Charging Room"))[lv - 5]
    if lv == 6:
        D.room([(27.5, 43.1), (50.0, 43.1), (50.0, 51.6), (27.5, 51.6)], "lab", n[0], c + "20", door=[(29.0, 43.1), (48.4, 43.1), (38.0, 51.6), (28.9, 51.6)], **lab())
        D.room([(50.0, 43.1), (56.5, 43.1), (56.5, 48.7), (50.0, 48.7)], "lab", n[1], c + "24", door=(51.2, 43.1), **lab(opts=dict(small=True)))
        D.room([(50.0, 48.7), (59.5, 48.7), (59.5, 52.6), (56.5, 52.6), (56.5, 56.6), (47.0, 56.6), (47.0, 51.6), (50.0, 51.6)], "lab", n[2], c + "26", door=[(47.0, 54.0), (51.0, 56.6)], **lab())
        D.area([(27.5, 51.6), (47.0, 51.6), (47.0, 56.6), (56.5, 56.6), (56.5, 67), (27.5, 67)], "commons", "Research Desks", floor=CARPET[lv], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=desks)
    else:
        D.room([(27.5, 43.1), (34.0, 43.1), (34.0, 51.6), (27.5, 51.6)], "lab", n[1], c + "18", door=[(29.0, 43.1), (28.9, 51.6)], **lab(opts=dict(small=True)))
        D.room([(34.0, 43.1), (56.5, 43.1), (56.5, 51.6), (34.0, 51.6)], "lab", n[0], c + "20", door=[(35.4, 43.1), (55.0, 43.1), (45.0, 51.6)], **lab())
        D.room([(44.0, 53.9), (51.6, 53.9), (51.6, 57.6), (44.0, 57.6)], "lab", n[2], c + "26", door=[(45.2, 53.9), (50.2, 57.6)], **lab(opts=dict(small=True)))
        D.room([(33.0, 53.9), (40.4, 53.9), (40.4, 57.6), (33.0, 57.6)], "conference", "Meeting Room", c + "28", door=(34.2, 53.9), **small())
        D.area([(27.5, 57.6), (56.5, 57.6), (56.5, 67), (27.5, 67)], "commons", "Research Desks", floor=CARPET[lv], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=desks)


def s_chem(D, c):
    """Four of the ten teaching labs, the coat room between them."""
    lv = D.lv
    x = XZ.cut(D, 42.0, 50, 67)
    for i, (a, b) in enumerate(((27.5, x), (x, 56.5))):
        D.room([(a, 43.1), (b, 43.1), (b, 51.4), (a, 51.4)], "lab", "Chemistry Lab", c + "2" + "02"[i], door=[(a + 1.5, 43.1), (b - 1.6, 51.4)], **lab(accent=("int_wall_orange", "long"), furnish=chem))
        D.room([(a, 54.6), (b, 54.6), (b, 67), (a, 67)], "lab", "Chemistry Lab", c + "2" + "46"[i], door=[(a + 1.6, 54.6), (b - 1.5, 54.6)], **lab(accent=("int_wall_orange", "long"), furnish=chem))
    D.area([(27.5, 51.4), (56.5, 51.4), (56.5, 54.6), (27.5, 54.6)], "corridor", "Coat Room", floor=CONC, ceil=OPEN, ceil_h=0, wall="int_wood_birch", light=strip(3.4, 5.0), furnish=coats)
    office_suite(D, c, False)
    D.area([(56.5, 56.6), (66.2, 56.6), (66.2, 59.6), (76, 59.6), (76, 67), (56.5, 67)], "commons", "Corner Lounge", floor=CARPET[lv], ceil=OPEN, ceil_h=0, wall=WHITE, light=dict(kind="globe", step=2.7, k=4.0), furnish=lounge)


def coats(R):
    for e in sorted(R.walls(2.0), key=lambda e: -e.L)[:6]:
        for a, b in e.free(0, 1.9, 0.3):
            if b - a > 1.2 and e.L > 3 and not any(h[4] == "glass" for h in e.holes):
                R.line(e, "wardrobe", a, b, 0.92, limit=8)
    for x in (32.0, 37.0, 47.0, 52.0):
        R.put("bench_campus_wood", (x, 53.0), 0.0)
        R.put("trash_bin", (x + 1.4, 53.0), 0.0)
    R.containers(2, 3)


def s_fitout(D, c):
    """Half of the block is still being fitted out: studs, board, scaffolding."""
    lv = D.lv
    office_suite(D, c)
    D.room([(27.5, 43.1), (41.0, 43.1), (41.0, 51.6), (27.5, 51.6)], "lab", "Tissue Engineering Lab", c + "20", door=[(29.0, 43.1), (39.6, 43.1), (34.0, 51.6)], **lab())
    x = XZ.cut(D, 41.0, 60, 67)
    D.area([(27.5, 51.6), (41.0, 51.6), (x, 67), (27.5, 67)], "commons", "Research Desks", floor=CARPET[lv], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=desks)
    D.room([(41.0, 43.1), (56.5, 43.1), (56.5, 48.7), (59.5, 48.7), (59.5, 52.6), (59.5, 56.6), (56.5, 56.6), (56.5, 67), (x, 67), (41.0, 51.6)], "makerspace", "Lab Under Construction", c + "22", door=[(42.6, 43.1), (55.0, 43.1), (56.5, 60.2)], w=1.6, floor="concrete_smooth", wall="drywall_grey", ceil=OPEN, ceil_h=0,
           light=strip(4.4, 4.6), furnish=fitout, loot=1.3)


def fitout(R):
    """Metal studs of rooms to come, stacks of board, a rolling scaffold, lamps on stands."""
    B, m, y = R.B, R.mesh, R.y
    def studs(a, b, h=3.0, skip=()):
        a, b = np.array(a, float), np.array(b, float)
        L = math.dist(a, b)
        d = (b - a) / L
        yaw = math.atan2(d[1], d[0])
        for k in (0.0, h - 0.04):
            c = (a + b) / 2
            m.box("metal_galvanized", c[0], c[1], y + k, y + k + 0.04, L, 0.09, yaw, "")
        for s in np.arange(0.03, L, 0.61):
            c = a + d * s
            m.box("metal_galvanized", c[0], c[1], y + 0.04, y + h - 0.04, 0.045, 0.085, yaw, "tb")
        for s0, s1 in [(0, L)]:
            c = (a + b) / 2
            R.put_box(c, L, 0.12, yaw, h)
            B.col.box(c[0], c[1], y, y + h, L, 0.09, yaw, TAG["metal"])
        for s0, w in skip:                                             # boards that are up already
            c = a + d * (s0 + w / 2) + np.array((-d[1], d[0])) * 0.052
            m.box("drywall_grey", c[0], c[1], y + 0.02, y + 2.5, w - 0.01, 0.014, yaw, "b")
    studs((43.6, 47.6), (48.6, 47.6), skip=((0.02, 1.22), (1.24, 1.22)))
    studs((48.6, 47.6), (48.6, 51.4), skip=((0.02, 1.22),))
    studs((43.6, 54.2), (43.6, 60.6), skip=((1.3, 1.22), (2.52, 1.22), (3.74, 1.22)))
    studs((43.6, 54.2), (47.4, 54.2))
    studs((50.4, 55.6), (55.0, 55.6), skip=((2.4, 1.22),))
    studs((50.4, 55.6), (50.4, 59.4))
    for p, a, n in (((52.0, 45.6), 0.1, 16), ((46.0, 57.8), 1.5, 11), ((53.6, 51.6), 0.0, 9)):      # stacks of plasterboard on timber
        if R.put_box(p, 2.5, 1.3, a, 0.5, 0.1):
            for s in (-0.9, 0.0, 0.9):
                q = np.array(p) + right(a) * s
                m.box("wood_ply", q[0], q[1], y, y + 0.09, 0.09, 1.22, a, "b")
            R.solid_box("drywall_grey", p, 0.09, 0.09 + n * 0.0245, 2.44, 1.22, a, mark=False, skip="")
    scaffold(R, (47.0, 50.0), 0.0)
    scaffold(R, (53.4, 58.6), math.pi / 2)
    for p, a in (((45.4, 45.4), 0.8), ((55.0, 47.0), 3.8), ((48.2, 57.6), 2.0)):
        if R.put_box(p, 0.6, 0.6, a, 1.8):
            for k in range(3):
                q = np.array(p) + fwd(a + k * 2.094) * 0.3
                m.tube("drywall_yellow", (q[0], y, q[1]), (p[0], y + 0.9, p[1]), 0.014, 5)
            m.tube("drywall_yellow", (p[0], y + 0.7, p[1]), (p[0], y + 1.65, p[1]), 0.014, 5)
            m.box("metal_black", p[0], p[1], y + 1.6, y + 1.84, 0.34, 0.1, a, "")
            q = np.array(p) + fwd(a) * 0.052
            m.box("light_panel", q[0], q[1], y + 1.63, y + 1.81, 0.3, 0.006, a, "")
            B.light(q[0] + fwd(a)[0] * 0.2, y + 1.7, q[1] + fwd(a)[1] * 0.2, R.key, 5.0, 9.0, (1.0, 0.93, 0.8), (0.3, 0.2), kind=0)
    S.things(R, "carton_stack_a", "workbench", n=3)
    crates(R, 3)
    for p in ((50.6, 49.6), (51.4, 53.8), (57.6, 50.4), (45.2, 61.6)):
        R.put(R.rnd.choice(("cone", "barrier_steel", "carton_stack_a")), p, R.rnd.uniform(0, 3))


def scaffold(R, p, yaw, L=2.4, w=1.0, h=1.9):
    """Rolling scaffold: a platform one can climb on to from the crates beside it."""
    if not R.put_box(p, L, w, yaw, h, 0.05):
        return
    m, y, r, f = R.mesh, R.y, right(yaw), fwd(yaw)
    q = lambda a, b: np.asarray(p) + r * a + f * b
    for a in (-L / 2, L / 2):
        for b in (-w / 2, w / 2):
            u = q(a, b)
            m.tube("drywall_yellow", (u[0], y + 0.12, u[1]), (u[0], y + h + 0.95, u[1]), 0.025, 6)
            wheel(m, u, f, 0.075, 0.05, y + 0.075)
            R.B.col.box(u[0], u[1], y, y + h + 0.95, 0.06, 0.06, yaw, TAG["metal"])
        for k in (0.4, 0.8, 1.2, 1.6, h + 0.5, h + 0.92):
            u, v = q(a, -w / 2), q(a, w / 2)
            m.tube("drywall_yellow", (u[0], y + k, u[1]), (v[0], y + k, v[1]), 0.018, 5)
    u, v = q(-L / 2, w / 2), q(L / 2, w / 2)
    m.tube("metal_galvanized", (u[0], y + 0.3, u[1]), (v[0], y + h - 0.1, v[1]), 0.018, 5)
    m.box("wood_ply", *q(0, 0), y + h - 0.05, y + h, L, w - 0.06, yaw, "")
    R.B.col.box(*np.asarray(p), y + h - 0.05, y + h, L, w, yaw, TAG["wood"])


def s_code(D, c):
    """Data theatre with steps to sit on, open work places, rooms for teams."""
    lv = D.lv
    office_suite(D, c)
    D.room([(27.5, 43.1), (41.0, 43.1), (41.0, 54.0), (27.5, 54.0)], "studio", "Data Theater", c + "20", door=[(29.2, 43.1), (28.6, 54.0)], w=1.6, **lab(floor="int_carpet_charcoal", wall=DARK, furnish=theater))
    D.room([(41.0, 43.1), (48.8, 43.1), (48.8, 49.6), (41.0, 49.6)], "complab", "Machine Learning Lab", c + "24", door=[(42.4, 43.1), (47.4, 49.6)], **small(ceil=OPEN, ceil_h=0))
    D.room([(48.8, 43.1), (56.5, 43.1), (56.5, 49.6), (48.8, 49.6)], "complab", "Network Science Lab", c + "26", door=[(50.2, 43.1), (55.0, 49.6)], **small(ceil=OPEN, ceil_h=0))
    D.area([(41.0, 49.6), (59.5, 49.6), (59.5, 56.6), (56.5, 56.6), (56.5, 67), (27.5, 67), (27.5, 54.0), (41.0, 54.0)], "commons", "Open Workspace", floor=CARPET[7], ceil=OPEN, ceil_h=0, wall=WHITE, light=strip(3.2, 5.2), furnish=code_commons)


def theater(R):
    """Three broad steps of oak in front of a curved wall of screens."""
    B, m, y = R.B, R.mesh, R.y
    for i in range(3):
        g = rect(31.0, 50.6 + i * 0.95, 39.8, 53.7)
        K.prism(B, R.key, rect(31.0, 50.6 + i * 0.95, 39.8, 50.6 + (i + 1) * 0.95 if i < 2 else 53.7), y, y + 0.42 * (i + 1), "wood_oak", "wood_oak", tag=TAG["wood"])
    R.take_poly(rect(31.0, 50.6, 39.8, 53.7), 1.2)
    for i in range(3):
        for x in np.arange(32.0, 39.4, 1.45):
            if R.rnd.random() < 0.7:
                m.box(R.rnd.choice(("int_fabric_teal", "int_fabric_mustard", "int_fabric_charcoal")), x, 51.05 + i * 0.95, y + 0.42 * (i + 1), y + 0.42 * (i + 1) + 0.07, 0.48, 0.44, R.rnd.uniform(-0.2, 0.2), "b")
    c, r = (35.4, 51.0), 6.2
    for a in np.linspace(-118, -62, 9):
        t = math.radians(a)
        p = np.array((c[0] + r * math.cos(t), c[1] + r * math.sin(t)))
        yaw = t + math.pi / 2
        m.box("metal_black", p[0], p[1], y + 0.55, y + 2.75, 0.76, 0.1, yaw, "")
        n = -np.array((math.cos(t), math.sin(t)))
        q = p + n * 0.055
        d = np.array((n[1], -n[0]))
        for k in range(3):
            m.vrect("screen_on", q - d * 0.365, q + d * 0.365, y + 0.58 + k * 0.72, y + 0.58 + k * 0.72 + 0.7)
        B.col.box(p[0], p[1], y, y + 2.75, 0.76, 0.12, yaw, TAG["metal"])
        m.box("metal_black", p[0], p[1], y, y + 0.55, 0.5, 0.06, yaw, "b")
        R.put_box(p, 0.8, 0.2, yaw, 2.7)
    S.armchairs(R.sub(rect(31.0, 47.4, 39.8, 50.2)), ("teal", "grey"))
    S.things(R, "podium", "plant_pot", "trash_bin", n=1)


def code_commons(R):
    """Desks in rows and groups of sofas round big screens."""
    a = R.sub(R.net.buffer(-0.01))
    k = 0
    for p, i, j in S.cells(R, 6.2, 5.6, 0.5):
        if (i + j) % 3 == 0:
            yaw = yaw_of(R.n) + (math.pi / 2 if i % 2 else 0)
            f, r = fwd(yaw), right(yaw)
            if R.put("console_tv_a", p + f * 1.7, yaw + math.pi, pad=0.05):
                R.put("sofa_" + ("teal", "navy", "grey")[k % 3], p - f * 1.0, yaw)
                R.put("table_low_a", p + f * 0.25, yaw)
                for sg in (-1, 1):
                    R.put("armchair_yellow" if k % 2 else "armchair_grey", p + r * sg * 1.6 + f * 0.1, yaw - sg * math.pi / 2)
                k += 1
    S.pcs(R, pitch=1.5, row=3.15, margin=0.7, chair=("chair_task", "chair_task_orange"))
    S.window_bar(R, top="int_wood_white")
    S.things(R, "plant_pot", "whiteboard_wall_notes", "trash_bin", "recycling_bin", n=2)


def video_room(R):
    """Two walls of screens, tables that can be moved."""
    for e in sorted([e for e in R.walls(4) if e.kind == "wall" and not any(h[4] == "glass" for h in e.holes)], key=lambda e: -e.L)[:2]:
        for a, b in e.free(0, 2.4, 0.4):
            for s in np.arange(a + 1.4, b - 1.3, 2.75):
                R.stand(e, "screen_projector_on", s)
    S.tables(R, "table_seminar", ("chair_task", "chair_task_orange"), per=2, pu=2.9, pv=2.9, margin=1.6)
    S.things(R, "server_rack", "plant_pot", "trash_bin", "whiteboard_wall_notes", n=1)


def team_tables(R):
    """Birch tables for six, boards on wheels between them."""
    a = math.atan2(R.d[1], R.d[0])
    r, f = right(a), fwd(a)
    for p, i, j in S.cells(R, 3.7, 3.0, 0.5):
        if (i + 2 * j) % 5 == 4:
            rolling_board(R, p, a + 0.5)
            R.put("armchair_yellow", p + r * 1.1 + f * 0.3, a - math.pi / 2)
        elif K.table(R, p, a, 2.5, 1.1, 0.74, "int_wood_birch", "metal_white"):
            clutter(R, p, a, 2.5, 1.1, 0.74)
            for sg in (-1, 1):
                for t in (-0.82, 0.0, 0.82):
                    R.put(SEATS[(i + j + int(t * 3)) % 4], p + r * t + f * sg * 0.88, a + (math.pi if sg > 0 else 0), pad=-0.04)
    S.things(R, "plant_pot", "whiteboard_wall_notes", "trash_bin", "screen_tv", n=2)


def study_gallery(R):
    """Long gallery at the east front: tables for groups, high counter at the glass."""
    S.window_bar(R, top="wood_oak")
    S.tables(R.sub(NE.quad(-1.5, 5.8, 33.0, 1.6)), "table_study", ("chair_shell_yellow", "chair_cafe_white", "chair_shell_black"), per=2, pu=2.9, pv=3.6, quarter=True)
    S.things(R, "plant_pot", "whiteboard_wall_notes", "trash_bin", "recycling_bin", n=2)


def centre(D, c):
    """The room with round corners east of the oval, the kitchen niche north of it, seats round the opening, the east lounge."""
    lv, fl = D.lv, D.fl
    pod = Polygon([(37.9, 32.0), (43.6, 30.1), (46.2, 38.0), (40.6, 40.2)]).buffer(-1.3, join_style="mitre").buffer(1.3, quad_segs=3)
    if lv == 6 or lv == 5:
        D.room(pod, "conference", "Conference Room", c + "01", door=(41.8, 39.8) if lv == 6 else (38.4, 34.2), **small(((0.947, -0.32), (0.32, 0.947)), ceil=WHITE, ceil_h=3.3, floor=CARPET[lv], opts=dict(glass_top=3.1)))
    elif lv == 3:
        cut = LineString([(36.5, 36.6), (47.5, 32.9)])
        for i, g in enumerate(shapely.ops.split(pod, cut).geoms):
            D.room(g, "seminar" if i else "conference", "Huddle Room", c + "01" + "AB"[i % 2], door=(39.2, 34.0) if g.centroid.y < 35 else (42.2, 39.7), **small(((0.947, -0.32), (0.32, 0.947)), ceil=WHITE, ceil_h=3.3, opts=dict(glass_top=3.1)))
    elif lv == 4:
        D.area(pod, "commons", "Round Lounge", floor="int_carpet_mustard", ceil=OPEN, ceil_h=0, light=False, furnish=ring_lounge)
    else:
        D.area(pod, "commons", "Stand-up Circle", floor="int_carpet_teal", ceil=OPEN, ceil_h=0, light=False, furnish=standup)
    # kitchen niche: charcoal block, white inside
    lab_ = fl.at(*NW(28.3, 19.8))
    D.room(NW.quad(28.6, 17.3, 32.7, 17.9), "solid", "Niche", solid=True)
    k = D.area(NW.quad(28.6, 17.9, 32.7, 22.0), "commons", "Kitchenette", floor="int_terrazzo_warm", ceil=WHITE, ceil_h=2.75, wall=WHITE, light=dict(kind="panel", step=2.0, k=4.4), furnish=niche, opts=dict(fascia=PANEL))
    if lab_ is not None and lab_ is not k and lab_.type != "commons":
        fl.wall(lab_, k)
    # east lounge
    D.area([tuple(NE(34.0, 8.6)), tuple(NE(34.0, -3)), (76, 43.2), (62.8, 43.2), (62.8, 41.2), tuple(NE(39.0, 8.6))], "commons", "East Gathering", floor=CONC, ceil=OPEN, ceil_h=0, wall=WHITE, light=dict(kind="globe", step=2.7, k=4.0), furnish=rug_lounge)
    D.set([(36.0, 31.6), (39.4, 30.2), (39.4, 28.6), (47.2, 26.2), (47.6, 29.4), (44.6, 30.6), (37.2, 32.6)], lambda R: S.armchairs(R, ("grey", "yellow"), 2.4))


def niche(R):
    """White kitchen line in the niche, an island like a pebble in front of it."""
    e = max((e for e in R.walls(2.0) if e.n @ NW.v > 0.9), key=lambda e: e.L, default=None)
    if e is not None:
        R.stand(e, "kitchen_line_a", 1.45)
        R.stand(e, "fridge", 3.1)
    c = NW(30.9, 20.9)
    if R.put_box(c, 1.5, 0.9, -0.42, 0.95, 0.1):
        g = shapely.affinity.rotate(shapely.affinity.scale(K.disc(c[0], c[1], 0.85, 24), 1.0, 0.62), -23.9)
        K.prism(R.B, R.key, g, R.y + 0.06, R.y + 0.92, "metal_white", "marble_light")
    S.things(R, "trash_bin", "recycling_bin", n=1)


def ring_lounge(R):
    c = np.array(R.net.centroid.coords[0])
    K.curved_sofa(R, tuple(c), 1.9, 20, 160, ("int_fabric_charcoal", "int_fabric_teal"))
    K.curved_sofa(R, tuple(c), 1.9, 200, 340, ("int_fabric_mustard", "int_fabric_charcoal"))
    K.table(R, tuple(c), 0, 1.2, 1.2, 0.42, "drywall_yellow", "metal_black", round_=True)
    K.ring_lamp(R, tuple(c), 2.0, R.y + 3.2, k=2.6)
    K.ring_lamp(R, tuple(c), 1.1, R.y + 3.6, k=1.8)


def standup(R):
    c = np.array(R.net.centroid.coords[0])
    for a in (30, 150, 270):
        t = math.radians(a)
        p = c + np.array((math.cos(t), math.sin(t))) * 2.6
        R.put("console_tv_a", p, t - math.pi / 2, pad=0.02)
    for a in (90, 210, 330):
        t = math.radians(a)
        p = c + np.array((math.cos(t), math.sin(t))) * 1.5
        if R.put("table_high", p, 0.0):
            for s in (-0.6, 0.6):
                R.put("stool_bar", p + (s, 0.1), 0.0, pad=-0.03)
    K.ring_lamp(R, tuple(c), 2.2, R.y + 3.3, k=2.8)


def oval_lamps(fl):
    """Long curved lines of light over the floor round the opening."""
    B, y, m = fl.b, fl.y + 3.7, fl.b.mesh(fl.level)
    for r, a0, a1 in ((4.3, -105, 60), (5.6, -80, 30)):
        P = K.arc(CC[0], CC[1], r, a0, a1, 22)
        glow_line(B, fl.level, P, y, fl.next_y - 0.4)


def glow_line(B, key, P, y, top, w=0.09):
    m = B.mesh(key)
    g = K.path(P, w)
    K.prism(B, key, g, y, y + 0.07, "metal_white", "metal_white", "light_panel", collide=False)
    L = 0
    for a, b in zip(P, P[1:]):
        L += math.dist(a, b)
        if L > 2.1:
            L = 0
            B.light(b[0], y - 0.04, b[1], key, 3.4, 9.0, None, (0.5, 0.5))
            m.tube("metal_grey", (b[0], y + 0.07, b[1]), (b[0], top, b[1]), 0.005, 3)


# ================================================================ level 8

def club(D):
    fl = D.fl
    c = "8"
    D.open_floor("lobby", "Event Foyer", floor="int_floor_grey", ceil="metal_panel_dark", ceil_h=0, wall=PANEL, light=dict(kind="globe", step=3.0, k=4.2), furnish=halls)
    mid = rect(23.4, 9.5, 52.0, 45.0)
    D.area(mid, "lobby", "Event Foyer", floor="int_floor_grey", ceil="metal_panel_dark", ceil_h=LOW, ceil_poly=mid.difference(shapely.union_all(RECESS)), wall=PANEL, light=downlights, furnish=foyer)
    core(D)
    oval(D, "int_floor_grey")
    # ---- west: catering
    z = [22.6] + [XZ.cutb(D, v, 0, 7.4) for v in (28.4, 33.4)] + [38.2]
    D.room([(0, z[1]), (7.4, z[1]), (7.4, z[2]), (0, z[2])], "conference", "Tasting Room", "870B", door=(7.4, z[1] + 1.0), **small())
    D.room([(0, z[2]), (7.4, z[2]), (7.4, z[3]), (0, z[3])], "office", "Dining Office", "870C", door=(7.4, z[2] + 1.0), **small())
    D.room([tuple(NW(-9, -5)), tuple(NW(9.8, -5)), tuple(NW(9.8, 8.0)), (17.2, 25.2), (7.4, 25.2), (7.4, z[1]), (0, z[1])], "servery", "Catering Kitchen", "870", door=[(8.4, 25.2), (15.6, 25.2)], furnish=lambda R: F.kitchen(R), wall="int_tile_cream", opts=dict(axis=NW.ax))
    D.area([(0, 38.2), (9.3, 38.2), (9.3, 45.2), (0, 45.2)], "commons", "West Gathering", floor="int_carpet_taupe", ceil=OPEN, ceil_h=0, wall=WHITE, light=dict(kind="globe", step=2.7, k=3.8), furnish=rug_lounge)
    # ---- north-west wing: machines
    D.room(NW.quad(9.8, -5, 28.6, 21.5), "mech", "Mechanical Penthouse", "860", door=[tuple(NW(11.2, 21.5)), tuple(NW(27.2, 21.5))], w=1.6, wall=WHITE, ceil_h=0, floor=CONC, light=strip(3.8, 5.0), furnish=machines, opts=dict(axis=NW.ax, no_ducts=True))
    # ---- north-east: the executive suite
    D.room([tuple(NW(28.6, -5)), (45.2, -2), tuple(NE(3.2, 20.0)), tuple(NE(3.2, 24.4)), tuple(NW(31.9, 7.4)), tuple(NW(28.6, 7.4))], "openoffice", "Executive Office", "850", door=tuple(NE(3.2, 22.0)), **small(NW.ax, floor="int_carpet_taupe", ceil_h=3.2))
    cut = [20.0] + [NE.cutb(D, t, -4, 2.6) for t in (16.8, 13.6, 10.4)] + [NE.cutb(D, 6.6, -4, 2.6)]
    for i in range(4):
        D.room(NE.quad(-6, cut[i], 2.4, cut[i + 1]), "office" if i < 3 else "conference", ("Hoteling Office", "Hoteling Office", "Workroom", "Video Conference")[i], "851" + "ABCD"[i], door=tuple(NE(2.4, cut[i] - 1.0)), **small(NE.ax, floor="int_carpet_taupe"))
    D.room([tuple(NE(-6, 6.6)), tuple(NE(6.6, 6.6)), tuple(NE(6.6, -3)), tuple(NE(-6, -3))], "office", "Corner Office", "855", door=tuple(NE(3.4, 6.6)), **small(NE.ax, floor="int_carpet_taupe", wall=WHITE, accent=("int_wood_birch", "long"), ceil_h=3.2))
    D.room(NE.quad(4.4, 20.0, 9.4, 13.0), "kitchen", "Suite Pantry", "848", door=tuple(NE(4.4, 14.4)), **back(NE.ax))
    D.room(NE.quad(9.4, 20.0, 14.6, 13.0), "storage", "Chairs and Tables", "846", door=tuple(NE(11.0, 20.0)), **back(NE.ax))
    D.room(NE.quad(4.4, 13.0, 14.6, 6.6), "conference", "Board Room", "844", door=[tuple(NE(4.4, 11.4)), tuple(NE(13.2, 6.6))], **small(NE.ax, floor="int_carpet_taupe", ceil_h=3.2, accent=("int_wood_birch", "long")))
    D.area(NE.quad(6.6, 6.6, 17.0, -3), "commons", "Executive Reception", floor="int_carpet_taupe", ceil=WHITE, ceil_h=3.4, wall="int_wood_birch", light=dict(kind="globe", step=2.6, k=4.0), furnish=reception)
    # ---- the hall for events
    D.room(NE.quad(17.0, 20.0, 33.8, -3), "seminar", "EXP Space", "840", door=[tuple(NE(18.8, 20.0)), tuple(NE(31.8, 20.0)), tuple(NE(33.8, 16.0)), tuple(NE(33.8, 6.0)), tuple(NE(17.0, 3.0))], w=1.8, glass=True, floor="int_carpet_navy", wall=DARK, ceil=OPEN, ceil_h=0,
           light=strip(3.2, 5.4), furnish=exp_space, opts=dict(axis=NE.ax, glass_top=3.4))
    # ---- south: the faculty club behind the glass of the terrace
    D.area([(22.4, 45.0), (39.4, 45.0), (39.4, 52.4), (45, 60), (40, 67), (22.4, 67)], "commons", "Faculty Club", floor=TERR, ceil=WHITE, ceil_h=3.6, wall="int_wall_cream", light=dict(kind="pendant", step=3.0, k=4.4), furnish=club_room)
    D.room([(11.8, 55.4), (22.4, 55.4), (22.4, 67), (11.8, 67)], "dining", "Private Dining Room", "812", door=[(20.8, 55.4), (22.4, 58.2)], w=1.6, glass=True, floor="int_carpet_taupe", ceil=WHITE, ceil_h=3.2, wall="int_wall_cream", furnish=lambda R: (S.rounds(R, "table_round", ("chair_shell_yellow", "chair_shell_black"), 4, 2.9), S.things(R, "plant_pot", "screen_tv", n=1)))
    D.room([(-2, 55.4), (11.8, 55.4), (11.8, 67), (-2, 67)], "kitchen", "Club Kitchen", "814", door=[(10.4, 55.4), (11.8, 58.0)], **back())
    D.area([(39.4, 43.4), (56.4, 43.4), (56.4, 52), (39.4, 54)], "commons", "Terrace Lounge", floor="int_floor_grey", ceil="metal_panel_dark", ceil_h=0, wall=PANEL, light=dict(kind="globe", step=2.8, k=4.0), furnish=lounge)
    D.area([(62.8, 41.0), (76, 41.0), (76, 50), (62.8, 50)], "commons", "Terrace Corner", floor="int_floor_grey", ceil="metal_panel_dark", ceil_h=0, wall=PANEL, light=dict(kind="globe", step=2.8, k=4.0), furnish=lounge)
    D.entries(depth=0)
    D.columns([(40.0, 44.0), (47.6, 44.0), (55.0, 44.0), (29.0, 47.6), (29.0, 55.4)], 0.5, PANEL, True)
    D.inlay(K.disc(*ORBIT, 3.3, 40), TERR)
    fl.fittings += [recesses, timber_wall]


class Raised:
    """The room as something sees it that stands on a plinth: the floor is h higher, the place is taken already."""

    def __init__(self, R, h):
        self.R, self.y = R, R.y + h

    def __getattr__(self, k):
        return getattr(self.R, k)

    def put_box(self, *a, **k):
        return True


def foyer(R):
    """Machines of the students on plinths, a round bench below a swarm of drones, high tables in front of the event hall."""
    B, m, y = R.B, R.mesh, R.y
    for a0, a1 in ((20, 160), (200, 340)):
        K.curved_sofa(R, ORBIT, 1.35, a0, a1, ("int_fabric_charcoal", "int_fabric_mustard", "int_fabric_charcoal"), inside=False)
    for i in range(15):
        t, h = i * 0.92, 2.35 + i * 0.115
        q = np.array(ORBIT) + (0.5 + 0.09 * i) * np.array((math.cos(t), math.sin(t)))
        drone(m, q, y + h, t + 1.3, 0.24, "drywall_yellow" if i % 5 == 0 else "metal_white")
        m.tube("metal_brushed", (q[0], y + h + 0.09, q[1]), (q[0], y + 4.85, q[1]), 0.004, 3)
    for p, a, w, d, thing, text in (((45.3, 23.6), 0.16, 2.0, 2.3, rover, "ROVER"), ((44.7, 29.4), 0.16, 1.2, 1.6, walker, "WALKER"), ((38.6, 30.2), -0.42, 1.2, 2.7, torpedo, "GLIDER"), ((46.4, 37.6), 0.16, 1.2, 1.6, walker, "WALKER II")):
        if not R.put_box(p, w, d, a, 1.9, 0.5):
            continue
        r, f = right(a), fwd(a)
        g = Polygon([np.array(p) + r * u * w / 2 + f * v * d / 2 for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        K.prism(B, R.key, g, y, y + 0.36, "metal_white", "metal_white", tag=TAG["metal"])
        thing(Raised(R, 0.36), p, a)
        for sg in (-1, 1):
            n = r * sg
            B.sign(m, text, np.array(p) + n * (w / 2 + 0.003), np.array((n[1], -n[0])), y + 0.2, 0.12, "int_text_dark")
        B.light(p[0], y + R.h - 0.5, p[1], R.key, 3.5, 8.0, None, (0.3, 0.3))
    for s in (22.2, 25.2, 28.4):
        p = NE(s, 21.7)
        if R.put("table_high", p, 0.16):
            for u in (-0.62, 0.62):
                R.put("stool_bar", p + NE.u * u, 0.2, pad=-0.03)
    R.reserve(NW(19.26, 21.75), 13.2, 0.36, math.atan2(NW.u[1], NW.u[0]), 3.3)
    halls(R)


def timber_wall(fl):
    """Upright slats in front of the machines, EXP in large letters on them."""
    B, y, m = fl.b, fl.y, fl.b.mesh(fl.level)
    a = math.atan2(NW.u[1], NW.u[0])
    for u in np.arange(12.9, 25.7, 0.16):
        c = NW(u, 21.5 + 0.07 + 0.035)
        m.box("int_wood_amber", c[0], c[1], y + 0.12, y + 3.3, 0.08, 0.07, a, "")
    c = NW(19.26, 21.5 + 0.07 + 0.04)
    for k, h, mat in ((0.04, 0.08, "metal_black"), (3.3, 0.06, "metal_black")):
        m.box(mat, c[0], c[1], y + k, y + k + h, 12.9, 0.09, a, "")
    B.col.box(c[0], c[1], y, y + 3.36, 12.9, 0.09, a, TAG["wood"])
    q = NW(19.26, 21.5 + 0.07 + 0.035)
    m.box("int_glow_white", q[0], q[1], y + 3.36, y + 3.385, 12.8, 0.05, a, "")
    f = NW(19.26, 21.5 + 0.07 + 0.074)
    B.sign(m, "EXP", f, NW.u, y + 1.95, 1.5, "int_text_white")
    for u in (14.5, 17.7, 20.9, 24.1):
        p = NW(u, 22.3)
        B.light(p[0], y + 3.5, p[1], fl.level, 3.4, 8.0, None, (0.6, 0.2))


def machines(R):
    """Air handlers in two rows, pumps, tanks and pipes."""
    B, m, y = R.B, R.mesh, R.y
    a = math.atan2(NW.u[1], NW.u[0])
    for i, (u, v, w, d) in enumerate(((14.6, 5.2, 6.4, 2.6), (23.2, 5.2, 6.4, 2.6), (14.6, 11.6, 6.4, 2.6), (23.2, 11.6, 6.4, 2.6))):
        p = NW(u, v)
        if not R.put_box(p, w, d, a, 2.9, 0.2):
            continue
        r, f = right(a), fwd(a)
        R.solid_box("metal_grey", p, 0, 0.18, w - 0.1, d - 0.1, a, mark=False)
        R.solid_box("metal_white", p, 0.18, 2.7, w, d, a, mark=False, skip="")
        for s in np.arange(-w / 2 + 0.8, w / 2, 1.6):
            for sg in (-1, 1):
                q = p + r * s + f * sg * (d / 2 + 0.006)
                m.box("metal_grey", q[0], q[1], y + 0.4, y + 2.4, 1.1, 0.014, a, "")
                q = p + r * (s + 0.42) + f * sg * (d / 2 + 0.03)
                m.box("metal_black", q[0], q[1], y + 1.3, y + 1.5, 0.04, 0.05, a, "")
        for s in (-w * 0.3, w * 0.3):
            q = p + r * s
            m.box("metal_galvanized", q[0], q[1], y + 2.7, y + R.h - 0.05, 1.1, 0.9, a, "tb")
        B.sign(m, f"AHU-{i + 1}", p + f * -(d / 2 + 0.016), r, y + 2.55, 0.12, "int_text_dark")
    for u in (11.4, 12.6, 13.8, 15.0):
        p = NW(u, 17.6)
        if R.put_box(p, 0.9, 0.9, a, 2.0, 0.1):
            m.cylinder("int_metal_teal" if u < 13 else "metal_white", p[0], p[1], y + 0.12, y + 1.9, 0.42, 18)
            m.disc("metal_white", p[0], y + 1.9, p[1], 0.42, 18, True)
            m.cylinder("metal_grey", p[0], p[1], y, y + 0.12, 0.3, 12)
            B.col.box(p[0], p[1], y, y + 1.9, 0.76, 0.76, a, TAG["metal"])
            m.tube("int_metal_teal", (p[0], y + 1.9, p[1]), (p[0], y + 3.9, p[1]), 0.06, 8)
    for v, mat, rr in ((17.4, "int_metal_teal", 0.09), (17.7, "int_metal_orange", 0.09), (8.3, "metal_galvanized", 0.16), (8.8, "metal_red", 0.05)):
        p, q = NW(10.2, v), NW(28.2, v)
        m.tube(mat, (p[0], y + 3.9, p[1]), (q[0], y + 3.9, q[1]), rr, 10)
    S.things(R, "server_rack", "cabinet_file", "workbench", "shelf_lab", "extinguisher", n=2)
    S.things(R, "carton_stack_a", n=2)
    crates(R, 2)
    R.containers(1, 1)


def reception(R):
    S.soft(R, ("grey",))
    R.put("desk_front", NE(15.6, 4.2), math.atan2(-NE.u[0], NE.u[1]))
    S.things(R, "plant_pot", n=3)
    S.things(R, "trash_bin", n=1)


def exp_space(R):
    """Event hall: a wall of screens, chairs in rows."""
    B, m, y = R.B, R.mesh, R.y
    e = NE(17.0, 11.5) + NE.u * 0.09
    a = math.atan2(NE.v[1], NE.v[0])
    for i in range(6):
        for j in range(3):
            p = NE(17.12, 7.4 + 1.45 * i + 0.72)
            d = NE.v
            m.vrect("screen_on", p - d * -0.71, p + d * -0.71, y + 0.9 + j * 0.84, y + 0.9 + j * 0.84 + 0.82)
    c = NE(17.09, 7.4 + 1.45 * 3)
    m.box("metal_black", c[0], c[1], y + 0.84, y + 3.46, 8.8, 0.05, a, "")
    stage = NE.quad(17.3, 16.6, 19.4, 6.8)
    K.prism(B, R.key, stage, y, y + 0.32, "wood_oak", "wood_oak", tag=TAG["wood"])
    R.take_poly(stage, 0.32)
    B.prop("podium", *NE(18.6, 7.8), math.atan2(NE.u[0], -NE.u[1]) + math.pi, y + 0.32, R.key)
    B.col.box(*NE(18.6, 7.8), y + 0.32, y + 1.6, 0.7, 0.55, 0, TAG["wood"])
    face = math.atan2(-NE.u[0], NE.u[1])
    for s in np.arange(22.0, 31.6, 1.05):
        for t in np.arange(3.4, 18.0, 0.62):
            if abs(t - 11.0) < 0.75 or R.rnd.random() < 0.06:
                continue
            R.put("chair_cafe_black" if int(s * 3) % 2 else "chair_cafe_black", NE(s, t), face, pad=-0.03)
    S.things(R, "plant_pot", "trash_bin", "screen_tv", n=2)


def club_room(R):
    """Square tables with yellow and grey chairs, sofas at the glass."""
    x0 = R.sub(Polygon([(23.4, 46.4), (38.6, 46.4), (38.6, 52), (37, 58), (34, 62), (23.4, 62)]))
    y = R.y
    for p, i, j in S.cells(x0, 2.7, 2.7, 0.4):
        if K.table(R, p, 0.785 if (i + j) % 2 else 0.0, 0.95, 0.95, 0.74, "int_wood_birch", "metal_black"):
            a = 0.785 if (i + j) % 2 else 0.0
            for k in range(4):
                b = a + k * math.pi / 2
                R.put("chair_shell_yellow" if (i + j + k) % 3 == 0 else "chair_shell_black" if (k + i) % 2 else "chair_cafe_white", np.asarray(p) + fwd(b) * 0.82, b + math.pi, pad=-0.05)
    S.things(R, "plant_pot", n=3)
    S.things(R, "trash_bin", n=1)
    S.window_bar(R, top="int_wood_birch")


def downlights(R):
    """Small round lamps in the dark ceiling."""
    x0, z0, x1, z1 = R.net.bounds
    top, inner = R.s.top, R.net.buffer(-0.45).difference(shapely.union_all(RECESS).buffer(0.4))
    for i, x in enumerate(np.arange(x0 + 0.9, x1, 1.6)):
        for j, z in enumerate(np.arange(z0 + 0.9, z1, 1.6)):
            if shapely.contains_xy(inner, x, z):
                R.mesh.cylinder("metal_white", x, z, top - 0.016, top, 0.085, 10)
                R.mesh.disc("light_panel", x, top - 0.015, z, 0.08, 10, False)
                if (i + j) % 2 == 0:
                    R.B.light(x, top - 0.12, z, R.key, 3.4, 8.0, None, (0.2, 0.2))


def recesses(fl):
    """White funnels in the dark ceiling: from an oval up to a round skylight, one over the stair, one over the bench."""
    B, y0, y1, m = fl.b, fl.y + LOW, fl.y + fl.H - 0.06, fl.b.mesh(fl.level)
    n = 56
    for g, c, r in ((RECESS[0], (31.9, 37.3), 1.25), (RECESS[1], (ORBIT[0] + 0.5, ORBIT[1] - 0.2), 0.95)):
        c, rim, low, nr = np.array(c), g.exterior, [], []
        t = np.linspace(0, 2 * math.pi, n + 1)
        e = np.stack([np.cos(t), np.sin(t)], 1)
        for d in e:
            q = shapely.get_coordinates(shapely.intersection(LineString([c, c + d * 9]), rim))[0]
            low.append(q)
            w = math.dist(q, c) - r
            k = math.hypot(w, y1 - y0)
            nr.append((-d[0] * (y1 - y0) / k, -w / k, -d[1] * (y1 - y0) / k))
        up = c + e * r
        pos = np.array([(q[0], y0, q[1]) for q in low] + [(q[0], y1, q[1]) for q in up])
        nrm = np.array(nr + nr)
        idx = np.array([v for i in range(n) for v in ((i, i + 1, n + 2 + i), (i, n + 2 + i, n + 1 + i))])
        uv = np.stack([np.tile(t * 2, 2), np.repeat([0.0, 1.0], n + 1)], 1)
        m.tris(WHITE, pos, nrm, uv, m._wind(pos, nrm, idx))
        m.flat("int_skylight", K.disc(*c, r, n), y1, False)
        K.prism(B, fl.level, g.buffer(0.09).difference(g), y0 - 0.05, y0 - 0.001, "metal_black", None, "metal_black", collide=False)
        for i in range(0, n, 7):
            a, b = low[i], low[(i + 7) % n]
            B.col.quad((a[0], y0, a[1]), (b[0], y0, b[1]), (up[(i + 7) % n][0], y1, up[(i + 7) % n][1]), (up[i][0], y1, up[i][1]), TAG.get("plaster", 0))
        B.light(c[0], y1 - 0.35, c[1], fl.level, 9.0, 15.0, (0.95, 0.97, 1.0), (1.4, 1.4))
        for a in range(0, 360, 90):
            q = c + (r + 0.7) * np.array((math.cos(math.radians(a)), math.sin(math.radians(a))))
            B.light(q[0], y0 + 0.1, q[1], fl.level, 2.4, 8.0, (0.95, 0.97, 1.0), (0.5, 0.5))


# ================================================================ the hung stair

def guard(B, key, P, y, posts=1.25, h=1.07, side=1):
    """Guard along a line of points: white posts and rail, a pane between them, a dark hand rail on the side one walks on (side 1: right of the line)."""
    m, C = B.mesh(key), B.col
    P = [np.asarray(p, float) for p in P]
    run = 0.0
    for i, (a, b) in enumerate(zip(P, P[1:])):
        L = math.dist(a, b)
        if L < 0.02:
            continue
        d = (b - a) / L
        n, yaw = np.array((-d[1], d[0])), math.atan2(d[1], d[0])
        c = (a + b) / 2
        m.box("metal_white", c[0], c[1], y + h - 0.045, y + h, L + 0.012, 0.07, yaw, "lr" if 0 < i < len(P) - 2 else "")
        u, v = a + n * side * 0.075, b + n * side * 0.075
        m.tube("metal_black", (u[0], y + 0.93, u[1]), (v[0], y + 0.93, v[1]), 0.019, 7)
        if i == 0 or run >= posts:
            run = 0.0
            m.box("metal_white", a[0], a[1], y, y + h - 0.045, 0.045, 0.045, yaw, "tb")
            u = a + n * side * 0.04
            m.box("metal_black", u[0], u[1], y + 0.91, y + 0.945, 0.02, 0.08, yaw, "")
        run += L
        g = n * 0.006
        m.vrect("glass_tinted", a + g, b + g, y + 0.07, y + h - 0.06)
        m.vrect("glass_tinted", b - g, a - g, y + 0.07, y + h - 0.06)
        C.wall(a, b, y, y + h, 0.06, TAG["glass"])
    b, a = P[-1], P[-2]
    yaw = math.atan2(*(b - a)[::-1])
    m.box("metal_white", b[0], b[1], y, y + h - 0.045, 0.045, 0.045, yaw, "tb")


def guard_slope(B, key, p, q, y, y1, side, k=3):
    """The same guard along a flight, from p (y) to q (y1)."""
    m, p, q = B.mesh(key), np.asarray(p, float), np.asarray(q, float)
    L = math.dist(p, q)
    d = (q - p) / L
    n = np.array((-d[1], d[0]))
    A = lambda s, h, o=0.0: np.array((p[0] + d[0] * s + n[0] * o, y + (y1 - y) * s / L + h, p[1] + d[1] * s + n[1] * o))
    m.beam("metal_white", A(0, 1.05), A(L, 1.05), 0.07, 0.045)
    m.tube("metal_black", A(0, 0.93, side * 0.075), A(L, 0.93, side * 0.075), 0.019, 7)
    for i in range(k + 1):
        s = min(max(L * i / k, 0.03), L - 0.03)
        a = A(s, 0)
        m.beam("metal_white", a, a + (0, 1.03, 0), 0.045, 0.045, skip="e")
    for i in range(k):
        s0, s1 = L * i / k, L * (i + 1) / k
        for sg in (1, -1):
            o = sg * 0.006
            c = (A(s0, 0.09, o), A(s1, 0.09, o), A(s1, 1.0, o), A(s0, 1.0, o))
            m.quad("glass_tinted", *(c if sg > 0 else (c[1], c[0], c[3], c[2])), (n[0] * sg, 0, n[1] * sg), ((s0, 0.9), (s1, 0.9), (s1, 0), (s0, 0)))
    B.col.quad(A(0, 0), A(L, 0), A(L, 1.07), A(0, 1.07), TAG["glass"])


def hung_stair(B):
    """Six runs of white steel in the oval, from level 2 to level 7, each half landing on steel rods that come down from the roof."""
    lv = [l for l in range(2, 8)]
    look = dict(tread=TERR, side="metal_white", rails="", rise=0.18, lip=0.035, nose=0.03, edge="rubber_black", riser=TERR)
    ring_ = K.ring(CC[0], CC[1], 2.0 - HW, 2.0 + HW, -111.9, 90, 16)
    outer = K.arc(CC[0], CC[1], 2.0 + HW - 0.05, -111.9, 90, 14)
    inner = K.arc(CC[0], CC[1], 2.0 - HW + 0.05, -111.9, 90, 7)
    rods = [tuple(CC + (2.0 + HW + 0.045) * np.array((math.cos(math.radians(a)), math.sin(math.radians(a))))) for a in (-104, -64, -24, 16, 50, 84)]
    top = B.floors[8].y + B.floors[8].H - 0.02
    for i in lv[:-1]:
        y0, y1 = B.floors[i].y, B.floors[i + 1].y
        h = (y0 + y1) / 2
        m = B.mesh(i)
        K.flight(B, i, A0, A1, 2 * HW, y0, h, **look)
        K.flight(B, i, B0, B1, 2 * HW, h, y1, **look)
        for p, q, a, b in ((A0, A1, y0, h), (B0, B1, h, y1)):
            r = np.array((-(q - p)[1], (q - p)[0])) / RUN * (HW - 0.03)
            for sg in (-1, 1):
                guard_slope(B, i, p + r * sg, q + r * sg, a + 0.14, b + 0.04, -sg)
        K.slab(B, i, ring_, h, 0.2, TERR, "metal_white", "metal_white")
        guard(B, i, outer, h, 1.2, side=1)
        guard(B, i, inner[::-1], h, 1.0, side=1)
        t = K.path(K.arc(CC[0], CC[1], 2.0 + HW - 0.03, -100, 80, 16), 0.035)
        K.prism(B, i, t, h - 0.225, h - 0.2, "int_glow_white", None, "int_glow_white", collide=False)
        for a in (-70, 0, 60):
            q = CC + 2.0 * np.array((math.cos(math.radians(a)), math.sin(math.radians(a))))
            B.light(q[0], h - 0.3, q[1], i, 2.4, 8.0, None, (0.5, 0.5))
        for r in rods:                                                   # shoe where the rod holds the landing
            m.box("metal_white", r[0], r[1], h - 0.24, h - 0.02, 0.07, 0.07, 0, "")
    low = (B.floors[2].y + B.floors[3].y) / 2 - 0.24
    side = [(A0 + AD * RUN * 0.5 - AN * (HW + 0.09), 0.5), (B0 + (B1 - B0) * 0.5 + (0, HW + 0.09), 1.5)]
    for i in range(2, 9):
        fl = B.floors[i]
        y0, y1 = fl.y, fl.next_y if i < 8 else top
        for r in rods:
            B.mesh(i).tube("metal_brushed", (r[0], max(y0, low), r[1]), (r[0], y1, r[1]), 0.022, 7)
        for r, k in side:
            z = B.floors[2].y + 5.35 * k / 2 + (0.0 if k < 1 else 0.0)
            if y1 > z:
                B.mesh(i).tube("metal_brushed", (r[0], max(y0, z - 0.1), r[1]), (r[0], y1, r[1]), 0.016, 6)
    # guards and white edges of the openings
    rim = [tuple(p) for p in np.array(LineString(RIM).segmentize(0.8).coords)]
    out = LineString(RIM).offset_curve(0.06) if LineString(RIM).offset_curve(0.06).distance(Point(CC)) > LineString(RIM).distance(Point(CC)) else LineString(RIM).offset_curve(-0.06)
    R0 = [tuple(p) for p in out.coords]
    if math.dist(R0[0], RIM[0]) > 1:
        R0 = R0[::-1]
    west_ = [(B1[0] - 0.05, B0[1] - HW), tuple(A0 + AN * HW - AD * 0.05)]
    for i in range(3, 9):
        fl = B.floors[i]
        y = fl.y
        start = tuple(A0 - AN * HW - AD * 0.06)
        end = (B1[0] - 0.06, B0[1] + HW)
        guard(B, i, [start, *R0[:1], *R0[1:], (B1[0] - 0.06, R0[-1][1]), end], y, 1.25, side=-1)
        guard(B, i, west_, y, 9, side=-1)
        if i == 7:
            guard(B, i, [west_[1], start], y, 9, side=-1)
        if i == 8:
            guard(B, i, [end, west_[0]], y, 9, side=-1)
            guard(B, i, [west_[1], start], y, 9, side=-1)
        lip = HOLE.difference(HOLE.buffer(-0.09)).difference(LineString([GATE_A[0], GATE_A[1], GATE_B[0], GATE_B[1]]).buffer(0.13, cap_style="flat"))
        for g in polygons(lip):
            if g.area > 0.02:
                K.prism(B, i, g, y - 0.52, y - 0.002, "metal_white", "metal_white", None, collide=False)
                K.prism(B, i, g, y - 0.56, y - 0.52, "int_glow_white", "", "int_glow_white", collide=False)
        for a in (-90, -30, 30, 80):
            q = CC + 3.0 * np.array((math.cos(math.radians(a)), math.sin(math.radians(a))))
            B.light(q[0], y - 0.65, q[1], i - 1, 1.8, 7.0, None, (0.4, 0.4))


# ================================================================ Columbus Avenue lobby and high bay

def columbus_stair(B):
    """Straight stair from the avenue up to level 2 with a landing half way."""
    x0, x1, head, foot = FLIGHT
    x, w = (x0 + x1) / 2, x1 - x0
    y0, y1 = B.floors[1].y, B.floors[2].y
    h = (y0 + y1) / 2
    look = dict(tread=TERR, side=PANEL, rails="lr", style="glass", rise=0.17, lip=0.04, nose=0.03, edge="rubber_black", riser=TERR)
    m0, m1 = foot - 3.7, head + 3.7
    K.flight(B, 1, (x, foot), (x, m0), w, y0, h, **look)
    K.flight(B, 1, (x, m1), (x, head), w, h, y1, **look)
    K.slab(B, 1, rect(x0 - 0.045, m1, x1 + 0.045, m0), h, 0.22, TERR, PANEL, PANEL, [((x0, m0), (x0, m1)), ((x1, m1), (x1, m0))], "glass")
    y = B.floors[2].y + 3.75
    K.baffles(Slats(B, 2), Polygon(CREST).intersection(rect(20, 40, 30, 62)).buffer(-0.2, join_style="mitre"), y, 0.14, 0.24, 0.0, "int_wood_amber", 0.09)
    for z in (47.0, 50.5, 54.0, 57.5):
        for x in (23.9, 26.3):
            B.light(x, y - 0.1, z, 2, 4.6, 12.0, None, (0.6, 0.6))
            B.mesh(2).box("light_panel", x, z, y - 0.012, y + 0.02, 0.12, 1.5, 0, "")


def high_bay_parts(B):
    """Columns, crane, netting, lamps and the folding glass door of the high bay."""
    f1, f2 = B.floors[1], B.floors[2]
    m1, m2, C = B.mesh(1), B.mesh(2), B.col
    y, top = f1.y, f2.y + f2.H
    zs = (50.0, 59.3)
    col = lambda x, z: (steel(m1, x, z, y, f2.y), steel(m2, x, z, f2.y, top), C.box(x, z, y, top, 0.32, 0.32, 0, TAG["metal"]))
    for x in (28.3, 37.4, 47.0, 56.6):
        for z in zs:
            col(x, z)
    col(66.6, 50.0)
    col(66.6, 59.3)
    # runway beams
    yb = f2.y + 2.55
    for z, s in ((zs[0] + 0.42, 1), (zs[1] - 0.42, -1)):
        ibeam(m2, (28.0, z), (67.0, z), yb, 0.6, 0.3, "bld_crane_yellow")
        m2.box("metal_black", 47.5, z, yb, yb + 0.05, 39.0, 0.06, 0, "b")
        for x in (28.3, 37.4, 47.0, 56.6, 66.6):
            m2.box("bld_crane_yellow", x, z - s * 0.2, yb - 0.85, yb - 0.6, 0.24, 0.5, 0, "")
    # bridge with trolley and hook
    bx, z0, z1 = 49.6, zs[0] + 0.42, zs[1] - 0.42
    for x in (bx - 0.7, bx + 0.7):
        m2.box("bld_crane_yellow", x, (z0 + z1) / 2, yb + 0.12, yb + 0.82, 0.34, z1 - z0 + 0.5, 0, "")
        for sg in (-1, 1):
            B.sign(m2, "12 TON", (x + sg * 0.172, 54.6), (0, -sg), yb + 0.47, 0.34, "int_text_dark")
    for z in (z0, z1):
        m2.box("metal_black", bx, z, yb + 0.05, yb + 0.4, 2.4, 0.26, 0, "")
    tz = 53.0
    m2.box("metal_grey", bx, tz, yb + 0.82, yb + 1.2, 1.8, 0.9, 0, "")
    m2.box("drywall_grey", bx + 0.2, tz + 0.1, yb + 1.2, yb + 1.6, 0.8, 0.6, 0, "b")
    for a in (-0.09, 0.09):
        m2.tube("metal_black", (bx + a, yb + 0.85, tz), (bx + a, f1.y + 4.0, tz), 0.012, 5)
    m1.box("bld_crane_yellow", bx, tz, f1.y + 3.55, f1.y + 4.0, 0.34, 0.2, 0, "")
    for i in range(6):
        a0, a1 = math.radians(-60 + i * 48), math.radians(-60 + (i + 1) * 48)
        p = lambda a: (bx + 0.13 * math.cos(a), f1.y + 3.33 - 0.13 * math.sin(a), tz)
        m1.tube("metal_black", p(a0), p(a1), 0.03, 7)
    m1.tube("metal_black", (bx, f1.y + 3.42, tz), (bx, f1.y + 3.56, tz), 0.03, 7)
    m2.tube("plastic_black", (bx + 1.1, yb + 0.1, 57.0), (bx + 1.1, f1.y + 1.5, 57.0), 0.012, 5)
    m1.box("bld_crane_yellow", bx + 1.1, 57.0, f1.y + 1.15, f1.y + 1.5, 0.09, 0.07, 0, "")
    # lamps
    for x in np.arange(31.0, 68.0, 5.2):
        for z in (52.3, 55.6, 61.4):
            if Polygon(BAY).intersection(f2.outline).buffer(-0.5).contains(Point(x, z)) and abs(x - bx) > 1.4:
                K.hang(B, 2, x, z, top, f2.y + 3.9, 0.3, 0.28, 13.0, 14.0, "metal_black")
    # netting of the flying cage
    x0, z0, x1, z1, h = CAGE
    ytop = y + h
    for mm, a, b in ((m1, y, f2.y), (m2, f2.y, ytop)):
        for p in ((x0, z0), (x1, z0), (x0, z1), (x1, z1), ((x0 + x1) / 2, z0), ((x0 + x1) / 2, z1)):
            mm.box("metal_black", p[0], p[1], a, b, 0.09, 0.09, 0, "b")
        for p, q in (((x0, z0), (x1, z0)), ((x0, z1), (x1, z1)), ((x1, z0), (x1, z1)), ((x0, z0), (x0, z1 - 2.0))):
            net(mm, p, q, a + 0.05, b, 0.32, 0.014)
    net(m2, (x0, z1 - 2.0), (x0, z1), f2.y, ytop, 0.32, 0.014)
    net(m1, (x0, z1 - 2.0), (x0, z1), y + 2.5, f2.y, 0.32, 0.014)
    for p, q in (((x0, z0), (x1, z0)), ((x0, z1), (x1, z1)), ((x1, z0), (x1, z1)), ((x0, z0), (x0, z1))):
        c = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        m2.box("metal_black", c[0], c[1], ytop - 0.05, ytop + 0.04, abs(q[0] - p[0]) + 0.09, abs(q[1] - p[1]) + 0.09, 0, "")
    for p, q in (((x0, z0), (x1, z0)), ((x0, z1), (x1, z1)), ((x1, z0), (x1, z1)), ((x0, z0), (x0, z1 - 2.0))):
        C.wall(np.array(p), np.array(q), y, ytop, 0.08, TAG["fabric"])
    # frames of the folding glass door towards the avenue
    zf = 63.45
    for x in np.linspace(41.4, 48.6, 7):
        m1.box("metal_black", x, zf, y, y + 3.45, 0.09, 0.12, 0, "b")
    for k in (0.0, 1.15, 2.3, 3.33):
        m1.box("metal_black", 45.0, zf, y + k, y + k + 0.1, 7.2, 0.08, 0, "b" if k == 0 else "")
    for i in range(12):
        m1.box("drywall_yellow" if i % 2 else "rubber_black", 41.7 + i * 0.6, 62.95, y + 0.001, y + 0.005, 0.6, 0.22, 0, "b")
    C.box(45.0, zf, y, y + 3.4, 7.2, 0.12, 0, TAG["glass"])


def steel(m, x, z, y0, y1, s=0.32, t=0.03, mat="metal_black"):
    """H-section column."""
    for a in (-s / 2, s / 2):
        m.box(mat, x, z + a, y0, y1, s, t, 0, "tb")
    m.box(mat, x, z, y0, y1, t, s, 0, "tb")


def ibeam(m, p, q, y, h, w, mat):
    """Rolled beam from p to q with its upper side at y."""
    c, L = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), math.dist(p, q)
    a = math.atan2(q[1] - p[1], q[0] - p[0])
    m.box(mat, *c, y - 0.05, y, L, w, a, "")
    m.box(mat, *c, y - h, y - h + 0.05, L, w, a, "")
    m.box(mat, *c, y - h + 0.05, y - 0.05, L, 0.04, a, "tb")
