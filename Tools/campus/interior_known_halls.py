"""Known rooms of the halls of residence: proctor desks and lounges, the event floor of East Village, the institute in West Village F,
the dining pavilion of Stetson West, the classrooms of West Village G. Sources and what is our own: docs/research/interiors.md.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

import interior_food as E
import interior_furnish as F
import interior_generic as G
import interior_kit as K
import interior_programs as pr
import interior_props as props
import interior_sets as T
from interior_builder import Builder
from interior_geom import TAG, fwd, polygons, right, yaw_of
from interior_hero import Draw
from interior_layout import Spec as S
from interior_propset import bevel
from interior_room import obb

WHITE, OAK, WALNUT, SLATE = "drywall_white", "wood_panel_oak", "wood_panel_walnut", "int_slate_tile"
DAY, WARM = (1.0, 0.95, 0.88), (1.0, 0.9, 0.76)
HALLS = dict(G.DORM, frame="metal_grey", rail="glass", door="door_wood")


# ---------------------------------------------------------------- small helpers

def side(R, d, low=0.85, high=2.1, need=1.0):
    """The wall on one side of the room (n s w e, plan axes) with its longest free stretch: (edge, from, to)."""
    n = np.array(dict(n=(0, 1), s=(0, -1), w=(1, 0), e=(-1, 0))[d], float)
    best = None
    for e in R.walls(need):
        if e.n @ n > 0.9:
            for a, b in e.free(low, high, 0.1):
                if best is None or b - a > best[2] - best[1]:
                    best = (e, a, b)
    return best


def words(R, text, wall, y=2.2, h=0.2, mat="int_text_dark", at=0.5, off=0.02):
    """Lettering on a wall (edge, from, to), as large as h but not wider than the free stretch."""
    e, a, b = wall
    k = min(1.0, (b - a - 0.3) / max(R.B.wide(text, h), 1e-3))
    R.B.sign(R.mesh, text, e.at(a + (b - a) * at, off), -right(e.yaw), R.y + y, h * k, mat)


def panel(R, wall, y0, y1, mat, t=0.03):
    """Flat cladding on a stretch of wall."""
    e, a, b = wall
    p = e.at((a + b) / 2, t / 2 + 0.004)
    R.mesh.box(mat, p[0], p[1], R.y + y0, R.y + y1, b - a, t, e.yaw, "k")


def slot(R, p, q, w=0.24, k=4.0, color=DAY, y=None):
    """Line of light in the ceiling from p to q."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    d, c, y = (q - p) / L, (p + q) / 2, R.s.top if y is None else y
    a = math.atan2(d[1], d[0])
    R.mesh.box("metal_white", c[0], c[1], y - 0.03, y, L + 0.08, w + 0.08, a, "tb")
    R.mesh.box("light_panel", c[0], c[1], y - 0.028, y - 0.01, L, w, a, "tlrfk")
    n = max(1, round(L / 2.2))
    for i in range(n):
        o = p + d * L * (i + 0.5) / n
        R.B.light(o[0], y - 0.08, o[1], R.key, k, 9.0, color, (min(1.9, L / n), w), yaw=a)


def slots(step=2.6, along="x", L=2.4, gap=1.4, k=4.0, w=0.24, color=DAY, margin=0.5):
    """Ceiling light for a room: rows of such lines along x, z or the room's own axis."""
    def f(R):
        d, n = (R.d, R.n) if along == "room" else (np.array([1.0, 0.0]), np.array([0.0, 1.0])) if along == "x" else (np.array([0.0, 1.0]), np.array([1.0, 0.0]))
        c = shapely.get_coordinates(R.net)
        (u0, u1), (v0, v1) = ((x.min() + margin, x.max() - margin) for x in (c @ d, c @ n))
        nu, nv = max(1, round((u1 - u0 + gap) / (L + gap))), max(1, round((v1 - v0) / step))
        net = R.net.buffer(-0.25)
        for i in range(nu):
            for j in range(nv):
                p = d * (u0 + (u1 - u0) * (i + 0.5) / nu) + n * (v0 + (v1 - v0) * (j + 0.5) / nv)
                a, b = p - d * L / 2, p + d * L / 2
                if net.covers(LineString([a, b])):
                    slot(R, a, b, w, k, color)
    return f


def spots(R, pts, y=None, k=3.4, every=1, r=0.09, rng=7.0, color=WARM):
    """Round downlights."""
    y = R.s.top if y is None else y
    for i, (x, z) in enumerate(pts):
        R.mesh.disc("light_warm", x, y - 0.014, z, r, 12, False)
        R.mesh.cylinder("metal_white", x, z, y - 0.014, y, r + 0.018, 12)
        if i % every == 0:
            R.B.light(x, y - 0.06, z, R.key, k, rng, color, (0.3, 0.3))


def grid(g, step, edge=0.8):
    """Points of a square grid inside a polygon."""
    x0, z0, x1, z1 = g.bounds
    nx, nz = max(1, round((x1 - x0 - 2 * edge) / step) + 1), max(1, round((z1 - z0 - 2 * edge) / step) + 1)
    X = np.linspace(x0 + edge, x1 - edge, nx) if nx > 1 else [(x0 + x1) / 2]
    Z = np.linspace(z0 + edge, z1 - edge, nz) if nz > 1 else [(z0 + z1) / 2]
    k = g.buffer(-0.3)
    return [(float(x), float(z)) for x in X for z in Z if k.covers(Point(x, z))]


def painting(R, wall, w=1.6, h=1.1, y=1.0, seed=1, colors=("int_wall_coral", "int_wall_navy", "int_wall_mustard", "int_wall_cream", "int_wall_teal", "int_wall_plum"), at=0.5):
    """Abstract picture of our own: a pale ground with a few flat bars and blocks."""
    e, a, b = wall
    rnd, m, r = np.random.default_rng(seed), R.mesh, right(e.yaw)
    c = e.at(a + (b - a) * at, 0.02)
    m.box("wood_dark", c[0], c[1], R.y + y, R.y + y + h, w, 0.035, e.yaw, "k")
    o = c + e.n * 0.02
    m.box("int_wall_cream", o[0], o[1], R.y + y + 0.03, R.y + y + h - 0.03, w - 0.06, 0.006, e.yaw, "k")
    for i in range(7):
        ww, hh = rnd.uniform(0.12, 0.45) * w, rnd.uniform(0.1, 0.5) * h
        q = o + r * rnd.uniform(-(w - ww) / 2 + 0.05, (w - ww) / 2 - 0.05) + e.n * (0.004 + 0.0012 * i)
        y0 = R.y + y + rnd.uniform(0.05, h - hh - 0.05)
        m.box(colors[(seed + i) % len(colors)], q[0], q[1], y0, y0 + hh, ww, 0.003, e.yaw, "ktblr")


def racks(R, n=3, colors=("int_fabric_charcoal", "fabric_navy", "fabric_grey", "int_fabric_burgundy", "int_fabric_green", "fabric_tan", "int_fabric_mustard")):
    """Rails full of coats."""
    m, y = R.mesh, R.y
    a = 0.0 if R.W > R.D else math.pi / 2
    r, f = right(a), fwd(a)
    c = np.array(R.net.centroid.coords[0])
    L = min(max(R.W, R.D) - 2.4, 3.4)
    for i in range(n):
        p = c + f * (i - (n - 1) / 2) * 1.55
        if not R.put_box(p, L, 0.6, a, 1.7):
            continue
        for s in (-1, 1):
            q = p + r * s * (L / 2 - 0.05)
            m.box("metal_brushed", q[0], q[1], y, y + 1.68, 0.04, 0.04, a, "b")
            m.box("metal_brushed", q[0], q[1], y, y + 0.05, 0.05, 0.6, a, "b")
        u, v = p - r * (L / 2 - 0.05), p + r * (L / 2 - 0.05)
        m.beam("metal_brushed", (u[0], y + 1.66, u[1]), (v[0], y + 1.66, v[1]), 0.035, 0.035)
        s = -L / 2 + 0.25
        while s < L / 2 - 0.2:
            q, w = p + r * s, R.rnd.uniform(0.05, 0.09)
            if R.rnd.random() < 0.8:
                m.box(R.rnd.choice(colors), q[0], q[1], y + 1.6 - R.rnd.uniform(0.8, 1.15), y + 1.6, w, 0.44, a, "")
            s += w + R.rnd.uniform(0.02, 0.12)
        R.B.col.box(p[0], p[1], y, y + 1.68, L, 0.5, a, TAG["fabric"])


# ---------------------------------------------------------------- pieces that several halls share

def class_rows(to, chair="chair_cafe_black", pitch=2.0, wall=None, table="table"):
    """Teaching room whose tables all look at the wall on the side `to`."""
    def f(R):
        w = side(R, to, need=2.7)
        if w is None:
            return F.classroom(R)
        e, a, b = w
        m = F.front(R, e, a, b)
        if table == "table":
            F.seats(R, e, m, 2.7, "table", chair, pitch, 1.95)
        else:
            F.seats(R, e, m, 2.75, "seat", chair, 1.0, 0.76)
        others = [x for x in R.walls(2) if x is not e]
        R.on_wall("whiteboard_wall", others)
        F.posters(R, 2, others)
        R.on_wall("trash_bin", near=R.door_point())
    return f


def laundry(R):
    """Machines along the long walls, a table to fold on, carts, a drinks machine."""
    F.laundry(R)
    R.containers(3, 1)


def desk(R, near=None, yaw=None, name=None, mat=WALNUT, far=4.0, avoid=(), seat=-0.5):
    """Proctor desk in front of a clad wall. It stands where whoever comes in passes it, and never in the way. seat: where its chair stands, from the middle along the wall."""
    door = np.asarray(R.door_point() if near is None else near, float)
    cand = []
    for e in R.walls(3.0, ("wall", "outer")):
        if yaw is not None and abs(math.remainder(e.yaw - math.radians(yaw), 2 * math.pi)) > 0.4:
            continue
        for a, b in e.free(0.0, 2.4, 0.05):
            for s in np.arange(a + 1.85, b - 1.8, 0.2):
                p = e.at(s, 1.5)
                if R.free(R.box("desk_front", p, e.yaw, pad=0.05)) and R.free(R.box("chair_task", e.at(s, 0.62), e.yaw)):
                    d = float(np.hypot(*(p - door)))
                    cand.append((abs(d - far) + (1.5 if e.windows else 0), len(cand), e, a, b, s))
    if not cand:
        return desk_free(R, door, name, mat, far)
    _, _, e, a, b, s = min(cand)
    R.put("desk_front", e.at(s, 1.5), e.yaw)
    R.put("chair_task", e.at(s + seat, 0.66), e.yaw + 0.25, check=False)
    w = (e, max(a, s - 2.3), min(b, s + 2.3))
    if mat and not e.windows:
        panel(R, w, 0.0, min(R.h - 0.05, 2.6), mat)
        if name:
            words(R, name, w, 2.15, 0.17, "int_text_white", off=0.05)
    R.clear(e.at(s, 2.9), 3.4, 1.7, e.yaw)
    R.reserve(e.at(s, 0.5), 4.5, 1.0, e.yaw, 2.4)
    return e, s


def desk_free(R, door, name, mat, far):
    """The same desk where every wall is of glass: it brings a clad screen of its own."""
    cand = []
    for x in np.arange(R.u0 + 1.0, R.u1 - 0.9, 0.3):
        for z in np.arange(R.v0 + 1.0, R.v1 - 0.9, 0.3):
            p = R.uv(x, z)
            to = door - p
            dist = float(np.hypot(*to))
            if dist < 2.8:
                continue
            ax = max((R.d, -R.d, R.n, -R.n), key=lambda v: float(v @ to))
            a = yaw_of(ax)
            back = p - ax * 1.45
            if R.free(R.box("desk_front", p, a, pad=0.05)) and R.free((back[0], back[1], 1.95, 0.12, math.cos(a), math.sin(a), 0.0, 2.3, 1.96)):
                cand.append((abs(dist - far) + 0.8 * float(shapely.distance(R.net.boundary, Point(back))), len(cand), p, a, ax))
    if not cand:
        return None
    _, _, p, a, ax = min(cand, key=lambda c: c[:2])
    R.put("desk_front", p, a)
    R.put("chair_task", p - ax * 0.8 - right(a) * 0.5, a + 0.25, check=False)
    back = p - ax * 1.45
    R.solid_box(mat or WALNUT, back, 0, 2.3, 3.8, 0.12, a, TAG["wood"])
    if name:
        R.B.sign(R.mesh, name, back + ax * 0.075, -right(a), R.y + 1.95, 0.17, "int_text_white")
    R.clear(p + ax * 1.4, 3.4, 1.7, a)
    return True


def reception(name, extra=("vending", "kiosk_info", "notice_board"), color="black", mat=WALNUT, near=None, yaw=None, sofas=1, more=None, seat=-0.5):
    """Lobby of a hall: desk with somebody on duty day and night, a seat to wait on, machines."""
    def f(R):
        for d in R.doors:
            if d[3].kind == "outer":
                R.clear(d[0] + d[1] * 1.3, d[2] + 0.4, 2.6, d[3].yaw)
        for e in R.E:
            if e.kind == "open":
                R.clear(e.at(e.L / 2, 0.5), e.L, 1.0, e.yaw)
        desk(R, near, yaw, name, mat, seat=seat)
        if more:
            more(R)
        done = 0
        for e in sorted(R.walls(2.3), key=lambda e: -e.L):
            for a, b in e.free(0, 0.8, 0.2, low=True):
                s = a + 1.2
                while s < b - 1.0 and done < sofas:
                    if F.sofa_group(R, e.at(s, 0.46), e.yaw, color):
                        done += 1
                        s += 3
                    s += 0.4
        for k in extra:
            R.containers(3, 1) if k == "vending" else R.on_wall(k)
        R.on_wall("plant_pot", n=2, low=True)
        F.bins(R)
    return f


def lobby(name, sign, **kw):
    """`after` for a generic storey: gives the main entrance hall its name and its desk."""
    look = {k: kw.pop(k) for k in ("floor", "wall", "ceil", "ceil_h", "base", "accent", "light") if k in kw}

    def f(B, fl, L):
        if fl.level != 1:
            return
        hall = max((s for s in fl.spaces if s.type == "lobby" and s.name == name), key=lambda s: s.poly.area, default=None)
        if hall is not None:
            hall.name, hall.furnish = name, reception(sign, **kw)
            for k, v in look.items():
                setattr(hall, k, v)
    return f


pool_table = K.pool_table


def pool(tables=1, colors=("orange", "grey"), wall="drywall_red", tv=True, shells="chair_shell_white", more=None, extra=("vending",)):
    """Common room with pool table and television."""
    def f(R):
        a = 0.0 if R.W >= R.D else math.pi / 2
        u = R.d if R.W >= R.D else R.n
        th = math.atan2(u[1], u[0])
        door, cand = R.door_point(), []
        for x in np.arange(R.u0 + 1.5, R.u1 - 1.4, 0.3):
            for z in np.arange(R.v0 + 1.5, R.v1 - 1.4, 0.3):
                p = R.uv(x, z)
                room = shapely.distance(R.net.boundary, Point(p))
                cand.append((abs(room - 2.1) - 0.05 * float(np.hypot(*(p - door))), len(cand), p))
        n = 0
        for _, _, p in sorted(cand, key=lambda c: c[:2]):
            if n == tables:
                break
            if R.free((p[0], p[1], 2.3, 1.75, math.cos(th), math.sin(th), 0.0, 1.0, 2.9)) and pool_table(R, p, th):
                R.reserve(p, 4.3, 3.2, th, 0.5)
                n += 1
        if tv:
            F.tv_corner(R)
        for e in sorted(R.walls(2.3), key=lambda e: -e.windows):
            for x, y in e.free(0, 0.8, 0.2, low=True):
                if y - x > 2.4 and F.sofa_group(R, e.at((x + y) / 2, 0.46), e.yaw, R.rnd.choice(colors)):
                    break
        for _ in range(int(R.area / 30) + 1):
            for _ in range(10):
                p = R.uv(R.rnd.uniform(R.u0 + 1.2, R.u1 - 1.2), R.rnd.uniform(R.v0 + 1.2, R.v1 - 1.2))
                if F.round_table(R, p, "table_cafe", shells, 3):
                    break
        for k in extra:
            R.containers(3, 1) if k == "vending" else R.on_wall(k)
        if more:
            more(R)
        R.on_wall("notice_board", [e for e in R.walls(1.6) if e.kind == "wall"])
        F.posters(R, 2)
        R.on_wall("plant_pot", n=2, low=True)
        F.bins(R)
    return f


# ---------------------------------------------------------------- East Village

EV = dict(HALLS, floor_dorm="int_carpet_charcoal", floor_hall="carpet_grey", ceil_lobby=OAK)


def east_village(plan):
    B = Builder(plan, EV)
    ev_ground(Draw(B, 1))
    for lv in B.floors:
        if 1 < lv < 17:
            ev_rooms(Draw(B, lv))
    if 17 in B.floors:
        ev_events(Draw(B, 17))
    return B


def ev_blocks(D):
    """Ducts behind stair A and beside the lifts."""
    D.shaft((22.3, 3.8, 23.2, 8.4))


def ev_ground(D):
    B, wood = D.B, dict(floor="wood_floor_oak", ceil=OAK, ceil_h=3.5, base="metal_grey")
    D.open_floor("lobby", "East Village Lobby", **wood, furnish=False, light=False)
    ev_blocks(D)
    hall = dict(floor="wood_floor_oak", ceil=WHITE, ceil_h=3.0, base="metal_grey")
    D.area((3.6, 8.4, 22.3, 12.0), "corridor", "Classroom Hall", **hall)
    D.area((22.3, 0, 28.7, 3.8), "lobby", "Elevator Lobby", furnish=ev_nook, **hall)
    D.area((25.7, 3.8, 28.7, 10.6), "lobby", "Elevator Lobby", furnish=False, **hall)
    # west: classrooms and what serves them
    blue = dict(accent=("int_wall_blue", "all"), floor="carpet_grey", ceil_h=3.2, light=slots(2.7, "x"), opts=dict(known=True))
    D.room((3.7, 0, 15.4, 8.4), "classroom", "Classroom", "101", door=(14.3, 8.4), furnish=class_rows("e"), **{**blue, "accent": ("int_wall_blue", math.pi / 2)})
    D.room((0, 0, 3.7, 8.4), "storage", "AV and Furniture Store", "101A", door=(3.7, 6.2))
    D.room((15.4, 0, 19.1, 8.4), "mech", "Electrical Room", "", door=(17.2, 8.4))
    D.room((19.1, 0, 22.3, 1.8), "solid", solid=True)
    D.room((3.6, 12.0, 14.6, 23), "classroom", "Classroom", "103", door=(13.4, 12.0), glass=True, furnish=class_rows("w", "chair_shell_white", table="table"), **blue)
    D.area((14.6, 12.0, 22.3, 18.3), "commons", "Study Steps", furnish=ev_waiting, **{**hall, "floor": "int_carpet_charcoal"})
    # front door, lobby and the glass wall towards the lounge
    D.room((22.3, 18.7, 29.8, 23), "vestibule", "Entrance", door=[(24.3, 18.7), (27.6, 18.7)], w=2.0, glass=True, floor="rubber_black", ceil=OAK, ceil_h=3.0, furnish=False,
           light=lambda R: [slot(R, (x, 20.3), (x + 1.4, 20.3)) for x in (23.4, 26.7)])
    lounge = Polygon([(31.3, 2), (36.8, 2), (36.8, 8.3), (54.2, 8.3), (54.2, 23), (36.8, 23), (36.8, 10.4), (31.3, 10.4)])
    D.room(lounge, "lounge", "Residents' Lounge", "", door=[(36.8, 13.4), (31.3, 4.6), (34.2, 10.4)], w=2.0, glass=True, furnish=ev_lounge, light=ev_lounge_light, wall=WHITE, **{**wood, "ceil": WHITE, "ceil_h": 3.3})
    D.room((28.7, 0, 31.3, 5.3), "solid", solid=True)
    D.area((28.7, 3.0, 31.4, 5.3), "lobby", "Elevator Lobby", furnish=False, **hall)
    D.room((36.8, 0, 40.6, 8.3), "mailroom", "Mail Room", "107", door=(38.8, 8.3), w=1.0)
    for i, (n, k) in enumerate((("Residential Life Office", "109"), ("Residence Director", "111"), ("Meeting Room", "113"))):
        x = 40.6 + 4.0 * i
        D.room((x, 0, x + 4.0, 8.3), "conference" if i == 2 else "office", n, k, door=(x + 0.9 + 2.2 * (i == 0), 8.3), glass=i == 2, opts=dict(known=True))
    # east: service rooms around the way to stair B
    D.area((54.2, 11.3, 71, 13.6), "corridor", "Service Corridor", ceil=WHITE, ceil_h=2.8, floor="vct_grey")
    D.area((63.6, 13.6, 71, 14.8), "corridor", "Service Corridor", ceil=WHITE, ceil_h=2.8, floor="vct_grey")
    D.room((54.2, 0, 60.0, 11.3), "storage", "Receiving", "115", door=(58.6, 11.3), w=1.6, leaf="door_metal")
    D.room((60.0, 0, 66.2, 11.3), "mech", "Mechanical Room", "117", door=(61.2, 11.3), leaf="door_metal")
    D.room((54.2, 13.6, 59.4, 23), "laundry", "Laundry", "116", door=(55.6, 13.6), glass=True, furnish=laundry)
    D.room((59.4, 13.6, 63.6, 23), "storage", "Furniture Store", "118", door=(60.6, 13.6))
    D.room((63.6, 14.8, 65.65, 23), "storage", "Trash Room", "", door=(64.6, 14.8))
    D.columns([(x, 11.1) for x in (15.5, 33.2, 39.6, 46.0)] + [(22.7, 13.0), (33.4, 7.6)], 0.6, WHITE, round_=True)
    D.set((22.3, 8.4, 36.8, 18.7), ev_lobby)
    D.set((29.8, 18.7, 36.8, 23), ev_wait)


def ev_nook(R):
    """Chairs at the window behind the lifts."""
    for x, c in ((23.6, "orange"), (25.4, "navy")):
        for sg in (-1, 1):
            R.put(f"armchair_{c}", (x + sg * 0.55, 1.7), sg * -0.5 + math.pi)
    R.put("table_cafe", (24.5, 2.8), 0.2)
    R.on_wall("plant_pot", low=True)


def ev_waiting(R):
    """Benches and lockers where the real house has an open stair down to more classrooms (that storey is not in the game)."""
    w = side(R, "e")
    T.tables(R.sub(box(15.0, 14.6, 21.2, 17.8)) or R, "table_study", ("chair_shell_orange", "chair_shell_white"), 2, 2.9, 2.9)
    if w:
        R.line(w[0], "locker_closed", w[1], w[2], 0.4, limit=10)
    R.containers(3, 2)
    R.on_wall("whiteboard_wall_notes")
    F.bins(R)


def ev_lobby(R):
    """Curved desk of narrow stone strips under the oak ceiling, dark slate beside the lifts, gates in front of them."""
    B, m, y = R.B, R.mesh, R.y
    K.gates(R, (25.75, 10.85), (28.65, 10.85), 3)                       # clear of the door of lift D, which ends at 9.3
    c = (33.5, 19.0)
    arc = K.arc(c[0], c[1], 2.35, 208, 332, 14)
    g = K.counter(B, R.key, arc, y, 0.42, 1.1, "limestone", "plastic_white", 0.05)
    R.take_poly(g, 1.1)
    inner = K.arc(c[0], c[1], 1.85, 212, 328, 12)
    K.prism(B, R.key, K.path(inner, 0.62), y + 0.7, y + 0.74, "int_wood_white", "int_wood_white", "int_wood_white", collide=False)
    R.take_poly(K.path(inner, 0.5), 0.74)
    for a in (250, 290):
        q = (c[0] + 1.85 * math.cos(math.radians(a)), c[1] + 1.85 * math.sin(math.radians(a)))
        B.prop("register_top", q[0], q[1], math.radians(a - 270), y + 0.74, R.key)
        q = (c[0] + 1.05 * math.cos(math.radians(a)), c[1] + 1.05 * math.sin(math.radians(a)))
        R.put("chair_task", q, math.radians(a - 270), check=False)
    R.clear((33.5, 15.4), 4.4, 1.8)
    # slate on the front of the lift block with the name of the house
    for e in R.walls(1.0):
        for a, b in e.free(0.1, 2.6, 0.02) if e.n[1] > 0.9 else ():
            if b - a > 1.2:
                panel(R, (e, a, b), 0.0, R.h - 0.03, SLATE, 0.05)
                if e.at((a + b) / 2, 0)[0] > 27:
                    words(R, "EAST VILLAGE", (e, a, b), 2.3, 0.26, "int_text_white", off=0.075)
    m.flat("int_carpet_charcoal", K.disc(28.4, 14.7, 2.3, 36), y + 0.006)
    for p, c in (((24.2, 13.6), "orange"), ((24.2, 16.4), "navy")):
        F.sofa_group(R, np.array(p), math.pi / 2, c)
    T.poufs(R.sub(box(26.4, 12.6, 30.4, 16.8)) or R, 3, ("int_fabric_mustard", "int_fabric_orange"))
    R.on_wall("kiosk_info", near=np.array((29.6, 17.0)))
    for x, z0, z1 in ((24.0, 11.4, 17.6), (27.2, 11.4, 17.6), (30.4, 11.4, 17.6), (34.0, 11.4, 15.6)):
        slot(R, (x, z0), (x, z1), 0.3, 5.0, DAY)
    for x in (24.0,):
        slot(R, (x, 9.2), (x + 1.4, 9.2), 0.3, 4.0, DAY)


def ev_wait(R):
    """Between the desk and the street windows."""
    for x in (31.2, 35.4):
        R.put("armchair_orange" if x < 33 else "armchair_navy", (x, 20.6), 0.4 if x < 33 else -0.4)
    R.on_wall("plant_pot", n=2, low=True)
    slot(R, (31.0, 20.4), (36.0, 20.4), 0.3, 4.0, DAY)


def ev_lounge(R):
    """Two carpets: round tables with four armchairs, and curved sofas; pairs of chairs in the window bays."""
    m, B = R.mesh, R.B
    for x0, x1, mat in ((40.1, 45.5, "int_carpet_taupe"), (46.7, 51.3, "int_carpet_orange")):
        m.box(mat, (x0 + x1) / 2, 14.85, R.y, R.y + 0.012, x1 - x0, 8.5, 0, "b")
    for (x, z), c in (((41.9, 12.5), "orange"), ((43.7, 16.8), "navy")):
        R.put("table_round", (x, z), 0.3, pad=-0.2)
        for i in range(4):
            a = math.pi / 4 + i * math.pi / 2
            q = np.array([x + math.cos(a) * 1.35, z + math.sin(a) * 1.35])
            R.put(f"armchair_{c}", q, yaw_of(np.array([x, z]) - q))
    for (x, z), a0, a1 in (((48.0, 12.8), -55, 40), ((49.9, 16.9), 125, 220)):
        K.curved_sofa(R, (x, z), 1.75, a0, a1, ("int_fabric_blue", "int_fabric_charcoal"))
        K.table(R, (x + 0.2, z), 0, 0.8, 0.8, 0.42, "int_wood_white", "metal_black", round_=True)
    T.poufs(R.sub(box(46.8, 14.2, 51.2, 15.6)) or R, 2, ("int_fabric_mustard", "int_fabric_orange"))
    for x in (39.0, 42.6, 46.4, 50.4):
        for sg in (-1, 1):
            R.put("armchair_grey", (x + sg * 0.95, 20.2), sg * -math.pi / 2, pad=-0.05)
        R.put("table_cafe", (x, 20.2), 0)
    for z in (6.3, 9.0):
        R.put("armchair_navy", (32.6, z), math.pi / 2)
    R.put("table_cafe", (32.6, 7.65), 0)
    w = side(R, "e")
    if w:
        panel(R, (w[0], w[1], w[2]), 0, 3.2, OAK)
        R.on_wall("screen_tv", [w[0]])
    R.on_wall("notice_board")
    R.on_wall("plant_pot", n=3, low=True)
    F.bins(R)


def ev_lounge_light(R):
    for x in (38.4, 41.4, 44.4, 47.4, 50.4):
        for z in (10.6, 13.6, 16.6, 19.6):
            K.prism(R.B, R.key, K.disc(x, z, 0.32, 18), R.s.top - 0.09, R.s.top, "metal_white", None, None, collide=False)
            R.mesh.disc("light_panel", x, R.s.top - 0.09, z, 0.31, 18, False)
            if (int(x) + int(z)) % 2:
                R.B.light(x, R.s.top - 0.12, z, R.key, 5.2, 9.0, DAY, (0.5, 0.5))
    for z in (5.2, 8.4):
        slot(R, (32.8, z), (35.4, z), 0.24, 4.0)


def pair(D, x0, x1, z0, z1, hall, n0, name="Double Room", beds=2):
    """Two rooms that share the bathroom between their doors. hall: n or s, the side of the corridor."""
    l, r = (D.shape(q).bounds for q in ((x0, z0, (x0 + x1) / 2, z1), ((x0 + x1) / 2, z0, x1, z1)))
    x0, x, x1, lv = l[0], r[0], r[2], D.lv                           # where the walls really stand: they meet the facade beside the windows
    b = 2.5
    zb = (z0, z0 + b) if hall == "n" else (z1 - b, z1)
    zc, zi = (z0, z0 + b) if hall == "n" else (z1, z1 - b)
    pas = 1.35
    out = []
    for i, (a, c, d) in enumerate(((x0, x, x0 + pas / 2), (x, x1, x1 - pas / 2))):
        out.append(D.room((a, z0, c, z1), "dorm", name, f"{lv}{n0 + 2 * i:02d}", door=(d, zc), opts=dict(beds=beds)))
    D.room((x0 + pas, zb[0], x1 - pas, zb[1]), "bath", "Bathroom", "", door=[(x0 + pas, (zb[0] + zb[1]) / 2 + (0.5 if hall == "n" else -0.5)), (x1 - pas, (zb[0] + zb[1]) / 2 + (0.5 if hall == "n" else -0.5))], w=0.9)
    return out


def ev_rooms(D):
    """Storeys 2 to 6: two corridors that meet at the lifts, pairs of rooms with a bathroom between them, a glass lounge over the street."""
    lv = D.lv
    D.open_floor("corridor", "Corridor", floor="carpet_grey", ceil=WHITE, ceil_h=2.6)
    ev_blocks(D)
    D.area((22.3, 0, 28.7, 3.8), "lobby", "Elevator Lobby", floor="carpet_grey", ceil=WHITE, ceil_h=2.6, furnish=ev_nook)
    D.area((25.7, 3.8, 28.7, 13.8), "lobby", "Elevator Lobby", floor="carpet_grey", ceil=WHITE, ceil_h=2.6, furnish=False)
    D.room((19.1, 0, 22.3, 1.8), "solid", solid=True)
    D.room((28.7, 0, 31.3, 5.3), "storage", "Trash and Recycling", "", door=(28.7, 4.4), leaf="door_metal")
    D.room((31.3, 0, 33.3, 11.3), "mech", "Electrical Room", "", door=(32.3, 11.3), leaf="door_metal")
    # west wing
    pair(D, 5.3, 12.2, 0, 8.4, "s", 2)
    pair(D, 12.2, 19.1, 0, 8.4, "s", 6)
    D.room((0, 0, 5.3, 8.4), "dorm", "Triple Room", f"{lv}00", door=(4.5, 8.4), opts=dict(beds=3))
    pair(D, 3.6, 11.4, 10.6, 19, "n", 1)
    D.room((11.4, 10.6, 15.6, 19), "dorm", "Resident Assistant", f"{lv}05", door=(14.7, 10.6), opts=dict(beds=1))
    D.room((15.6, 10.6, 22.3, 19), "laundry", "Laundry", f"{lv}07", door=(17.0, 10.6), furnish=laundry)
    D.room((20.1, 10.6, 22.3, 13.8), "storage", "Janitor", "", door=(21.2, 10.6), leaf="door_metal")
    D.room((22.3, 13.8, 29.8, 23), "lounge", "Student Lounge", f"{lv}09", door=[(24.0, 13.8)], w=2.0, glass=True, floor="carpet_grey", ceil=WHITE, ceil_h=2.75, furnish=ev_floor_lounge, light=ev_discs,
           wall=WHITE, accent=("drywall_red", -math.pi / 2))
    # east wing
    w = (65.6 - 33.3) / 5
    for i in range(5):
        x = 33.3 + w * i
        pair(D, x, x + w, 0, 11.3, "s", 10 + 4 * i)
        if i < 4:
            pair(D, x, x + w, 13.6, 23, "n", 13 + 4 * i)
    D.room((29.8, 13.6, 33.3, 23), "study", "Study Room", f"{lv}11", door=(32.2, 13.6), glass=True)
    x = 33.3 + w * 4
    D.room((x, 13.6, x + 3.3, 23), "dorm", "Single Room", f"{lv}29", door=(x + 0.8, 13.6), opts=dict(beds=1))
    D.room((x + 3.3, 14.8, 65.65, 23), "dorm", "Single Room", f"{lv}31", door=(x + 4.2, 14.8), opts=dict(beds=1))


def ev_discs(R):
    for x, z in grid(R.net, 2.5, 1.2):
        y = R.s.top
        K.prism(R.B, R.key, K.disc(x, z, 0.36, 18), y - 0.09, y, "metal_white", None, None, collide=False)
        R.mesh.disc("light_panel", x, y - 0.09, z, 0.35, 18, False)
        R.B.light(x, y - 0.12, z, R.key, 4.0, 8.0, DAY, (0.55, 0.55))


def ev_floor_lounge(R):
    """Red wall with glass boards, leather armchairs around the television, white tables with yellow and grey chairs, stripes in the carpet."""
    m, y = R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    for i, (x, w, mat) in enumerate(((x0 + 2.0, 0.22, "int_carpet_mustard"), (x0 + 2.5, 0.1, "carpet_red"), (x0 + 4.7, 0.34, "carpet_red"), (x0 + 5.3, 0.12, "int_carpet_mustard"))):
        m.box(mat, x, (z0 + z1) / 2, y, y + 0.006, w, z1 - z0 - 0.3, 0, "blrfk")
    w = side(R, "w")
    if w:
        e, a, b = w
        R.stand(e, T.have("console_tv_a", "console_tv_b"), (a + b) / 2 + 1.6)
        c = e.at((a + b) / 2 + 1.6, 2.7)
        for s in (-0.9, 0.0, 0.9):
            R.put("armchair_black", c + e.d * s * 1.25, e.yaw + math.pi)
        R.put("table_low_a", e.at((a + b) / 2 + 1.6, 1.6), e.yaw)
        for k in (0, 1):                                              # boards of white glass
            q = e.at(a + 0.9 + 1.7 * k, 0.03)
            m.box("plastic_white", q[0], q[1], y + 0.9, y + 2.1, 1.5, 0.02, e.yaw, "k")
    for (x, z) in ((x1 - 1.6, z0 + 1.9), (x1 - 1.6, z0 + 4.4)):
        if K.table(R, (x, z), 0, 1.5, 0.8, 0.74, "plastic_white", "metal_brushed", pad=0.0):
            F.chairs_at(R, ("chair_shell_yellow", "chair_shell_black")[int(z) % 2], np.array([x, z]), 0, 1.5, 0.8, "fb", 2)
    R.on_wall("bin_closed")
    R.containers(3, 1)
    R.on_wall("plant_pot", n=2, low=True)
    w = side(R, "e")
    if w:
        painting(R, w, 1.8, 1.0, 1.05, 3 + R.fl.level)


def arches(R, wall, top, reach=1.5, mat=WALNUT, h=2.0, lamps=True, lip=0.1):
    """Wood-clad piers between the windows of a facade that curve into the ceiling."""
    m, y = R.mesh, R.y
    for e in R.walls(0.3, ("outer",)):
        if e.n @ np.array(wall, float) < 0.9:
            continue
        for a, b in e.free(0.4, 2.0, 0.0):
            if not 0.28 < b - a < 2.4:
                continue
            a, b = a + 0.03, b - 0.03
            P = [(lip, y), (lip, y + h)] + [(lip + (reach - lip) * (1 - math.cos(t)), y + h + (top - 0.03 - y - h) * math.sin(t)) for t in np.linspace(0, math.pi / 2, 9)[1:]]
            for (o0, y0), (o1, y1) in zip(P, P[1:]):
                p, q, r, s = e.at(a, o0), e.at(b, o0), e.at(b, o1), e.at(a, o1)
                n = np.array([e.n[0] * (y1 - y0), -(o1 - o0), e.n[1] * (y1 - y0)])
                L = math.hypot(o1 - o0, y1 - y0)
                m.facing(mat, (p[0], y0, p[1]), (q[0], y0, q[1]), (r[0], y1, r[1]), (s[0], y1, s[1]), n / np.linalg.norm(n), ((a, y0), (b, y0), (b, y0 + L), (a, y0 + L)))
            F_ = [(0.0, top - 0.03), (0.0, y)] + P
            for s, sg in ((a, -1), (b, 1)):
                pos = np.array([(*e.at(s, o)[:1], yy, *e.at(s, o)[1:]) for o, yy in F_])
                nr = np.tile((e.d[0] * sg, 0.0, e.d[1] * sg), (len(F_), 1))
                idx = np.array([(0, i, i + 1) for i in range(1, len(F_) - 1)])
                m.tris(mat, pos, nr, np.array([(o, yy) for o, yy in F_]), m._wind(pos, nr, idx))
            R.B.col.box(*e.at((a + b) / 2, lip / 2), y, y + h, b - a, lip, e.yaw, TAG["wood"])
            if lamps:
                q = e.at((a + b) / 2, reach - 0.35)
                spots(R, [tuple(q)], top - 0.04, 2.6, 1, 0.06, 5.0)


def ev_events(D):
    """Storey 17: event floor with the view over the city, in front of it the foyer, to the west kitchen, cloakroom and restrooms."""
    foyer = dict(floor="int_carpet_sand", ceil=WHITE, ceil_h=2.85, base="wood_dark", wall="int_wall_cream")
    D.open_floor("lobby", "Pre-Function Lobby", **foyer, furnish=False, light=False)
    ev_blocks(D)
    D.area((22.3, 0, 28.7, 3.8), "lobby", "Elevator Lobby", furnish=ev_nook, **foyer)
    D.area((25.7, 3.8, 28.7, 11.0), "lobby", "Elevator Lobby", furnish=False, **foyer)
    D.area((7.9, 8.4, 25.7, 10.7), "corridor", "Event Corridor", **foyer)
    D.area((12.3, 10.6, 16.4, 12.0), "corridor", "Event Corridor", **foyer)
    D.room((19.1, 0, 22.3, 1.8), "solid", solid=True)
    D.room((22.3, 10.7, 25.8, 14.0), "solid", solid=True)
    D.room((28.7, 0, 31.3, 5.3), "storage", "Chair Store", "", door=(28.7, 4.4))
    D.room((31.3, 0, 33.3, 11.3), "mech", "Electrical Room", "", door=(32.3, 11.3), leaf="door_metal")
    D.room((33.3, 0, 36.5, 11.3), "server", "AV Control", "1706", door=(34.9, 11.3), opts=dict(known=True))
    D.room((36.5, 0, 65.65, 23), "auditorium", "East Village Event Room", "1708", door=[(36.5, 13.0), (36.5, 15.2), (36.5, 17.4), (36.5, 19.6), (65.65, 14.1)], w=1.9, glass=True, floor="int_carpet_sand", ceil="int_wall_charcoal", ceil_h=0,
           wall="int_wall_cream", base="wood_dark", furnish=ev_banquet, light=ev_clouds, loot=0.8, opts=dict(known=True))
    D.area((65.65, 13.0, 71, 14.8), "corridor", "Stair Landing", **{**foyer, "ceil_h": 2.6})
    # west
    D.room((0, 0, 7.9, 10.7), "kitchen", "Catering Kitchen", "1701", door=(7.9, 9.6), w=1.6, leaf="door_metal")
    D.room((3.5, 10.7, 7.9, 19), "storage", "Table Store", "1703", door=(5.8, 10.7), furnish=table_store)
    D.room((7.9, 10.7, 12.3, 12.0), "solid", solid=True)
    D.room((7.9, 12.0, 16.4, 19), "conference", "Meeting Room", "1705", door=(14.9, 12.0), glass=True, opts=dict(known=True))
    D.room((16.4, 10.7, 22.3, 19), "storage", "Coat Room", "1707", door=(20.6, 10.7), w=1.6, furnish=racks, wall="int_wall_cream", floor="int_carpet_sand", ceil=WHITE, light=dict(kind="panel", step=3.0, k=4.6))
    D.room((7.9, 0, 12.2, 8.4), "restroom", "Restroom", "1702", door=(11.3, 8.4))
    D.room((12.2, 0, 17.0, 8.4), "restroom", "Restroom", "1704", door=(13.1, 8.4))
    D.room((17.0, 0, 19.1, 5.4), "solid", solid=True)
    D.room((17.0, 5.4, 19.1, 8.4), "restroom", "All-Gender Restroom", "", door=(18.0, 8.4))
    D.set((22.0, 10.7, 36.5, 23), ev_foyer)


def ev_foyer(R):
    m, y = R.mesh, R.y
    arches(R, (0, -1), R.s.top, 1.2, h=1.9)
    for x, z in ((27.2, 18.2), (31.6, 18.2)):
        R.put("table_low_b", (x, z), 0)
        for i in range(4):
            sg, k = (-1, 1)[i % 2], (-1, 1)[i // 2]
            R.put("armchair_orange" if i % 3 else "armchair_grey", (x + sg * 1.25, z + k * 0.62), sg * -math.pi / 2)
    for x, z in ((25.4, 15.2), (29.4, 14.9), (33.2, 14.6)):                  # tall tables for the reception
        if R.put_box((x, z), 0.7, 0.7, 0, 1.1):
            K.turned(R.B, R.key, (x, z), y, [(0.33, 0.0), (0.2, 0.42), (0.19, 0.6), (0.36, 1.03)], "int_fabric_white", 20)      # stretched cloth
            K.prism(R.B, R.key, K.disc(x, z, 0.37, 20), y + 1.03, y + 1.06, "int_fabric_white", "int_fabric_white", collide=False)
            R.B.col.box(x, z, y, y + 1.06, 0.64, 0.64, 0, TAG["fabric"])
    w = side(R, "w")
    if w:
        painting(R, w, 2.2, 1.2, 1.0, 5)
    R.on_wall("plant_pot", n=3, low=True)
    F.bins(R)
    spots(R, [(x, z) for x in (24.6, 27.4, 30.2, 33.0, 35.4) for z in (12.4, 15.0, 17.8)], None, 4.2, 1, 0.09, 8.0)
    spots(R, [(27.2, z) for z in (2.0, 5.0, 8.2)] + [(24.2, 9.6)], None, 3.6)


def table_store(R):
    """Folded tables on edge and stacks of chairs."""
    m, y = R.mesh, R.y
    w = side(R, "w", 0.0, 1.9)
    if w:
        e, a, b = w
        for i in range(8):
            q = e.at((a + b) / 2, 0.14 + 0.09 * i)
            m.box("int_wood_white" if i % 2 else "plastic_white", q[0], q[1], y + 0.05, y + 0.95 + 0.02 * (i % 3), min(b - a - 0.6, 1.8), 0.045, e.yaw, "b")
        q = e.at((a + b) / 2, 0.45)
        R.put_box(q, 1.9, 0.86, e.yaw, 1.0)
        R.B.col.box(q[0], q[1], y, y + 1.0, 1.85, 0.8, e.yaw, TAG["wood"])
    F.cartons(R, 5)
    R.containers(2, 4)


def ev_clouds(R):
    """Long white panels at slightly different heights under a dark ceiling, with downlights."""
    top, g = R.s.top, R.net.buffer(-0.45, join_style="mitre")
    n = 0
    for i, x in enumerate(np.arange(37.6, 61.0, 4.1)):
        for j, (z0, z1) in enumerate(((4.4, 9.2), (9.6, 14.4), (14.8, 19.4))):
            q = shapely.intersection(box(x, z0, x + 3.8, z1), g)
            if q.area < 6:
                continue
            y = top - (0.34, 0.24, 0.3)[(i + j) % 3]
            K.prism(R.B, R.key, q, y, y + 0.07, WHITE, WHITE, WHITE, collide=False)
            c = q.centroid
            spots(R, [(c.x - 1.1, c.y - 1.3), (c.x + 1.1, c.y - 1.3), (c.x - 1.1, c.y + 1.3), (c.x + 1.1, c.y + 1.3)], y, 4.6, 3, 0.08, 9.0, DAY)
            n += 1


def ev_banquet(R):
    """Round tables for eight, a low stage under the projection wall at the east end."""
    B, m, y = R.B, R.mesh, R.y
    arches(R, (0, -1), R.s.top, 1.5, h=1.95)
    # projection wall with a dark frame, one walks round it to the stair
    x, z0, z1 = 62.3, 8.6, 16.2
    R.solid_box("wood_panel_walnut", (x, (z0 + z1) / 2), 0, 2.72, z1 - z0, 0.36, -math.pi / 2, TAG["wood"])
    p, q = (x - 0.19, z0 + 0.35), (x - 0.19, z1 - 0.35)
    m.vrect("int_wall_cream", p, q, y + 0.35, y + 2.6)
    B.prop("screen_projector_on", x - 0.2, (z0 + z1) / 2, -math.pi / 2, y - 0.05, R.key)
    R.solid_box("wood_floor_oak", (x - 1.55, (z0 + z1) / 2), 0, 0.22, 6.2, 2.4, -math.pi / 2, TAG["wood"], mark=False)
    R.reserve((x - 1.55, (z0 + z1) / 2), 6.4, 2.5, -math.pi / 2, 0.4)
    B.prop("podium", x - 1.7, z0 + 1.6, -math.pi / 2, y + 0.22, R.key)
    B.col.box(x - 1.7, z0 + 1.6, y + 0.22, y + 1.4, 0.7, 0.55, -math.pi / 2, TAG["wood"])
    for z in (z0 - 1.6, z1 + 1.8):
        R.put("plant_pot", (x, z), 0)
    i = 0
    for cx in np.arange(39.2, 59.6, 3.35):
        for cz in (6.3, 9.7, 13.1, 16.5):
            i += 1
            o = 0.0 if i % 2 else 0.35
            c = np.array([cx, cz + o])
            if not R.put_box(c, 1.2, 1.2, 0, 0.75):
                continue
            mat = "int_fabric_charcoal" if (i // 2) % 3 else "int_fabric_white"
            K.prism(B, R.key, K.disc(c[0], c[1], 0.8, 20), y + 0.02, y + 0.75, mat, mat, collide=False)
            B.col.box(c[0], c[1], y, y + 0.75, 1.3, 1.3, 0.4, TAG["fabric"])
            for k in range(7):
                a = 2 * math.pi * k / 7 + 0.3 * i
                q = c + np.array([math.cos(a), math.sin(a)]) * 1.14
                R.put(T.have("chair_cafe_wood", "chair_cafe"), q, yaw_of(c - q), pad=-0.05)
    R.on_wall("plant_pot", n=4, low=True)
    F.bins(R)


# ---------------------------------------------------------------- West Village F: John D. O'Bryant African American Institute

def known(sp, **kw):
    """Copy of a room of the common programmes that is not swapped for one that suits a hall of residence better."""
    c = sp.copy(**kw)
    c.kw = dict(c.kw, opts=dict(c.kw.get("opts") or {}, known=True))
    return c


def ground(shift=0):
    """Ground floors: common rooms rather than flats."""
    return pr.Fill([known(pr.SEM), known(pr.CLASS), pr.READING, known(pr.SEM)], [pr.STUDY, known(pr.OFF), pr.STUDY], [pr.STO], [pr.READING, pr.GAMES], shift)


class Face:
    """One side of a board that stands free, to be used like the edge of a room."""

    def __init__(self, c, yaw, w, t):
        self.yaw, self.n, self.d = yaw, fwd(yaw), right(yaw)
        self.p = np.asarray(c, float) - self.d * w / 2 + self.n * t / 2

    def at(self, s, off=0.0):
        return self.p + self.d * s + self.n * off


def stele(R, p, yaw, seed, title=None):
    """Board of an exhibition: white, two metres high, a picture on both sides."""
    m, y, w = R.mesh, R.y, 1.3
    if not R.put_box(p, w, 0.5, yaw, 2.1):
        return
    m.box("plastic_white", p[0], p[1], y + 0.06, y + 2.1, w, 0.07, yaw, "")
    for k in (-0.5, 0.5):
        q = np.asarray(p, float) + right(yaw) * k
        m.box("metal_black", q[0], q[1], y, y + 0.06, 0.06, 0.5, yaw, "b")
    R.B.col.box(p[0], p[1], y, y + 2.1, w, 0.1, yaw, TAG["wood"])
    for i, a in enumerate((yaw, yaw + math.pi)):
        e = Face(p, a, w, 0.07)
        painting(R, (e, 0.0, w), 1.05, 0.85 if title else 1.1, 0.75, seed + i)
        if title:
            words(R, title, (e, 0.0, w + 0.1), 1.78, 0.12, "int_text_dark", off=0.012)


def vitrine(R, p, yaw, seed):
    """Glass case on an oak base with books, small pictures and bowls on a pale cloth."""
    if not R.put_box(p, 1.5, 0.66, yaw, 1.35):
        return
    m, y, r, f, rnd = R.mesh, R.y, right(yaw), fwd(yaw), np.random.default_rng(seed)
    p = np.asarray(p, float)
    m.box("rubber_black", p[0], p[1], y, y + 0.07, 1.38, 0.54, yaw, "tb")
    m.box(OAK, p[0], p[1], y + 0.07, y + 0.86, 1.5, 0.66, yaw)
    m.box("int_wall_cream", p[0], p[1], y + 0.86, y + 0.872, 1.4, 0.56, yaw, "b")
    for i, k in enumerate((-0.52, -0.2, 0.16, 0.5)):
        q, kind = p + r * k + f * rnd.uniform(-0.06, 0.06), (i + seed) % 3
        if kind == 0:                                                    # two books, one on the other
            m.box(("int_wall_navy", "drywall_red", "int_wall_teal")[(i + seed) // 3 % 3], q[0], q[1], y + 0.872, y + 0.907, 0.22, 0.3, yaw + rnd.uniform(-0.2, 0.2), "b")
            m.box("int_wall_mustard", q[0], q[1], y + 0.907, y + 0.932, 0.17, 0.24, yaw + rnd.uniform(-0.4, 0.4), "b")
        elif kind == 1:                                                  # framed picture on a stand
            m.box("wood_dark", q[0], q[1], y + 0.872, y + 1.17, 0.24, 0.03, yaw, "b")
            for g in (1, -1):
                u = q + f * g * 0.0165
                m.box("int_wall_cream", u[0], u[1], y + 0.9, y + 1.145, 0.19, 0.003, yaw)
                u = q + f * g * 0.019
                m.box("int_wall_coral", u[0], u[1], y + 0.93, y + 1.04, 0.1, 0.002, yaw)
        else:                                                            # bowl
            K.turned(R.B, R.key, q, y + 0.872, ((0.05, 0.0), (0.06, 0.02), (0.13, 0.12), (0.12, 0.125), (0.04, 0.03)), "int_wall_coral", 14)
    m.box("glass_clear", p[0], p[1], y + 0.862, y + 1.3, 1.46, 0.62, yaw, "b")
    for a in (-1, 1):
        for b in (-1, 1):
            q = p + r * a * 0.735 + f * b * 0.315
            m.box("metal_brushed", q[0], q[1], y + 0.86, y + 1.31, 0.016, 0.016, yaw, "b")
    R.B.col.box(p[0], p[1], y, y + 1.3, 1.5, 0.66, yaw, TAG["wood"])


def pictures(R, walls, step=1.9, w=1.15, seed=61, colors=None):
    """A row of framed pictures on each of the walls, high and low ones in turn."""
    for i, e in enumerate(walls):
        for a, b in e.free(0.7, 2.3, 0.3):
            n = int((b - a) / step)
            for k in range(n):
                h, s = (0.85, 1.15)[(i + k) % 2], a + (b - a) * (k + 0.5) / n
                painting(R, (e, a, b), w, h, 1.6 - h / 2, seed + 7 * i + k, *([colors] if colors else []), at=(k + 0.5) / n)
                q = e.at(s, 0.05)
                R.take(obb(q[0], q[1], w / 2, 0.05, e.yaw, 0.9, 2.2))


def wall_at(R, x, z):
    """The wall that runs past a point, and how far along it that is."""
    p = np.array((x, z), float)
    e = min(R.walls(0.5), key=lambda e: float(np.hypot(*(e.at(np.clip((p - e.p) @ e.d, 0.0, e.L)) - p))))
    return e, float((p - e.p) @ e.d)


def hung(R, e, name, s, gap=0.25):
    """Board or screen with bare wall on both sides: nothing tall and nothing that hangs comes closer than the gap."""
    o = obb(*e.at(s, 0.06), props.size(name)[0] / 2 + gap, 0.06, e.yaw, 0.8, 2.1)
    if not R.free(o, False, False) or not R.stand(e, name, s):
        return False
    R.take(o)
    return True


def side_by_side(R, e, s, *names):
    """Things along the wall e one beside the other, from s on. Returns where they end."""
    for n in names:
        R.stand(e, n, s + props.size(n)[0] / 2)
        s += props.size(n)[0] + 0.02
    return s


def row(R, names, near=None):
    """Shelves and cabinets side by side at one of the inner walls, if possible from a corner on, where it is far from the door or near a point. The last ones are left out if it gets too long."""
    while names:
        w, h, cand = sum(props.size(n)[0] + 0.02 for n in names), max(props.size(n)[2] for n in names), []
        for e, a, b in R.spots(w + 0.02, 0.0, h, 0.02, R.walls(1.0, ("wall",))):
            for s in (a, *np.arange(a + 0.2, b - w, 0.2), b - w):
                if R.free(obb(*e.at(s + w / 2, 0.32), w / 2 - 0.02, 0.31, e.yaw, 0.0, h)):
                    d = np.hypot(*(e.at(s + w / 2) - (R.door_point() if near is None else near)))
                    cand.append((float(d if near is not None else -d) - (1.5 if s < 0.03 or s + w > e.L - 0.03 else 0.0), len(cand), e, s))
        if cand:
            _, _, e, s = min(cand, key=lambda c: c[:2])
            return side_by_side(R, e, s, *(names if s < 0.03 else names[::-1]))                 # the tall ones in the corner
        names = names[:-1]


def in_row(R, f, *names):
    """Furnishes the room with f, but what f would spread along the walls under these names stands in one row."""
    plain, held = R.on_wall, {}

    def on_wall(name, *a, n=1, **k):
        if name not in names:
            return plain(name, *a, n=n, **k)
        held[name] = n
        if len(held) == len(names):
            row(R, [x for x in names for _ in range(held[x])])
    R.on_wall = on_wall
    f(R)
    del R.on_wall


def low_shelves(R, e, s, n, seed):
    """Low shelves side by side from s on, framed pictures above them."""
    L = side_by_side(R, e, s, *["shelf_low"] * n) - s
    for i in range(k := max(1, round(L / 1.7))):
        painting(R, (e, s, s + L), min(1.3, L / k - 0.24), 0.8, 1.32, seed + i, at=(i + 0.5) / k)
    R.take(obb(*e.at(s + L / 2, 0.05), L / 2 + 0.3, 0.05, e.yaw, 1.2, 2.3))


def board_table(R, c, d, n, deep=1, chair="chair_task", ends=(-1, 1)):
    """Seminar tables pushed together, n in a row along d and one or two deep, with chairs on both sides and at the ends."""
    c, d = np.asarray(c, float), np.asarray(d, float)
    o, a, k = np.array([-d[1], d[0]]), math.atan2(d[1], d[0]), ((0.0,), (-0.46, 0.46))[deep - 1]
    seat = lambda p, to: R.put(chair, p, yaw_of(to) + R.rnd.uniform(-0.17, 0.17), pad=-0.03)
    for i in range(n):
        for j in k:
            R.put("table_seminar", c + d * (i - (n - 1) / 2) * 1.82 + o * j, a)
    for i in range(2 * n):
        for s in (-1, 1):
            seat(c + d * (i - n + 0.5) * 0.91 + o * s * (0.46 * deep + 0.34), -o * s)
    for s in ends:
        for j in k:
            seat(c + d * s * (0.91 * n + 0.34) + o * j, -d * s)


def meeting(wall, tables, hang, shelves, chair="chair_task"):
    """Furnisher for a meeting room, laid out from the wall on the side `wall`, which one sees from inside, places from left to right. tables: (place, distance of
    the middle from the wall, along it or out into the room, tables in a row, how many deep, ends with chairs), 0 in a row is a round table; hang: (board or screen, place);
    shelves: low ones at another wall (x, z of their start, number)."""
    def f(R):
        e = side(R, wall)[0]
        for name, s in hang:
            hung(R, e, name, s)
        for s, v, way, n, deep, ends in tables:
            if n:
                board_table(R, e.at(s, v), dict(along=e.d, out=e.n)[way], n, deep, chair, ends)
            else:
                F.round_table(R, e.at(s, v), "table_round", chair, 4)
        x, z, n = shelves
        low_shelves(R, *wall_at(R, x, z), n, 150 + int(x))
        rest = [x for x in R.walls(1.2) if x is not e]
        R.on_wall("plant_pot", rest, near=R.far_corner(), low=True)
        F.posters(R, 1, rest)
    return f


def study_room(hang, shelves, sofa=None):
    """Furnisher for a study room: tables for four with lamps, boards and screens (name, x, z), a row of low shelves (x, z of its start, number), a sofa with armchairs (x, z, colour)."""
    def f(R):
        for name, x, z in hang:
            e, s = wall_at(R, x, z)
            hung(R, e, name, s)
        x, z, n = shelves
        low_shelves(R, *wall_at(R, x, z), n, 150 + int(x))
        if sofa:
            e, s = wall_at(R, *sofa[:2])
            F.sofa_group(R, e.at(s, 0.5), e.yaw, sofa[2])
        keep = len(R.keep)
        for x in R.walls(2.0):                                           # nobody can sit with the back right at a wall
            R.clear(x.at(x.L / 2, 0.15), x.L, 0.3, x.yaw)
        T.tables(R, "table_study", ("chair_task", "chair_cafe_wood"), 2, 3.4, 2.7, skip=0.0, quarter=R.W < R.D)
        del R.keep[keep:]
        R.on_wall("plant_pot", n=2, low=True)
        F.posters(R, 1)
        F.bins(R)
    return f


def heritage(R):
    """Room with the collection of the institute: pictures on white walls, glass cases and benches in the middle."""
    e = max(R.walls(4.0), key=lambda e: e.windows)
    c, u, v = np.array(R.net.centroid.coords[0]), e.d, e.n
    a = math.atan2(u[1], u[0])
    pictures(R, [x for x in R.walls(3.0) if x.kind == "wall"])
    for i, k in enumerate((-2.3, 0.0, 2.3)):
        vitrine(R, c + u * k - v * 1.0, a, 7 + i)
    for k in (-1.3, 1.3):
        bench(R, c + u * k + v * 0.9, a)
    for k, o in ((-3.0, 1.2), (3.5, 0.6)):
        R.put("sculpture_plinth", c + u * k + v * o, a, pad=0.2)
    R.on_wall("plant_pot", n=1, low=True)


def obryant(R):
    """Lobby of the institute: oak wall with the doors of the Cabral Center, framed pictures, lockers, a desk, a small exhibition."""
    B, m, y = R.B, R.mesh, R.y
    for d in R.doors:
        R.clear(d[0] + d[1] * 1.4, d[2] + 0.4, 2.8, d[3].yaw)
    d = desk(R, mat=None, far=6.0)
    if d:
        words(R, "O'BRYANT INSTITUTE", (d[0], d[1] - 2.2, d[1] + 2.2), 2.52, 0.2, "int_text_dark", off=0.062)
    for e in R.walls(1.5):
        if e.n[0] < 0.99:                                                # oak only on the long wall in the west
            continue
        ways = sorted((float((np.asarray(p) - e.p) @ e.d), w / 2 + 0.062) for p, _, w, o in R.doors if o is e)     # with their frames, which the oak runs up to
        for a, b in zip([0.04] + [s + w for s, w in ways], [s - w for s, w in ways] + [e.L - 0.04]):
            panel(R, (e, a, b), 0.0, R.h - 0.05, OAK, 0.05)
            k = max(1, round((b - a) / 1.2))
            for i in range(1, k):                                        # joints between the panels
                q = e.at(a + (b - a) * i / k, 0.056)
                m.box("wood_dark", q[0], q[1], y, y + R.h - 0.05, 0.02, 0.006, e.yaw, "kb")
        for s, w in ways:
            panel(R, (e, s - w, s + w), 2.182, R.h - 0.05, OAK, 0.05)
            if w > 0.8:
                words(R, "CABRAL CENTER", (e, s - 1.2, s + 1.2), 2.52, 0.2, "int_text_dark", off=0.062)
        for a, b in e.free(0.0, 2.3, 0.3):
            on = Face(e.at((a + b) / 2), e.yaw, b - a, 0.112), 0.0, b - a
            if e.at(b)[1] < 21.0:                                        # beside stair B
                n = int((b - a) / 0.4)
                for i in range(n):
                    k = (a + b) / 2 + (i - (n - 1) / 2) * 0.4
                    R.container(2, e, k) if i in (2, 7) else R.stand(e, "locker_closed", k, 0.06)
            elif e.at(a)[1] > 28.0 or e.at(b)[1] > 34.0:
                n = max(1, int((b - a) / 1.75))
                for i in range(n):
                    painting(R, on, 1.25, 0.9, 1.15, 11 + i, at=(i + 0.5) / n)
                R.take(obb(*e.at((a + b) / 2, 0.06), (b - a) / 2, 0.06, e.yaw, 0.9, 2.2))
    for p, n, w, o in R.doors:                                           # numbers of the rooms again, in front of the oak
        if n[0] > 0.8 and o.other is not None and o.other.num:
            r = right(o.yaw) * -1.0
            B.sign(m, o.other.num, p + r * (w / 2 + 0.24) + n * 0.058, r, y + 1.52, 0.055, plate=True)
    for i, x in enumerate((57.6, 59.9, 62.2)):                           # exhibition between the corridor and the glass
        vitrine(R, (x, 19.2), 0.0, 3 + i)
    stele(R, (62.5, 22.3), math.pi / 2 - 0.28, 41, "OUR STORIES")
    stele(R, (62.5, 24.4), math.pi / 2 + 0.28, 52, "OUR STORIES")
    island(R, (57.8, 16.9), "int_fabric_mustard", 1.05)
    for p, a, c in (((63.55, 16.1), -math.pi / 2, "teal"), ((57.4, 31.6), 0.0, "orange"), ((63.6, 32.6), -math.pi / 2, "navy")):
        F.sofa_group(R, np.array(p), a, c)
    bench(R, (58.6, 24.4), 0.0, 2.4)
    # ring in the floor: our own sign, plain
    c = np.array((58.6, 27.4))
    g = K.ring(c[0], c[1], 1.25, 1.5).union(K.ring(c[0], c[1], 0.5, 0.62))
    m.flat("int_marble_black", g, y + 0.004)
    K.ring_lamp(R, c, 1.4, R.s.top - 0.28, 2.6, rose=0.17)
    mats(R)
    R.on_wall("plant_pot", n=3, low=True)
    R.on_wall("kiosk_info")
    F.bins(R)


def cabral(R):
    """Flat hall for 150 people: rows of black chairs, a low stage with a lectern before an oak wall, framed pictures on white walls."""
    m, B, y = R.mesh, R.B, R.y
    cand = [e for e in R.walls(5.0) if not e.door and e.kind == "wall"] or [e for e in R.walls(4.0) if not e.door]
    e = max(cand, key=lambda e: e.L - 2 * e.windows)
    mid = e.L / 2
    q = e.at(mid, 1.35)
    R.solid_box("wood_floor_oak", q, 0, 0.3, min(e.L - 2.4, 7.0), 2.5, e.yaw, TAG["wood"], mark=False)
    R.stand(e, "screen_projector_on", mid)
    for a, b in e.free(0.3, 2.6, 0.06):                                  # oak behind the stage, slats on both sides of the screen
        a, b = max(a, mid - 3.5), min(b, mid + 3.5)
        if b - a > 0.5:
            panel(R, (e, max(a, mid - 1.5), min(b, mid + 1.5)), 0.3, R.h - 0.02, OAK, 0.02)
            for u, v in ((a, min(b, mid - 1.5)), (max(a, mid + 1.5), b)):
                if v - u > 0.4:
                    panel(R, (e, u, v), 0.3, R.h - 0.02, "wood_dark", 0.02)
                    K.slats(B, R.key, e.at(u, 0.026), e.at(v, 0.026), y + 0.3, y + R.h - 0.04, 0.12, 0.06, 0.05, OAK)
    spots(R, [e.at(mid + k, 1.6) for k in (-2.4, 0.0, 2.4)], None, 3.0)
    R.reserve(q, min(e.L - 2.4, 7.0) + 0.3, 2.7, e.yaw, 0.5)
    p = e.at(mid + 2.4, 1.5)
    B.prop("podium", p[0], p[1], e.yaw, y + 0.3, R.key)
    B.col.box(p[0], p[1], y + 0.3, y + 1.6, 0.7, 0.55, e.yaw, TAG["wood"])
    keep = len(R.keep)
    for x in R.walls(1.5):                                               # ways round the rows, the widest before the doors to the lobby
        if x is not e:
            w = 1.45 if x.n[0] < -0.9 else 1.1
            R.clear(x.at(x.L / 2, w / 2), x.L, w, x.yaw)
    F.seats(R, e, mid, 4.3, "seat", T.have("chair_shell_black", "chair_cafe_black"), 1.0, 0.6)
    del R.keep[keep:]
    for x in [w for w in R.walls(2.5) if w is not e and not w.windows]:
        for a, b in x.free(0.8, 2.2, 0.3):
            n = int((b - a) / 2.0)
            for k in range(n):
                painting(R, (x, a, b), 1.2, 0.85, 1.15, 31 + k + int(a * 3), at=(k + 0.5) / n)
    R.on_wall("plant_pot", n=2, low=True)
    R.containers(1, 1)


def cabral_lamps(R):
    """Lines of light along the hall. Each row is laid out from wall to wall, because the wall to the lobby stands at an angle to them."""
    n, g = round((R.D - 0.6) / 2.5), R.net.buffer(-0.45, join_style="mitre")
    for j in range(n):
        v = R.v0 + R.D * (j + 0.5) / n
        q = shapely.get_coordinates(shapely.intersection(g, LineString([R.uv(R.u0, v), R.uv(R.u1, v)])))
        if len(q) == 2:
            a, L = min(q, key=lambda p: p @ R.d), float(np.hypot(*(q[1] - q[0])))
            for i in range(k := round((L + 1.2) / 3.6)):
                c = a + R.d * L * (i + 0.5) / k
                slot(R, c - R.d * 1.2, c + R.d * 1.2, 0.24, 4.6)


def campus_model(R, c, yaw, w=1.5, d=1.15, scale=1 / 480, at=(-95.0, 30.0)):
    """Model of the campus on a table: white blocks from the outlines of the real map, this building in red."""
    import campus_table
    import plan
    B, m, y, c = R.B, R.mesh, R.y, np.asarray(c, float)
    if not R.put_box(c, w, d, yaw, 1.0, 0.05):
        return
    R.solid_box("wood_dark", c, 0.0, 0.08, w - 0.2, d - 0.2, yaw, collide=False, mark=False)
    R.solid_box(OAK, c, 0.08, 0.84, w, d, yaw, TAG["wood"], mark=False)
    m.box("int_wall_slate", c[0], c[1], y + 0.84, y + 0.85, w - 0.06, d - 0.06, yaw, "b")
    r, f, o, src = right(yaw), fwd(yaw), B.frame.local(np.array([at]))[0], plan.osm_buildings()
    board = Polygon([c + r * a * (w / 2 - 0.04) + f * b * (d / 2 - 0.04) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    for s in campus_table.table():
        ids = s["osm"] if isinstance(s["osm"], (list, tuple)) else [s["osm"]]
        g = shapely.union_all([src[i][1] for i in ids]).simplify(3.0)
        g = shapely.intersection(shapely.transform(g, lambda p: (B.frame.local(p) - o) * scale + c), board)
        mat = "drywall_red" if s["id"] == B.plan.id else "plastic_white"
        for q in polygons(g):
            K.prism(B, R.key, q, y + 0.85, y + 0.85 + max(5.0, s["roof"]) * scale * 1.3, mat, mat, collide=False)


def visitors(R):
    """Visitor Center: counter for the campus tours before the south windows, a model of the campus, its name between the restrooms, seats, racks with leaflets."""
    for d in R.doors:
        R.clear(d[0] + d[1] * 1.1, d[2] + 0.4, 2.2, d[3].yaw)
    R.clear((33.4, 49.4), 4.2, 2.2)                                      # the corridor ends here
    R.put("desk_front", (36.1, 54.9), 0.0)
    R.put("chair_task", (35.5, 55.75), 0.25, check=False)
    R.reserve((36.1, 56.0), 4.0, 1.4, 0.0, 0.8)
    campus_model(R, (34.7, 52.4), 0.0)
    e = next((e for e in R.walls(0.8) if e.n[0] > 0.9 and e.at(e.L / 2)[1] > 52), None)
    if e:                                                                # one field over the end of the wall between the restrooms
        w = Face((e.p[0], 53.78), math.pi / 2, 2.0, 0.0), 0.0, 2.0
        panel(R, w, 0.0, R.h - 0.02, "drywall_red")
        words(R, "VISITOR CENTER", w, 2.3, 0.2, "int_text_white", off=0.04)
        R.B.prop("screen_tv", *w[0].at(1.0, 0.036), w[0].yaw, R.y, R.key)
        R.take(obb(*w[0].at(1.0, 0.06), 1.0, 0.06, w[0].yaw, 0.0, 2.3))
    F.sofa_group(R, np.array((36.5, 48.45)), math.pi, "black")
    for k in ("shelf_low", "shelf_low", "kiosk_info", "notice_board"):
        R.on_wall(k)
    mats(R)
    R.on_wall("plant_pot", n=2, low=True)
    F.bins(R)


def institute_library(R):
    """Shelves along the walls and in short ranges, clover tables with black and red task chairs, large round lamps."""
    m, y = R.mesh, R.y
    e = max((e for e in R.walls(5.0) if not e.windows and not e.door), key=lambda e: e.L)
    books, case, low = "shelf_books", "trophy_case", "shelf_low"
    line = [books] * 3 + [case] + [books] * 3 + [low] * 2 + [books] * 2      # the red wall shows between the shelves
    s = (e.L - sum(props.size(n)[0] + 0.02 for n in line)) / 2
    for i, n in enumerate(line):
        if n == low and line[i - 1] != low:
            low_shelves(R, e, s, 2, 211)
        elif n != low:
            side_by_side(R, e, s, n)
        s += props.size(n)[0] + 0.02
    c = np.array(R.net.centroid.coords[0])
    for p, i, j in T.cells(R, 3.9, 3.6, 0.9):
        if (i + 2 * j) % 4 == 3 and R.put_box(p, 1.9, 0.62, 0, 1.2):      # low double shelves
            for s in (-0.46, 0.46):
                R.B.prop("shelf_low", p[0] + s, p[1] - 0.16, 0.0, y, R.key)
                R.B.prop("shelf_low", p[0] + s, p[1] + 0.16, math.pi, y, R.key)
            R.B.col.box(p[0], p[1], y, y + 1.1, 1.85, 0.6, 0, TAG["wood"])
            continue
        if not R.put_box(p, 1.1, 1.1, 0, 0.76):
            continue
        g = shapely.union_all([K.disc(p[0] + math.cos(a) * 0.42, p[1] + math.sin(a) * 0.42, 0.52, 16) for a in (0.5, 0.5 + 2.094, 0.5 + 4.189)])
        K.prism(R.B, R.key, g, y + 0.7, y + 0.74, "plastic_white", "plastic_white", "plastic_white", collide=False)
        m.box("metal_brushed", p[0], p[1], y + 0.02, y + 0.7, 0.09, 0.09, 0.3, "tb")
        m.box("metal_brushed", p[0], p[1], y, y + 0.022, 0.6, 0.6, 0.3, "b")
        R.B.col.box(p[0], p[1], y, y + 0.74, 1.3, 1.3, 0.3, TAG["wood"])
        for k in range(4):
            a = 0.5 + k * math.pi / 2 + 0.5
            q = p + np.array((math.cos(a), math.sin(a))) * 1.24
            R.put(("chair_task", "chair_task_red")[(k + i) % 2], q, yaw_of(p - q), pad=-0.05)
    outer = [e for e in R.walls(2.0) if e.windows]
    for e in outer:
        for a, b in e.free(0, 0.8, 0.3, low=True):
            for s in np.arange(a + 0.9, b - 0.8, 2.6):
                for k in (0.0, 0.5, -0.5):                               # where nobody sits right in front of it
                    if a + 0.45 < s + k < b - 0.45 and R.free(obb(*e.at(s + k, 1.35), 0.42, 0.42, e.yaw, 0.0, 1.0)) and R.put("armchair_orange", e.at(s + k, 0.55), e.yaw):
                        break
    for i, (x, z) in enumerate(grid(R.net, 3.7, 1.8)):
        K.prism(R.B, R.key, K.disc(x, z, 0.75, 22), R.s.top - 0.16, R.s.top - 0.1, "metal_white", None, None, collide=False)
        m.disc("light_panel", x, R.s.top - 0.16, z, 0.73, 22, False)
        R.B.light(x, R.s.top - 0.2, z, R.key, 5.6, 9.0, DAY, (1.0, 1.0))
    F.bins(R)


def lime_corner(R):
    """Common room of West Village F: lime wall, navy benches, tables, a large picture on the long inner wall."""
    inner = [e for e in R.walls(2.0) if e.kind == "wall" and not e.windows]
    gaps = sorted(((b - a, i, e, a, b) for i, e in enumerate(inner) for a, b in e.free(0.7, 2.4, 0.2)), key=lambda t: (-t[0], t[1]))
    if gaps and gaps[0][0] > 2.0:
        L, _, e, a, b = gaps[0]
        w, q = min(3.4, L - 0.5), e.at((a + b) / 2, 0.05)
        painting(R, (e, a, b), w, 1.4, 0.85, 23, ("int_wall_navy", "int_wall_lime", "int_wall_teal", "int_wall_mustard", "int_wall_lime"))
        R.take(obb(q[0], q[1], w / 2, 0.05, e.yaw, 0.8, 2.3))
    for e in sorted(R.walls(2.3), key=lambda e: -e.windows)[:2]:
        for a, b in e.free(0, 0.8, 0.25, low=True)[:1]:
            n = int((b - a) / 2.0)
            for k in range(min(n, 3)):
                bench(R, e.at(a + (b - a) * (k + 0.5) / n, 0.36), e.yaw, 1.7, seat="fabric_navy")
    done = [q for q in (np.array((19.1, 40.1)),) if R.net.contains(Point(*q)) and F.round_table(R, q, "table_cafe", "chair_shell_white", 4)]
    for q in (np.array(v) for v in grid(R.net, 0.45, 1.3)):
        if len(done) < 4 and all(np.hypot(*(q - o)) > 2.5 for o in done) and R.free((q[0], q[1], 0.98, 0.98, 1.0, 0.0, 0.0, 0.75, 1.4)):
            if F.round_table(R, q, "table_cafe", "chair_shell_white", 4):
                done.append(q)
    e, s = wall_at(R, 17.15, 37.47)
    if R.stand(e, "screen_tv", s) and R.put("sofa_grey", e.at(s, 2.85), yaw_of(-e.n)):       # television over a low cupboard, sofa, armchairs, rug and table before it
        m, y, p = R.mesh, R.y, e.at(s, 0.22)
        F.rug(R, e.at(s, 1.75), e.yaw, "b")
        R.put("table_low_a", e.at(s, 1.85), e.yaw)
        for k in (-1.0, 1.0):
            R.put("armchair_teal", e.at(s + 1.5 * k, 1.9), yaw_of(-e.d * k - e.n * 0.35))
        R.put("lamp_floor", e.at(s - 1.25, 2.95))
        if R.put_box(p, 1.8, 0.4, e.yaw, 0.5):
            m.box("metal_black", *p, y, y + 0.1, 1.6, 0.28, e.yaw, "tb")
            bevel(m, "int_wood_birch", *p, y + 0.1, y + 0.46, 1.8, 0.39, 0.006, grain="x", yaw=e.yaw)
            for k in (-1, 0, 1):                                         # doors
                q = e.at(s + 0.59 * k, 0.422)
                m.box("plastic_white", *q, y + 0.12, y + 0.44, 0.575, 0.014, e.yaw, "k")
                m.box("metal_black", *(q + e.n * 0.01), y + 0.4, y + 0.412, 0.12, 0.012, e.yaw, "k")
            m.box("plastic_black", *e.at(s - 0.5, 0.22), y + 0.46, y + 0.51, 0.34, 0.24, e.yaw, "b")
            for k, h, mat in ((0.0, 0.03, "int_wall_coral"), (0.012, 0.055, "int_wall_navy")):
                m.box(mat, *e.at(s + 0.55, 0.22), y + 0.46 + (h - 0.03), y + 0.46 + h, 0.24 - k, 0.17 - k, e.yaw + 8 * k, "b")
            R.B.col.box(*p, y, y + 0.46, 1.8, 0.4, e.yaw, TAG["wood"])
    R.containers(3, 1)
    R.on_wall("plant_pot", n=2, low=True)
    F.posters(R, 2)
    F.bins(R)


def bench(R, p, yaw, w=1.8, d=0.58, seat="int_fabric_charcoal", back=False):
    """Bench: cushions on an oak board, below it frames of dark steel. back: with cushions to lean on, for a bench along a wall."""
    if not R.put_box(p, w, d, yaw, 0.84 if back else 0.46):
        return False
    m, y, p, r, f = R.mesh, R.y, np.asarray(p, float), right(yaw), fwd(yaw)
    for i in range(k := max(2, round(w / 1.3) + 1)):
        q = p + r * (i / (k - 1) - 0.5) * (w - 0.26)
        for s in (-1, 1):
            m.box("metal_black", *(q + f * s * (d / 2 - 0.07)), y, y + 0.28, 0.04, 0.04, yaw, "tb")
        m.box("metal_black", *q, y + 0.245, y + 0.28, 0.04, d - 0.18, yaw, "tfk")
    bevel(m, OAK, *p, y + 0.28, y + 0.32, w, d, 0.006, grain="x", yaw=yaw)
    for i in range(k := max(1, round(w / 0.65))):
        q = p + r * ((i + 0.5) / k - 0.5) * w
        bevel(m, seat, *q, y + 0.32, y + 0.455, w / k - 0.004, d - 0.008, 0.024, "b", yaw=yaw)
        if back:
            bevel(m, seat, *(q - f * (d / 2 - 0.075)), y + 0.455, y + 0.84, w / k - 0.004, 0.14, 0.024, "b", yaw=yaw)
    R.B.col.box(p[0], p[1], y, y + 0.46, w, d, yaw, TAG["fabric"])
    if back:
        R.B.col.box(*(p - f * (d / 2 - 0.075)), y + 0.46, y + 0.84, w, 0.14, yaw, TAG["fabric"])
    return True


def island(R, c, seat, r=1.25):
    """Round bench with a plant in its middle, a ring of light above it."""
    B, y = R.B, R.y
    if not R.put_box(c, 1.8 * r, 1.8 * r, 0.0, 0.8):
        return
    K.prism(B, R.key, K.ring(*c, 0.5, r - 0.1), y, y + 0.1, "wood_dark", collide=False)
    K.prism(B, R.key, K.ring(*c, 0.45, r), y + 0.1, y + 0.45, seat, seat, seat, collide=False)
    K.prism(B, R.key, K.ring(*c, 0.38, 0.45), y + 0.1, y + 0.72, OAK, OAK, collide=False)
    B.mesh(R.key).flat("mulch", K.disc(*c, 0.38), y + 0.66)
    for k, h, a in ((0.7, 0.95, 0.7), (0.62, 0.72, 2.9)):                    # two make a full plant. They are slim enough not to reach the ring, the rims of the pots lie below the mulch
        B.prop("plant_pot", c[0], c[1], a, y + 0.65 - 0.43 * h, R.key, k, h, k)
    for a in (0.0, math.pi / 4):
        B.col.box(c[0], c[1], y, y + 0.45, 1.75 * r, 1.75 * r, a, TAG["fabric"])
    B.col.box(c[0], c[1], y, y + 0.72, 0.8, 0.8, 0.0, TAG["wood"])
    K.ring_lamp(R, c, r, R.s.top - 0.26, 3.0, rose=0.17)


def panels(step=3.1, k=4.8, but=(), color=None):
    """Ceiling panels in a grid that leaves out circles (x, z, radius)."""
    def f(R):
        for i in range(n := max(1, round(R.W / step))):
            for j in range(m := max(1, round(R.D / step))):
                p = R.uv(R.u0 + R.W * (i + 0.5) / n, R.v0 + R.D * (j + 0.5) / m)
                if R.net.buffer(-0.7).covers(Point(p)) and all(np.hypot(*(p - (x, z))) > r for x, z, r in but):
                    R.fixture(p, "panel", yaw_of(R.n), k, color)
    return f


def more_lamps(*pts, base=None):
    """The usual lamps of the room, or those of `base`, and one more at each of these places, where a corner would stay dark."""
    def f(R):
        kind, _, k, color = ("panel", 0, 4.6, None) if base else F.LIGHT.get(R.s.type, ("panel", 0, 4.8, None))
        own, R.s.light = R.s.light, base
        F.lamps(R)
        R.s.light = own
        for p in pts:
            R.fixture(np.array(p), kind, yaw_of(R.n), k, color)
    return f


def office(R):
    """Office with its shelves and cabinets in one row, nothing tall before the window."""
    for e in R.E:
        for a, b, y0, y1, kind in e.holes:
            if kind == "window":
                R.keep.append(obb(*e.at((a + b) / 2, 0.35), (b - a) / 2, 0.35, e.yaw, y0 + 0.42, y1))
    in_row(R, F.office, "shelf_books", "cabinet_file")


def open_office(R):
    """Open office with its shelves and cabinets in one row."""
    in_row(R, F.openoffice, "shelf_books", "cabinet_file")


def residence_office(R):
    """Office of the hall: the usual desk, across from the door a sofa for talks, beside it low shelves, a board with notices."""
    e, s = wall_at(R, 27.33, 52.2)
    R.stand(e, "sofa_orange", s)
    low_shelves(R, *wall_at(R, 24.85, 50.47), 2, 176)
    office(R)
    R.on_wall("notice_board", near=R.door_point())


def mats(R):
    """Dark mats inside the doors to the street."""
    for p, n, w, e in R.doors:
        if e.kind == "outer":
            t = right(e.yaw) * (w / 2 + 0.1)
            g = shapely.intersection(R.net, Polygon([p - t, p + t, p + t + n * 1.7, p - t + n * 1.7]))
            R.mesh.flat("rubber_black", g, R.y + 0.005)
            R.mesh.flat("int_carpet_charcoal", g.buffer(-0.05, join_style="mitre"), R.y + 0.008)


def north_entrance(R):
    """Passage from the street between two glass fronts."""
    F.corridor(R)
    mats(R)


WHERE = {1: ("O'BRYANT INSTITUTE", "CABRAL CENTER", "VISITOR CENTER"), 2: ("INSTITUTE LIBRARY", "TUTORING CENTER", "INSTITUTE LOUNGE")}
ISLAND = (23.75, 30.75)


def stair_hall(R):
    """Hall of the main stair and the lifts: number of the floor and the way on an oak wall, a round bench in the middle, pictures on the way south."""
    lv = R.fl.level
    R.clear((23.4, 37.8), 2.2, 8.4)
    w = side(R, "e", 0.0, 2.4, 3.0)
    if w:
        e, a, b = w
        panel(R, w, 0.0, R.h - 0.02, OAK, 0.04)
        words(R, str(lv), (e, a + 0.2, a + 1.6), 1.55, 1.3, "int_text_dark", off=0.05)
        for i, t in enumerate(WHERE[lv]):
            words(R, t, (e, a + 1.7, b - 0.1), 1.98 - 0.42 * i, 0.21, "int_text_dark", off=0.05)
        R.stand(e, "kiosk_info", a + 0.55)
        bench(R, e.at((a + b) / 2 + 0.75, 0.36), e.yaw, 2.4)
    island(R, ISLAND, ("int_fabric_burgundy", "int_fabric_teal")[lv - 1])
    w = side(R, "w", 0.7, 2.3, 3.0)
    if w:
        e, a, b = w
        for i in range(3):
            painting(R, w, 1.15, 1.15, 0.95, 70 + 9 * lv + i, at=(i + 0.5) / 3)
        R.take(obb(*e.at((a + b) / 2, 0.05), (b - a) / 2, 0.05, e.yaw, 0.9, 2.2))
        bench(R, e.at((a + b) / 2, 0.34), e.yaw, 2.4)
    for e in R.walls(1.5):
        if e.n[0] > 0.9 and e.p[0] < 17:                                 # end of the hall behind the doors of the restrooms
            R.container(3, e, e.L - 0.56)
    south = [e for e in R.walls(0.8) if e.n[1] < -0.9 and e.p[0] < 21.6]
    R.on_wall("water_fountain", south, near=np.array((18.6, 32.6)), jitter=False)
    stair = [e for e in R.walls(2.0) if e.n[1] > 0.9 and e.p[0] < 21]
    R.on_wall("notice_board", stair, near=np.array((17.5, 29.2)), jitter=False)
    for p in ((21.0, 32.15), (24.75, 35.1)):
        R.put("plant_pot", p, 0.4)
    R.on_wall("extinguisher", near=np.array((20.9, 28.2)))
    F.bins(R, np.array((21.4, 37.2)))


def walk(R):
    """Corridor: framed pictures, a field of coloured carpet before every door, one for both where two doors meet in a corner."""
    pictures(R, [e for e in R.walls(1.6) if e.kind == "wall"], 2.4, 1.15, 90 + 40 * R.fl.level)
    fields = []
    for p, n, w, e in R.doors:
        t = right(e.yaw) * (w / 2 + 0.2)
        g = Polygon([p - t, p + t, p + t + n * 0.98, p - t + n * 0.98])
        both = [f for f in fields if f.intersects(g)]
        if both:
            c = shapely.get_coordinates([g, *both])
            u, v = c @ R.d, c @ R.n
            g = Polygon([R.uv(a, b) for a, b in ((u.min(), v.min()), (u.max(), v.min()), (u.max(), v.max()), (u.min(), v.max()))])
        fields = [f for f in fields if f not in both] + [g]
    for i, g in enumerate(fields):
        R.mesh.flat(("int_carpet_mustard", "int_carpet_teal", "int_carpet_orange", "int_carpet_plum")[i % 4], shapely.intersection(R.net, g), R.y + 0.004)
    R.on_wall("extinguisher", n=2)
    F.bins(R)


def walk_lamps(R):
    v, n = (R.v0 + R.v1) / 2, round(R.W / 3.7)
    for i in range(n):
        u = R.u0 + R.W * (i + 0.5) / n
        slot(R, R.uv(u - 1.1, v), R.uv(u + 1.1, v), 0.16, 4.4)


def crossing(R):
    """Bridge between the two bars: a long bench with small tables on the east side, sofas on the other, between them the way."""
    seat, chair, sofa = (("int_fabric_teal", "chair_cafe_wood", "orange"), ("int_fabric_mustard", "chair_cafe_black", "navy"))[R.fl.level - 1]
    R.clear((23.6, 45.2), 2.3, 6.4, 0.22)
    for e in R.walls(4.0, ("outer",)):
        c = e.L / 2
        if e.n[0] < 0:
            bench(R, e.at(c, 0.34), e.yaw, 5.4, 0.62, seat, back=True)
            for i in range(4):
                p = e.at(c + (i - 1.5) * 1.32, 1.0)
                if K.table(R, p, e.yaw, 0.72, 0.62, top="int_wood_birch"):
                    R.put(chair, e.at(c + (i - 1.5) * 1.32, 1.62), yaw_of(-e.n) + R.rnd.uniform(-0.2, 0.2), pad=-0.04)
        else:
            F.sofa_group(R, e.at(c - 1.5, 0.46), e.yaw, sofa)
            F.sofa_group(R, e.at(c + 1.6, 0.46), e.yaw, sofa)
    R.on_wall("plant_pot", n=2, low=True)
    F.bins(R)


def institute_kitchen(R):
    """Kitchen for the events next door: cupboards and sinks along the wall of the hall, across from them shelves, two fridges and three ranges under a hood, work tables down the middle."""
    w, e = (side(R, k, 0.0, 2.1)[0] for k in "we")
    side_by_side(R, e, 1.5, "pantry_a", "kitchen_line_a", "workbench_prep_b", "shelf_lab_pans", "shelf_lab_pans")
    side_by_side(R, w, 0.15, "shelf_lab_pans", "shelf_lab_pans", "fridge", "fridge")
    side_by_side(R, w, side_by_side(R, w, 3.9, "stove_range", "stove_range", "stove_range") + 0.13, "workbench_prep_a", "shelf_lab")
    hood = w.at(5.09, 0.64)
    R.B.prop("hood_steel", *hood, w.yaw, R.s.top, R.key)
    R.B.light(hood[0], R.s.top - 0.78, hood[1], R.key, 2.6, 4.0, WARM, (1.8, 0.3), yaw=w.yaw)
    for i in range(3):
        R.put("workbench_prep_" + "bab"[i], w.at(4.65 + 1.84 * (i - 1), 2.53), w.yaw)
    R.s.light = panels(2.9, 5.0, [(*hood, 1.5)])
    north = [x for x in R.walls(2.0) if x.n[1] > 0.9]
    R.on_wall("notice_board", north)
    R.on_wall("extinguisher", north)
    F.bins(R)


def event_store(R):
    """Store of the hall: shelves with boxes, folded tables flat on a trolley and stacked chairs along one side, lockers and boards of an exhibition across from the lower ones."""
    B, m, y = R.B, R.mesh, R.y
    w, e = (side(R, k, 0.0, 2.0)[0] for k in "we")
    parcels(R, w, 0.5, 2.75)
    c = w.at(4.1, 0.44)
    if R.put_box(c, 2.0, 0.8, w.yaw, 1.0):                               # trolley
        m.box("metal_galvanized", *c, y + 0.15, y + 0.19, 1.9, 0.76, w.yaw, "")
        for k in (-0.31, 0.31):
            for i in (-0.8, 0.8):
                q = c + w.d * i + w.n * k
                m.box("metal_grey", *q, y + 0.07, y + 0.15, 0.03, 0.05, w.yaw, "tb")
                a, b = q - w.n * 0.02, q + w.n * 0.02
                m.tube("rubber_black", (a[0], y + 0.065, a[1]), (b[0], y + 0.065, b[1]), 0.065, 12, True)
            m.box("metal_galvanized", *(c + w.d * 0.93 + w.n * k), y + 0.19, y + 0.98, 0.03, 0.03, w.yaw, "b")
        m.box("metal_galvanized", *(c + w.d * 0.93), y + 0.95, y + 0.98, 0.03, 0.62, w.yaw, "")
        for i in range(9):                                               # each table: its folded legs, on them the white top with its black edge
            q, h = c + w.d * R.rnd.uniform(-0.03, 0.01) + w.n * R.rnd.uniform(-0.01, 0.01), y + 0.19 + 0.06 * i
            m.box("metal_grey", *q, h, h + 0.034, 1.6, 0.6, w.yaw, "tb")
            m.box("rubber_black", *q, h + 0.034, h + 0.056, 1.8, 0.74, w.yaw, "")
            m.box("plastic_white", *q, h + 0.056, h + 0.06, 1.79, 0.73, w.yaw, "b")
        B.col.box(*c, y, y + 0.73, 1.9, 0.76, w.yaw, TAG["wood"])
    for i in range(3):
        for k in range(5 - i % 2):                                       # chairs, one in the other
            R.put("chair_cafe_black", w.at(5.62 + 0.6 * i, 0.32 + 0.022 * k), w.yaw, 0.085 * k, check=False)
    for i in range(4):
        R.container(2, e, 6.4 + 0.41 * i)
    if R.put_box(e.at(2.5, 0.28), 1.4, 0.52, e.yaw, 1.5):
        for i in range(4):                                               # boards, leaning on the wall
            a, b = e.at(2.5 + 0.03 * i, 0.3 + 0.05 * i), e.at(2.5 + 0.03 * i, 0.05 + 0.05 * i)
            m.beam(("wood_ply", "plastic_white")[i % 2], (a[0], y, a[1]), (b[0], y + 1.42, b[1]), 1.3, 0.028)
        B.col.box(*e.at(2.5, 0.22), y, y + 1.4, 1.35, 0.4, e.yaw, TAG["wood"])
    R.stand(e, "carton_stack_a", 8.65)
    F.cartons(R, 3)


def wash_house(R):
    """Laundry: washers along the wall of the stair, dryers across from them, tables to fold on, chairs by the windows."""
    a, b = sorted([e for e in R.walls(3.0) if e.kind == "wall"], key=lambda e: -e.L)[:2]
    R.line(a, "washer", 0.1, a.L - 0.1, 0.71)
    R.line(b, "dryer_big", 1.5, 3.7, 1.08)                               # clear of the window beside them
    R.stand(b, "sink_laundry", 0.95)
    for x, z in ((4.6, 54.2), (7.4, 54.4)):
        R.put("table_seminar", (x, z), 0.07, pad=0.3)
    e, s = wall_at(R, 5.75, 57.1)
    for i in range(5):
        R.stand(e, "chair_cafe", s + 0.58 * i, 0.06)
    e, s = wall_at(R, 1.53, 53.6)                                        # between two windows
    R.container(1, e, s)
    R.containers(3, 1)
    e, s = wall_at(R, 9.5, 52.97)                                        # on both sides of the door
    R.stand(e, "trash_bin", 0.36), R.stand(e, "recycling_bin", e.L - 0.36)
    R.on_wall("notice_board")


def parcels(R, e, a, b, step=1.1):
    """Steel shelves with parcels."""
    m, y, r, n = R.mesh, R.y, right(e.yaw), int((b - a) / step)
    for i in range(n):
        p = e.at((a + b) / 2 + (i - (n - 1) / 2) * step, 0.27)
        if not R.put_box(p, step - 0.02, 0.5, e.yaw, 1.9):
            continue
        for k in (-1, 1):
            for o in (-0.22, 0.22):
                m.box("metal_black", *(p + r * k * (step / 2 - 0.03) + e.n * o), y, y + 1.9, 0.035, 0.035, e.yaw, "b")
        for j in range(4):
            h, x = y + 0.14 + 0.46 * j, 0.06 - step / 2
            m.box("metal_galvanized", p[0], p[1], h - 0.03, h, step - 0.03, 0.48, e.yaw, "")
            while (w := R.rnd.uniform(0.2, 0.42)) < step / 2 - 0.05 - x:
                if R.rnd.random() < 0.86:
                    d, q = R.rnd.uniform(0.26, 0.42), p + r * (x + w / 2)
                    m.box(R.rnd.choice(("cardboard", "cardboard", "cardboard", "int_wall_cream", "plastic_blue")), q[0], q[1], h, h + R.rnd.uniform(0.1, 0.36), w - 0.04, d, e.yaw + R.rnd.uniform(-0.07, 0.07), "b")
                x += w
        R.B.col.box(p[0], p[1], y, y + 1.9, step - 0.03, 0.48, e.yaw, TAG["metal"])


def mail_room(R):
    """Mail Room of the hall: a wall of letter boxes, parcels on shelves across from it, a table to sort on."""
    m, y = R.mesh, R.y
    w = side(R, "w", 0.0, 2.1, 2.0)
    if w:
        e, a, b = w
        n, c = int((min(b - a, 5.0) - 0.2) / 0.18), (a + b) / 2
        L = n * 0.18
        if R.put_box(e.at(c, 0.19), L + 0.16, 0.38, e.yaw, 2.1):
            R.solid_box(OAK, e.at(c, 0.19), 0.0, 2.05, L + 0.16, 0.36, e.yaw, TAG["wood"], mark=False)
            at = lambda s, o: e.at(c - L / 2 + s, 0.37 + o)
            m.box("metal_brushed", *at(L / 2, 0.004), y + 0.46, y + 1.86, L, 0.008, e.yaw, "k")
            for i in range(n + 1):
                m.box("metal_black", *at(i * 0.18, 0.01), y + 0.46, y + 1.86, 0.012, 0.004, e.yaw, "ktb")
            for j in range(11):
                m.box("metal_black", *at(L / 2, 0.01), y + 0.454 + 0.14 * j, y + 0.466 + 0.14 * j, L, 0.004, e.yaw, "klr")
                for i in range(n if j < 10 else 0):
                    m.box("paper_white", *at((i + 0.5) * 0.18, 0.009), y + 0.55 + 0.14 * j, y + 0.572 + 0.14 * j, 0.06, 0.002, e.yaw, "ktblr")
    w = side(R, "e", 0.0, 2.0, 1.5)
    if w:
        parcels(R, *w)
    c = np.array((14.0, 52.9))
    if R.put("table_seminar", c, math.pi / 2):
        for dx, dz, w, d, h in ((0.1, -0.55, 0.36, 0.3, 0.2), (-0.12, -0.12, 0.3, 0.42, 0.14), (0.08, 0.5, 0.42, 0.34, 0.27)):
            m.box("cardboard", c[0] + dx, c[1] + dz, y + 0.74, y + 0.74 + h, w, d, dx, "b")
    F.cartons(R, 4)
    R.containers(2, 3)
    R.on_wall("notice_board")
    R.containers(1, 1)


def wheel_stall(R, e, u, v, d=1.485):
    """Stall for wheelchairs along the wall e, between the side wall at u and the next stall at v: a wide front whose door stands open, a rail on the side wall."""
    m, y, k, w = R.mesh, R.y, math.copysign(1.0, v - u), abs(v - u)
    at = lambda x, o: e.at(u + k * x, o)                                     # x from the side wall
    R.solid_box("metal_grey", at((w - 1.0) / 2, d), 0.3, 1.85, w - 1.0, 0.025, e.yaw, skip="", mark=False)
    for x in (w - 1.0, w - 0.045):                                           # posts on both sides of the door
        R.solid_box("metal_grey", at(x, d), 0.0, 1.93, 0.07, 0.03, e.yaw, mark=False)
        m.box("metal_brushed", *at(x, d), y, y + 0.1, 0.078, 0.04, e.yaw, "b")
    m.box("metal_brushed", *at(w / 2, d), y + 1.908, y + 1.943, w, 0.04, e.yaw, "")
    h, t = at(w - 0.09, d), -e.n * 0.985 - e.d * k * 0.17                    # hinge and direction of the door
    for mat, s, l, b, y0, y1 in (("metal_grey", 0.44, 0.88, 0.022, 0.3, 1.85), ("metal_brushed", 0.82, 0.09, 0.05, 1.03, 1.08)):
        m.box(mat, *(h + t * s), y + y0, y + y1, l, b, math.atan2(t[1], t[0]), "")
    R.put("toilet", at(0.46, 0.42), e.yaw, check=False)
    R.B.prop("grab_bar", *at(0.03, 0.75), yaw_of(e.d * k), y, R.key)
    R.reserve(at(w / 2, 0.76), w, 1.5, e.yaw)


def washroom(back, front):
    """Restroom: along the wall `back` a wide stall for wheelchairs and a common one, along the wall `front` basins with mirrors, between them a hand dryer over the bin."""
    def f(R):
        m, y, door = R.mesh, R.y, R.door_point()
        e, b = (max((x for x in R.walls(1.4) if x.n @ np.array(dict(n=(0, 1), s=(0, -1), w=(1, 0), e=(-1, 0))[d], float) > 0.9), key=lambda x: x.L) for d in (back, front))
        far = lambda x, s: float(np.hypot(*(x.at(s) - door)))
        u, k = (e.L, -1.0) if far(e, e.L) > far(e, 0.0) - 0.2 else (0.0, 1.0)
        w = e.L - 0.98 if e.L < 2.9 else 1.5
        wheel_stall(R, e, u, u + k * w)
        s = u + k * (w + 0.49)
        R.put("stall", e.at(s, 0.75), e.yaw, check=False, solid=False)
        R.put("toilet", e.at(s, 0.42), e.yaw, check=False)
        R.reserve(e.at(s, 0.76), 0.96, 1.5, e.yaw)
        for q in (u + k * (w - 0.5), s):
            R.clear(e.at(q, 1.95), 0.78, 0.85, e.yaw)
        got = []
        for s in sorted(np.arange(0.77, b.L - 0.76, 0.05), key=lambda s: far(b, s)):
            if (not got or abs(s - got[-1]) > 2.03) and R.stand(b, "sink_counter", s):
                R.stand(b, "mirror_wall", s, check=False)
                got.append(s)
        if got:
            t = got[0] + math.copysign(1.02, far(b, got[0] + 1) - far(b, got[0] - 1))
            m.box("metal_brushed", *b.at(t, 0.08), y + 1.15, y + 1.46, 0.27, 0.16, b.yaw, "k")
            m.box("metal_black", *b.at(t, 0.1), y + 1.135, y + 1.15, 0.13, 0.07, b.yaw, "t")
            R.stand(b, "trash_bin", t)
    return f


def front_office(R):
    """Front room of the institute's offices: one island of four desks as far as possible from the two doors, shelves on the wall behind it, a sofa where one comes in."""
    v, door = (R.v0 + R.v1) / 2 - 0.28, R.door_point()
    a, u = max(((R.d, R.u0), (-R.d, R.u1)), key=lambda t: min(np.hypot(*(R.uv(t[1], v) - d[0])) for d in R.doors))
    c = R.uv(u, v) + a * 3.0
    for i in range(4):
        n, k = R.n * (1, -1)[i % 2], R.d * (0.81, -0.81)[i // 2]
        if R.put("desk_office", c + k + n * 0.41, yaw_of(-n) + math.pi):
            R.put(("chair_task", "chair_task_red", "chair_task_red", "chair_task")[i], c + k + n * 1.13, yaw_of(-n) + R.rnd.uniform(-0.3, 0.3), pad=-0.04)
    back, end, start = ([e for e in R.walls(1.0) if e.n @ n > 0.9] for n in (-R.n, a, -a))
    R.on_wall("sofa_teal", start, near=door, low=True)
    R.on_wall("printer", start)
    row(R, ["shelf_books", "shelf_books", "cabinet_file", "cabinet_file", "cabinet_file"], c)
    R.on_wall("plant_pot", end, n=2, low=True)
    R.on_wall("notice_board", start)
    F.posters(R, 2)
    F.bins(R)


def hang(R, walls, step, seed):
    """Framed pictures wherever nothing else stands or hangs before the walls."""
    for i, e in enumerate(walls):
        for a, b in e.free(0.7, 2.3, 0.3):
            n = int((b - a) / step)
            for k in range(n):
                o = obb(*e.at(a + (b - a) * (k + 0.5) / n, 0.05), 0.62, 0.05, e.yaw, 0.9, 2.2)
                if R.free(o, False, False):
                    h = (0.85, 1.15)[(i + k) % 2]
                    painting(R, (e, a, b), 1.15, h, 1.6 - h / 2, seed + 7 * i + k, at=(k + 0.5) / n)
                    R.take(o)


def director(R):
    """Office of the institute's director: the usual desk, a round table to talk at, a sofa, pictures."""
    office(R)
    c = np.array(R.net.centroid.coords[0])
    for q in sorted((np.array(v) for v in grid(R.net, 0.4, 1.2)), key=lambda q: float(np.hypot(*(q - c)))):
        if R.free((q[0], q[1], 1.0, 1.0, 1.0, 0.0, 0.0, 0.75, 1.42)) and F.round_table(R, q, "table_round", "chair_task", 4):
            break
    R.on_wall("sofa_navy", near=R.door_point(), low=True)
    hang(R, [e for e in R.walls(3.0) if e.kind == "wall"], 2.2, 140)


def board_room(R):
    """Long table for twelve, a screen on the inner wall."""
    board_table(R, (35.3, 52.4), (0.0, 1.0), 3, 2, ends=())
    w = side(R, "w", 0.0, 2.1, 4.0)
    if w:
        e = w[0]
        hung(R, e, "screen_tv", e.p[1] - 52.4)
        hung(R, e, "whiteboard_wall_notes", e.p[1] - 55.2)
    R.on_wall("shelf_low", R.walls(1.0, ("outer",)), n=2)
    R.on_wall("plant_pot", n=2, low=True)
    F.posters(R, 1)
    F.bins(R)


def quiet_study(R):
    """Reading places under the south windows, two tables in the middle, low shelves along the wall of the stair, armchairs by the west windows."""
    for e in R.walls(3.0, ("outer",)):
        if e.n[1] < -0.9:
            for a, b in e.free(0, 0.8, 0.4, low=True):
                n = int((b - a) / 2.4)
                for i in range(n):
                    s = a + (b - a) * (i + 0.5) / n
                    if R.stand(e, "table_study", s, 0.12):
                        F.chairs_at(R, "chair_task", e.at(s, 0.63), e.yaw, 1.8, 1.0, "f", 2)
        else:
            for i, s in enumerate((2.2, 4.5)):
                R.put(("armchair_teal", "armchair_orange")[i], e.at(s, 0.62), e.yaw + (-0.25, 0.25)[i])
            R.put("lamp_floor", e.at(3.35, 0.4), e.yaw)
    for p in ((4.65, 53.35), (8.0, 53.6)):                                 # a way between them to the shelves
        if R.put("table_study", p, math.pi / 2, pad=0.02):
            F.chairs_at(R, "chair_task", np.array(p), math.pi / 2, 1.8, 1.0, "fb", 2)
    w = side(R, "n", 0.0, 2.1, 4.0)
    if w:
        e, a, b = w
        R.line(e, "shelf_low", a + 0.2, b - 0.2, 0.92, limit=5)
        for i in range(2):
            painting(R, w, 1.3, 0.9, 1.3, 171 + i, at=0.28 + 0.44 * i)
        R.take(obb(*e.at((a + b) / 2, 0.05), (b - a) / 2, 0.05, e.yaw, 1.2, 2.3))
    R.on_wall("notice_board")
    R.on_wall("plant_pot", n=2, low=True)
    F.posters(R, 1)
    F.bins(R)


def institute_lounge(R):
    """Lounge of floor 2: a planted bench in the light from above, a kitchen line, high tables, sofas along the glass front."""
    B, m, y = R.B, R.mesh, R.y
    g = Polygon(B.frame.local(np.array(SKYLIGHT)))
    R.clear((55.3, 18.2), 1.9, 9.0)                                          # from the corridor to stair B and to the library
    R.clear((57.0, 24.1), 5.4, 2.0)
    c = np.array(g.centroid.coords[0])
    q = shapely.get_coordinates(g)
    a = math.atan2(*(q[2] - q[1])[::-1])
    if R.put_box(c, 3.3, 2.5, a, 1.0):
        ring = lambda o, i: shapely.difference(g.buffer(o, join_style="mitre"), g.buffer(i, join_style="mitre"))
        K.prism(B, R.key, ring(0.2, -0.28), y, y + 0.1, "wood_dark", collide=False)
        K.prism(B, R.key, ring(0.3, -0.24), y + 0.1, y + 0.45, OAK, OAK, OAK, collide=False)
        K.prism(B, R.key, ring(-0.24, -0.3), y, y + 0.62, "metal_black", "metal_black", collide=False)
        m.flat("mulch", g.buffer(-0.3, join_style="mitre"), y + 0.56)
        for i, k in enumerate((-0.62, 0.0, 0.62)):
            B.prop("plant_pot", *(c + right(a) * k + fwd(a) * (0.12, -0.14, 0.1)[i]), 0.9 * i, y + 0.16 + 0.05 * (i % 2), R.key)
        B.col.box(c[0], c[1], y, y + 0.45, 3.1, 2.35, a, TAG["wood"])
        B.col.box(c[0], c[1], y, y + 0.62, 2.0, 1.25, a, TAG["metal"])
    w = side(R, "w", 0.0, 2.3, 3.0)
    if w:
        e, s0, s1 = w
        panel(R, w, 0.0, R.h - 0.02, OAK, 0.03)
        words(R, "INSTITUTE LOUNGE", (e, s0 + 0.3, s1 - 0.3), 2.5, 0.2, "int_text_dark", off=0.04)
    F.kitchenette(R, stove=False)
    for i, z in enumerate((14.9, 16.9)):
        p = np.array((58.6 + 1.7 * i, z))
        if R.put("table_high", p, 0.4 * i):
            for k in range(3):
                n = fwd(0.4 * i + (k + i) * math.pi / 2)
                R.put("stool_bar", p + n * 0.64, yaw_of(-n), pad=-0.03)
    east = max(R.walls(4.0, ("outer",)), key=lambda e: e.L)
    for i, s in enumerate(np.linspace(1.7, east.L - 1.7, 3)):
        F.sofa_group(R, east.at(s, 0.5), east.yaw, ("orange", "teal", "navy")[i])
    for p in ((63.4, 24.7), (63.5, 13.6)):
        R.put("plant_pot", p, 0.6)
    R.on_wall("extinguisher")
    F.bins(R)


# Floors 1 and 2. The floor plans of the building show only its stairs and lifts and the flats above, so the rooms down here are ours. They are drawn in
# the building's plan axes (x east, z south); the curved north bar has axes of its own, u along its corridor from (36, 29) and v across it to the south.
NO, NU, NV = np.array((36.0, 29.0)), np.array((0.92848, -0.37139)), np.array((0.37139, 0.92848))
LIFTS, EAST, SB = -7.7, 53.47, 50.4                       # u of the wall beside the lifts, x of the west wall of the institute's lobby, z of the corridor wall in the south bar
SKYLIGHT = ((-221.274, 153.371), (-220.433, 154.958), (-222.667, 156.205), (-223.523, 154.627))      # in the floor of storey 3, campus metres
POLISHED = dict(floor="terrazzo_light", base="wood_dark")
LOW = 2.75                                                 # ceiling of the corridors, and of the halls that they open into without a step


def nb(u, v):
    return tuple(NO + NU * u + NV * v)


def strip(u0, u1, v0, v1):
    return Polygon([nb(u0, v0), nb(u1, v0), nb(u1, v1), nb(u0, v1)])


def shut(g, type, name="", num="", bar=False, ways=(), **kw):
    """Closed room for `zones`, whose areas are otherwise open to the corridors. bar: it stands square to the north bar. ways: places of its doors, with
    the width as a third number where that is not 1 m; without them the generator chooses the place."""
    opts = dict(dict(axis=(NU, NV)) if bar else {}, known=True, ways=ways, **kw.pop("opts", {}))
    return g, type, name, dict(kw, num=num, group=None, opts=opts)


def f_after(B, fl, L):
    """Doors, and on floor 2 the light well. The main stair opens to the side, because a lift stands close before its front."""
    for s in fl.spaces:
        for x, z, *w in s.opts.get("ways", ()):
            fl.door(s, None, np.array((x, z)), w=w[0] if w else 1.0)
    for s in fl.spaces:
        s.dim = min(s.dim, 0.999)                                            # no room is left in the dark by chance
        if s.type == "office" and s.furnish is True:
            s.furnish = office
        elif s.name == "Institute Offices":
            s.furnish = (front_office, open_office)[fl.level - 1]
    corners(fl)
    fl.fittings.append(black_frames)
    # The doors of the stairs hang as the plan has them on the storeys above: an open leaf leaves the way up free.
    fl.door("Stair A", "Stair Hall", np.array((19.86, 28.28)), hinge=np.array((20.24, 27.84)))
    hall = min(fl.find("Corridor"), key=lambda s: shapely.distance(s.poly, shapely.points(9.9, 49.2)))
    fl.door("Stair C", hall, np.array((9.333, 49.191)), hinge=np.array((9.367, 48.692)))
    if fl.level == 1:
        fl.door("Stair B", "O'Bryant Institute Lobby", np.array((54.929, 13.466)), hinge=np.array((55.341, 13.183)))
    if fl.level == 2:
        fl.door("Stair B", "Institute Lounge", np.array((54.69, 13.63)))
        fl.wall(fl.find("209")[0], fl.find("Stair Hall")[0])                 # glass only towards the corridor: this side carries the signs
        light_well(B, fl)


def corners(fl):
    """Every wall of a storey ends at the far side of the wall that it meets or runs into. Square ends would stick out of all the corners that are not square."""
    plain = fl.derive

    def derive():
        plain()
        ends = [(w, e) for w in fl.walls if w.style != "open" for e in (0, 1)]
        pts, meet = shapely.points(np.array([w.q if e else w.p for w, e in ends])), {}
        for i, j in zip(*shapely.STRtree(pts).query(pts, predicate="dwithin", distance=0.006)):
            if i != j:
                meet.setdefault(i, []).append(ends[j])
        for i, M in meet.items():
            (w, e), away = ends[i], [-o.d if k else o.d for o, k in M]
            d, o = w.d if e else -w.d, M[0][0]
            c, far = float(d @ away[0]), o.n if o.n @ d > 0 else -o.n          # c: 1 = straight on
            if len(M) == 1 and o.t == w.t and c > -0.8:                      # up to where the outer sides of the two meet
                w.ext[e] = w.t / 2 * math.sqrt((1 - c) / (1 + c)) + 0.0004
            if abs(d @ o.n) > 0.15 and (len(M) == 1 or len(M) == 2 and away[0] @ away[1] < -0.999):
                w.cut[e] = [((w.q if e else w.p) + far * (o.t / 2 + 0.0002), far)]
    fl.derive = derive


def black_frames(fl):
    """Glass walls in black from the floor up: posts beside the glass over their doors, and the gap between baseboard and frame closed in the colour of the baseboard."""
    mesh, black = fl.b.mesh(fl.level), fl.b.palette["glass_frame"]
    for w in fl.walls:
        for o in w.ops if w.style == "glass" else ():
            if o.kind == "door" and o.vis > o.y1 + 0.1:
                for c in (w.at(o.s0 - 0.0295), w.at(o.s1 + 0.0295)):         # half a millimetre into the opening, else a bright line of wall shows beside them
                    mesh.box(black, c[0], c[1], fl.y + o.y1 + 0.06, fl.y + o.vis, 0.06, w.t + 0.03, math.atan2(w.d[1], w.d[0]), "b")
    for s in fl.spaces:
        for info in fl.edges.get(id(s), ()) if s.base and not s.void else ():
            for i, e in enumerate(info):
                if e["wall"] is not None and e["wall"].style == "glass" and e["kind"] == "wall":
                    fl._band(mesh, info, i, s.base, 0.1, 0.121, 0.014, [(a, b, fl.y + c, fl.y + d) for a, b, c, d, _ in e["holes"]])


def light_well(B, fl):
    """Opening in the ceiling below the glass in the floor of storey 3: white sides, bright top."""
    g = Polygon(B.frame.local(np.array(SKYLIGHT)))
    x, z = g.centroid.coords[0]
    s = fl.at(x, z)
    s.ceil_poly = shapely.difference(fl.outline, g)
    c = shapely.get_coordinates(g)

    def build(f):
        K.prism(B, f.level, shapely.difference(g.buffer(0.09, join_style="mitre"), g), s.top - 0.2, 7.0, WHITE, None, WHITE, collide=False)
        B.mesh(f.level).flat("int_skylight", g, 7.0, False)
        B.light(x, 6.94, z, f.level, 9.0, 10.0, (0.9, 0.95, 1.0), (2.4, 1.7), yaw=math.atan2(*(c[2] - c[1])[::-1]))
    fl.fittings.append(build)


# areas that both floors have in common
# The wall of stair A runs on to the corner before the lifts, then the wall follows their fronts. Beside lift B it is thinner than theirs: 3 cm to the east, its far side is in line with it.
LANDING = [(20.613, 27.711), (21.218, 27.502), (21.141, 27.311), (21.8, 26.0), (22.6, 25.8), (23.275, 26.454), (24.083, 26.129), (24.7, 25.0)]
SHAFTS = Polygon([*LANDING, nb(LIFTS, -8.0), nb(LIFTS, -14), (18.6, 23.0), (19.2, 26.5)])
MAIN = Polygon([(15.85, 29.0), (20.0, 27.0), *LANDING, nb(LIFTS, -7.094), nb(LIFTS + 0.03, -7.094), nb(LIFTS + 0.03, 1.1), (25.4, 34.425), (25.4, 41.942), (21.328, 42.279), (21.33, 32.609), (15.85, 32.609)])
WAY = Polygon([nb(LIFTS + 0.03, -1.1), (EAST, 20.827), (EAST, 23.197), nb(LIFTS + 0.03, 1.1)])
CROSSING = Polygon([(21.328, 42.279), (28.782, 41.663), (29.2, 45), (28.224, 48.493), (17.38, 48.312), (16.5, 46)])
SOUTH = [(9.1, 47), (17.38, 48.312), (28.224, 48.493), (28.4, 47), (31.3, 47), (31.3, SB), (12.1, SB), (12.1, 52.9), (9.225, 52.9), (9.225, 51.117), (9.1, 51.108)]
CORNER = Polygon([nb(14, 0), (EAST, 21), (EAST, 13.5), (52.0, 10.0), (50.5, 8.0), nb(14, -16)])                 # beside stair B
TIP = Polygon([(54.5, 12.5), (55.94, 12.626), (63.455, 12.492), (65.5, 11.5), (63, -1), (50, 5)])               # behind stair B
FRONT = [(EAST, 13.5), (54.5, 12.5), (55.94, 12.626), (63.455, 12.492), (66, 12.6)]                             # north side of the hall before stair B
WEST = Polygon([(6, 32), (15.75, 32), (15.75, 37.4), (21.33, 37.4), (21.33, 43), (6, 43)])
SOUTHWEST = Polygon([(-1, 47), (5, 47.5), (6.4, 49.5), (12.1, 51), (12.1, 59), (-1, 59)])                       # round stair C
SPINE = Polygon([(25.4, 30), nb(-7.5, 0), nb(-7.5, 14), (28.782, 41.663), (25.4, 41.942)])


def halls():
    """Closed shafts beside the lifts, restrooms by the main stair, and the ways from stair to stair. They come last and cut the rooms to size."""
    return [(SHAFTS, "solid", "Shaft", dict(group=None, solid=True)), (box(14.2, 29.0, 15.85, 32.609), "solid", "Shaft", dict(group=None, solid=True)),
            shut(box(15.75, 32.609, 18.55, 37.4), "restroom", "Women's Restroom", ways=[(17.2, 32.609)], furnish=washroom("s", "w"), accent=("int_tile_teal", -math.pi / 2)), shut(box(18.55, 32.609, 21.33, 37.4), "restroom", "Men's Restroom", ways=[(19.95, 32.609)], furnish=washroom("s", "w"), accent=("int_tile_teal", -math.pi / 2)),
            (MAIN, "lobby", "Stair Hall", dict(POLISHED, ceil=WHITE, ceil_h=LOW, furnish=stair_hall, light=more_lamps((17.3, 31.2), (24.9, 27.5), base=panels(3.0, 4.6, [(*ISLAND, 1.9)])))),
            (WAY, "corridor", "Corridor", dict(furnish=walk, light=walk_lamps, opts=dict(axis=(NU, NV)))), (CROSSING, "lounge", "Crossing", dict(ceil_h=LOW, furnish=crossing))]


WVF = dict(
    lines={(1, 2): [[nb(18.6, 0), nb(LIFTS, 0), 2.2], [(31.3, 49.3), (9.3, 49.3), 1.9, dict(depth=(0, 0))]]},
    zones={
        1: [shut(CORNER, "classroom", "", 101, True), shut(strip(-1.5, 2.9, 0, -14), "seminar", "", 105, True, style="glass", accent=("int_wall_mustard", "long"),
                 furnish=meeting("w", [(4.95, 2.13, "along", 3, 1, (-1,))], [("screen_tv", 4.6), ("whiteboard_wall_notes", 7.3)], (33.13, 19.41, 1))), shut(strip(LIFTS, -1.5, 0, -14), "classroom", "", 107, True),
            shut(Polygon([nb(0, 0), (EAST, 22), (EAST, 40), nb(0, 16)]), "auditorium", "Cabral Center", 106, True, [(EAST, 28.6, 2.0)], furnish=cabral, floor="concrete_polished", wall=WHITE, ceil=WHITE,
                 ceil_h=2.95, base="wood_dark", light=cabral_lamps, loot=0.8),
            shut(strip(-5.1, 0, 0, 16), "kitchen", "Institute Kitchen", 108, True, furnish=institute_kitchen), shut(strip(-7.5, -5.1, 0, 16), "storage", "Event Storage", "", True, furnish=event_store),
            shut(TIP, "gallery", "Heritage Room", 110, ways=[(59.7, 12.56, 2.0)], wall=WHITE, ceil=WHITE, floor="wood_floor_oak", furnish=heritage, style="glass"),
            shut(SPINE, "conference", "Meeting Room", 114, style="glass", accent=("int_wall_petrol", "long"),
                 furnish=meeting("e", [(4.4, 2.45, "out", 2, 2, ())], [("screen_tv", 4.4), ("whiteboard_wall_notes", 7.3)], (30.35, 41.42, 1), "chair_task_orange")),
            shut(WEST, "lounge", "Common Room", ways=[(21.33, 40.6)], furnish=lime_corner, light=more_lamps((19.2, 38.7), (13.2, 33.6)), floor="carpet_grey", accent=("int_wall_lime", "outer"), style="glass"),
            shut(SOUTHWEST, "laundry", "Laundry", ways=[(10.6, 52.9)], furnish=wash_house), shut(box(12.1, SB, 16, 59), "mailroom", "Mail Room", ways=[(16, 55.2)], furnish=mail_room), shut(box(23.4, SB, 27.4, 59), "office", "Residence Office", furnish=residence_office),
            shut(box(27.4, SB, 31.3, 53.8), "restroom", "All-Gender Restroom", "011", ways=[(31.3, 52.1)], furnish=washroom("n", "s"), light=dict(k=7.0), accent=("int_tile_teal", math.pi)), shut(box(27.4, 53.8, 31.3, 59), "restroom", "All-Gender Restroom", "012", ways=[(31.3, 55.7)], furnish=washroom("w", "n"), accent=("int_tile_teal", 0.0)),
            *halls(), (Polygon(SOUTH), "corridor", "Corridor", dict(furnish=walk, light=more_lamps((10.6, 51.7)))), (strip(2.9, 6.1, -1.1, -16), "vestibule", "North Entrance", dict(POLISHED, furnish=north_entrance, opts=dict(axis=(NV, -NU)))),
            (Polygon([*FRONT, (66, 38), (EAST, 38)]), "lobby", "O'Bryant Institute Lobby", dict(POLISHED, furnish=obryant, ceil=WHITE, ceil_h=2.95)),
            (box(16, SB, 23.4, 59), "lobby", "West Village F Lobby", dict(POLISHED, furnish=reception("WEST VILLAGE F", color="grey", more=mats, seat=0.85), opts=dict(entry=True))),
            (box(31.3, 47, 39, 59), "lobby", "Visitor Center", dict(floor="int_floor_grey", ceil=WHITE, ceil_h=2.9, furnish=visitors))],
        2: [shut(TIP, "openoffice", "Student Organizations", 201, ways=[(59.7, 12.56)], style="glass", furnish=open_office),
            shut(CORNER, "conference", "Conference Room", 203, True, accent=("int_wall_navy", "long"), furnish=meeting("e", [(2.3, 3.4, "along", 3, 2, (-1, 1))], [("screen_tv", 2.3)], (47.3, 19.36, 3))),
            shut(strip(-1.5, 2.9, 0, -14), "seminar", "", 207, True, accent=("int_wall_teal", "long"),
                 furnish=meeting("w", [(5.05, 2.13, "along", 3, 1, (-1,))], [("whiteboard_wall_notes", 3.4), ("screen_tv", 6.3)], (33.13, 19.41, 1), "chair_cafe_wood")),
            shut(strip(LIFTS, -1.5, 0, -14), "study", "Tutoring Center", 209, True, style="glass", accent=("int_wall_orange", "long"),
                 furnish=study_room([("whiteboard_wall_notes", 31.82, 22.79), ("whiteboard_wall_notes", 33.16, 26.14), ("screen_tv", 27.95, 29.35)], (27.42, 28.02, 3))),
            shut(Polygon([nb(8.2, 0), (EAST, 22), (EAST, 25.361), (66, 25.361), (66, 38), nb(8.2, 16)]), "study", "Institute Library", 204, True, [(57.0, 25.361)], furnish=institute_library, light=False,
                 floor="carpet_grey", accent=("drywall_red", "long"), style="glass"),
            shut(strip(0, 8.2, 0, 16), "classroom", "", 206, True), shut(strip(-7.5, 0, 0, 16), "classroom", "", 208, True),
            shut(SPINE, "seminar", "", 210, style="glass", accent=("int_wall_sky", "long"),
                 furnish=meeting("e", [(2.1, 2.1, "", 0, 0, ()), (4.4, 3.6, "", 0, 0, ()), (6.8, 2.1, "", 0, 0, ())], [("screen_tv", 4.4), ("whiteboard_wall_notes", 7.3)], (30.35, 41.42, 1), "chair_cafe_wood")),
            shut(WEST, "study", "Study Lounge", 211, ways=[(21.33, 40.6)], light=more_lamps((19.2, 38.7), (13.2, 33.6)), style="glass",
                 furnish=study_room([("screen_tv", 17.15, 37.47), ("whiteboard_wall_notes", 19.94, 37.47)], (15.68, 33.1, 4), (12.6, 32.67, "teal"))),
            shut(SOUTHWEST, "study", "Quiet Study", 218, ways=[(10.6, 52.9)], furnish=quiet_study), shut(box(12.1, SB, 19.8, 59), "classroom", "", 216), shut(box(19.8, SB, 23.7, 59), "seminar", "Group Study", 215, style="glass", accent=("int_wall_plum", "long"),
                 furnish=meeting("w", [(2.05, 1.0, "out", 1, 1, (1,)), (4.6, 1.0, "out", 1, 1, (1,))], [("screen_tv", 2.05), ("whiteboard_wall_notes", 4.6)], (23.63, 53.82, 1), "chair_cafe_wood")),
            shut(box(23.7, SB, 27.5, 59), "seminar", "Group Study", 214, style="glass", accent=("int_wall_green", "long"),
                 furnish=meeting("e", [(2.45, 1.0, "out", 1, 1, (1,)), (4.95, 1.0, "out", 1, 1, (1,))], [("screen_tv", 2.45), ("whiteboard_wall_notes", 4.95)], (23.77, 54.62, 1))), shut(box(27.5, SB, 32.2, 59), "office", "Director's Office", 213, furnish=director), shut(box(32.2, 47, 39, 59), "conference", "Conference Room", 212, style="glass", accent=("drywall_red", "long"), furnish=board_room),
            *halls(), (Polygon([(32.2 if x == 31.3 else x, z) for x, z in SOUTH]), "corridor", "Corridor", dict(furnish=walk, light=more_lamps((10.6, 51.7)))),
            (Polygon([*FRONT, (66, 25.361), (EAST, 25.361)]), "lounge", "Institute Lounge", dict(ceil=WHITE, furnish=institute_lounge, light=panels(3.0, 4.6, [(59.48, 20.54, 2.0)])))]},
    must={1: [S("suite", w=7.9, name="Institute Offices", num="103", at=nb(10.05, -5), style="glass")], 2: [S("suite", w=11.1, name="Institute Offices", num="205", at=nb(8.45, -5), style="glass")]},
    after=f_after)


# ---------------------------------------------------------------- Stetson West: dining pavilion

def stetson_west(plan):
    B = Builder(plan, dict(HALLS, floor_hall="vct_beige", floor_lobby="vct_beige", floor_dining="terrazzo_light"))
    spec = {**G.T["stetson_west"], "must": {(2, 4): [S("restroom", 42, 5.0, 6.4, name="Shared Bathroom", at=(12, 24)), S("restroom", 36, 4.4, 5.6, name="Shared Bathroom", at=(8, 30)),
                                                    S("lounge", 44, 5.4, 7.4, name="Multimedia and Study Lounge", at=(12, 33), style="glass", opts={"vending": 1}),
                                                    S("storage", 10, 1.8, 2.4, name="Trash Room", at=(8, 38))]},
            "lines": {None: [[(9.8, 0), (9.8, 43), 1.9]]},
            "zones": {2: [(box(0, 8.2, 8.9, 13.3), "lounge", "Stair Lounge", dict(floor="vct_beige", furnish=sw_stairhall))]},
            "after": sw_stair}
    G.draw(B, spec, levels=[l for l in B.floors if l > 1])
    sw_ground(Draw(B, 1))
    B.later.append(lambda: sw_flight(B))
    return B


STEPS = (2.7, 9.9, 8.55, 11.6)                      # flight from the Forsyth Street doors up to storey 2


def sw_stair(B, fl, L):
    if fl.level == 2:
        x0, z0, x1, z1 = STEPS
        fl.add(box(*STEPS), "void", group="circ", void=True, shaft=False, ceil=WHITE, ceil_h=2.8, opts=dict(gates=[LineString([(x1, z0), (x1, z1)])]))
        for s in fl.spaces:
            if s.name == "Stair Lounge":
                s.opts["axis"] = ((1, 0), (0, 1))
    s = fl.at(15.8, 9.0)
    if s is not None and s.type == "dorm" and s.poly.bounds[0] > 12.5:      # behind the lifts, reached through the room beside it
        s.type, s.name, s.num, s.floor = "bath", "Bathroom", "", None


def sw_flight(B):
    x0, z0, x1, z1 = STEPS
    y0, y1 = B.floors[1].y, B.floors[2].y
    K.flight(B, 1, (x0, (z0 + z1) / 2), (x1, (z0 + z1) / 2), z1 - z0 - 0.14, y0, y1, "terrazzo_light", WHITE, nose=0.03, lip=0.04)


def sw_stairhall(R):
    F.sofa_group(R, np.array((4.6, 8.75)), math.pi, "teal")
    R.on_wall("plant_pot", n=2, low=True)
    R.on_wall("notice_board")


def sw_ground(D):
    tile = dict(floor="vct_beige", ceil=WHITE, ceil_h=2.8)
    D.open_floor("dining", "Stetson West Dining Hall", floor="terrazzo_light", ceil=WHITE, ceil_h=0, furnish=False, light=False, base="metal_grey")
    D.entries(2.6, 0.8, "lobby", "Courtyard Entrance", floor="terrazzo_light", ceil=WHITE, ceil_h=0)
    # residence bar
    D.area((8.85, 0, 10.75, 44), "corridor", "Corridor", **tile)
    D.area((10.75, 3.3, 11.95, 11.65), "corridor", "Corridor", **tile)
    D.area((6.3, 39.2, 8.85, 44), "corridor", "Corridor", **tile)
    D.area((0, 5.0, 8.85, 16.6), "lobby", "Stetson West Lobby", furnish=sw_lobby, opts=dict(entry=True), **tile)
    x0, z0, x1, z1 = STEPS
    D.room(STEPS, "lobby", "Main Stair", group="circ", furnish=False, light=False, shaft=True, loot=0, floor="vct_beige", opts=dict(no_plate=True))
    D.area((10.75, 13.4, 17.8, 16.6), "lobby", "Dining Hall Entrance", furnish=False, **tile)
    D.rooms(0, 8.85, 16.6, 39.2, 6, "dorm", "Double Room", nums=[str(103 + 2 * i) for i in range(6)], door="e", along="z")
    D.room((0, 0, 8.85, 5.0), "dorm", "Double Room", "101", door=(8.85, 3.6))
    D.room((10.75, 0, 18, 3.3), "storage", "Trash Room", "", door=(10.75, 1.8), leaf="door_metal")
    D.room((14.3, 6.95, 17.6, 13.4), "storage", "Storage", "", door=(16.0, 13.4))
    D.room((10.75, 11.65, 14.3, 13.4), "restroom", "All-Gender Restroom", "101A", door=(10.75, 12.5))
    D.room((10.75, 16.6, 16.9, 23.4), "shop", "Night Owl To Go", "110", door=[(14.6, 16.6)], w=1.8, glass=True, furnish=to_go, floor="int_floor_grey", ceil=WHITE, light=slots(2.4, "x", 2.0, 1.0))
    D.rooms(10.75, 18, 23.4, 44, 5, "dorm", "Double Room", nums=[str(112 + 2 * i) for i in range(5)], door="w", along="z")
    # pavilion: kitchen at the north wall, counters in front of it, tables to the courtyard
    D.room((17.6, 0, 38.4, 7.4), "kitchen", "Kitchen", "120", door=[(19.2, 7.4), (36.6, 7.4)], w=1.2, ceil_h=2.8)
    D.room((38.4, 0, 46, 7.4), "seminar", "Demonstration Kitchen", "122", door=(40.0, 7.4), glass=True, furnish=demo, floor="tile_white", ceil=WHITE)
    D.area((17.8, 7.4, 46, 14.2), "servery", "Stetson West Dining Hall", floor="int_slate_tile", ceil="int_wall_charcoal", ceil_h=0, furnish=False, light=False, base="metal_grey")
    D.columns([(x, z) for x in (23.6, 30.4, 37.2) for z in (14.2, 20.4, 26.6)], 0.5, WHITE, round_=True)
    D.set((17.8, 7.4, 46, 14.0), sw_food)
    D.set((17.2, 14.6, 46, 33), sw_tables)


def sw_lobby(R):
    """Desk beside the stair that leads up from the street doors."""
    B = R.B
    for d in R.doors:
        if d[3].kind == "outer":
            R.clear(d[0] + d[1] * 1.3, d[2] + 0.3, 2.6, d[3].yaw)
    x0, z0, x1, z1 = STEPS
    R.clear((1.6, 10.75), 2.6, 5.0)
    p = np.array((6.0, 15.0))
    R.put("desk_front", p, 0.0)
    R.put("chair_task", p + (-0.5, 0.85), 0.25, check=False)
    w = side(R, "s", 0.1, 2.5)
    if w:
        panel(R, (w[0], w[1], w[2]), 0, 2.7, WALNUT)
        words(R, "STETSON WEST", w, 2.2, 0.2, "int_text_white", off=0.05)
    F.sofa_group(R, np.array((4.2, 5.6)), math.pi, "teal")
    R.containers(3, 2)
    for k in ("kiosk_info", "notice_board", "plant_pot", "plant_pot"):
        R.on_wall(k)
    F.bins(R)


def to_go(R):
    """Night shop for food to take away."""
    w = side(R, "s", 0.0, 2.05)
    if w:
        K.coolers(R, w[0], w[1], w[2])
    w = side(R, "e", 0.0, 1.9)
    if w:
        n = int((w[2] - w[1]) / 1.9)
        for i in range(n):
            K.gondola(R, w[0].at(w[1] + (w[2] - w[1]) * (i + 0.5) / n, 0.46), 1.8, w[0].yaw, 1.75)
    K.gondola(R, (14.3, 19.7), 1.8, math.pi / 2, 1.3)
    p = (12.2, 18.1)
    if R.put_box(p, 0.7, 1.9, 0, 1.0):
        K.counter(R.B, R.key, [(p[0], p[1] - 0.95), (p[0], p[1] + 0.95)], R.y, 0.62, 0.94, "int_wall_orange", "plastic_white")
        R.B.prop("register_top", p[0], p[1], math.pi / 2, R.y + 0.94, R.key)
    R.containers(3, 1)


def demo(R):
    """Teaching kitchen: island with a hood, cameras and screens over it, two rows of stools."""
    m, y = R.mesh, R.y
    c = np.array(R.net.centroid.coords[0]) + (0, -0.6)
    if R.put_box(c, 3.0, 1.0, 0, 0.95):
        K.counter(R.B, R.key, [c - (1.5, 0), c + (1.5, 0)], y, 0.9, 0.92, "metal_brushed", "int_granite_black")
        m.box("rubber_black", c[0], c[1], y + 0.92, y + 0.94, 0.8, 0.5, 0, "b")
        m.box("metal_brushed", c[0], c[1], y + 2.1, y + R.h, 1.2, 0.8, 0, "t")
    for i in range(4):
        R.put(T.have("stool_bar"), c + (-1.2 + 0.8 * i, 1.0), 0.3 * i, pad=-0.04)
    w = side(R, "n", 0.0, 2.0)
    if w:
        R.line(w[0], T.have("kitchen_line_a"), w[1], w[2], 2.42, limit=2)
    R.on_wall("screen_tv", n=3)


COUNTERS = (  # x from-to, food, name, colours of front and sign, lines of the boards
    ((19.4, 26.6), "hot", "HEARTH", "int_tile_red", "drywall_red", ("ROAST CHICKEN", "MAC AND CHEESE", "GREEN BEANS", "SOUP OF THE DAY")),
    ((28.6, 35.8), "fruit", "PAPER LANTERN", "int_wood_birch", "int_wall_charcoal", ("RICE BOWLS", "NOODLES", "ROLLS", "MISO SOUP")))


def sw_food(R):
    """Two counters in front of the kitchen, an open cooking island and a drinks table between them and the tables."""
    m, y = R.mesh, R.y
    for (a, b), food, name, front, sign, menu in COUNTERS:
        E.station(R, (a, 9.75), (b, 9.75), name, front, sign, "metal_brushed", food, back=2.2, menu=menu, titles=("TODAY", "ALWAYS"), fascia_y=2.36, hoods=2 if food == "hot" else 1)
    # exhibition kitchen: guests look at the cooks from three sides
    c = np.array((40.6, 10.8))
    g = [(c[0] - 1.9, c[1] + 1.2), (c[0] + 1.9, c[1] + 1.2)]
    K.counter(R.B, R.key, g[::-1], y, 0.7, 0.92, "int_tile_teal", "int_granite_black")
    R.take_poly(K.path(g, 0.7), 0.95)
    E.guard(R, [g[1], g[0]], 0.92)
    K.counter(R.B, R.key, [(c[0] + 1.6, c[1] - 1.0), (c[0] - 1.6, c[1] - 1.0)], y, 0.8, 0.92, "metal_brushed", "metal_brushed", 0.0)
    R.take_poly(box(c[0] - 1.6, c[1] - 1.4, c[0] + 1.6, c[1] - 0.6), 0.95)
    E.hood(R, (c[0], c[1] - 0.9), 3.0, 1.1, 0.0, 2.05, 0.4)
    for i, k in enumerate(("drink", "coffee", "cereal")):
        E.machine(R, (18.35, 10.2 + 1.1 * i), math.pi / 2, k)
    for x in (22.0, 26.4, 30.8, 35.2, 40.0):
        slot(R, (x - 1.3, 12.6), (x + 1.3, 12.6), 0.24, 5.0, DAY)
    for x in np.arange(19.6, 43.6, 1.9):
        spots(R, [(x, 11.2)], None, 3.4, 1, 0.08, 6.0)


def sw_tables(R):
    """Seats for about a hundred and fifty: rows in the middle, booths on the inner wall, high tables at the glass."""
    m, y = R.mesh, R.y
    for d in R.doors:
        R.clear(d[0] + d[1] * 1.4, d[2] + 0.4, 2.8, d[3].yaw)
    T.window_bar(R, 3.0, 0.3, stool=T.have("stool_bar"), top="int_wood_birch")
    R.clear((26.0, 15.4), 17.0, 1.7)
    for i, x in enumerate(np.arange(21.4, 43.4, 2.75)):
        for j, z in enumerate(np.arange(17.4, 31.2, 2.15)):
            p = np.array((x, z))
            four = (i + j) % 3
            w = 1.35 if four else 0.8
            if K.table(R, p, 0, w, 0.8, 0.74, ("int_wood_birch", "plastic_white")[j % 2], "metal_brushed", pad=-0.1):
                F.chairs_at(R, ("chair_cafe_wood", "chair_cafe_black", "chair_shell_green")[(i + 2 * j) % 3], p, 0, w, 0.8, "fb", 2 if four else 1, pull=0.03, jitter=0.06)
    R.on_wall("screen_tv", n=3)
    R.on_wall("plant_pot", n=4, low=True)
    F.bins(R, np.array((20.0, 15.2)))
    F.bins(R, np.array((42.0, 15.0)))
    R.on_wall(T.have("tray_return", "shelf_low"))
    spots(R, [(x, z) for x in np.arange(20.4, 43.6, 2.9) for z in np.arange(16.0, 31.6, 2.9)], None, 5.2, 2, 0.1, 9.0, DAY)
    for x, z in ((23.0, 18.6), (28.5, 18.6), (34.0, 18.6), (39.5, 18.6), (23.0, 24.8), (28.5, 24.8), (34.0, 24.8)):
        K.ring_lamp(R, (x, z), 0.75, R.s.top - 0.42, 1.6, 0.08)


# ---------------------------------------------------------------- West Village A, B, C, E, G

def market(R):
    """Small grocery on the ground floor: shelves, coolers, a till at the door."""
    m, y = R.mesh, R.y
    walls = sorted([e for e in R.walls(2.0) if not e.door], key=lambda e: e.windows - 0.1 * e.L)
    if walls:
        for a, b in walls[0].free(0, 2.05, 0.15)[:1]:
            K.coolers(R, walls[0], a, b)
    if len(walls) > 1:
        for a, b in walls[1].free(0, 1.9, 0.15)[:1]:
            for i in range(min(3, int((b - a) / 1.9))):
                K.gondola(R, walls[1].at(a + 0.95 + 1.9 * i, 0.46), 1.8, walls[1].yaw, 1.75)
    d = R.doors[0] if R.doors else None
    if d is not None:
        for sg in (1, -1):
            p = d[0] + d[1] * 1.7 + d[3].d * sg * 2.3
            a = d[3].yaw + math.pi / 2
            if R.put_box(p, 1.9, 0.7, a, 1.0):
                r = right(a)
                K.counter(R.B, R.key, [p - r * 0.95, p + r * 0.95], y, 0.62, 0.94, "int_wall_green", "plastic_white")
                R.B.prop("register_top", p[0], p[1], a, y + 0.94, R.key)
                break
        words(R, "CORNER PANTRY", max(((e, a, b) for e in walls for a, b in e.free(2.1, 2.5, 0.1)), key=lambda t: t[2] - t[1]), 2.38, 0.22, "int_text_dark")
    long_u = R.W >= R.D
    for p, i, j in T.cells(R, 2.6 if long_u else 1.9, 1.9 if long_u else 2.6, 1.3):
        K.gondola(R, p, 1.7, math.atan2(R.d[1], R.d[0]) + (0 if long_u else math.pi / 2), 1.35)
    R.containers(1, 1)


def bay(R):
    """Where the corridor ends in a glass bay: an orange bench below the windows, pictures on the inner wall, a few seats."""
    B, m, y = R.B, R.mesh, R.y
    for e in sorted([e for e in R.walls(1.8) if e.windows], key=lambda e: -e.windows)[:1]:
        for a, b in e.free(0, 0.8, 0.12, low=True)[:1]:
            wide = [F.sight(R, e.at(s, 0.3), e.n) for s in (a + 0.6, b - 0.6)]
            for i in range(min(int((b - a) / 1.25), 4)):                   # from the wide end, and only while people can still pass
                s = a + 1.25 * (i + 0.5) if wide[0] >= wide[1] else b - 1.25 * (i + 0.5)
                if F.sight(R, e.at(s, 0.3), e.n) < 1.7:
                    break
                q, k = e.at(s, 0.33), e.at(s, 0.1)
                if R.put_box(q, 1.22, 0.6, e.yaw, 0.72):
                    m.box("int_fabric_orange", q[0], q[1], y + 0.06, y + 0.44, 1.22, 0.58, e.yaw, "b")
                    m.box("int_fabric_orange", k[0], k[1], y + 0.44, y + 0.72, 1.22, 0.12, e.yaw, "b")
                    B.col.box(q[0], q[1], y, y + 0.44, 1.22, 0.58, e.yaw, TAG["fabric"])
    pictures(R, [x for x in R.walls(1.3) if x.kind == "wall" and not x.windows], 1.9, 1.05, 97 + R.fl.level, ("int_wall_navy", "int_wall_mustard", "int_wall_cream", "int_wall_teal"))
    R.on_wall("plant_pot", low=True)
    R.on_wall("table_cafe", low=True)
    T.armchairs(R, ("grey", "orange"), 2.6)
    R.containers(1, 1)
    spots(R, grid(R.net, 2.2, 0.8), k=3.6)


def orange_lobby(R):
    """Street lobby of West Village A North after its renovation: gates and desk, orange glass wall, lamps at odd angles, a long banquette."""
    B, m, y = R.B, R.mesh, R.y
    for d in R.doors:
        if d[3].kind == "outer":
            R.clear(d[0] + d[1] * 1.4, d[2] + 0.4, 2.8, d[3].yaw)
    K.gates(R, (30.75, 17.15), (32.95, 21.2), 4)                       # from the corner of the lift block to the wall, clear of lift C and of 108
    desk(R, name="WEST VILLAGE A", mat="int_wall_orange", far=5.5)
    for e in sorted(R.walls(2.5), key=lambda e: -e.windows)[:3]:
        if e.windows < 0.8:
            continue
        for a, b in e.free(0, 0.8, 0.2, low=True):                        # orange bench along the glass with white tables
            n = int((b - a) / 1.9)
            for i in range(n):
                q = e.at(a + (b - a) * (i + 0.5) / n, 0.36)
                if R.put_box(q, 1.85, 0.62, e.yaw, 0.8):
                    m.box("int_fabric_orange", q[0], q[1], y + 0.06, y + 0.44, 1.86, 0.6, e.yaw, "b")
                    k = e.at(a + (b - a) * (i + 0.5) / n, 0.13)
                    m.box("int_fabric_orange", k[0], k[1], y + 0.44, y + 0.82, 1.86, 0.14, e.yaw, "b")
                    B.col.box(q[0], q[1], y, y + 0.44, 1.86, 0.6, e.yaw, TAG["fabric"])
                    t = e.at(a + (b - a) * (i + 0.5) / n, 1.05)
                    if K.table(R, t, e.yaw, 0.75, 0.75, 0.74, "plastic_white", "metal_brushed", round_=True):
                        R.put("chair_shell_white", e.at(a + (b - a) * (i + 0.5) / n, 1.75), e.yaw + math.pi, pad=-0.05)
    T.poufs(R, 5, ("int_fabric_orange", "int_fabric_blue", "fabric_grey"))
    crossed(R)
    R.on_wall("kiosk_info")
    R.on_wall("plant_pot", low=True)
    F.bins(R)


def crossed(R, step=2.3, k=3.6):
    """White tube lamps hung at odd angles."""
    rnd = np.random.default_rng(int(R.area))
    for x, z in grid(R.net, step, 1.2):
        a, L = rnd.uniform(0, math.pi), 1.5
        d, y = np.array((math.cos(a), math.sin(a))) * L / 2, R.s.top - rnd.choice((0.2, 0.28, 0.36))
        if not R.net.buffer(-0.15).covers(LineString([(x - d[0], z - d[1]), (x + d[0], z + d[1])])):
            continue
        R.mesh.box("light_panel", x, z, y - 0.05, y, L, 0.05, a, "")
        for s in (-0.6, 0.6):
            q = np.array((x, z)) + d * 2 / L * s
            R.mesh.tube("metal_grey", (q[0], y, q[1]), (q[0], R.s.top, q[1]), 0.005, 3)
        R.B.light(x, y - 0.1, z, R.key, k, 8.0, DAY, (1.3, 0.1), kind=0)


def a_north_after(B, fl, L):
    if fl.level != 1:
        return
    for s in fl.spaces:
        if s.name == "Quad Lounge" and s.type == "lobby":
            s.furnish, s.light, s.floor = pool(1, ("grey", "orange"), more=orange_panel), (lambda R: crossed(R, 2.6, 4.0)), "int_carpet_taupe"
            s.ceil, s.ceil_h = WHITE, 0


def orange_panel(R):
    """Glossy orange panels on the longest closed wall."""
    e = max((e for e in R.walls(2.0) if e.kind == "wall"), key=lambda e: max((b - a for a, b in e.free(0.1, 2.5, 0.05)), default=0), default=None)
    if e is None:
        return
    a, b = max(e.free(0.1, 2.5, 0.05), key=lambda t: t[1] - t[0])
    n = max(1, round((b - a) / 1.2))
    for i in range(n):
        panel(R, (e, a + (b - a) * i / n + 0.012, a + (b - a) * (i + 1) / n - 0.012), 0.02, R.h - 0.06, "int_wall_orange" if i % 4 else "int_metal_orange", 0.03)


def g_lounge(R):
    """Waiting area of the classrooms: blue chairs with tall black backs, beige sofas, a long table, yellow wall."""
    m, y = R.mesh, R.y
    F.sofa_group(R, np.array(R.net.centroid.coords[0]), yaw_of(R.n), "yellow")
    for e in sorted(R.walls(2.2), key=lambda e: -e.L):
        for a, b in e.free(0, 1.5, 0.2, low=False):
            for s in np.arange(a + 0.5, b - 0.45, 0.92):
                q = e.at(s, 0.46)
                if R.put_box(q, 0.8, 0.74, e.yaw, 1.35):
                    m.box("int_fabric_blue", q[0], q[1], y + 0.12, y + 0.44, 0.78, 0.7, e.yaw, "b")
                    k = e.at(s, 0.14)
                    m.box("int_fabric_charcoal", k[0], k[1], y + 0.12, y + 1.35, 0.8, 0.12, e.yaw, "b")
                    R.B.col.box(q[0], q[1], y, y + 0.44, 0.78, 0.7, e.yaw, TAG["fabric"])
    done = []
    for x, z in grid(R.net, 0.45, 1.5):
        q = np.array((x, z))
        if len(done) < 7 and all(np.hypot(*(q - o)) > 2.35 for o in done) and R.free((x, z, 1.05, 1.05, 1.0, 0.0, 0.0, 0.75, 1.5)):
            if F.round_table(R, q, "table_cafe", ("chair_shell_white", "chair_shell_black")[len(done) % 2], 4):
                done.append(q)
    R.containers(3, 2)
    R.on_wall("screen_tv")
    R.on_wall("plant_pot", n=2, low=True)
    F.bins(R)


def tiers(R):
    """Classroom with rows of desks that rise away from the board. The board hangs on the end wall beside the door, so the door stays level."""
    door = R.door_point()
    ends = [e for e in R.walls(4.0) if abs(float(e.n @ R.d)) > 0.7]
    if not ends:
        return F.lecture(R)
    e = min(ends, key=lambda e: abs(float((door - e.p) @ e.n)))
    fr = e.free(0.85, 2.1, 0.2)
    depth = F.sight(R, e.at(e.L / 2, 0.05), e.n)
    if not fr or depth < 7:
        return F.lecture(R)
    a, b = max(fr, key=lambda x: x[1] - x[0])
    F.front(R, e, a, b, podium=False)
    R.put("podium", e.at(max(a, b - 1.0), 1.2), e.yaw)
    c = shapely.get_coordinates(R.net)
    lo, hi = float(((c - e.p) @ e.d).min()), float(((c - e.p) @ e.d).max())
    first, pitch = 3.5, 1.32
    rows = int((depth - first - 0.2) / pitch)
    rise = min(0.17, max(0.0, (R.h - 2.1) / max(rows - 1, 1)))
    m, y = R.mesh, R.y
    for i in range(rows):
        v, h = first + i * pitch, rise * i
        end = depth + 2 if i == rows - 1 else v + pitch
        if h > 0.02:
            q = Polygon([e.at(lo - 1, v), e.at(hi + 1, v), e.at(hi + 1, end), e.at(lo - 1, end)])
            for g in polygons(shapely.intersection(R.net, q)):
                if g.area > 0.2:
                    m.flat(R.s.floor, g, y + h)
                    R.B.col.flat(g, y + h, TAG["carpet"])
            x = shapely.intersection(LineString([e.at(lo - 1, v), e.at(hi + 1, v)]), R.net)
            for k in getattr(x, "geoms", [x]):
                t = shapely.get_coordinates(k)
                if len(t) > 1:
                    s0, s1 = sorted(float((j - e.p) @ e.d) for j in (t[0], t[-1]))
                    m.vrect("rubber_black", e.at(s1, v), e.at(s0, v), y + h - rise, y + h)
                    R.B.col.quad((*e.at(s1, v)[:1], y + h - rise, *e.at(s1, v)[1:]), (*e.at(s0, v)[:1], y + h - rise, *e.at(s0, v)[1:]),
                                 (*e.at(s0, v)[:1], y + h, *e.at(s0, v)[1:]), (*e.at(s1, v)[:1], y + h, *e.at(s1, v)[1:]), TAG["rubber"] if "rubber" in TAG else TAG["carpet"])
        # one long desk per row between the aisles along the walls
        x = shapely.intersection(LineString([e.at(lo, v + 0.42), e.at(hi, v + 0.42)]), R.net.buffer(-0.05))
        t = shapely.get_coordinates(x)
        if len(t) < 2:
            continue
        s0, s1 = sorted(float((j - e.p) @ e.d) for j in (t[0], t[-1]))
        s0, s1 = s0 + 1.05, s1 - 1.05
        if s1 - s0 < 1.5:
            continue
        k = e.at((s0 + s1) / 2, v + 0.42)
        m.box("int_wood_birch", k[0], k[1], y + h + 0.7, y + h + 0.74, s1 - s0, 0.46, e.yaw)
        f = e.at((s0 + s1) / 2, v + 0.23)
        m.box("int_wood_birch", f[0], f[1], y + h + 0.06, y + h + 0.7, s1 - s0, 0.025, e.yaw)
        R.B.col.box(k[0], k[1], y + h, y + h + 0.74, s1 - s0, 0.46, e.yaw, TAG["wood"])
        R.reserve(k, s1 - s0, 0.46, e.yaw, 0.74)
        n = int((s1 - s0) / 0.66)
        for j in range(n):
            R.put(R.rnd.choice(("chair_task", "chair_task", "chair_task_orange")), e.at(s0 + (s1 - s0) * (j + 0.5) / n, v + 0.95), e.yaw + R.rnd.uniform(-0.2, 0.2), y=h, pad=-0.05, doors=h < 0.1)
    R.s.opts["tiers"] = (e, first, pitch, rise, rows)
    R.on_wall("trash_bin", near=door)


RED = dict(accent=("drywall_red", "long"))
lounge = lambda name, at, area=90, lo=8.5, hi=12.5, tables=1, colors=("orange", "grey"), **kw: S("lounge", area, lo, hi, name=name, at=at, **{**dict(style="glass", furnish=pool(tables, colors), floor="int_carpet_charcoal", accent=("drywall_red", "long")), **kw})
wash = lambda at, num="", area=38, name="Laundry": S("laundry", area, 4.6, 6.4, name=name, num=num, at=at, furnish=laundry, style="glass")
allgender = lambda at, num: S("restroom", 16, 2.2, 2.8, name="All-Gender Restroom", num=num, at=at)

A_NORTH = dict(
    zones={1: [(Polygon([(27.0, 5.0), (33.6, 9.0), (39.6, 16.4), (33.4, 21.4), (31.7, 22.9), (29.7, 20.7), (29.4, 16.4), (23.6, 16.4)]), "lobby", "500 Parker Lobby", dict(furnish=orange_lobby, light=False, floor="int_carpet_charcoal", ceil=WHITE, ceil_h=0)),
               (box(3.6, 10.6, 14.0, 21.5), "lobby", "Quad Lounge", {})]},
    must={1: [S("lounge", 75, 7.5, 11, name="Multipurpose Room", num="104", at=(13, 8.6), style="glass", furnish=lambda R: T.tables(R, "table_seminar", ("chair_shell_white", "chair_shell_orange"), 2, 2.5, 2.4), floor="carpet_grey", accent=("int_wall_orange", "long")),
              S("office", 16, 3, 4, name="Residential Life Office", at=(4, 9))],
          2: [S("lounge", 60, 6, 8.5, name="Study Lounge", at=(13, 12), style="glass"), wash((33, 22), area=30)],
          (3, 13): [S("laundry", 18, 3.0, 4.0, name="Laundry", at=(22, 17)), S("storage", 9, 1.8, 2.4, name="Trash Room", at=(20, 13)),
                    S("lounge", 26, 4.0, 5.6, name="Bay Lounge", at=(36.4, 30.8), open=True, furnish=bay, light=False, accent=("int_wall_orange", "long"))]},
    after=a_north_after)

A_SOUTH = dict(
    lines=[[(9.3, 2.9), (10, 10), (12.4, 20), (14.2, 28), (15.6, 40), (15, 50), (13.2, 60), (12.1, 72.4), 1.9], [(12.1, 71.5), (43, 71.5), 1.9, dict(depth=(17, 8.2))]],
    lobby=2.4, lobby_name="West Village A South Lobby",
    must={1: [lounge("Common Room", (14.4, 56), 110, 9, 13), wash((14, 64)), S("mailroom", 22, 3, 4, name="Mail Room", at=(20, 70))],
          (2, 6): [S("laundry", 18, 3.0, 4.0, name="Laundry", at=(14, 62)), S("storage", 9, 1.8, 2.4, name="Trash Room", at=(13, 58)),
                   S("lounge", 24, 3.6, 5.2, name="Bay Lounge", at=(42.6, 70.4), open=True, furnish=bay, light=False), S("lounge", 24, 3.6, 5.2, name="Bay Lounge", at=(9.3, 3.2), open=True, furnish=bay, light=False)]},
    after=lobby("West Village A South Lobby", "WEST VILLAGE A", color="orange", floor="int_floor_grey"))

B_ = dict(
    lines=[[(0.3, 9), (43.5, 9), 1.9, dict(depth=(8.8, 17))], [(29.7, 9), (29.7, 46.2), 1.9]],
    zones={1: [(box(20.8, 41.4, 28.76, 50.5), "lobby", "West Village B Lobby", {}), (Polygon([(30.6, 31.9), (39, 31.9), (39, 35.7), (34.7, 35.7), (34.7, 34.6), (30.6, 34.6)]), "vestibule", "East Entrance", {})]},
    lobby_name="West Village B Lobby",
    must={1: [S("lounge", 105, 7.5, 12, name="Sofa Lounge", at=(28.7, 19), style="glass", furnish=lambda R: (T.soft(R, ("orange", "teal", "grey"), 3.9, 3.4), pool(0, ("orange", "black"))(R)),
                floor="int_carpet_charcoal", **RED),
              allgender((28.7, 25.5), "112"), S("shop", 80, 8, 11, name="Corner Pantry", num="114", at=(28.7, 35), style="glass", furnish=market, floor="int_floor_grey", ceil=WHITE, light=slots(2.4, "x", 2.0, 1.0)),
              wash((30.7, 27), "110", 40, "Laundry and Vending"), S("mailroom", 24, 3, 4.2, name="Mail Room", at=(28.7, 29))],
          (2, 7): [S("laundry", 18, 3.0, 4.0, name="Laundry", at=(30.7, 29)), S("storage", 9, 1.8, 2.4, name="Trash Room", at=(30.7, 33))]},
    after=lobby("West Village B Lobby", "WEST VILLAGE B", floor="int_floor_grey", color="black"))

C_ = dict(
    lines=[[(27.5, 3.4), (27.5, 43.5), 1.9], [(0.3, 43.5), (43.6, 43.5), 1.9, dict(depth=(17, 9.0))]],
    zones={1: [(Polygon([(18, 3), (26.56, 0), (26.56, 13.2), (18, 13.2)]), "lobby", "West Village C Lobby", {})]},
    lobby_name="West Village C Lobby",
    must={1: [lounge("Game Lounge", (28.5, 30), 105, 9, 12.5, colors=("black", "grey")), allgender((28.5, 19.7), "136"), S("classroom", 66, 8.0, 10, name="Classroom", num="121", at=(18, 44.5)),
              wash((8, 44.5), "125", 40, "Laundry and Vending"), S("mailroom", 22, 3, 4, name="Mail Room", at=(26.5, 15.5)), S("study", 60, 6.5, 9, name="Study Lounge", at=(28.5, 9), style="glass")],
          (2, 7): [S("laundry", 18, 3.0, 4.0, name="Laundry", at=(28.5, 24)), S("storage", 9, 1.8, 2.4, name="Trash Room", at=(28.5, 21))]},
    after=lobby("West Village C Lobby", "WEST VILLAGE C", mat="drywall_red", floor="int_floor_grey", color="black"))

E_ = dict(
    lobby_name="West Village E Lobby",
    must={1: [lounge("Game Lounge", (17.5, 12), 95, 11, 13.5), wash((26, 12), area=36), S("mailroom", 20, 3, 4, name="Mail Room", at=(31, 12))],
          2: [allgender((19.1, 12), "244"), S("laundry", 18, 3.0, 4.0, name="Laundry", at=(24, 12)), S("storage", 9, 1.8, 2.4, name="Trash Room", at=(28, 12))],
          (3, 8): [S("laundry", 18, 3.0, 4.0, name="Laundry", at=(24, 12)), S("storage", 9, 1.8, 2.4, name="Trash Room", at=(28, 12))]},
    after=lobby("West Village E Lobby", "WEST VILLAGE E", floor="int_floor_grey", color="grey", sofas=2))

HALL = dict(floor="carpet_grey", ceil_h=0, wall=WHITE, furnish=tiers, opts=dict(one_door=True))

def g_after(B, fl, L):
    lobby("West Village G Lobby", "WEST VILLAGE G", floor="int_floor_grey", color="black", sofas=2)(B, fl, L)
    for s in fl.spaces:                                       # the door of a tiered classroom lies at its low end
        if s.name == "Tiered Classroom":
            d, n = (np.asarray(v, float) for v in s.opts["axis"])
            c = shapely.get_coordinates(s.poly)
            u, v = c @ d, c @ n
            low = v < v.min() + 1.0                           # the side along the corridor
            fl.door(s, None, d * (u[low].max() - 1.75) + n * v.min(), w=2.0)


def g_foyer(R):
    """Glass corner at the street door of the classrooms."""
    for d in R.doors:
        R.clear(d[0] + d[1] * 1.4, d[2] + 0.4, 2.8, d[3].yaw)
    R.put("sofa_grey", (45.6, 1.3), math.pi)
    R.put("armchair_yellow", (47.6, 2.0), -2.4)
    for k in ("kiosk_info", "plant_pot", "notice_board"):
        R.on_wall(k)
    F.bins(R)


G_ = dict(
    zones={1: [(Polygon([(30, -1), (53, -1), (48.6, 8.75), (39.9, 1.55), (38.6, 2.75), (28, 2.75)]), "lobby", "Classroom Entrance", dict(furnish=g_foyer, floor="int_floor_grey"))]},
    lobby_name="West Village G Lobby",
    fill={1: ground, None: pr.apartments},
    must={1: [S("lecture", 125, 10, 13.5, name="Tiered Classroom", num="102", at=(38, 6), **HALL), S("lecture", 125, 10, 13.5, name="Tiered Classroom", num="104", at=(30, 15.6), **HALL),
              S("lecture", 125, 10, 13.5, name="Tiered Classroom", num="106", at=(22, 26), **HALL), S("lecture", 125, 9, 13.5, name="Tiered Classroom", num="108", at=(16.6, 34), **HALL),
              S("lounge", 120, 15, 19, name="Classroom Lobby", at=(20.6, 24), open=True, furnish=g_lounge, floor="int_carpet_charcoal", accent=("int_wall_mustard", "outer")),
              S("restrooms", 44, 6.0, 8.0, at=(14, 34)), lounge("Game Lounge", (12.6, 72), 110, 9, 14), wash((24, 84)), S("mailroom", 22, 3, 4, name="Mail Room", at=(16, 84))],
          (2, 6): [S("laundry", 18, 3.0, 4.0, name="Laundry", at=(11, 62)), S("storage", 9, 1.8, 2.4, name="Trash Room", at=(11, 58))]},
    after=g_after)


# ---------------------------------------------------------------- Speare Hall, Willis Hall

BARS = [[(10.3, 0), (10.3, 42.5), 1.9, dict(depth=(12, 7.7))], [(50.2, 0), (50.2, 42.5), 1.9, dict(depth=(7.7, 12))]]
SX0, SX1, SZ0, SZ1 = 18.95, 42.0, 11.95, 15.1         # Speare Commons: its two ends, the wall to the corridor, the edge of the gallery
SPIRAL = ((29.0, SZ1), 2.3, 4.0, 71.0, 109.0)          # curved stair: centre, inner and outer radius, first angle and sweep
ARCH = [21.83 + 2.63 * k for k in range(7)]           # middle of the seven arches
STONE = "int_terrazzo_warm"


def sector(c, r0, r1, a0, a1, n=16):
    A = np.radians(np.linspace(a0, a1, n))
    return Polygon([(c[0] + r1 * math.cos(a), c[1] + r1 * math.sin(a)) for a in A] + [(c[0] + r0 * math.cos(a), c[1] + r0 * math.sin(a)) for a in A[::-1]])


def speare_after(B, fl, L):
    lobby("Speare Hall Lobby", "SPEARE HALL", color="navy", extra=("vending", "vending", "kiosk_info", "notice_board"), sofas=2)(B, fl, L)
    if fl.level == 1:
        under = next(s for s in fl.spaces if s.name == "Speare Commons" and not s.shaft)
        for s in fl.spaces:
            if s.type == "corridor" and shapely.distance(s.poly, under.poly) < 0.05:
                fl.wall(under, s)
        for x in (20.6, 30.4, 40.3):
            fl.door(under, None, np.array((x, SZ0)), w=2.0, h=2.4, style="open")
        for x in (24.3, 28.9, 33.3, 38.7):
            fl.columns.append((K.disc(x, SZ1 - 0.36, 0.25, 18), "drywall_blue"))
        fl.inlays.append((box(39.75, 19.1, 41.6, 20.85), "rubber_black"))
    elif fl.level == 2:
        c, r0, r1, _, _ = SPIRAL
        fl.add(box(SX0, SZ1, SX1, 21.7), "void", "Speare Commons", group="circ", void=True, shaft=False, section="commons", wall=WHITE, base="", ceil=WHITE, ceil_h=0, light=False, furnish=False,
               opts=dict(rail="woodbars", gates=[LineString([(c[0] - r1 - 0.04, SZ1), (c[0] - r0 + 0.04, SZ1)])]))


def porthole(R, e, s, y, text, r=0.6):
    """Round window in a thick frame of dark wood: a pane of blue glass with a word on it."""
    m, n, k = R.mesh, 28, right(e.yaw)
    A = np.linspace(0, 2 * math.pi, n + 1)
    P = lambda a, q, o: (*(e.at(s, o) + k * q * math.cos(a))[:1], R.y + y + q * math.sin(a), *(e.at(s, o) + k * q * math.cos(a))[1:])
    face = (e.n[0], 0.0, e.n[1])
    pos = [P(0, 0, 0.02)] + [P(a, r, 0.02) for a in A]
    nr = np.tile(face, (len(pos), 1))
    m.tris("int_floor_blue", pos, nr, np.zeros((len(pos), 2)), m._wind(pos, nr, np.array([(0, i, i + 1) for i in range(1, n + 1)])))
    for q0, o0, q1, o1 in ((r - 0.02, 0.02, r - 0.02, 0.09), (r - 0.02, 0.09, r + 0.12, 0.09), (r + 0.12, 0.09, r + 0.12, 0.0)):
        pos = [P(a, q0, o0) for a in A] + [P(a, q1, o1) for a in A]
        if q0 != q1:
            nr = np.tile(face, (len(pos), 1))
        else:
            sg = 1 if q0 > r else -1
            nr = np.array([(k[0] * math.cos(a) * sg, math.sin(a) * sg, k[1] * math.cos(a) * sg) for a in A] * 2)
        idx = np.array([t for i in range(n) for t in ((i, i + 1, i + n + 2), (i, i + n + 2, i + n + 1))])
        m.tris("wood_dark", pos, nr, [(a * q0, 0.0) for a in A] + [(a * q0, 0.14) for a in A], m._wind(pos, nr, idx))
    R.B.sign(m, text, e.at(s, 0.026), -k, R.y + y, 0.115, "int_text_white")


def settee(R, p, yaw, colors, backs=()):
    """Row of low square seats on steel legs, some with a patterned cushion at the back."""
    m, y, w, p = R.mesh, R.y, 0.74, np.asarray(p, float)
    r, f, n = right(yaw), fwd(yaw), len(colors)
    if not R.put_box(p, n * w, 0.76, yaw, 0.8):
        return False
    for i, c in enumerate(colors):
        q = p + r * (i - (n - 1) / 2) * w
        m.box(c, q[0], q[1], y + 0.27, y + 0.43, w - 0.015, 0.74, yaw)
        if i in backs:
            b = q - f * 0.27
            m.box(("int_fabric_plum", "int_fabric_mustard")[i % 2], b[0], b[1], y + 0.43, y + 0.8, w - 0.07, 0.17, yaw, "b")
    for i in range(n + 1):
        for s in (-0.32, 0.32):
            q = p + r * ((i - n / 2) * w * 0.97) + f * s
            m.box("metal_brushed", q[0], q[1], y, y + 0.27, 0.03, 0.03, yaw, "tb")
    R.B.col.box(p[0], p[1], y, y + 0.43, n * w, 0.74, yaw, TAG["fabric"])
    return True


def cube(R, p, lamp=False):
    """White cube table, with a small lamp on it at the windows."""
    m, y, p = R.mesh, R.y, np.asarray(p, float)
    if not R.put_box(p, 0.56, 0.56, 0, 1.0):
        return
    R.solid_box("plastic_white", p, 0.0, 0.46, 0.56, 0.56, 0.0, TAG["wood"], mark=False)
    if lamp:
        m.cylinder("metal_brushed", p[0], p[1], y + 0.46, y + 0.48, 0.09, 12)
        m.box("metal_brushed", p[0], p[1], y + 0.48, y + 0.76, 0.018, 0.018, 0, "tb")
        K.turned(R.B, R.key, p, y + 0.72, [(0.17, 0.0), (0.14, 0.24)], "light_warm", 14)
        m.disc("light_warm", p[0], y + 0.73, p[1], 0.16, 14, False)
        R.B.light(p[0], y + 1.05, p[1], R.key, 1.4, 4.0, WARM, (0.2, 0.2), kind=0)


def commons(R):
    """Speare Commons, two storeys high behind the seven arches: a tapered lamp in every arch, a broad sill beam at the height of the upper floor,
    a curved stair to the gallery, low benches in dark colours."""
    B, m, y, key = R.B, R.mesh, R.y, R.key
    x0, z0, x1, z1 = R.net.bounds
    y1 = B.floors[2].y
    top = y1 + B.floors[2].H
    for d in R.doors:
        R.clear(d[0] + d[1] * 1.4, d[2] + 0.4, 2.8, d[3].yaw)
    # curved stair; below its low end stands a bench, so nobody bumps into the steps from underneath
    c, r0, r1, a0, sw = SPIRAL
    K.spiral(B, key, c, r0, r1, a0, sw, y, y1, STONE, "int_wood_birch", "woodbars", 0.172)
    n = math.ceil((y1 - y) / 0.172 - 1e-6)
    h = (y1 - y) / n
    for i in range(n):                                                     # upper and lower edge of the string boards
        A = [math.radians(a0 + sw * k / n) for k in (i, i + 1)]
        for q0, q1 in ((r0 - 0.05, r0), (r1, r1 + 0.05)):
            for o, up in ((0.04, 1.0), (-0.24, -1.0)):
                pos = [(c[0] + q * math.cos(a), y + (i + k) * h + o, c[1] + q * math.sin(a)) for q, a, k in ((q0, A[0], 0), (q1, A[0], 0), (q1, A[1], 1), (q0, A[1], 1))]
                nr = np.tile((0, up, 0), (4, 1))
                m.tris("int_wood_birch", pos, nr, [(0, 0), (0.05, 0), (0.05, 0.3), (0, 0.3)], m._wind(pos, nr, np.array([(0, 1, 2), (0, 2, 3)])))
    g = sector(c, r0 + 0.02, r1 - 0.02, a0 + 0.3 * sw, a0 + 0.62 * sw).buffer(-0.12).buffer(0.12)
    K.prism(B, key, g, y, y + 0.44, "int_wood_birch", "int_wood_birch", collide=False)
    K.prism_col(B, g, y, y + 0.44, TAG["wood"])
    for i in range(12):                                                    # underside, for whoever walks below
        u, v = i / 12, (i + 1) / 12
        q = [(c[0] + r * math.cos(math.radians(a0 + sw * t)), y + (y1 - y) * t - 0.42, c[1] + r * math.sin(math.radians(a0 + sw * t))) for r, t in ((r0, u), (r1, u), (r1, v), (r0, v))]
        if q[2][1] > y:
            B.col.quad(*q, TAG["wood"])
    R.take_poly(sector(c, r0 - 0.1, r1 + 0.1, a0 - 2, a0 + sw + 2), 2.9)
    R.clear((31.2, 17.7), 2.0, 2.2)
    # beam along the glass, lamps, ceiling
    R.solid_box("int_wall_cream", ((x0 + 39.3) / 2, z1 - 0.21), y1 - y - 0.33, y1 - y + 0.25, 39.3 - x0, 0.42, 0.0, skip="", mark=False)
    for x in ARCH:
        p, foot = (x, z1 - 0.98), y + 3.3
        for a, b in ((0.03, 0.62), (0.67, 1.27), (1.32, 1.95)):
            K.turned(B, key, p, foot, [(0.225 + 0.077 * a, a), (0.225 + 0.077 * b, b)], "light_warm", 18)
        for a in (0.0, 0.62, 1.27, 1.95):
            K.prism(B, key, K.disc(*p, 0.238 + 0.077 * a, 18), foot + a, foot + a + 0.05, "plastic_white", "plastic_white", "light_warm" if a == 0 else "plastic_white", collide=False)
        m.box("metal_brushed", p[0], p[1], foot + 2.0, top, 0.02, 0.02, 0, "tb")
        B.light(p[0], foot - 0.12, p[1], key, 6.5, 10.0, WARM, (0.4, 0.4), kind=0)
        for z in (13.3, 17.6):
            K.prism(B, key, K.disc(x, z, 0.24, 18), top - 0.07, top, "metal_white", None, None, collide=False)
            m.disc("light_warm", x, top - 0.07, z, 0.22, 18, False)
            B.light(x, top - 0.12, z, key, 6.0, 10.0, WARM, (0.4, 0.4))
    for k in range(8):
        m.box(WHITE, 20.515 + 2.63 * k, (11.45 + z1) / 2, top - 0.18, top, 0.3, z1 - 11.45, 0, "t")
    B.sign(m, "SPEARE COMMONS", (36.0, z0 + 0.012), (1.0, 0.0), y1 - 0.28, 0.24, "int_text_dark")
    # benches on dark carpets, small tables with lamps at the glass
    P, K_, G_ = "int_carpet_plum", "leather_black", "int_carpet_purple"
    for x, w in ((21.8, 5.2), (35.3, 7.0)):
        m.box("int_carpet_navy", x, z1 - 1.75 if w > 6 else 18.2, y, y + 0.012, w, 3.0 if w > 6 else 4.4, 0, "b")
    settee(R, (21.8, z1 - 0.95), 0.0, (P, K_, K_, P), (0, 2))
    settee(R, (21.8, 16.7), math.pi, (K_, G_, K_), (1,))
    settee(R, (20.6, 18.3), -math.pi / 2, (P,))
    cube(R, (21.6, 18.3))
    cube(R, (22.9, 18.3))
    for x in (19.8, 23.8, 35.35):
        cube(R, (x, z1 - 0.95), True)
    settee(R, (33.6, z1 - 0.95), 0.0, (K_, G_, P), (0, 1))
    settee(R, (37.1, z1 - 0.95), 0.0, (P, K_, K_), (0, 2))
    for x, c_ in ((33.0, P), (34.6, K_), (36.4, G_), (37.9, P)):
        settee(R, (x, z1 - 2.6), 0.0, (c_,))
    w = side(R, "w")
    if w:
        painting(R, w, 2.6, 1.5, 1.0, 8, ("int_wall_orange", "int_wall_navy", "int_wall_mustard", "int_wall_sky", "int_wall_plum", "int_wall_petrol"))
    for q in ((25.0, z1 - 0.7), (31.3, z1 - 0.7), (19.6, 15.8)):
        R.put(T.have("planter_tall_b", "plant_pot"), q, 0.4)


def commons_desk(R):
    """Below the gallery: reception between two blue columns under a dark blue field, round windows in the wall behind."""
    B, m, y = R.B, R.mesh, R.y
    for d in R.doors:
        R.clear(d[0] + d[1] * 1.2, d[2] + 0.3, 2.4, d[3].yaw)
    line = [(34.1, 14.05), (37.9, 14.05)]
    g = K.counter(B, R.key, line, y, 0.66, 1.08, "int_wall_slate", "plastic_white")
    R.take_poly(g, 1.1)
    for i in range(3):
        m.box("plastic_white", 34.8 + 1.2 * i, 14.05 + 0.342, y + 0.2, y + 0.92, 1.1, 0.02, math.pi, "k")
    K.prism(B, R.key, box(34.2, 13.2, 37.8, 13.7), y + 0.7, y + 0.74, "plastic_white", "plastic_white", "plastic_white", collide=False)
    R.take_poly(box(34.2, 13.2, 37.8, 13.7), 0.76)
    for x in (35.0, 37.0):
        B.prop("register_top", x, 13.45, math.pi, y + 0.74, R.key)
        R.put("chair_task", (x, 12.8), math.pi + 0.15, check=False)
    m.box("int_wall_navy", 36.0, 13.5, y + R.h - 0.16, y + R.h, 4.5, 2.5, 0, "t")
    names = ["WELCOME", "STUDENT LIFE", "ADVICE", "HOUSING", "JOBS", "EVENTS"]
    for e in R.walls(1.8):
        if e.n[1] > 0.9:
            for a, b in e.free(0.7, 2.4, 0.15):
                n = int((b - a) / 2.1)
                for i in range(n):
                    porthole(R, e, a + (b - a) * (i + 0.5) / n, 1.6, names[(i + int(a)) % len(names)])
    spots(R, [(x, 13.3) for x in np.arange(20.3, 41.5, 2.35) if not 33.6 < x < 38.4], None, 4.0, 1, 0.1, 7.0)
    spots(R, [(x, 13.4) for x in (34.7, 36.0, 37.3)], y + R.h - 0.16, 4.0, 1, 0.08, 7.0)
    R.on_wall("kiosk_info")
    R.on_wall("notice_board")
    R.on_wall("plant_pot", n=2, low=True)
    F.bins(R)


def commons_gallery(R):
    """Upper floor of the commons: seats and study tables along the windows to the roof, a free way along the railing."""
    for d in R.doors:
        R.clear(d[0] + d[1] * 1.2, d[2] + 0.4, 2.4, d[3].yaw)
    R.clear(((SX0 + SX1) / 2, SZ1 - 0.95), SX1 - SX0, 1.7)
    for e in R.walls(2.3):
        if e.n[1] > 0.9:
            for i, (a, b) in enumerate(e.free(0, 0.8, 0.3, low=True)):
                k = int((b - a) / 3.6)
                for j in range(k):
                    F.sofa_group(R, e.at(a + (b - a) * (j + 0.5) / k, 0.46), e.yaw, ("orange", "navy", "grey")[(i + j) % 3])
    F.tv_corner(R)
    R.containers(2, 1)
    R.on_wall("plant_pot", n=3, low=True)
    F.bins(R)


SPEARE = dict(
    palette=dict(G.DORM, rail="woodbars"),
    lines={1: BARS + [[(10.3, 11), (50.2, 11), 1.9, dict(wall="drywall_yellow")]], 2: BARS + [[(10.3, 12.5), (50.2, 12.5), 1.9, dict(depth=(0, 0))]], None: BARS},
    zones={1: [(box(SX0, SZ0, SX1, SZ1), "lobby", "Speare Commons", dict(floor=STONE, ceil=WHITE, ceil_h=2.9, light=False, furnish=commons_desk)),
               (box(SX0, SZ1, SX1, 21.7), "lobby", "Speare Commons", dict(floor=STONE, shaft=True, section="commons", wall=WHITE, light=False, furnish=commons))],
           2: [(box(SX0, 10.6, SX1, SZ1), "lobby", "Commons Gallery", dict(floor="carpet_grey", ceil=WHITE, ceil_h=0, light=False, furnish=commons_gallery, accent=("int_wall_orange", -math.pi / 2)))]},
    lobby_name="Speare Hall Lobby",
    must={1: [S("study", 50, 5.0, 6.4, name="Study Lounge", at=(21.5, 10), style="glass", floor="carpet_grey", accent=("int_wall_teal", "long")), lounge("Multimedia Lounge", (40.2, 10), 44, 4.2, 6.6, colors=("navy", "grey"), tables=0),
              known(pr.OFF, name="Residence Office", at=(36.6, 10)), S("restroom", 34, 4.4, 5.6, name="Shared Bathroom", at=(9.4, 24)), S("restroom", 34, 4.4, 5.6, name="Shared Bathroom", at=(51.2, 24)),
              known(pr.OFF, name="Student Services", at=(11.4, 14)), known(pr.OFF, name="Student Services", at=(11.4, 17)), S("storage", 20, 2.4, 3.4, name="Commons Store", at=(11.4, 19.6)), known(pr.OFF, name="Student Services", at=(49.1, 14)), known(pr.CONF, name="Meeting Room", at=(49.1, 18))],
          (2, 4): [S("restroom", 38, 4.6, 6.0, name="Shared Bathroom", at=(9.4, 24)), S("restroom", 38, 4.6, 6.0, name="Shared Bathroom", at=(51.2, 24)),
                   S("lounge", 46, 5.4, 7.5, name="Multimedia Lounge", at=(11.2, 16), style="glass", opts={"vending": 1}), S("study", 46, 5.4, 7.5, name="Study Lounge", at=(49.2, 16), style="glass"),
                   S("storage", 9, 1.6, 2.2, name="Trash Room", at=(9.4, 30)), S("storage", 9, 1.6, 2.2, name="Trash Room", at=(51.2, 30))]},
    after=speare_after)

def willis_wing(R):
    """The narrow end of the game lounge: pictures and shelves with board games on the inner wall."""
    inner = [e for e in R.walls(2.0) if e.kind == "wall" and e.n[0] < -0.9 and e.at(e.L / 2)[1] > 33]
    pictures(R, inner[:2], 1.4, 1.3, 83, ("int_wall_teal", "int_wall_mustard", "int_wall_navy", "int_wall_coral"))
    R.on_wall("shelf_low", inner, n=2)


WILLIS = dict(
    lobby_name="Willis Hall Lobby",
    must={1: [lounge("Game Lounge", (40.0, 26), 80, 10.5, 13.5, furnish=pool(1, ("teal", "grey"), more=willis_wing), accent=("int_wall_teal", "long")), allgender((42.0, 24.4), "100T1"), S("mailroom", 20, 2.8, 4, name="Mail Room", at=(42, 38)), wash((20, 48.8), area=36)],
          None: [S("laundry", 18, 3.0, 4.0, name="Laundry", at=(42.0, 30)), S("storage", 9, 1.6, 2.2, name="Trash Room", at=(42.0, 34))]},
    after=lobby("Willis Hall Lobby", "WILLIS HALL", color="teal"))


KNOWN = {
    "east_village": dict(draw=east_village), "stetson_west": dict(draw=stetson_west), "west_village_f": WVF, "west_village_a_north": A_NORTH, "west_village_a_south": A_SOUTH,
    "west_village_b": B_, "west_village_c": C_, "west_village_e": E_, "west_village_g": G_, "speare_hall": SPEARE, "willis_hall": WILLIS,
}
