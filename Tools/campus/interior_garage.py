"""Parking garages: open decks with columns and beams, stalls and cars, a ramp between walls, stairs and lifts, parking on the roof.
Where everything stands is worked out in garages.py; here it is built.
"""
import math

import numpy as np
from shapely.geometry import box

import garages as G
from interior_builder import Builder
from interior_geom import TAG, orect
from interior_hero import Draw

CONCRETE, STEEL, YELLOW = "concrete_smooth", "metal_galvanized", "int_metal_yellow"
PALETTE = dict(floor_hall=CONCRETE, floor_lobby=CONCRETE, frame=YELLOW, door="door_metal", door_class="door_metal", wall=CONCRETE, wall_hall=CONCRETE, stair_wall=CONCRETE)
LEVELS = ("world_paint_teal", "int_metal_orange", "world_paint_navy", "world_paint_red", "bld_panel_blue", "int_metal_teal", "bld_panel_red", "world_paint_gold", "bld_panel_charcoal", "bld_panel_teal")
CARS = ("car_sedan", "car_sedan_black", "car_sedan_blue", "car_sedan_red", "car_sedan_white", "car_suv", "car_suv_blue", "car_suv_red", "car_suv_silver", "car_suv_white")
COOL = (0.93, 0.97, 1.0)
DRAW, ROOF_DRAW = 140.0, 240.0


def draw(plan):
    B, s = Builder(plan, PALETTE), G.SPEC[plan.id]
    for lv in sorted(B.floors):
        B.section(lv, name=f"deck {lv}", draw=DRAW)
        deck(B, s, lv)
    B.starts = [(1, tuple(c + u)) for c, u, *_ in G.gates(plan)]                 # people also come in by the driveways
    if s.get("ramp"):
        B.later.append(lambda: ramp(B, s))
    if not s.get("plaza"):
        B.later.append(lambda: roof(B))
    return B


def deck(B, s, lv):
    D, a, fl = Draw(B, lv), G.layout(B.plan, lv), B.floors[lv]
    hall = D.open_floor("garage", f"Level {lv}" if len(B.floors) > 1 else "Parking", furnish=lambda R: furnish(R, s, a, lv), light=False, loot=0.17)
    for shape, kind, name, door in s.get("rooms", []):
        D.room(shape, kind, name, door=door)
    if s.get("ramp"):
        c, u, L, hw = G.climb(s["ramp"])
        shaft = D.room(box(*s["ramp"][:4]), "void", void=True, shaft=True, wall=CONCRETE, wall_t=G.RAMP_WALL, top_y=B.plan.height if lv == max(B.floors) else None)
        h = min(2.35, fl.H - 0.12)
        D.way(shaft, hall, c - u * 0.1, 2 * hw - 0.2, h)
        if lv > 1:
            D.way(shaft, hall, c + u * (L + 0.1), 2 * hw - 0.2, h)
    fl.columns += [(orect(x, z, G.COLUMN, G.COLUMN), CONCRETE) for x, z, _ in a.columns]
    fl.inlays += [(g, m) for g, m in ((a.white, "road_marking_white"), (a.yellow, "road_marking_yellow")) if not g.is_empty]


def car(rnd):
    return rnd.choice(("van", "van_blue", "van_black")) if rnd.random() < 0.05 else rnd.choice(CARS)


def furnish(R, s, a, lv):
    B, mesh, y, rnd, top = R.B, R.mesh, R.y, R.rnd, R.s.top
    deep = max(0.12, min(0.5, R.h - 2.05))                                   # beams: people still walk below them
    for p, q in a.beams:
        mesh.beam(CONCRETE, (p[0], top - deep / 2, p[1]), (q[0], top - deep / 2, q[1]), 0.42, deep, skip="t")
        B.col.wall(p, q, top - deep, top, 0.42, TAG["concrete"])
    # a band with the number of the storey on every column, seen from both ends of the aisle
    paint = LEVELS[(lv - 1) % len(LEVELS)]
    for x, z, axis in a.columns:
        w = G.COLUMN + 0.012
        mesh.box(paint, x, z, y + 1.12, y + 1.72, w, w, 0.0, skip="tb")
        mesh.box(YELLOW, x, z, y, y + 0.22, w, w, 0.0, skip="b")
        if len(B.floors) > 1:
            for n in (((0, 1), (0, -1)) if axis == "z" else ((1, 0), (-1, 0))):
                n = np.array(n, float)
                B.sign(mesh, str(lv), np.array((x, z)) + n * (w / 2 + 0.003), (n[1], -n[0]), y + 1.42, 0.36)
    for x, z, t in a.stops:
        mesh.box(CONCRETE, x, z, y, y + 0.11, 1.75, 0.16, t, skip="b")
    if lv == 1:
        for g in G.gates(B.plan):
            gate(R, *g)
        if s.get("bikes"):
            bikes(R, s["bikes"])
    top_level = max(B.floors)
    full = 0.72 - 0.42 * (lv - 1) / max(1, top_level)                         # the lower a deck, the fuller
    for x, z, t in a.stalls:
        if rnd.random() < full:
            R.put(car(rnd), (x + rnd.uniform(-0.12, 0.12), z + rnd.uniform(-0.12, 0.12)), t + (math.pi if rnd.random() < 0.25 else 0.0) + rnd.gauss(0, 0.012))
    for x, z, t in a.lamps:
        R.fixture((x, z), "strip", t, 7.0, COOL)
    R.on_wall("extinguisher", n=3 + int(R.area / 1500))
    R.on_wall("trash_bin", n=2)


def gate(R, c, u, w, h, way):
    """Island with ticket machine and barrier behind a driveway. c: middle of the opening on the inside, u: direction in which one drives in."""
    B, mesh, y = R.B, R.mesh, R.y
    r = np.array([-u[1], u[0]])                                              # to the right when driving in
    t = math.atan2(u[0], -u[1])
    m = c if w > 5.5 else c + r * (w / 2 + 0.55) * (-1 if way == "in" else 1)     # the machine stands on the driver's side
    at = lambda s, o: m + u * s + r * o
    q = at(3.5, 0.0)
    R.reserve(q, 0.9, 4.0, t, 1.2)
    mesh.box(CONCRETE, q[0], q[1], y, y + 0.14, 0.9, 4.0, t, skip="b")
    mesh.box("road_marking_yellow", q[0], q[1], y + 0.14, y + 0.145, 0.9, 4.0, t, skip="b")
    B.col.box(q[0], q[1], y, y + 0.145, 0.9, 4.0, t, TAG["concrete"])
    lanes = ((1, 1.0), (-1, -1.0)) if w > 5.5 else ((1, 1.0),) if way == "in" else ((-1, -1.0),)
    for d, side in lanes:                                                    # d: driving in or out, side: where its lane runs
        p, b = at(3.5 - d * 1.1, side * 0.12), at(3.5 + d * 1.2, side * 0.12)
        mesh.box("metal_white", p[0], p[1], y + 0.145, y + 1.42, 0.34, 0.42, t, skip="b")
        mesh.box(LEVELS[0], p[0], p[1], y + 1.42, y + 1.56, 0.38, 0.46, t)
        f = p + r * side * 0.171
        mesh.box("bld_panel_blue", f[0], f[1], y + 1.12, y + 1.32, 0.012, 0.26, t)
        mesh.box("metal_black", f[0], f[1], y + 0.92, y + 0.98, 0.012, 0.16, t)
        B.col.box(p[0], p[1], y + 0.14, y + 1.5, 0.36, 0.44, t, TAG["metal"])
        mesh.box(YELLOW, b[0], b[1], y + 0.145, y + 1.12, 0.3, 0.34, t, skip="b")
        B.col.box(b[0], b[1], y + 0.14, y + 1.12, 0.3, 0.34, t, TAG["metal"])
        L = min(2.7, w / 2 - 0.8 if w > 5.5 else w - 1.0)                     # the arm stands open
        rise = min(h - 1.15, L * 0.97)
        run = math.sqrt(max(L * L - rise * rise, 0.0))
        o = b + r * side * 0.17
        for k in range(6):
            e0, e1 = k / 6, (k + 1) / 6
            A = lambda e: (o[0] + r[0] * side * run * e, y + 1.0 + rise * e, o[1] + r[1] * side * run * e)
            mesh.beam("metal_white" if k % 2 else "metal_red", A(e0), A(e1), 0.05, 0.09)
    # bar at the height that still fits, on two chains
    n = -u
    e = c - u * (R.B.plan.wall + 0.10)
    low = min(h - 0.16, 2.2)
    a, b = e - r * (w / 2 - 0.35), e + r * (w / 2 - 0.35)
    mesh.beam(YELLOW, (a[0], y + low, a[1]), (b[0], y + low, b[1]), 0.10, 0.22)
    for s in (0.12, 0.88):
        p = a + (b - a) * s
        mesh.tube("metal_black", (p[0], y + low + 0.1, p[1]), (p[0], y + h + 0.25, p[1]), 0.012, 4)
    B.sign(mesh, "MAX CLEARANCE 6'-8\"", e + n * 0.054, (n[1], -n[0]), y + low, 0.12, "int_text_dark")


def bikes(R, g):
    """Fenced corner for bicycles."""
    x0, z0, x1, z1 = g
    n = max(1, int((z1 - z0 - 1.4) / 1.25))
    for i in range(n):
        z = z0 + 0.9 + 1.25 * i
        if R.put("bike_rack", ((x0 + x1) / 2 + 0.6, z), 0.0) and R.rnd.random() < 0.75:
            for o in (-0.5, 0.42):
                if R.rnd.random() < 0.7:
                    R.put(R.rnd.choice(("bike", "bike_red", "bike_green", "bike_silver", "bike_yellow")), ((x0 + x1) / 2 + 0.6 + o, z), R.rnd.uniform(-0.05, 0.05), check=False)
    k = int((z1 - z0) / 3.03)
    for i in range(k):
        if i != k // 2:
            R.put("fence_chain", (x0, z0 + 1.55 + 3.03 * i), math.pi / 2, check=False)


def ramp(B, s):
    """All runs of the ramp, one above the other, between the walls of their shaft."""
    c, u, L, hw = G.climb(s["ramp"])
    r = np.array([-u[1], u[0]])
    lv = sorted(B.floors)
    ys = [B.floors[k].y for k in lv] + [B.plan.height]
    t = math.atan2(u[1], u[0])
    for i, k in enumerate(lv):
        y0, y1, mesh = ys[i], ys[i + 1], B.mesh(k)
        g = (y1 - y0) / L
        nn = np.array((-u[0] * g, 1.0, -u[1] * g))
        nn /= np.linalg.norm(nn)
        A = lambda e, o, h=0.0: (c[0] + u[0] * e + r[0] * o, y0 + g * e + h, c[1] + u[1] * e + r[1] * o)
        n = max(2, round(L / 1.6))
        for a, b in ((-hw, -0.07), (0.07, hw)):
            mesh.facing(CONCRETE, A(0, a), A(0, b), A(L, b), A(L, a), nn, ((a, 0), (b, 0), (b, L), (a, L)))
        for j in range(n):
            e0, e1 = L * j / n, L * (j + 1) / n
            mesh.facing("road_marking_yellow" if j % 2 else CONCRETE, A(e0, -0.07), A(e0, 0.07), A(e1, 0.07), A(e1, -0.07), nn, ((-0.07, e0), (0.07, e0), (0.07, e1), (-0.07, e1)))
        thick = 0.26
        mesh.facing(CONCRETE, A(0, -hw, -thick), A(0, hw, -thick), A(L, hw, -thick), A(L, -hw, -thick), -nn, ((-hw, 0), (hw, 0), (hw, L), (-hw, L)))
        B.col.quad(A(0, -hw), A(0, hw), A(L, hw), A(L, -hw), TAG["concrete"])
        B.col.quad(A(0, -hw, -thick), A(L, -hw, -thick), A(L, hw, -thick), A(0, hw, -thick), TAG["concrete"])
        for sg in (-1, 1):                                                   # kerbs
            mesh.beam("road_marking_yellow", A(0, sg * (hw - 0.1), 0.05), A(L, sg * (hw - 0.1), 0.05), 0.2, 0.17, skip="b")
        if i + 1 < len(lv):                                                  # lamps under the next run, where there is one
            for e in (L * 0.2, L * 0.5, L * 0.8):
                p, h = A(e, 0.0), ys[i + 2] - ys[i + 1]
                yy = ys[i + 1] + h / L * e - thick - 0.03
                B.prop("light_strip", p[0], p[2], math.atan2(r[1], r[0]), yy, k)
                B.light(p[0], yy - 0.1, p[2], k, 6.0, 9.0, COOL, (1.45, 0.1), yaw=math.atan2(r[1], r[0]))
        up = f"LEVEL {lv[i + 1]}" if i + 1 < len(lv) else "ROOF"
        o = c - u * 0.205                                                    # over the way in, where there is room
        room = B.floors[k].H - (min(2.35, B.floors[k].H - 0.12) + 0.06)
        if room > 0.17:
            B.sign(mesh, f"\u2191 {up}", o, r, y0 + B.floors[k].H - room / 2, min(0.2, room * 0.62), "int_text_dark")


def roof(B):
    """Cars and lamps on the parking deck under the sky; its lines belong to the shell."""
    a, y, rnd = G.layout(B.plan, None), B.plan.height, B.rnd
    B.section("roof", name="roof parking", draw=ROOF_DRAW, role="exterior")
    for x, z, t in a.stalls:
        if rnd.random() < 0.2:
            B.prop(car(rnd), x + rnd.uniform(-0.12, 0.12), z + rnd.uniform(-0.12, 0.12), t + (math.pi if rnd.random() < 0.25 else 0.0) + rnd.gauss(0, 0.012), y, "roof")
    for x, z in a.poles:
        B.prop("lamp_campus", x, z, 0.0, y, "roof")
        B.light(x, y + 4.3, z, "roof", 25.0, 18.0, (1.0, 0.82, 0.6), (0.0, 0.0), kind=0)
