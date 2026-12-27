"""Cabot Physical Education Center and Barletta Natatorium, two buildings joined by passages on both storeys.

cabot_center: lobby with the Hall of Fame and the track hall "the Cage" (four-lane straights, two-lane oval round green turf, white lattice frames).
barletta_natatorium: the pool with its diving well, the basketball hall Solomon Court and the racquetball courts, with locker rooms between them.

Plan axes: Cabot x from Forsyth Street to the lobby, z from Huntington Avenue into the block. Barletta x from the lobby on Forsyth Street to the
back, z away from Cabot. Sources and what is our own: docs/research/interiors.md.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

import interior_furnish as F
import interior_kit as K
import interior_sets as S
from interior_builder import Builder
from interior_geom import TAG, fwd, polygons, rect, right, triangulate
from interior_hero import Draw
from matthews_base import lettering

RED, WHITE, BLOCK = "drywall_red", "drywall_white", "cmu_painted"
PALETTE = dict(floor_lobby="vct_grey", floor_hall="vct_beige", floor_class="vct_grey", carpet="int_carpet_charcoal", ceil_lobby=WHITE, ceil_open="ceiling_exposed", wall_hall=BLOCK,
               frame="metal_black", rail="rails", rail_metal="metal_black", tile_wall="tile_white", light=(1.0, 0.97, 0.92), lockers=False)


def draw(plan):
    return cabot(plan) if plan.id == "cabot_center" else barletta(plan)


# ---------------------------------------------------------------- helpers for both buildings

def wall_band(R, mat, y0, y1, cap=None, t=0.015, d=0.07, cap_h=0.05):
    """Paint or tiles in front of the walls of a room between two heights above its floor, cut round doors and windows, with a ledge on top.
    mat: a material, or a function(edge) that names the one for each wall (None for no band)."""
    m, y = R.mesh, R.y
    colour = mat if callable(mat) else lambda e, name=mat: name
    for ring in R.fl.edges[id(R.s)]:
        for i, e in enumerate(ring):
            mat = colour(e) if e["kind"] in ("wall", "outer") and e["L"] > 0.03 else None
            if mat is None:
                continue
            a, b = (0.0 if o["kind"] == "open" or o["L"] < 0.02 else float(e["d"] @ o["n"]) for o in (ring[i - 1], ring[(i + 1) % len(ring)]))
            hs = []
            for s0, s1, h0, h1, kind in e["holes"]:
                c = 0.0 if kind in ("glass", "window") else 0.075
                hs.append((s0 - c - a * t, s1 + c - a * t, y + h0 - (c if h0 > 0.05 else 0), y + h1 + c))
            p, q = e["p"] + e["d"] * a * t + e["n"] * t, e["q"] + e["d"] * b * t + e["n"] * t
            m.face(mat, p, q, y + y0, y + y1, hs)
            if y0 > 0.05:
                m.facing(mat, (p[0], y + y0, p[1]), (q[0], y + y0, q[1]), (e["q"][0], y + y0, e["q"][1]), (e["p"][0], y + y0, e["p"][1]), (0, -1, 0), ((0, 0), (1, 0), (1, t), (0, t)))
            if cap:
                x = 0.0
                for s0, s1, h0, h1 in sorted(h for h in hs if h[2] < y + y1 + cap_h and h[3] > y + y1) + [(e["L"] + b * d, 0, 0, 0)]:
                    if s0 - x > 0.05:
                        u, v = e["p"] + e["d"] * x + e["n"] * d / 2, e["p"] + e["d"] * s0 + e["n"] * d / 2
                        m.beam(cap, (u[0], y + y1 + cap_h / 2, u[1]), (v[0], y + y1 + cap_h / 2, v[1]), d, cap_h, skip="" if hs else "e")
                    x = max(x, s1)


def letters(m, mat, s, c, r, y, h, space=0.0, tol=0.0):
    """Words cut out of real shapes: large ones that are read from far away, and figures that glow. c plan point of the middle, r direction
    of reading, y height of the middle, h height of the capitals. tol, for small words high up: strokes bolder by this much on both
    sides, so that they last at a distance, and round letters with fewer corners."""
    g, w = lettering(s, h, space)
    p = triangulate(g.buffer(tol, join_style="mitre").simplify(tol) if tol else g).reshape(-1, 2)
    u, i = np.unique(np.round(p, 4), axis=0, return_inverse=True)
    pos = np.stack([c[0] + r[0] * (u[:, 0] - w / 2), y - h / 2 + u[:, 1], c[1] + r[1] * (u[:, 0] - w / 2)], 1)
    n = np.tile((-r[1], 0.0, r[0]), (len(u), 1))
    m.tris(mat, pos, n, u, m._wind(pos, n, i.reshape(-1, 3)))


def joints(R, y0, y1, t, w=0.4, h=0.2, line=0.008, mat="concrete_smooth"):
    """Joints of glazed blocks, one above the other, in front of the walls of a room, t metres from the wall."""
    m, y = R.mesh, R.y
    for ring in R.fl.edges[id(R.s)]:
        for e in ring:
            if e["kind"] not in ("wall", "outer") or e["L"] < 0.2:
                continue
            p, q = e["p"] + e["n"] * t, e["q"] + e["n"] * t
            hs = [(a - 0.08, b + 0.08, y + c - 0.1, y + d + 0.08) for a, b, c, d, _ in e["holes"]]
            for i in range(1, round((y1 - y0) / h)):
                yy = y + y0 + i * h
                for a, b in free_parts(0.0, e["L"], [(a, b) for a, b, c, d in hs if c < yy < d]):
                    m.vrect(mat, p + e["d"] * a, p + e["d"] * b, yy - line / 2, yy + line / 2)
            n = max(1, round(e["L"] / w))
            for i in range(1, n):
                s = e["L"] * i / n
                for a, b in free_parts(y + y0, y + y1, [(c, d) for a, b, c, d in hs if a < s < b]):
                    m.vrect(mat, p + e["d"] * (s - line / 2), p + e["d"] * (s + line / 2), a, b)


def red_line(B, fl):
    """Red line on the walls of the corridors and lobbies of a storey, just below the posters."""
    for s in fl.spaces:
        if s.group == "circ" and s.net is not None and not (s.solid or s.void or s.shaft):
            wall_band(Upper(B, s, fl.y), lambda e: RED if e["L"] > 0.3 else None, 0.86, 0.98, t=0.007)


def free_parts(a, b, taken):
    """What is left of the stretch a..b."""
    out = []
    for c, d in sorted(taken) + [(b, b)]:
        if min(c, b) - a > 0.02:
            out.append((a, min(c, b)))
        a = max(a, d)
    return out


def on_floor(s, c, r, h, space=0.0):
    """Lettering on the floor as a polygon: c middle, r direction of reading, h height of the capitals."""
    g, w = lettering(s, h, space)
    r = np.asarray(r, float)
    f = np.array([r[1], -r[0]])
    return shapely.transform(g, lambda p: np.asarray(c, float) + (p[:, :1] - w / 2) * r + (p[:, 1:] - h / 2) * f)


def ink(line, w):
    return line.buffer(w / 2, cap_style="flat", join_style="mitre")


def highbay(B, k, x, z, y, top, power=46.0, rng=18.0, r=0.27):
    """Round high-bay lamp on a rod."""
    m = B.mesh(k)
    m.tube("metal_grey", (x, y + 0.4, z), (x, top, z), 0.012, 4)
    m.cylinder("metal_black", x, z, y + 0.24, y + 0.42, 0.1, 8)
    K.turned(B, k, (x, z), y, [(r, 0.0), (r * 0.94, 0.09), (0.1, 0.25)], "metal_brushed", 12)
    m.disc("light_panel", x, y + 0.02, z, r * 0.96, 12, False)
    B.light(x, y - 0.03, z, k, power, rng, (1.0, 0.98, 0.94), (r * 1.6, r * 1.6))


def rolled_net(m, x, z0, z1, y, sag=0.42, r=0.12, bays=9, mat="int_felt_white"):
    """Divider net, rolled up under the roof; it hangs down between its ties."""
    n = 5
    f = lambda i: (x, y - sag * (1 - (2 * ((i % n) / n) - 1) ** 2) * (1 if i % n else 0), z0 + (z1 - z0) * i / (n * bays))
    for i in range(n * bays):
        m.tube(mat, f(i), f(i + 1), r, 7)
    for i in range(bays + 1):
        p = f(i * n)
        m.tube("metal_black", p, (p[0], p[1] + 0.35, p[2]), 0.012, 4)
        m.tube("rubber_black", (p[0], p[1], p[2] - 0.04), (p[0], p[1], p[2] + 0.04), r + 0.012, 8, True)


def net(m, a, b, c, d, cell=0.3, w=0.012, mat="prop_net_dark"):
    """Net of strings between four corners in space (a to b along the bottom, d to c along the top); its material is seen from both sides."""
    a, b, c, d = (np.asarray(p, float) for p in (a, b, c, d))
    n = np.cross(b - a, d - a)
    n = n / np.linalg.norm(n)

    def string(p, q):
        t = q - p
        L = np.linalg.norm(t)
        if L > 0.05:
            s = np.cross(n, t / L) * w / 2
            m.quad(mat, p - s, q - s, q + s, p + s, n, ((0, 0), (L, 0), (L, w), (0, w)))
    k = max(1, round(max(np.linalg.norm(b - a), np.linalg.norm(c - d)) / cell))
    for i in range(k + 1):
        string(a + (b - a) * i / k, d + (c - d) * i / k)
    k = max(1, round(max(np.linalg.norm(d - a), np.linalg.norm(c - b)) / cell))
    for i in range(k + 1):
        string(a + (d - a) * i / k, b + (c - b) * i / k)


def curtain(m, p, q, y0, y1, mat, fold=0.32, deep=0.11):
    """Hanging cloth or net in folds, seen from both sides."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    d = (q - p) / L
    n = np.array([-d[1], d[0]])
    k = max(2, round(L / fold))
    at = [p + d * L * i / k + n * (deep / 2 if i % 2 else -deep / 2) for i in range(k + 1)]
    for a, b in zip(at, at[1:]):
        m.vrect(mat, a, b, y0, y1)
        m.vrect(mat, b, a, y0, y1)


def seat_plank(R, p, L, yaw, mat="wood_oak", leg="metal_black", h=0.46, wide=0.38):
    """Bench without a back."""
    p = np.asarray(p, float)
    if not R.put_box(p, L, wide + 0.04, yaw, h):
        return False
    R.solid_box(mat, p, h - 0.06, h, L, wide, yaw, skip="", mark=False)
    for s in (-0.4, 0.4) if L < 3.2 else (-0.42, 0, 0.42):
        R.solid_box(leg, p + right(yaw) * L * s, 0, h - 0.06, 0.06, wide - 0.06, yaw, skip="tb", mark=False)
    return True


def cloth_table(R, p, yaw, L=1.83, text=None, mat="plastic_black", h=0.76):
    """Folding table under a cloth that reaches down to the floor."""
    p = np.asarray(p, float)
    if not R.put_box(p, L, 0.78, yaw, h):
        return False
    R.solid_box(mat, p, 0, h, L, 0.76, yaw, mark=False)
    if text:
        f = fwd(yaw)
        R.B.sign(R.mesh, text, p + f * 0.39, -right(yaw), R.y + h * 0.58, 0.16, "int_text_white")
    return True


def mat_stack(R, p, yaw, n=4, w=2.4, d=1.5, t=0.28):
    """Crash mats piled up."""
    p = np.asarray(p, float)
    if not R.put_box(p, w, d, yaw, n * t):
        return False
    c = ("int_fabric_blue", "fabric_red", "int_fabric_charcoal")
    for i in range(n):
        o = right(yaw) * R.rnd.uniform(-0.06, 0.06) + fwd(yaw) * R.rnd.uniform(-0.05, 0.05)
        R.solid_box(c[i % 3], p + o, i * t, (i + 1) * t - 0.012, w, d, yaw + R.rnd.uniform(-0.03, 0.03), skip="", collide=False, mark=False)
    R.B.col.box(p[0], p[1], R.y, R.y + n * t, w, d, yaw, TAG["fabric"])
    return True


def rolled_mat(R, p, yaw, L=2.6, r=0.42, mat="int_fabric_charcoal"):
    """Rolled-up floor mat on its side."""
    p = np.asarray(p, float)
    if not R.put_box(p, L, 2 * r, yaw, 2 * r):
        return False
    a, b = p - right(yaw) * L / 2, p + right(yaw) * L / 2
    R.mesh.tube(mat, (a[0], R.y + r, a[1]), (b[0], R.y + r, b[1]), r, 14, True)
    for s in (-0.3, 0.3):
        c = p + right(yaw) * L * s
        u, v = c - right(yaw) * 0.03, c + right(yaw) * 0.03
        R.mesh.tube("plastic_white", (u[0], R.y + r, u[1]), (v[0], R.y + r, v[1]), r + 0.008, 14)
    R.B.col.box(p[0], p[1], R.y, R.y + 2 * r, L, 1.7 * r, yaw, TAG["fabric"])
    return True


def lockers(R, accent=RED, islands=True, every=7):
    """Full lockers along the walls and in rows with benches between them."""
    for e in R.walls(1.4):
        for a, b in e.free(0, 1.85, 0.1):
            n = int((b - a) / 0.4)
            for i in range(n):
                s = (a + b) / 2 + (i - (n - 1) / 2) * 0.4
                R.container(2, e, s) if i % every == every // 2 else R.stand(e, "locker_closed", s, 0.02)
    long_x = R.net.bounds[2] - R.net.bounds[0] > R.net.bounds[3] - R.net.bounds[1]
    x0, z0, x1, z1 = R.net.bounds
    U, V = ((x0, x1), (z0, z1)) if long_x else ((z0, z1), (x0, x1))
    P = (lambda u, v: np.array([u, v])) if long_x else (lambda u, v: np.array([v, u]))
    turn = 0.0 if long_x else math.pi / 2
    w, L = V[1] - V[0], U[1] - U[0]
    if islands and w > 5.6 and L > 4.5:                                        # rows across the room
        n = int((L - 2.6) / 3.1)
        for i in range(n):
            u = U[0] + 1.3 + (L - 2.6) * (i + 0.5) / max(n, 1)
            m = int((w - 3.4) / 0.4)
            for j in range(m):
                v = (V[0] + V[1]) / 2 + (j - (m - 1) / 2) * 0.4
                for s in (-1, 1):
                    R.put("locker_closed", P(u + s * 0.235, v), turn + s * math.pi / 2, pad=-0.01)
        for i in range(n + 1):
            u = U[0] + 1.3 + (L - 2.6) * i / max(n, 1)
            seat_plank(R, P(min(max(u, U[0] + 1.45), U[1] - 1.45), (V[0] + V[1]) / 2), min(w - 4.0, 3.0), turn + math.pi / 2)
    else:
        for i in range(max(1, int(L / 3.2))):
            seat_plank(R, P(U[0] + L * (i + 0.5) / max(1, int(L / 3.2)), (V[0] + V[1]) / 2), min(2.2, L - 2.0), turn)
    R.on_wall("trash_bin", near=R.door_point())


def showers(R):
    """Shower heads on both long walls with half-high walls between them."""
    x0, z0, x1, z1 = R.net.bounds
    along_x = x1 - x0 > z1 - z0
    U, V = ((x0, x1), (z0, z1)) if along_x else ((z0, z1), (x0, x1))
    P = (lambda u, v: np.array([u, v])) if along_x else (lambda u, v: np.array([v, u]))
    n = max(2, int((U[1] - U[0] - 0.4) / 1.02))
    for v, s in ((V[0], 1), (V[1], -1)):
        for i in range(n):
            u = U[0] + 0.2 + 1.02 * (i + 0.5)
            p = P(u, v + s * 0.6)
            if not R.free((p[0], p[1], 0.3, 0.3, 1.0, 0.0, 0, 2.0, 0.45)):
                continue
            a, b = P(u, v + s * 0.02), P(u, v + s * 0.3)
            R.mesh.tube("chrome", (a[0], R.y + 2.05, a[1]), (b[0], R.y + 2.02, b[1]), 0.012, 5)
            R.mesh.cylinder("chrome", b[0], b[1], R.y + 1.97, R.y + 2.02, 0.08, 10)
            R.mesh.disc("chrome", b[0], R.y + 1.97, b[1], 0.08, 10, False)
            c = P(u, v + s * 0.03)
            R.mesh.box("chrome", c[0], c[1], R.y + 1.05, R.y + 1.15, 0.1, 0.1, 0)
            w = P(u + 0.51, v + s * 0.45)
            if i < n - 1 and R.free((w[0], w[1], 0.06, 0.4, 1.0, 0.0, 0, 1.6, 0.5)):
                R.solid_box("int_tile_slate", w, 0, 1.5, *((0.06, 0.9) if along_x else (0.9, 0.06)), skip="b")


def training(R):
    """Treatment tables, taping bench, ice machine and shelves of the athletic trainers."""
    x0, z0, x1, z1 = R.net.bounds
    for i in range(int((x1 - x0 - 1.0) / 2.2)):
        p = np.array([x0 + 1.5 + i * 2.2, z0 + 2.3])
        if R.put_box(p, 0.8, 2.0, 0, 0.8):
            R.solid_box("int_fabric_charcoal", p, 0.62, 0.74, 0.75, 1.95, 0, skip="", mark=False)
            R.solid_box("wood_oak", p, 0.2, 0.62, 0.62, 1.7, 0, skip="t", mark=False)
            R.mesh.box("fabric_red", p[0], p[1] - 0.8, R.y + 0.74, R.y + 0.84, 0.6, 0.3, 0, "b")
    p = np.array([(x0 + x1) / 2, z1 - 1.75])                                   # high taping bench
    if R.put_box(p, 3.0, 0.75, 0, 0.95):
        R.solid_box("wood_panel_oak", p, 0, 0.84, 2.9, 0.62, 0, mark=False)
        R.solid_box("fabric_red", p, 0.84, 0.95, 3.0, 0.75, 0, skip="", mark=False)
    R.on_wall("sink_counter", n=2, low=True)
    R.on_wall("shelf_lab", n=3)
    R.on_wall("fridge", n=1)
    R.on_wall("desk_office", n=1, low=True)
    R.on_wall("mats_rolled", n=1)
    R.on_wall("stability_ball", n=2, low=True)
    F.posters(R, 2)


def team_room(R, title="HUSKIES"):
    """Wooden stalls with stools along the walls, a screen, the name on the wall."""
    B, m, y = R.B, R.mesh, R.y
    for e in R.walls(1.6):
        for a, b in e.free(0, 2.1, 0.35):
            n = int((b - a) / 0.86)
            for i in range(n):
                s = (a + b) / 2 + (i - (n - 1) / 2) * 0.86
                p = e.at(s, 0.3)
                if not R.put_box(p, 0.84, 0.56, e.yaw, 2.1):
                    continue
                r, f = right(e.yaw), fwd(e.yaw)
                m.box("wood_oak", *(p - f * 0.26), y, y + 2.1, 0.82, 0.03, e.yaw, "b")
                for o in (-0.4, 0.4):
                    m.box("wood_oak", *(p + r * o), y, y + 2.1, 0.035, 0.54, e.yaw, "b")
                m.box("wood_oak", *p, y + 0.02, y + 0.46, 0.77, 0.52, e.yaw, "b")
                m.box("fabric_red", *p, y + 0.46, y + 0.5, 0.74, 0.5, e.yaw, "b")
                m.box("wood_oak", *p, y + 1.72, y + 1.75, 0.77, 0.52, e.yaw, "")
                m.box("wood_oak", *p, y + 2.07, y + 2.1, 0.77, 0.52, e.yaw, "")
                m.box(R.rnd.choice(("fabric_red", "int_fabric_charcoal", "int_fabric_white")), *(p - f * 0.12), y + 1.0, y + 1.62, 0.46, 0.09, e.yaw + R.rnd.uniform(-0.1, 0.1), "")
                if R.rnd.random() < 0.7:
                    m.box(R.rnd.choice(("plastic_black", "fabric_red")), *(p - f * 0.03), y + 1.75, y + 1.95, 0.42, 0.26, e.yaw, "b")
                B.col.box(p[0], p[1], y, y + 0.5, 0.84, 0.56, e.yaw, TAG["wood"])
                k = p - f * 0.16
                B.col.box(k[0], k[1], y + 0.5, y + 2.1, 0.84, 0.24, e.yaw, TAG["wood"])
    c = np.array(R.net.centroid.coords[0])
    for d in (-1.5, 1.7) if R.area > 60 else (0.1,) if R.area > 30 else ():
        seat_plank(R, c + (0, d), 2.4, 0.0)
    R.on_wall("whiteboard_wall_notes", n=1, near=c)
    F.bins(R)


# ---------------------------------------------------------------- Cabot Center

FRAMES = (3.4, 11.5, 19.6, 27.7, 35.9, 44.0, 52.2)            # lattice frames, on the piers between the windows
N0, S0, S1 = 0.4, 40.2, 39.84                                 # the long walls of the track hall; S1 where the weight room stands forward to a window pier
TURF = rect(7.4, 6.9, 50.2, 33.2).buffer(-7.0).buffer(7.0, quad_segs=9)


def cabot(plan):
    B = Builder(plan, PALETTE)
    B.section("cage", "track hall", 1, 130.0)
    for lv in B.floors:
        B.section(lv, draw=80.0)
        D = Draw(B, lv)
        cabot_ground(D) if lv == 1 else cabot_upper(D)
        D.fl.fittings.append(lambda fl: red_line(B, fl))
    B.later.append(lambda: cage_frame(B))
    return B


def cabot_ground(D):
    fl = D.fl
    lamp = dict(step=3.3, k=5.4)
    D.open_floor("corridor", "Locker Corridor", ceil_h=2.9)
    hall = D.room((-1, -1, 57.4, S0), "gym", "Solomon Indoor Track", group="cage", shaft=True, section="cage", floor="track_rubber", wall=BLOCK, base="", light=False, loot=0.36, furnish=cage, opts=dict(no_ducts=True))
    # along the south side of the hall
    D.room((-1, S0, 16.9, 54), "fitness", "Weight Room", 101, door=["e.72"], w=2.0, wall=WHITE, accent=(RED, "long"), ceil_h=0, ceil="ceiling_exposed", light=dict(kind="strip", step=3.1, k=5.6), furnish=weights)
    D.room((16.9, S0, 26.8, 46.5), "office", "Athletic Training Room", 103, door="s.7", w=1.2, floor="vct_grey", ceil_h=2.8, light=dict(step=2.8, k=5.2), furnish=training)
    tank = D.room((26.8, S0, 41.2, 46.5), "fitness", "Rowing Tank", 105, door=["s.12", "s.9"], w=1.2, floor="int_tile_slate", wall=WHITE, ceil_h=3.2, ceil=WHITE, furnish=rowing, light=dict(kind="strip", step=2.8, k=4.6), opts=dict(wainscot=("int_tile_teal", 1.2)))
    D.area((16.9, 46.5, 41.2, 49.1), "corridor", "Locker Corridor", ceil_h=2.9, light=dict(k=5.0))
    D.room((26.9, 49.1, 33.4, 54), "restroom", "All-Gender Restroom", 104, door="n.5")
    D.area((24.4, 49.1, 26.9, 54), "corridor", "Locker Corridor", ceil_h=2.9, opts=dict(quiet=True))
    snack = D.room((44.6, S0, 51.8, 46.8), "cafe", "Snack Bar", 110, door=["e.7"], w=1.2, floor="vct_grey", wall=WHITE, accent=(RED, "all"), ceil_h=3.0, light=dict(step=2.8, k=4.6), furnish=snack_bar)
    way = D.area((41.2, S0, 44.6, 49.1), "corridor", "Track Passage", floor="vct_beige", ceil_h=3.0, light=dict(k=5.0))
    fame = D.area([(40.7, 49.1), (44.6, 49.1), (44.6, 46.8), (57.4, 46.8), (57.4, 54), (40.7, 54)], "lobby", "Hall of Fame", ceil_h=3.3, light=lamp, furnish=False)
    gate = D.area((51.8, S0, 57.4, 46.8), "lobby", "Track Entrance", ceil_h=3.3, light=lamp, furnish=False)
    lobby = D.area((57.4, 40, 77, 54), "lobby", "Cabot Lobby", ceil_h=3.6, light=dict(step=3.1, k=5.8), furnish=False, opts=dict(entry=True))
    office = D.room((70.8, 40, 77, 45.4), "office", "Ticket Office", 116, door="w.82", ceil_h=2.8, furnish=ticket_office)
    D.room((70.8, 45.4, 77, 49.7), "restroom", "All-Gender Restroom", 118, door="w.4")
    # doors into the hall and counters
    for sp, x in ((way, 42.9), (gate, 54.6)):
        fl.door(hall, sp, D.pt((x, S0)), w=2.0, leaf="door_glass_double")
    fl.door(hall, D.fl.at(8.0, 45.0), D.pt((8.4, S0)), w=2.0, leaf="door_metal")
    fl.door(hall, snack, D.pt((48.2, S0)), w=4.6, h=(1.05, 2.6), style="window")
    fl.door(hall, tank, D.pt((34.0, S0)), w=5.0, h=(1.25, 2.6), style="window")
    fl.door(snack, fame, D.pt((47.6, 46.8)), w=3.6, h=2.4, style="counter")
    fl.door(office, lobby, D.pt((70.8, 42.6)), w=2.2, h=2.2, style="counter")
    D.entries(depth=0)
    # floors
    inner = rect(41.2, 46.8, 77, 54).union(rect(51.8, S0, 77, 54))
    red, dark = patchwork(inner)
    fl.inlays[:0] = [(red, "int_floor_red"), (dark, "int_floor_grey")]
    track_floor(fl)
    D.set((41, 46.9, 57.4, 54), hall_of_fame)
    D.set((51.8, S0, 57.4, 46.7), track_gate)
    D.set((57.4, 40, 70.8, 54), cabot_lobby)


def patchwork(g, a=1.22):
    """Vinyl tiles of the lobby: steps of red and dark grey blocks on light grey."""
    x0, z0, x1, z1 = g.bounds
    out = ([], [])
    for i in range(int((x1 - x0) / a) + 1):
        for j in range(int((z1 - z0) / a) + 1):
            k = (i + 2 * j) % 7
            if k in (0, 1, 3):
                out[0 if k < 2 else 1].append(rect(x0 + i * a, z0 + j * a, x0 + (i + 1) * a, z0 + (j + 1) * a))
    return [shapely.union_all(o, grid_size=1e-3) for o in out]


def track_floor(fl):
    """Track: turf with round corners, two lanes round it, two more along the straights, runways and the sand pit."""
    white = "plastic_white"
    w = 0.05
    fl.inlays.append((TURF, "turf_field"))
    lines = [ink(TURF.buffer(o, quad_segs=9).exterior, w) for o in (0.15, 1.2, 2.27)]
    for s, z in ((-1, 6.9), (1, 33.2)):
        for o in (3.34, 4.41):
            lines.append(ink(LineString([(1.4, z + s * o), (56.4, z + s * o)]), w))
        for o in (0.15, 1.2, 2.27):                                              # the straights go on beyond the bends
            lines += [ink(LineString([(1.4, z + s * o), (14.4, z + s * o)]), w), ink(LineString([(43.2, z + s * o), (56.4, z + s * o)]), w)]
        for x in (3.0, 53.8):                                                   # start and finish
            lines.append(ink(LineString([(x, z + s * 0.13), (x, z + s * 4.43)]), w))
        for i in range(4):
            o = z + s * (0.68 + 1.065 * i)
            lines += [on_floor(str(i + 1), (4.1, o), (0, 1), 0.62), on_floor(str(i + 1), (52.7, o), (0, -1), 0.62)]
    # runways: pole vault along Forsyth Street, long jump on the other side
    for x, z0, z1 in ((2.8, 13.9, 32.0), (54.8, 8.0, 24.6)):
        for s in (-0.61, 0.61):
            lines.append(ink(LineString([(x + s, z0), (x + s, z1)]), w))
    lines += [rect(54.2, 24.4, 55.4, 24.6), ink(LineString([(2.2, 32.0), (3.4, 32.0)]), w), ink(LineString([(54.2, 8.0), (55.4, 8.0)]), w)]
    fl.inlays.append((rect(53.35, 26.0, 56.25, 32.4), "rubber_black"))
    fl.inlays.append((rect(53.5, 26.15, 56.1, 32.25), "world_sand"))
    fl.inlays.append((Polygon([(2.5, 12.75), (3.1, 12.75), (2.88, 13.7), (2.72, 13.7)]), "metal_brushed"))
    # small soccer field on the turf
    f = rect(10.0, 9.2, 47.6, 30.9)
    c = (28.8, 20.05)
    lines += [ink(f.exterior, 0.08), ink(LineString([(c[0], 9.2), (c[0], 30.9)]), 0.08), ink(K.disc(*c, 3.0, 36).exterior, 0.08)]
    for x, s in ((10.0, 1), (47.6, -1)):
        lines.append(ink(LineString([(x, 14.6), (x + s * 5.0, 14.6), (x + s * 5.0, 25.5), (x, 25.5)]), 0.08))
    fl.inlays.append((shapely.union_all(lines, grid_size=1e-3), white))


def cage(R):
    """The track hall: red wall up to the windows, pits at both ends, nets, hurdles, mats and goals."""
    B, k, m, y = R.B, R.key, R.mesh, R.y
    wall_band(R, RED, 0.0, 2.7, "metal_white", d=0.09)
    for x in FRAMES:                                                        # feet of the frames
        for z, s in ((N0, 1), (S1, -1)):
            R.reserve((x, z + s * 0.72), 0.5, 1.35, 0, 3)
    letters(m, "plastic_white", "NORTHEASTERN TRACK AND FIELD", (24.3, S0 - 0.07 - 0.023), (-1, 0), y + 1.95, 0.52, 0.06)
    letters(m, "plastic_red", "THE CAGE", (49.4, S0 - 0.07 - 0.008), (-1, 0), 4.85, 0.6, 0.06)
    # pole vault: landing mats, box, stands with the bar
    p = np.array([2.8, 9.9])
    R.solid_box("int_fabric_blue", p, 0, 0.72, 4.0, 5.1, 0, skip="b")
    R.solid_box("fabric_red", p, 0.72, 0.8, 4.04, 5.14, 0, skip="b", mark=False)
    for sx in (-1, 1):
        R.solid_box("int_fabric_blue", np.array([2.8 + sx * 1.3, 13.1]), 0, 0.72, 1.4, 1.3, 0, skip="b")
        R.solid_box("fabric_red", np.array([2.8 + sx * 1.3, 13.1]), 0.72, 0.8, 1.44, 1.32, 0, skip="b", mark=False)
        q = np.array([2.8 + sx * 2.17, 12.5])
        R.solid_box("metal_black", q, 0, 0.09, 0.24, 1.3, 0)
        m.tube("metal_white", (q[0], y + 0.09, q[1]), (q[0], y + 5.2, q[1]), 0.035, 8, True)
        B.col.box(q[0], q[1], y, y + 5.2, 0.08, 0.08, 0, TAG["metal"])
        m.box("metal_black", q[0] - sx * 0.08, q[1], y + 4.32, y + 4.4, 0.16, 0.06, 0)
    m.tube("int_metal_yellow", (0.75, y + 4.42, 12.5), (4.85, y + 4.42, 12.5), 0.016, 6, True)
    R.clear((2.8, 22.0), 1.6, 19.0)
    # hurdles on the straight along Huntington Avenue
    for x in (17.2, 25.7, 34.2):
        for i in range(4):
            if (x, i) not in ((25.7, 1), (34.2, 3), (17.2, 2)):
                hurdle(R, (x, 6.22 - 1.065 * i), math.pi / 2)
    for i in range(7):                                                      # and a row of them pushed together at the wall
        hurdle(R, (37.4 + i * 0.3, 38.9), math.pi / 2, mark=i in (0, 3, 6))
    # goals, balls, benches, mats
    goal(R, (9.5, 20.05), math.pi / 2)
    goal(R, (48.1, 20.05), -math.pi / 2)
    for p, a in (((21.4, 30.6), 0.0), ((24.6, 30.6), 0.0), ((36.8, 30.6), 0.0)):
        R.put("bleacher", p, a)
    for p, a, n in (((17.0, 14.2), 0.3, 4), ((39.4, 25.4), -0.2, 5), ((30.6, 11.2), 1.5, 3), ((55.0, 21.0), 0.0, 3)):
        mat_stack(R, p, a, n)
    for p, a, c in (((20.0, 23.8), 0.5, "int_fabric_charcoal"), ((36.4, 15.6), -0.4, "fabric_red"), ((36.9, 14.5), -0.4, "int_fabric_charcoal"), ((13.4, 27.0), 1.4, "int_fabric_blue")):
        rolled_mat(R, p, a, 2.6, 0.45, c)
    for q, a in (((25.2, 18.4), 0.3), ((33.0, 22.6), 1.1), ((5.0, 38.8), 0.0), ((49.4, 38.9), 0.0), ((50.8, 38.9), 0.0)):
        R.put("ball_cage", q, a)
    for q in ((26.6, 16.4), (27.6, 16.4), (28.6, 16.4), (29.6, 16.4), (30.6, 16.4), (22.0, 20.0), (22.0, 21.0), (12.6, 10.6), (45.0, 29.4), (56.6, 17.4), (52.2, 25.4)):
        R.put("cone", q)
    for q, a in (((43.4, 12.6), 0.4), ((44.4, 12.2), 0.1), ((43.9, 11.4), 1.0)):
        R.put("plyo_box", q, a)
    for x, z in ((13.6, S1), (24.4, S0), (30.6, S0), (47.0, S0)):
        seat_plank(R, (x, z - 0.42), 2.4, 0.0, "plastic_grey", "metal_brushed")
    for x in (7.4, 15.6, 23.6, 31.8, 39.9, 48.1):
        seat_plank(R, (x, N0 + 0.45), 2.6, 0.0, "plastic_grey", "metal_brushed")
    for x in (45.4, 21.6):
        R.put("medicine_ball_rack", (x, S0 - 0.42), 0.0)
    R.on_wall("extinguisher", n=3)
    R.on_wall("water_fountain", n=2, near=np.array([57.0, S0]))
    F.bins(R, np.array([51.0, S0]))


def hurdle(R, p, yaw, mark=True):
    """Hurdle: two posts on feet with a white board; runners come along the direction yaw."""
    p, y, m = np.asarray(p, float), R.y, R.mesh
    if mark and not R.put_box(p, 1.15, 0.5, yaw, 1.0):
        return
    r, f = right(yaw), fwd(yaw)
    for s in (-0.54, 0.54):
        q = p + r * s
        m.box("metal_white", q[0], q[1], y + 0.03, y + 0.94, 0.035, 0.035, yaw, "tb")
        k = q - f * 0.24
        m.box("metal_red", k[0], k[1], y, y + 0.045, 0.045, 0.6, yaw, "b")
    m.box("plastic_white", p[0], p[1], y + 0.93, y + 1.0, 1.18, 0.03, yaw)
    for s in (-0.36, 0.36):
        q = p + r * s
        m.box("plastic_black", q[0], q[1], y + 0.931, y + 0.999, 0.2, 0.046, yaw, "tb")
    m.box("metal_white", p[0], p[1], y + 0.5, y + 0.53, 1.05, 0.025, yaw, "lr")
    if mark:
        R.B.col.box(p[0], p[1], y, y + 1.0, 1.18, 0.1, yaw, TAG["metal"])


def goal(R, p, yaw, w=3.0, h=2.0, d=1.1):
    """Small soccer goal with a net; it opens in the direction yaw."""
    p, y, m = np.asarray(p, float), R.y, R.mesh
    r, f = right(yaw), fwd(yaw)
    P = lambda a, b, t: (p[0] + r[0] * a - f[0] * b, y + t, p[1] + r[1] * a - f[1] * b)
    o = w / 2
    for a, b in ((P(-o, 0, 0.0), P(-o, 0, h)), (P(o, 0, 0.0), P(o, 0, h)), (P(-o - 0.04, 0, h), P(o + 0.04, 0, h))):
        m.tube("metal_white", a, b, 0.05, 8, True)
    for a, b in ((P(-o, 0, 0.05), P(-o, d, 0.05)), (P(o, 0, 0.05), P(o, d, 0.05)), (P(-o, d, 0.05), P(o, d, 0.05)), (P(-o, 0, h), P(-o, d, 0.05)), (P(o, 0, h), P(o, d, 0.05))):
        m.tube("metal_white", a, b, 0.025, 6)
    net(m, P(-o, d, 0.05), P(o, d, 0.05), P(o, 0, h), P(-o, 0, h), 0.17, 0.008, "prop_net")
    for s in (-1, 1):
        a = P(s * o, 0, h), P(s * o, d, 0.05), P(s * o, 0, 0.05)
        for i in range(1, 7):                                                # side nets: strings that follow the slope and level ones
            t = i / 7
            m.tube("prop_net", P(s * o, d * t, 0.05), P(s * o, d * t, h - (h - 0.05) * t), 0.004, 3)
        for i in range(1, 11):
            yy = 0.05 + (h - 0.05) * i / 11
            m.tube("prop_net", P(s * o, 0, yy), P(s * o, d * (h - yy) / (h - 0.05), yy), 0.004, 3)
        R.B.col.tri(*a, TAG["fabric"])
        q = p + r * s * o
        R.B.col.box(q[0], q[1], y, y + h, 0.1, 0.1, yaw, TAG["metal"])
    R.B.col.quad(P(-o, 0, h), P(o, 0, h), P(o, d, 0.05), P(-o, d, 0.05), TAG["fabric"])
    c = p - f * d / 2
    R.reserve(c, w + 0.2, d + 0.2, yaw, 1.9)


def cage_frame(B):
    """Steel of the track hall: white lattice frames that grow out of red feet, purlins, lamps, nets and the loudspeaker."""
    k = "cage"
    m, C, y = B.mesh(k), B.col, B.floors[1].y
    mid = (N0 + S1) / 2
    half = mid - N0
    inner = [(1.12, y + 1.25), (1.38, 3.6), (1.75, 5.6), (2.3, 7.3), (3.3, 8.5), (5.4, 9.12), (9.0, 9.55), (14.0, 9.8), (half, 9.88)]
    si, yi = np.array([p[0] for p in inner]), np.array([p[1] for p in inner])
    low = lambda s: float(np.interp(s, si, yi))                              # lower chord over the distance from the wall
    out = lambda h: float(np.interp(h, yi, si))                              # inner chord of the column over the height
    top = lambda s: 10.34 + 0.1 * s / half
    for x in FRAMES:
        for sg, z0 in ((1, N0), (-1, S1)):
            P = lambda s, h: (x, h, z0 + sg * s)
            m.box(RED, x, z0 + sg * 0.72, y, y + 1.25, 0.42, 1.2, 0, "b")
            m.box("metal_white", x, z0 + sg * 0.72, y + 1.25, y + 1.29, 0.48, 1.26, 0, "")
            C.box(x, z0 + sg * 0.72, y, y + 1.29, 0.42, 1.2, 0, TAG["metal"])
            C.box(x, z0 + sg * 0.78, y + 1.29, 6.6, 0.24, 1.3, 0, TAG["metal"])
            m.beam("metal_white", P(0.24, y + 1.29), P(0.24, top(0.24) + 0.06), 0.2, 0.12, "e")
            for a, b in zip(inner, inner[1:]):
                m.beam("metal_white", P(*a), P(*b), 0.2, 0.12)
            hs = np.linspace(y + 1.35, 8.3, 8)                               # lacing of the column
            for i, (a, b) in enumerate(zip(hs, hs[1:])):
                u, v = (P(0.26, a), P(out(b), b)) if i % 2 == 0 else (P(out(a), a), P(0.26, b))
                m.beam("metal_white", u, v, 0.07, 0.07, "e")
            m.beam("metal_white", P(0.26, 8.3), P(out(8.3), 8.3), 0.07, 0.07, "e")
            m.beam("metal_white", P(0.26, 8.3), P(1.75, top(1.75)), 0.07, 0.07, "e")
            m.beam("metal_white", P(1.75, top(1.75)), P(out(8.3), 8.3), 0.07, 0.07, "e")
            ss = np.linspace(3.3, half, 13)
            m.beam("metal_white", P(1.75, top(1.75)), P(3.3, low(3.3)), 0.07, 0.07, "e")
            for i, (a, b) in enumerate(zip(ss, ss[1:])):                     # and of the beam
                u, v = (P(a, low(a)), P(b, top(b))) if i % 2 == 0 else (P(a, top(a)), P(b, low(b)))
                m.beam("metal_white", u, v, 0.07, 0.07, "e")
            m.beam("metal_white", P(0.24, top(0.24)), P(half, top(half)), 0.2, 0.12, "e")
    for z in np.linspace(N0 + 1.6, S1 - 1.6, 11):                            # purlins
        m.beam("metal_white", (0.45, 10.56, z), (57.35, 10.56, z), 0.12, 0.16, "e")
    xs = [2.0] + [(a + b) / 2 for a, b in zip(FRAMES, FRAMES[1:])] + [54.8]
    for x in xs:
        for z in (5.2, 15.2, 25.4, 35.4):
            highbay(B, k, x, z, 9.0, 10.6, 62.0, 21.0, 0.3)
    for x in (7.6, 21.8, 36.0, 50.2):                                         # the part of their light that goes up to the roof
        for z in (6.9, 20.1, 33.3):
            B.light(x, 8.85, z, k, 34.0, 12.0, (1.0, 0.98, 0.94), (6.8, 6.4), direction=(0, 1, 0))
    # nets: white ones rolled up, a black one half drawn up in the middle, a gathered one beside it
    rolled_net(m, 19.95, 4.6, 36.0, 8.95)
    rolled_net(m, 36.25, 4.6, 36.0, 8.95)
    net(m, (28.05, 3.7, 6.0), (28.05, 3.7, 32.4), (28.05, 9.3, 32.4), (28.05, 9.3, 6.0), 0.28, 0.014)
    m.tube("rubber_black", (28.05, 3.7, 6.0), (28.05, 3.7, 32.4), 0.035, 6)
    m.tube("metal_black", (28.05, 9.3, 5.0), (28.05, 9.3, 35.0), 0.03, 6)
    for z, r in ((33.5, 0.2), (34.0, 0.17)):
        K.turned(B, k, (28.05, z), y + 0.5, [(r * 0.5, 0.0), (r * 1.25, 0.12), (r * 1.1, 0.8), (r * 0.7, 1.4), (r, 2.2), (r * 0.8, 5.0), (r * 0.6, 7.9)], "int_fabric_charcoal", 9)
        C.box(28.05, z, y + 0.5, y + 5.0, 0.3, 0.3, 0, TAG["fabric"])
    m.box("plastic_black", 31.8, 20.3, 8.1, 9.0, 0.95, 0.95, 0.4)
    for a in (-0.3, 0.3):
        m.tube("metal_black", (31.8 + a, 9.0, 20.3), (31.8 + a, 10.5, 20.3), 0.012, 4)
    # air duct along Huntington Avenue
    m.tube("metal_white", (1.0, 8.2, 4.9), (56.8, 8.2, 4.9), 0.27, 12, True)
    for x in xs:
        m.tube("metal_grey", (x, 8.45, 4.9), (x, 10.5, 4.9), 0.01, 3)
        m.box("metal_grey", x, 4.9, 7.9, 7.94, 0.5, 0.22, 0)


def weights(R):
    """The weight room of 2001: racks on platforms along the windows, machines, dumbbells in front of mirrors."""
    x0, z0, x1, z1 = R.net.bounds
    for i in range(4):
        z = z0 + 2.0 + i * 2.85
        R.put("platform_lifting", (x0 + 2.3, z), math.pi / 2, solid=False)
        R.put("rack_squat", (x0 + 2.0, z), -math.pi / 2)
        R.put("rack_plates", (x0 + 0.6, z + 1.42), -math.pi / 2)
    S.line_up(R, [("machine_chest_press",), ("machine_leg_press",), ("machine_cable",), ("machine_lat_pulldown",), ("machine_leg_extension",)], (x0 + 6.4, z0 + 6.4), (x1 - 2.6, z0 + 6.4), 5, 0)
    for e in R.walls(4):
        if e.n[1] < -0.9:                                                    # south wall: dumbbells and mirrors
            for a, b in e.free(0, 1.2, 0.3):
                R.line(e, "rack_weights", a, b, limit=5)
            for a, b in e.free(1.25, 2.6, 0.3):
                R.line(e, "mirror_wall", a, b, 1.42)
    S.line_up(R, ["bench_weights"], (x0 + 6.2, z1 - 2.3), (x1 - 2.4, z1 - 2.3), 5, 180)
    for i, n in enumerate(("rower", "rower", "bike_exercise", "bike_exercise")):
        R.put(n, (x0 + 11.6 + i * 1.05, z0 + 1.9), 0.0)
    R.put("rack_kettlebell", (x1 - 0.4, z0 + 2.4), -math.pi / 2)
    R.on_wall("water_fountain", n=1)
    R.on_wall("screen_tv", n=1)
    F.bins(R)


def rowing(R):
    """Rowing tank: a boat of eight seats made of concrete between two troughs of water, oars on both sides."""
    B, m, y = R.B, R.mesh, R.y
    x0, x1, zc = 28.2, 39.8, 43.3
    w, h, t = 1.5, 0.42, 0.12
    for s in (-1, 1):
        R.solid_box("int_concrete_white", np.array([(x0 + x1) / 2, zc + s * (0.5 + w + t / 2)]), 0, h, x1 - x0 + 2 * t, t, 0)
        for x in (x0 - t / 2, x1 + t / 2):
            R.solid_box("int_concrete_white", np.array([x, zc + s * (0.5 + w / 2)]), 0, h, t, w, 0, mark=False)
        m.flat("int_water_pool", rect(x0, min(zc + s * 0.5, zc + s * (0.5 + w)), x1, max(zc + s * 0.5, zc + s * (0.5 + w))), y + 0.3)
    R.solid_box("int_concrete_white", np.array([(x0 + x1) / 2, zc]), 0, h, x1 - x0 + 2 * t, 1.0, 0)
    R.reserve(np.array([(x0 + x1) / 2, zc]), x1 - x0 + 0.3, 4.4, 0, 0.6)
    for i in range(8):
        x = x0 + 1.5 + i * 1.32
        s = 1 if i % 2 else -1
        m.box("wood_oak", x, zc, y + h, y + h + 0.012, 0.75, 0.26, 0, "b")
        m.box("metal_brushed", x + 0.1, zc, y + h + 0.012, y + h + 0.1, 0.26, 0.24, 0, "b")
        m.box("wood_oak", x + 0.1, zc, y + h + 0.1, y + h + 0.14, 0.3, 0.3, 0, "b")
        m.beam("plastic_black", (x - 0.5, y + h + 0.02, zc - 0.13), (x - 0.62, y + h + 0.26, zc - 0.13), 0.1, 0.03)
        m.beam("plastic_black", (x - 0.5, y + h + 0.02, zc + 0.13), (x - 0.62, y + h + 0.26, zc + 0.13), 0.1, 0.03)
        a, b = (x - 0.1, y + h + 0.34, zc - s * 0.1), (x - 0.5, y + h + 0.3, zc + s * 0.62)
        e = (x - 1.2, y + 0.34, zc + s * 1.86)
        m.tube("metal_black", (x - 0.45, y + h, zc + s * 0.44), b, 0.018, 5)
        m.tube("wood_oak", a, e, 0.022, 6, True)
        m.beam("plastic_red", (e[0] + 0.06, e[1] + 0.02, e[2] - s * 0.12), (e[0] - 0.14, e[1] - 0.02, e[2] + s * 0.28), 0.03, 0.2)
    for e in R.walls(3):
        if e.n[1] > 0.9:
            for a, b in e.free(1.2, 2.2, 0.3):                              # above the tiles, below the letters
                k = int((b - a) / 1.42)
                for i in range(k):
                    R.stand(e, "mirror_wall", (a + b) / 2 + (i - (k - 1) / 2) * 1.42, y=0.2)
    letters(m, "plastic_red", "ROW TOGETHER", (34.0, R.net.bounds[3] - 0.012), (-1, 0), y + 2.55, 0.26, 0.05)
    R.on_wall("extinguisher", n=1)


def snack_bar(R):
    """Counter towards the lobby, tables at the window into the track hall."""
    B, y = R.B, R.y
    x0, z0, x1, z1 = R.net.bounds
    R.solid_box("int_wood_white", np.array([47.6, z1 - 0.02]), 1.0, 1.04, 3.7, 0.7, 0, skip="", collide=True, mark=False)
    R.reserve((47.6, z1 - 0.5), 3.6, 0.9, 0, 1.1)
    for x, n in ((46.3, "register_top"), (48.4, "coffee_machine_big")):
        B.prop(n, x, z1 - 0.12, math.pi, y + 1.04, R.key)
    R.put("fridge", (x0 + 0.42, z1 - 1.4), math.pi / 2)
    R.put("sink_counter", (x0 + 0.34, z1 - 3.0), math.pi / 2)
    R.put("vending", (x0 + 0.5, z0 + 2.4), math.pi / 2)
    for i, x in enumerate((46.4, 48.6, 50.6)):
        F.round_table(R, np.array([x, z0 + 1.35]), "table_cafe", ("chair_cafe_black", "chair_shell_black")[i % 2], 3)
    letters(R.mesh, "plastic_red", "SNACK BAR", (47.6, z1 + 0.14 + 0.02), (1, 0), y + 2.66, 0.24, 0.05)
    R.on_wall("menu_board", n=1)
    F.bins(R)


def ticket_office(R):
    x0, z0, x1, z1 = R.net.bounds
    R.solid_box("int_wood_white", np.array([x0 + 0.02, 42.6]), 1.0, 1.04, 0.7, 2.3, 0, skip="", mark=False)
    R.reserve((x0 + 0.6, 42.6), 1.1, 2.2, 0, 1.1)
    letters(R.mesh, "plastic_red", "TICKETS", (x0 - 0.14 - 0.02, 42.6), (0, 1), R.y + 2.45, 0.26, 0.05)
    F.office(R)


def hall_of_fame(R):
    """Red wall with the names, touch screens, trophy cases between the stairs and the lobby."""
    B, m, y = R.B, R.mesh, R.y
    zs = R.net.bounds[3]
    m.box("int_wall_red", 53.3, zs - 0.03, y, y + 3.3, 8.0, 0.06, 0, "b")
    B.col.box(53.3, zs - 0.03, y, y + 3.3, 8.0, 0.06, 0, TAG["wood"])
    letters(m, "plastic_white", "HALL OF FAME", (53.3, zs - 0.068), (-1, 0), y + 2.72, 0.4, 0.05)
    for x in (52.2, 54.4):
        B.prop("touch_kiosk_screen", x, zs - 0.062, 0.0, y, R.key)
    for x in (50.6, 56.0):
        R.put("trophy_case", (x, zs - 0.34), 0.0)
    for i in range(6):                                                       # plates with the inducted teams
        for j in range(3):
            m.box("brass", 52.0 + i * 0.52, zs - 0.066, y + 1.98 + j * 0.13, y + 2.07 + j * 0.13, 0.44, 0.012, 0)
    seat_plank(R, (50.6, 49.6), 2.2, 0.0)
    seat_plank(R, (54.4, 49.6), 2.2, 0.0)
    R.put("plant_pot", (45.2, zs - 0.6))
    R.put("kiosk_info", (45.3, 47.6), math.pi / 2)
    R.on_wall("extinguisher", n=1)
    F.bins(R, np.array([48.8, zs]))


def track_gate(R):
    """In front of the doors to the track hall."""
    B, m, y = R.B, R.mesh, R.y
    letters(m, "plastic_red", "SOLOMON INDOOR TRACK", (54.6, R.net.bounds[1] + 0.02), (1, 0), y + 2.75, 0.22, 0.05)
    R.put("trophy_case", (R.net.bounds[0] + 0.34, 42.4), math.pi / 2)
    seat_plank(R, (56.9, 42.6), 1.8, math.pi / 2)
    R.put("plant_pot", (56.7, 41.0))
    F.posters(R, 2)


def cabot_lobby(R):
    """Entrance: ticket table, statue on a white show case, red wall with frosted glass, pictures of games."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    F.husky(R, np.array([64.4, 48.1]), 0.0, 0.95, "bld_panel_white")
    letters(m, "plastic_red", "NORTHEASTERN", (64.4, 48.1 - 0.725 - 0.008), (-1, 0), y + 0.6, 0.1, 0.05)
    # red wall opposite the doors
    m.box("int_wall_red", 63.2, z1 - 0.03, y, y + 3.6, 7.2, 0.06, 0, "b")
    B.col.box(63.2, z1 - 0.03, y, y + 3.6, 7.2, 0.06, 0, TAG["wood"])
    letters(m, "plastic_white", "CABOT CENTER", (63.2, z1 - 0.068), (-1, 0), y + 2.9, 0.46, 0.05)
    for x in (61.0, 65.4):
        m.box("glass_frosted", x, z1 - 0.075, y + 0.9, y + 2.4, 1.5, 0.012, 0, "")
        for dx in (-0.7, 0.7):
            for h in (1.0, 2.3):
                m.tube("chrome", (x + dx, y + h, z1 - 0.06), (x + dx, y + h, z1 - 0.1), 0.018, 6, True)
        for i, t in enumerate(("TRACK HALL", "ROWING TANK", "WEIGHT ROOM") if x < 62 else ("SOLOMON COURT", "BARLETTA POOL", "RACQUETBALL")):
            letters(m, "plastic_red", t, (x, z1 - 0.09), (-1, 0), y + 2.0 - i * 0.34, 0.105, 0.05)
    R.put("trophy_case", (63.2, z1 - 0.32), 0.0)
    cloth_table(R, (59.6, 45.0), -math.pi / 2, 1.83, "TICKETS")
    cloth_table(R, (59.6, 47.1), -math.pi / 2, 1.83, "PROGRAMS")
    for q in ((58.8, 45.2), (58.8, 47.0)):
        R.put("chair_shell_black", q, math.pi / 2)
    B.prop("register_top", 59.62, 45.3, -math.pi / 2, y + 0.76, R.key)
    for i in range(3):                                                       # posts with belts lead to the table
        x = 61.3 + i * 1.5
        for z in (44.0, 45.7):
            m.cylinder("metal_black", x, z, y, y + 0.03, 0.16, 12)
            m.disc("metal_black", x, y + 0.03, z, 0.16, 12)
            m.tube("metal_black", (x, y + 0.03, z), (x, y + 0.98, z), 0.025, 7, True)
            B.col.box(x, z, y, y + 0.98, 0.1, 0.1, 0, TAG["metal"])
            R.reserve((x, z), 0.32, 0.32, 0, 1.0)
            if i < 2:
                m.beam("fabric_red", (x, y + 0.9, z), (x + 1.5, y + 0.9, z), 0.006, 0.05, "e")
    R.put("sofa_grey", (68.0, z1 - 0.5), 0.0)
    R.put("plant_pot", (66.6, z1 - 0.6))
    R.put("bench_campus_wood", (70.3, 44.4), -math.pi / 2)
    R.put("plant_pot", (58.2, 41.2))
    R.on_wall("kiosk_info", n=1, near=np.array([70.8, 47.6]))
    R.containers(3, 1, near=np.array([70.8, 48.4]))
    F.bins(R, np.array([60.0, 40.5]))
    F.posters(R, 3)


def cabot_upper(D):
    fl = D.fl
    D.open_floor("corridor", "Athletics Corridor", ceil_h=2.8, light=dict(k=5.0))
    void = D.void((-1, -1, 57.4, S0), shaft=False, group="cage", section="cage", wall=BLOCK, ceil="metal_white", ceil_h=0, light=False)
    # above the weight room and along the hall
    studio = D.room((-1, S0, 16.9, 54), "dance", "Fitness Studio", 201, door=["e.72"], w=2.0, wall=WHITE, accent=(RED, "long"), ceil_h=0, ceil="ceiling_exposed", light=dict(kind="strip", step=3.2, k=5.0), furnish=fitness_studio)
    a = D.room((16.9, S0, 24.6, 46.5), "openoffice", "Track Office", 203, door="s.7", ceil_h=2.7)
    b = D.room((24.6, S0, 31.4, 46.5), "openoffice", "Coaches' Offices", 205, door="s.3", ceil_h=2.7)
    c = D.room((31.4, S0, 41.2, 46.5), "fitness", "Cardio Room", 207, door=["s.15", "e.7"], w=1.2, wall=WHITE, ceil_h=3.0, ceil=WHITE, furnish=cardio, light=dict(kind="strip", step=3.0, k=5.0))
    D.area((16.9, 46.5, 41.2, 49.1), "corridor", "Athletics Corridor", ceil_h=2.8, light=dict(k=5.0))
    D.area((24.4, 49.1, 26.9, 54), "corridor", "Athletics Corridor", ceil_h=2.8, opts=dict(quiet=True))
    D.room((26.9, 49.1, 33.4, 54), "restroom", "All-Gender Restroom", 204, door="n.5")
    view = D.area((41.2, S0, 57.4, 46.5), "balcony", "Track Gallery", floor="rubber_floor", ceil_h=3.2, light=dict(step=3.2, k=4.6), furnish=track_gallery, loot=0.8)
    D.area((41.2, 46.5, 57.4, 49.1), "corridor", "Athletics Corridor", ceil_h=2.8, light=dict(k=5.0))
    D.area((40.7, 49.1, 48.4, 54), "lobby", "Upper Lobby", ceil_h=2.9, light=dict(step=3.0, k=5.0), furnish=False)
    D.room((48.4, 49.1, 57.4, 54), "conference", "Varsity Club Room", 210, door=["n.2", "n.85"], glass=True, ceil_h=2.75)
    # above the lobby: academic centre
    D.area((57.4, 46.5, 68.9, 49.1), "corridor", "Academic Corridor", ceil_h=2.8, light=dict(k=5.0))
    D.area((64.6, 46.5, 68.9, 54), "lobby", "Upper Lobby", ceil_h=2.9, light=dict(step=3.0, k=5.0), furnish=False)
    D.room((57.4, 40, 68.0, 46.5), "study", "Shanahan Academic Center", 220, door=["s.15", "s.85"], glass=True, ceil_h=2.9, floor="int_carpet_burgundy", furnish=academic, light=dict(step=2.8, k=5.0))
    D.room((68.0, 40, 77, 49.7), "openoffice", "Tutoring Center", 222, door=[(68.9, 48.4)], ceil_h=2.8)
    D.room((57.4, 49.1, 64.6, 54), "conference", "Conference Room", 224, door="n.75", glass=True, ceil_h=2.75)
    fl.open(view, void)
    for r, x, w in ((studio, 8.4, 9.0), (a, 20.7, 5.4), (b, 28.0, 4.6), (c, 36.3, 7.4)):
        fl.door(r, void, D.pt((x, S0)), w=w, h=(0.95, 2.55), style="window")
    D.set((44.9, 49.2, 48.3, 54), upper_seats)


def upper_seats(R):
    R.on_wall("plant_pot", n=1, low=True)
    R.on_wall("notice_board", n=1)


def cardio(R):
    """Machines at the windows over the track."""
    x0, z0, x1, z1 = R.net.bounds
    k = ("treadmill", "elliptical", "treadmill", "bike_exercise", "elliptical", "treadmill", "bike_exercise", "treadmill")
    for i, n in enumerate(k):
        R.put(n, (x0 + 0.75 + i * (x1 - x0 - 1.5) / 7, z0 + 1.35), 0.0)
    for i in range(3):
        R.put("rower", (x0 + 1.6 + i * 1.2, z1 - 1.6), 0.0)
    R.put("bike_recumbent", (x0 + 6.0, z1 - 1.5), 0.0)
    R.on_wall("water_fountain", n=1)
    R.on_wall("screen_tv", n=1)
    F.bins(R)


def fitness_studio(R):
    """Mirrors and a barre, bicycles for a class with the one of the coach in front, mats laid out for the next hour."""
    F.dance(R)
    for i in range(4):
        for j in range(3):
            R.put("bike_exercise", (2.6 + i * 1.8, 43.2 + j * 2.0), math.pi)
    R.put("bike_exercise", (5.3, 50.0), 0.0)
    for i in range(4):
        for j in range(2):
            R.mesh.box(("int_fabric_blue", "fabric_red")[(i + j) % 2], 10.8 + i * 1.5, 43.6 + j * 2.6, R.y, R.y + 0.014, 0.62, 1.8, 0, "b")
    for p in ((16.2, 41.0), (15.3, 40.8), (16.2, 42.0)):
        R.put("stability_ball", p)


def track_gallery(R):
    """Open gallery over the track: two rows of seats, high tables."""
    x0, z0, x1, z1 = R.net.bounds
    for i in range(6):
        if i != 3:
            R.put("seats_arena_4", (x0 + 1.9 + i * 2.35, z0 + 1.5), 0.0)
            R.put("seats_arena_4", (x0 + 1.9 + i * 2.35, z0 + 2.6), 0.0)
    for x in (43.2, 47.2, 52.0, 55.6):
        if R.put("table_high", (x, z1 - 1.5)):
            for a in range(3):
                R.put("stool_bar", np.array([x, z1 - 1.5]) + 0.62 * np.array([math.cos(a * 2.1), math.sin(a * 2.1)]), R.rnd.uniform(0, 6), pad=-0.05)
    F.bins(R)


def academic(R):
    """Study hall: long tables, shelves, a corner with sofas."""
    for x in (59.6, 62.8):
        for z, chair, a in ((42.2, "chair_task", 0.88), (44.9, "chair_cafe_white", 0.78)):
            if R.put("table_study", (x, z), 0.0, pad=0.03):
                for d in (-0.45, 0.45):
                    R.put(chair, (x + d, z + a), 0.0)
    R.put("sofa_grey", (67.35, 43.4), -math.pi / 2)
    S.things(R, "shelf_books", "whiteboard_wall", "screen_tv", "plant_pot", "printer", n=1)
    F.posters(R, 2)


# ---------------------------------------------------------------- Barletta Natatorium

ZG, ZF, ZD = 35.75, 40.0, 41.2                                # gallery of the pool: edge of the upper floor, wall below its front, its front edge
WELL, COURSE = (4.0, 13.8), (15.0, 37.86)                     # diving well and the course of 25 yards
P0, P1 = 46.0, 59.8                                           # long sides of the basin
LANE = (P1 - P0) / 6
MARK = "water"                                                # dark lines that shine through the water
DECK_TILE, GLAZED = "brick_paver_red", "bld_panel_teal"       # small brown-red tiles of the deck, slate-blue glazed block of the walls
HX0, HX1, HZ0, HZ1 = 45.5, 92.23, 30.2, 68.0                  # Solomon Court
CX, CZ, CL, CW = 68.7, 48.2, 28.65, 15.24
BLOCK_X = (62.5, 74.9)                                        # red block with the camera platform behind the south stand
ROWS, TREAD, RISE = 7, 0.85, 0.42
PORTALS = ((61.8, 64.2), (73.2, 75.6))
TRUSSES = (48.4, 54.2, 60.0, 65.8, 71.6, 77.4, 83.2, 89.0)


def barletta(plan):
    B = Builder(plan, PALETTE)
    B.section("pool", "natatorium", 1, 120.0)
    B.section("court", "Solomon Court", 1, 130.0)
    for lv in B.floors:
        B.section(lv, draw=80.0)
        D = Draw(B, lv)
        barletta_ground(D) if lv == 1 else barletta_upper(D)
        D.fl.fittings.append(lambda fl: red_line(B, fl))
    B.later += [lambda: pool_hall(B), lambda: court_hall(B)]
    return B


def hall_shape():
    return rect(HX0, HZ0, HX1, HZ1).difference(rect(89.4, 30, 93, 34.2)).difference(rect(BLOCK_X[0], 62.6, BLOCK_X[1], 69))


def barletta_ground(D):
    fl = D.fl
    lamp = dict(step=3.3, k=5.4)
    D.open_floor("corridor", "Natatorium Corridor", ceil_h=2.9, light=dict(k=5.0))
    # wing with the racquetball courts
    D.area((16.9, 6.5, 20, 29.7), "corridor", "Racquetball Corridor", floor="rubber_floor", ceil_h=2.9, light=dict(k=5.0))
    D.area((9.5, 3.7, 20, 6.5), "lounge", "Racquet Lounge", floor="rubber_floor", ceil_h=2.9, furnish=racquet_lounge)
    D.room((4, -1, 9.5, 6.5), "office", "Court Sports Office", 131, door=[(9.5, 5.2)], ceil_h=2.8)
    for i in range(3):
        D.room((4, 6.5 + 6.1 * i, 16.9, 6.5 + 6.1 * (i + 1)), "gym", "Racquetball Court", 1 + i, door="e.5", glass=True, wall=WHITE, ceil=WHITE, ceil_h=0, base="", light=False, loot=0.5,
               furnish=racquetball, opts=dict(glass_top=3.2, one_door=True))
    # lobby on Forsyth Street, rooms beside the pool
    D.area([(-1, 24), (9.0, 24), (9.0, ZF), (6.2, ZF), (6.2, 37.0), (-1, 37.0)], "lobby", "Natatorium Lobby", ceil_h=3.1, light=lamp, furnish=False, opts=dict(entry=True))
    guard = D.room((-1, 37.0, 6.2, ZF), "office", "Pool Office and First Aid", 101, door="n.7", ceil_h=2.6, floor="vct_grey")
    D.area((9.0, 24.8, 41, 29.7), "corridor", "Natatorium Corridor", ceil_h=2.9, light=dict(k=5.0))
    team = D.room((9.0, 33.0, 16.3, ZF), "locker", "Swim Team Room", 103, door="w.25", ceil_h=2.55, wall=WHITE, floor="rubber_floor", furnish=team_room, light=dict(step=2.6, k=4.6))
    D.area((27.4, 29.7, 29.6, ZF), "corridor", "Pool Passage", floor="int_tile_slate", ceil_h=2.6, light=dict(k=4.6))
    W = changing(D, 16.3, 27.4, "Women's Locker Room", 105, RED)
    M = changing(D, 29.6, 40.7, "Men's Locker Room", 107, "int_wall_charcoal")
    # strip between the pool and the court
    D.area((40.7, 29.7, 45.4, 58.4), "corridor", "Team Corridor", ceil_h=2.9, light=dict(k=5.0))
    D.room((42.95, 37.6, 45.5, 44.4), "storage", "Ball Room", 141, door="w.3", furnish=ball_room)
    D.room((42.95, 44.4, 45.5, 50.4), "laundry", "Towel Service", 143, door="w.5")
    D.room((42.95, 50.4, 45.5, 56.2), "office", "Timing Room", 145, door="w.6", floor="vct_grey")
    D.shaft((40.7, 58.4, 41.95, 68))
    # concourse behind the north stand
    D.area((45.4, 24, 93.1, HZ0), "lobby", "Court Concourse", ceil_h=3.0, light=lamp, furnish=False)
    D.area([(89.4, 24), (93.1, 24), (93.1, 34.3), (89.4, 34.3)], "lobby", "East Lobby", ceil_h=3.0, light=lamp, furnish=False)
    D.area((HX1, 31.0, 103, 34.4), "lobby", "East Lobby", ceil_h=2.9, light=lamp, furnish=False)
    D.area((HX1, 34.3, 94.7, 68), "corridor", "Locker Corridor", ceil_h=2.8, light=dict(k=5.0))
    home = D.room((94.7, 34.4, 103, 43.4), "locker", "Home Team Room", 151, door="w.3", w=1.2, wall=WHITE, accent=(RED, "long"), floor="int_carpet_charcoal", ceil_h=2.8, furnish=team_room, light=dict(step=2.7, k=4.8))
    D.room((94.7, 43.4, 103, 50.6), "locker", "Visiting Team Room", 153, door="w.5", ceil_h=2.7, wall=WHITE, floor="rubber_floor", furnish=lockers)
    D.room((94.7, 50.6, 103, 56.6), "office", "Sports Medicine", 155, door="w.5", floor="vct_grey", ceil_h=2.75, furnish=training, light=dict(step=2.8, k=5.0))
    D.room((94.7, 56.6, 103, 61.2), "restroom", "All-Gender Restroom", 157, door="w.5")
    D.room((94.7, 61.2, 103, 68), "storage", "Equipment Room", 159, door="w.35", w=1.2, furnish=equipment)
    # Solomon Court with the rooms in the red block
    hall = D.room(hall_shape(), "gym", "Solomon Court", group="court", shaft=True, section="court", floor="wood_floor_maple", wall="int_tile_cream", base="", light=False, loot=0.3, furnish=solomon, opts=dict(no_ducts=True))
    vest = D.room((67.35, 62.6, 70.05, 68), "vestibule", "South Entrance", floor="rubber_floor", wall=RED, ceil=WHITE, ceil_h=2.7, group="south", opts=dict(entry=True))
    cast = D.room((BLOCK_X[0], 62.6, 67.35, 68), "office", "Broadcast Room", 161, door="e.7", ceil_h=2.7, floor="vct_grey")
    refs = D.room((70.05, 62.6, BLOCK_X[1], 68), "locker", "Officials' Room", 163, door="w.7", ceil_h=2.7)
    fl.door(hall, vest, D.pt((CX, 62.6)), w=2.0, leaf="door_metal")
    # the pool
    pool = D.room((-1, ZF, 40.7, 68), "gym", "Barletta Pool", group="pool", shaft=True, section="pool", floor=DECK_TILE, wall=BLOCK, base="", light=False, loot=0.35, top_y=3.56, furnish=deck, opts=dict(no_ducts=True))
    basin(D)
    # ways between them
    con = fl.at(50.0, 28.0)
    fl.door(pool, fl.at(7.5, 38.5), D.pt((7.6, ZF)), w=2.0, leaf="door_glass_double")
    fl.door(pool, fl.at(28.5, 38.0), D.pt((28.5, ZF)), w=1.2, leaf="door_glass")
    fl.door(pool, team, D.pt((12.6, ZF)), leaf="door_metal")
    fl.door(pool, guard, D.pt((3.2, ZF)), w=3.6, h=(1.05, 2.35), style="window")
    for z in (43.2, 57.2):
        fl.door(pool, fl.at(41.5, z), D.pt((40.7, z)), w=1.2 if z > 50 else 2.0, leaf="door_metal")
    for x0, x1 in PORTALS:
        fl.door(hall, con, D.pt(((x0 + x1) / 2, HZ0)), w=2.0, leaf="door_glass_double")
    fl.door(hall, con, D.pt((47.2, HZ0)), w=1.2, leaf="door_metal")
    fl.door(hall, fl.at(44.0, 35.6), D.pt((HX0, 35.6)), w=2.0, leaf="door_metal")
    fl.door(hall, fl.at(44.0, 57.3), D.pt((HX0, 57.3)), w=1.2, leaf="door_metal")
    fl.door(hall, fl.at(93.5, 36.0), D.pt((HX1, 37.6)), w=2.0, leaf="door_metal")
    fl.door(hall, fl.at(93.5, 60.0), D.pt((HX1, 59.4)), w=2.0, leaf="door_metal")
    D.entries(depth=0)
    red, dark = patchwork(rect(45.4, 24, 97.4, 34.4))
    fl.inlays[:0] = [(red, "int_floor_red"), (dark, "int_floor_grey")]
    red, dark = patchwork(rect(-1, 24, 9.0, ZF))
    fl.inlays[:0] = [(red, "int_floor_red"), (dark, "int_floor_grey")]
    deck_floor(fl)
    court_floor(fl)
    D.set((-1, 24, 9.0, ZF), natatorium_lobby)
    D.set((45.6, 24, 89.3, HZ0), concourse)
    D.set((89.4, 26, 93, 34.2), east_lobby)


def changing(D, x0, x1, name, num, accent):
    """Locker room with showers and toilets of its own; the showers lead to the pool."""
    fl = D.fl
    main = D.room((x0, 29.7, x1, 35.6), "locker", name, num, door="n.3", w=1.2, ceil_h=2.6, accent=(accent, "long"), furnish=lockers, light=dict(step=2.6, k=4.8))
    m = x0 + (x1 - x0) * 0.55
    sh = D.room((x0, 35.6, m, ZF), "bath", "Showers", ceil_h=2.5, wall="int_tile_slate", furnish=showers, opts=dict(one_door=True))
    wc = D.room((m, 35.6, x1, ZF), "restroom", name.replace("Locker Room", "Restroom"), ceil_h=2.5, opts=dict(one_door=True))
    fl.door(sh, main, D.pt((x0 + 1.2, 35.6)), style="open", w=1.2)
    fl.door(wc, main, D.pt((x1 - 1.4, 35.6)), leaf="door_wood")
    fl.requests.append((sh, None, D.pt(((x0 + m) / 2, ZF)), 1.1, None, "door_metal", "door"))
    return main


# ---------------------------------------------------------------- the pool

def basin(D):
    """Sunken floor of the diving well and the course, each with a recess for steps in the north deck."""
    kw = dict(group="pool", section="pool", shaft=True, base="", light=False, furnish=False, loot=0.12, top_y=3.56)
    well = rect(WELL[0], P0, WELL[1], P1).union(rect(11.9, P0 - 1.3, 13.5, P0 + 0.1))
    course = rect(COURSE[0], P0, COURSE[1], P1).union(rect(35.6, P0 - 1.3, 37.2, P0 + 0.1))
    D.room(well, "gym", "Diving Well", floor="int_tile_slate", opts=dict(drop=1.25, tag="water", side="int_tile_slate", quiet=True, no_ducts=True), **kw)
    D.room(course, "gym", "Barletta Pool", floor="tile_white", opts=dict(drop=1.25, tag="water", side="tile_white", quiet=True, no_ducts=True), **kw)


def deck_floor(fl):
    """Coping, depths and lane marks."""
    ws = [rect(WELL[0], P0, WELL[1], P1).union(rect(11.9, P0 - 1.3, 13.5, P0)), rect(COURSE[0], P0, COURSE[1], P1).union(rect(35.6, P0 - 1.3, 37.2, P0))]
    water = shapely.union_all(ws)
    coping = water.buffer(0.34, join_style="mitre").difference(water)
    mid = rect(WELL[1], P0, COURSE[0], P1)
    fl.inlays.append((coping.difference(mid), "int_tile_cream"))
    fl.inlays.append((mid, "plastic_white"))
    fl.inlays.append((shapely.union_all([rect(WELL[1] + 0.12, P0 + LANE * (i + 0.5) - 0.3, WELL[1] + 0.3, P0 + LANE * (i + 0.5) + 0.3) for i in range(6)]), "plastic_red"))
    t = []
    for x, s in ((5.2, "12 FT"), (9.6, "12 FT"), (17.0, "7 FT"), (24.6, "5 FT"), (33.4, "4 FT")):
        t += [on_floor(s, (x, P0 - 0.17), (1, 0), 0.16), on_floor(s, (x, P1 + 0.17), (-1, 0), 0.16)]
    fl.inlays.append((shapely.union_all(t), "plastic_black"))
    fl.inlays.append((shapely.union_all([on_floor("NO DIVING", (x, P1 + 0.62), (-1, 0), 0.2) for x in (24.0, 32.0)] + [on_floor("NO DIVING", (x, P0 - 0.62), (1, 0), 0.2) for x in (24.0, 31.0)]), "int_tile_cream"))
    marks = []
    for i in range(6):                                                         # black line in the middle of every lane, with a T at both ends
        z = P0 + LANE * (i + 0.5)
        marks += [rect(COURSE[0] + 1.6, z - 0.13, COURSE[1] - 1.6, z + 0.13), rect(COURSE[0] + 1.5, z - 0.5, COURSE[0] + 1.76, z + 0.5), rect(COURSE[1] - 1.76, z - 0.5, COURSE[1] - 1.5, z + 0.5)]
    fl.inlays.append((shapely.union_all(marks), "int_tile_black"))


def deck(R):
    """Everything that stands on the deck."""
    B, k, m, y = R.B, R.key, R.mesh, R.y
    C = B.col
    for g in (rect(WELL[0], P0, WELL[1], P1), rect(COURSE[0], P0, COURSE[1], P1)):
        R.reserve(np.array(g.centroid.coords[0]), g.bounds[2] - g.bounds[0] + 0.3, P1 - P0 + 0.3, 0, 0.3)
    wall_band(R, GLAZED, 0.0, 2.2, "int_tile_cream", t=0.02, d=0.045, cap_h=0.07)
    joints(R, 0.0, 2.2, 0.029)
    # starting blocks: on the bulkhead and at the end of the deck, tops of red
    for i in range(6):
        z = P0 + LANE * (i + 0.5)
        for x, s in ((COURSE[0] - 0.42, 1), (COURSE[1] + 0.42, -1)):
            m.box("plastic_white", x - s * 0.06, z, y, y + 0.5, 0.42, 0.5, 0, "b")
            a, b = (x - s * 0.34, y + 0.56), (x + s * 0.3, y + 0.47)
            m.beam("plastic_red", (a[0], a[1], z), (b[0], b[1], z), 0.56, 0.06)
            for e in (-0.2, 0.2):
                m.tube("chrome", (x + s * 0.1, y + 0.5, z + e), (x + s * 0.2, y + 0.84, z + e), 0.014, 5)
            m.tube("chrome", (x + s * 0.2, y + 0.84, z - 0.21), (x + s * 0.2, y + 0.84, z + 0.21), 0.014, 5)
            letters(m, "plastic_black", str(i + 1) if s < 0 else str(6 - i), (x - s * 0.276, z), (0, s), y + 0.27, 0.24)
            C.box(x, z, y, y + 0.56, 0.64, 0.56, 0, TAG["plastic"])
            R.reserve((x, z), 0.66, 0.6, 0, 0.9)
    # springboards over the diving well, with a way round behind them
    for z in (49.4, 56.4):
        R.solid_box("int_concrete_white", np.array([2.78, z]), 0, 0.62, 1.4, 0.7, 0, mark=False)
        for x in (2.3, 3.3):
            for e in (-0.27, 0.27):
                m.tube("chrome", (x, y + 0.62, z + e), (x, y + 0.92, z + e), 0.03, 7)
            m.tube("chrome", (x, y + 0.92, z - 0.33), (x, y + 0.92, z + 0.33), 0.045, 9, True)
        m.box("bld_frame_silver", 4.05, z, y + 0.97, y + 1.02, 4.2, 0.5, 0)
        C.box(4.05, z, y + 0.93, y + 1.02, 4.2, 0.5, 0, TAG["metal"])
        for e in (-0.36, 0.36):
            m.tube("chrome", (1.72, y, z + e), (1.72, y + 1.85, z + e), 0.02, 6)
            m.tube("chrome", (1.72, y + 1.85, z + e), (3.1, y + 1.85, z + e), 0.02, 6)
            m.tube("chrome", (3.1, y + 1.85, z + e), (3.1, y + 0.62, z + e), 0.02, 6)
            C.box(2.41, z + e, y + 0.62, y + 1.86, 1.4, 0.05, 0, TAG["metal"])
        for i in range(3):                                                    # steps at the back
            R.solid_box("int_concrete_white", np.array([1.96 - i * 0.24, z]), 0, 0.75 - i * 0.25, 0.24, 0.62, 0, mark=False)
        R.reserve((2.5, z), 2.4, 0.9, 0, 1.9)
    # trampoline for dry practice
    p = np.array([2.6, 63.4])
    if R.put_box(p, 3.6, 2.2, 0, 1.0):
        for sx in (-1.6, 1.6):
            for sz in (-0.9, 0.9):
                m.tube("metal_grey", (p[0] + sx, y, p[1] + sz), (p[0] + sx, y + 0.9, p[1] + sz), 0.03, 6)
        ring_ = rect(p[0] - 1.8, p[1] - 1.1, p[0] + 1.8, p[1] + 1.1).difference(rect(p[0] - 1.45, p[1] - 0.75, p[0] + 1.45, p[1] + 0.75))
        K.prism(B, k, ring_, y + 0.88, y + 0.96, "int_fabric_blue", "int_fabric_blue", "int_fabric_blue", collide=False)
        bed = rect(p[0] - 1.45, p[1] - 0.75, p[0] + 1.45, p[1] + 0.75)
        m.flat("plastic_black", bed, y + 0.92, True)
        m.flat("plastic_black", bed, y + 0.9, False)
        C.box(p[0], p[1], y + 0.8, y + 0.95, 3.6, 2.2, 0, TAG["fabric"])
        for sx in (-1.6, 1.6):
            C.box(p[0] + sx, p[1], y, y + 0.8, 0.08, 1.9, 0, TAG["metal"])
    # benches of the teams, chairs of the life guards, boards for training
    for x in (9.6, 14.6, 19.6, 24.6, 29.6, 34.6):
        for e in (-1.05, 1.05):
            seat_plank(R, (x + e, 65.15), 1.9, 0, "metal_brushed", "metal_grey")
    for z in (47.4, 51.0, 54.8, 58.2):
        seat_plank(R, (40.2, z), 2.6, math.pi / 2, "wood_dark", "metal_grey")
    guard_chair(R, (26.4, 61.3), math.pi)
    guard_chair(R, (9.0, 61.3), math.pi)
    for z in (62.3, 64.3):
        deck_rack(R, (40.31, z))
    q = np.array([37.6, 63.6])
    if R.put_box(q, 1.6, 0.9, 0, 1.0):                                         # cart with kick boards
        R.solid_box("metal_white", q, 0.12, 0.2, 1.6, 0.9, 0, skip="", mark=False)
        for i in range(12):
            m.box(("plastic_blue", "plastic_red", "int_metal_yellow")[i % 3], q[0] - 0.7 + i * 0.127, q[1], y + 0.2, y + 0.92, 0.1, 0.7, 0, "b")
        C.box(q[0], q[1], y, y + 0.92, 1.6, 0.9, 0, TAG["plastic"])
    # wheels that hold the lane ropes
    q = np.array([33.0, 64.0])
    if R.put_box(q, 1.5, 1.6, 0, 1.5):
        a, b = (q[0] - 0.6, y + 0.8, q[1]), (q[0] + 0.6, y + 0.8, q[1])
        for i in range(7):
            u = q[0] - 0.55 + i * 0.16
            m.tube(("plastic_red", "plastic_white")[i % 2], (u, y + 0.8, q[1]), (u + 0.155, y + 0.8, q[1]), 0.5, 14, True)
        for e in (-0.7, 0.7):
            m.tube("metal_grey", (q[0] + e, y, q[1] - 0.6), (q[0] + e, y + 0.8, q[1]), 0.03, 6)
            m.tube("metal_grey", (q[0] + e, y, q[1] + 0.6), (q[0] + e, y + 0.8, q[1]), 0.03, 6)
        m.tube("metal_grey", (a[0] - 0.12, a[1], a[2]), (b[0] + 0.12, b[1], b[2]), 0.03, 6)
        C.box(q[0], q[1], y, y + 1.3, 1.4, 1.1, 0, TAG["plastic"])
    # stair from the deck up to the front of the gallery, against the outer wall
    R.reserve((1.3, 43.5), 1.7, 4.9, 0, 3.0)
    cloth_table(R, (38.95, 60.9), -math.pi / 2, 1.83, "TIMING", "plastic_red")
    for d in (-0.45, 0.45):
        R.put("chair_shell_white", (39.7, 60.9 + d), -math.pi / 2, pad=-0.05)
    R.on_wall("extinguisher", n=2)
    R.on_wall("trash_bin", n=2, near=np.array([28.5, ZF]))
    R.on_wall("water_fountain", n=1, near=np.array([20.0, ZF]))
    for x, z in ((17.0, 43.0), (24.0, 43.4), (32.0, 42.8), (20.6, 62.6), (31.2, 61.8)):
        B.drop(x, z, y, 0, R.rnd.uniform(-3, 3), k)


def deck_rack(R, p):
    """Steel shelves at the end wall of the pool: pull buoys below, folded towels above."""
    m, y, rnd = R.mesh, R.y, R.rnd
    if not R.put_box(p, 0.46, 1.5, 0, 1.6):
        return
    for dx in (-0.2, 0.2):
        for dz in (-0.72, 0.72):
            m.box("metal_grey", p[0] + dx, p[1] + dz, y, y + 1.6, 0.04, 0.04, 0, "b")
    for h in (0.16, 0.6, 1.04, 1.48):
        m.box("metal_brushed", p[0], p[1], y + h, y + h + 0.03, 0.42, 1.46, 0, "")
    for h, c in ((0.19, ("plastic_blue", "plastic_red")), (0.63, ("int_metal_yellow", "plastic_blue"))):
        for i in range(6):
            z = p[1] - 0.56 + i * 0.224
            m.tube(c[i % 2], (p[0] - 0.14, y + h + 0.09, z), (p[0] + 0.12, y + h + 0.09, z), 0.09, 10, True)
    for i in range(4):
        z, h = p[1] - 0.52 + i * 0.35, rnd.choice((0.12, 0.2, 0.28))
        m.box(("int_fabric_white", "fabric_red")[i == 2], p[0], z, y + 1.07, y + 1.07 + h, 0.32, 0.27, rnd.uniform(-0.05, 0.05), "b")
    R.B.col.box(p[0], p[1], y, y + 1.6, 0.46, 1.5, 0, TAG["metal"])


def guard_chair(R, p, yaw):
    """High chair of a life guard; it looks along yaw."""
    p, m, y = np.asarray(p, float), R.mesh, R.y
    if not R.put_box(p, 0.8, 1.1, yaw, 2.6):
        return
    r, f = right(yaw), fwd(yaw)
    for a in (-0.34, 0.34):
        for b, c in ((0.45, 0.2), (-0.45, -0.2)):
            u, v = p + r * a + f * b, p + r * a + f * c
            m.beam("metal_white", (u[0], y, u[1]), (v[0], y + 1.75, v[1]), 0.05, 0.05)
    for i in range(4):
        h = 0.35 + i * 0.36
        u = p - f * (0.45 - 0.25 * h / 1.75)
        m.beam("metal_white", (*(u - r * 0.34)[:1], y + h, *(u - r * 0.34)[1:]), (*(u + r * 0.34)[:1], y + h, *(u + r * 0.34)[1:]), 0.05, 0.03)
    m.box("plastic_red", p[0], p[1], y + 1.75, y + 1.82, 0.74, 0.6, yaw)
    q = p - f * 0.27
    m.box("plastic_red", q[0], q[1], y + 1.82, y + 2.5, 0.7, 0.05, yaw)
    R.B.col.box(p[0], p[1], y, y + 1.82, 0.74, 0.8, yaw, TAG["metal"])


def terrace(B, k, o, u, v, y0, rows, depth, rise, segs, first=0, last=0.0, top="bld_arena_step", front="bld_arena_grey", side="bld_arena_grey", edge="bld_arena_dark", ends="lr", nose=0.045):
    """Stepped stand: o plan point at the front, u along the rows, v towards the back. Rows first..rows-1; the last tread is `last` deeper,
    or there is none if it ends at a floor of the same height."""
    m, C = B.mesh(k), B.col
    o, u, v = (np.asarray(x, float) for x in (o, u, v))
    P = lambda a, b, y: (o[0] + u[0] * a + v[0] * b, y, o[1] + u[1] * a + v[1] * b)
    U3, V3 = np.array([u[0], 0, u[1]]), np.array([v[0], 0, v[1]])
    yaw = math.atan2(u[1], u[0])
    for a0, a1 in segs:
        for i in range(first, rows):
            b0, b1 = i * depth, (i + 1) * depth + (last if i == rows - 1 else 0.0)
            h0, h1 = y0 + i * rise, y0 + (i + 1) * rise
            w = a1 - a0
            m.facing(front, P(a0, b0, h0), P(a1, b0, h0), P(a1, b0, h1 - 0.03), P(a0, b0, h1 - 0.03), -V3, ((0, rise), (w, rise), (w, 0), (0, 0)))
            m.facing(edge, P(a0, b0, h1 - 0.03), P(a1, b0, h1 - 0.03), P(a1, b0, h1), P(a0, b0, h1), -V3, ((0, 0.03), (w, 0.03), (w, 0), (0, 0)))
            if b1 - b0 > nose:
                m.facing(edge, P(a0, b0, h1), P(a1, b0, h1), P(a1, b0 + nose, h1), P(a0, b0 + nose, h1), (0, 1, 0), ((0, 0), (w, 0), (w, nose), (0, nose)))
                m.facing(top, P(a0, b0 + nose, h1), P(a1, b0 + nose, h1), P(a1, b1, h1), P(a0, b1, h1), (0, 1, 0), ((0, 0), (w, 0), (w, b1 - b0), (0, b1 - b0)))
            for a, s, e in ((a0, -1, "l"), (a1, 1, "r")):
                if e in ends:
                    m.facing(side, P(a, b0, y0), P(a, b1, y0), P(a, b1, h1), P(a, b0, h1), U3 * s, ((b0, 0), (b1, 0), (b1, y0 - h1), (b0, y0 - h1)))
            d = max(b1 - b0, 0.05)
            c = P((a0 + a1) / 2, b0 + d / 2, 0)
            C.box(c[0], c[2], y0, h1, w, d, yaw, TAG["concrete"])


def aisle(B, k, o, u, v, y0, rows, depth, rise, a0, a1, first=0, deep=0.3, mat="bld_arena_step", edge="road_marking_yellow", rail=0):
    """Half steps between the rows of a stand. Beside every second row stands a hoop to hold on to (rail = -1 or 1, the side), next to the
    seats: the way into the row in front of them stays free."""
    m, C = B.mesh(k), B.col
    o, u, v = (np.asarray(x, float) for x in (o, u, v))
    P = lambda a, b, y: (o[0] + u[0] * a + v[0] * b, y, o[1] + u[1] * a + v[1] * b)
    U3, V3 = np.array([u[0], 0, u[1]]), np.array([v[0], 0, v[1]])
    yaw, w, n = math.atan2(u[1], u[0]), a1 - a0, 0.05
    for i in range(first, rows):
        b1, h0 = i * depth, y0 + i * rise
        b0, h1 = b1 - deep, h0 + rise / 2
        m.facing(mat, P(a0, b0, h0), P(a1, b0, h0), P(a1, b0, h1), P(a0, b0, h1), -V3, ((0, rise / 2), (w, rise / 2), (w, 0), (0, 0)))
        m.facing(edge, P(a0, b0, h1), P(a1, b0, h1), P(a1, b0 + n, h1), P(a0, b0 + n, h1), (0, 1, 0), ((0, 0), (w, 0), (w, n), (0, n)))
        m.facing(mat, P(a0, b0 + n, h1), P(a1, b0 + n, h1), P(a1, b1, h1), P(a0, b1, h1), (0, 1, 0), ((0, 0), (w, 0), (w, deep), (0, deep)))
        for a, s in ((a0, -1), (a1, 1)):
            m.facing(mat, P(a, b0, h0), P(a, b1, h0), P(a, b1, h1), P(a, b0, h1), U3 * s, ((0, rise / 2), (deep, rise / 2), (deep, 0), (0, 0)))
        c = P((a0 + a1) / 2, (b0 + b1) / 2, 0)
        C.box(c[0], c[2], h0, h1, w, deep, yaw, TAG["concrete"])
        if rail and i % 2 == 1:
            a = a0 + 0.04 if rail < 0 else a1 - 0.04
            p, q, c = P(a, b1 - 0.4, h0), P(a, b1 - 0.03, h1), P(a, b1 - 0.215, 0)
            for t in (p, q):
                m.tube("metal_black", t, (t[0], h1 + 0.86, t[2]), 0.02, 6)
            m.tube("metal_black", (p[0], h1 + 0.86, p[2]), (q[0], h1 + 0.86, q[2]), 0.02, 6, True)
            C.box(c[0], c[2], h0, h1 + 0.86, 0.04, 0.1, yaw, TAG["metal"])       # shorter than the hoop: people pass it on both sides


def pool_hall(B):
    """Building parts of the pool: upper walls, gallery, water, ropes, flags, roof beams, lamps and boards."""
    k = "pool"
    m, C = B.mesh(k), B.col
    y, y2 = B.floors[1].y, B.floors[2].y
    void = next(s for s in B.floors[2].spaces if s.void and s.section == "pool")
    top = void.top
    for e in (e for ring in B.floors[2].edges[id(void)] for e in ring):          # walls between the rooms below and the upper storey
        if e["kind"] in ("wall", "outer"):
            m.vrect(BLOCK, e["p"], e["q"], 3.56, y2)
            if e["kind"] == "wall":
                C.wall(e["p"] - e["n"] * 0.07, e["q"] - e["n"] * 0.07, 3.5, y2, 0.14, TAG["concrete"])
    X0, X1 = 0.38, 40.63
    # gallery: front plate, five rows with benches of planks, stepped aisles
    g0, rise, depth = 3.8, (y2 - 3.8) / 6, 0.85
    front = rect(X0, ZF - 0.02, X1, ZD)
    K.prism(B, k, front, g0 - 0.25, g0, "int_concrete_white", "bld_arena_step", "int_concrete_white")
    C.flat(front, g0 - 0.25, TAG["concrete"])
    o, u, v = (0.0, ZF), (1, 0), (0, -1)
    terrace(B, k, o, u, v, g0, 6, depth, rise, [(X0, X1)], ends="", top="concrete_smooth", front="int_concrete_white", last=-depth)
    aisles = ((7.4, 8.5), (19.9, 21.0), (32.4, 33.5))
    for a0, a1 in aisles:
        aisle(B, k, o, u, v, g0, 6, depth, rise, a0, a1, mat="int_concrete_white", rail=1)
    x = X0 + 0.25
    for a0, a1 in (*aisles, (X1 - 0.25, 0)):
        n = max(1, round((a0 - 0.15 - x) / 3.0))
        L = (a0 - 0.15 - x) / n
        for r in range(5):
            h, z = g0 + (r + 1) * rise, ZF - (r + 1) * depth + 0.2
            for i in range(n):
                c = x + L * (i + 0.5)
                for d in (-0.085, 0.085):
                    m.box("wood_oak", c, z + d, h + 0.36, h + 0.4, L - 0.06, 0.15, 0)
                for e in (-0.38, 0.38):
                    m.box("metal_black", c + L * e, z, h, h + 0.36, 0.05, 0.3, 0, "tb")
            C.box(x + (a0 - 0.15 - x) / 2, z, h, h + 0.38, a0 - 0.15 - x, 0.32, 0, TAG["wood"])
        x = a1 + 0.15
    gap = 2.15                                                               # the stair from the deck arrives here
    m.box("int_concrete_white", (gap + X1) / 2, ZD - 0.07, g0, g0 + 0.45, X1 - gap, 0.14, 0, "b")
    C.box((gap + X1) / 2, ZD - 0.07, g0, g0 + 1.07, X1 - gap, 0.1, 0, TAG["metal"])
    for h in (0.62, 0.78, 0.94):
        m.tube("metal_black", (gap, g0 + h, ZD - 0.07), (X1, g0 + h, ZD - 0.07), 0.013, 5)
    m.tube("metal_black", (gap, g0 + 1.07, ZD - 0.07), (X1, g0 + 1.07, ZD - 0.07), 0.024, 7, True)
    for x in np.linspace(gap + 0.05, X1 - 0.1, 25):
        m.tube("metal_black", (x, g0 + 0.45, ZD - 0.07), (x, g0 + 1.07, ZD - 0.07), 0.018, 5)
    K.flight(B, k, (1.33, ZD + 4.5), (1.33, ZD), 1.5, y, g0, tread="concrete_smooth", side="int_concrete_white", rails="r", style="rails", closed=True, lip=0.05, nose=0.03, edge="road_marking_yellow")
    for r in range(0, 5, 2):
        for x in (3.0, 14.0, 26.5, 37.0):
            B.drop(x, ZF - (r + 1) * depth + 0.62, g0 + (r + 1) * rise, 0, x, k)
    # steps into the water, rails beside them
    for x0 in (11.9, 35.6):
        K.steps(B, k, (x0, P0 - 1.3), (x0 + 1.6, P0 - 1.3), (0, 1), y, 5, 0.25, 0.325, "tile_white", edge="int_tile_slate")
        for x in (x0 + 0.05, x0 + 1.55):
            m.tube("chrome", (x, y, P0 - 1.5), (x, y + 0.86, P0 - 1.4), 0.021, 7)
            m.tube("chrome", (x, y + 0.86, P0 - 1.4), (x, y - 0.12, P0 + 0.12), 0.021, 7)
            m.tube("chrome", (x, y - 0.12, P0 + 0.12), (x, y - 1.2, P0 + 0.12), 0.021, 7)
    # the water, darker over the marks of the lanes
    yw = y - 0.12
    marks = []
    for i in range(6):
        z = P0 + LANE * (i + 0.5)
        marks += [rect(COURSE[0] + 1.6, z - 0.14, COURSE[1] - 1.6, z + 0.14), rect(COURSE[0] + 1.45, z - 0.5, COURSE[0] + 1.75, z + 0.5), rect(COURSE[1] - 1.75, z - 0.5, COURSE[1] - 1.45, z + 0.5)]
    marks = shapely.union_all(marks)
    for g in (rect(WELL[0], P0, WELL[1], P1).union(rect(11.9, P0 - 1.0, 13.5, P0)), rect(COURSE[0], P0, COURSE[1], P1).union(rect(35.6, P0 - 1.0, 37.2, P0))):
        m.flat("int_water_pool", g.difference(marks), yw)
        m.flat(MARK, shapely.intersection(g, marks), yw)
    # lane ropes, flags
    for i in range(1, 6):
        z = P0 + LANE * i
        n = 26
        for j in range(n):
            a, b = COURSE[0] + (COURSE[1] - COURSE[0]) * j / n, COURSE[0] + (COURSE[1] - COURSE[0]) * (j + 1) / n
            m.tube("plastic_red" if j % 2 == 0 or j in (1, n - 1) else "plastic_white", (a, yw + 0.01, z), (b, yw + 0.01, z), 0.058, 6)
    for x in (COURSE[0] + 4.57, COURSE[1] - 4.57):
        za, zb, h = P0 - 0.7, P1 + 0.7, y + 2.05
        for z in (za, zb):
            m.tube("chrome", (x, y, z), (x, h + 0.05, z), 0.025, 7, True)
            C.box(x, z, y, h, 0.06, 0.06, 0, TAG["metal"])
        sag = lambda z: h - 0.12 * (1 - ((z - (za + zb) / 2) / ((zb - za) / 2)) ** 2)
        n = 48
        for i in range(n):
            a, b = za + (zb - za) * i / n, za + (zb - za) * (i + 1) / n
            c, mat = (a + b) / 2, ("plastic_black", "plastic_white")[i % 2]
            tri = [(x, sag(a), a), (x, sag(b), b), (x, sag(c) - 0.42, c)]
            for s in (1, -1):
                nn = np.tile((s, 0.0, 0), (3, 1))
                m.tris(mat, tri, nn, [(0, 0), (0.3, 0), (0.15, 0.4)], m._wind(np.array(tri), nn, np.array([(0, 1, 2)])))
    # concrete beams across the lanes with pairs of slanting lamps between them
    zs = lambda x: float(np.interp(x, (0.4, 101.9), (65.7, 67.1)))
    n = 30
    xs = [X0 + (X1 - X0) * (i + 0.5) / n for i in range(n)]
    for x in xs:
        m.box("int_concrete_white", x, (ZG + zs(x)) / 2, top - 0.72, top, 0.17, zs(x) - ZG - 0.01, 0, "tfk")
    m.box("int_concrete_white", (X0 + X1) / 2, ZG, top - 0.8, top, X1 - X0, 0.24, 0, "tlr")
    C.wall(np.array([X0, ZG]), np.array([X1, ZG]), y2 + 3.0, top, 0.14, TAG["concrete"])
    for x in np.arange(5.0, 39.0, 5.37):
        x = min(xs, key=lambda q: abs(q - x)) + (X1 - X0) / n / 2
        for z0 in (43.2, 49.0, 54.8, 60.6):
            for s in (-1, 1):
                a, b = np.array([x + s * 0.06, top - 0.62]), np.array([x + s * 0.42, top - 0.36])
                nn = np.array([(b - a)[1] * s, -(b - a)[0] * s, 0.0])
                nn = nn / np.linalg.norm(nn)
                q = [(a[0], a[1], z0 - 2.3), (a[0], a[1], z0 + 2.3), (b[0], b[1], z0 + 2.3), (b[0], b[1], z0 - 2.3)]
                m.facing("light_panel", *q, nn, ((0, 0), (4.6, 0), (4.6, 0.45), (0, 0.45)))
                m.facing("metal_white", *[(p[0] - nn[0] * 0.02, p[1] - nn[1] * 0.02, p[2]) for p in q], -nn, ((0, 0), (4.6, 0), (4.6, 0.45), (0, 0.45)))
            B.light(x, top - 0.7, z0, k, 30.0, 16.0, (0.97, 1.0, 0.98), (0.8, 4.4))
    for x in (8.0, 20.5, 33.0):
        B.light(x, 8.6, 37.6, k, 12.0, 9.0, None, (0.4, 1.2))
        m.box("metal_white", x, 37.6, 8.62, 8.72, 0.2, 1.4, 0, "b")
        m.box("light_panel", x, 37.6, 8.6, 8.62, 0.16, 1.36, 0, "t")
        for d in (-0.5, 0.5):
            m.tube("metal_grey", (x, 8.72, 37.6 + d), (x, top, 37.6 + d), 0.008, 3)
    # piers along the outer wall
    for x in (6.85, 11.69, 16.52, 21.36, 26.19, 31.02, 35.85):
        z = zs(x)
        m.box("int_concrete_white", x, z - 0.13, y, top, 0.42, 0.26, 0, "tb")
        C.box(x, z - 0.13, y, top, 0.42, 0.26, 0, TAG["concrete"])
    # end wall: records, clock, scoreboard, banner
    xe = X1 - 0.004
    board(B, k, (xe, 47.6), (-1, 0), 3.95, 5.6, 2.85)
    red_board(B, k, (xe, 54.6), (-1, 0), 3.95, 6.4, 2.85)
    m.box("int_fabric_white", xe - 0.018, 54.6, 3.27, 3.87, 0.024, 7.1, 0)              # painted banner of the fans, as in the photo
    for s, z, h in (("WELCOME", 52.6, 0.34), ("TO THE", 54.55, 0.2), ("DOGHOUSE", 56.6, 0.34)):
        letters(m, "plastic_red", s, (xe - 0.038, z), (0, 1), 3.57, h, 0.05, 0.004)
    K.clock(B, k, (xe, 60.9), (-1, 0), 5.6, 0.42)
    title(m, (xe, 43.0), (-1, 0), 6.7, ("AMERICA", "EAST", "CONFERENCE", "CHAMPIONS"))   # the one of the photo
    title(m, (xe, 63.4), (-1, 0), 6.7, ("SWIMMING", "AND DIVING", "CHAMPIONS"), "2001", True)
    m.t[DECK_TILE] = [(a, b, uv * 2, c) for a, b, uv, c in m.t[DECK_TILE]]      # the pattern at half its size: tiles of 10 x 5 cm
    # far wall above the diving well
    letters(m, "plastic_red", "NORTHEASTERN", (X0 + 0.012, 53.0), (0, -1), 7.6, 1.1, 0.06)
    for z, s in ((44.6, "2002"), (61.4, "2003")):
        title(m, (X0 + 0.01, z), (1, 0), 8.65, ("CONFERENCE", "CHAMPIONS"), s, True)


def board(B, k, c, n, y, w, h):
    """Black scoreboard of the pool: six lanes with times. c: middle of the wall behind it, n: into the hall."""
    m, c, n = B.mesh(k), np.asarray(c, float), np.asarray(n, float)
    r = np.array([n[1], -n[0]])
    th = math.atan2(r[1], r[0])
    q = c + n * 0.09
    m.box("plastic_black", q[0], q[1], y, y + h, w, 0.18, th)
    f = c + n * 0.189
    letters(m, "plastic_white", "LANE", f - r * (w / 2 - 0.55), r, y + h - 0.24, 0.15, 0.05)
    letters(m, "plastic_white", "PLACE", f - r * (w / 2 - 1.7), r, y + h - 0.24, 0.15, 0.05)
    letters(m, "plastic_white", "TIME", f + r * (w / 2 - 1.5), r, y + h - 0.24, 0.15, 0.05)
    for i, (p, t) in enumerate(((4, "1:52.07"), (2, "1:50.31"), (1, "1:49.64"), (3, "1:51.18"), (5, "1:53.92"), (6, "1:55.40"))):
        yy = y + h - 0.62 - i * 0.38
        letters(m, "led_red", str(i + 1), f - r * (w / 2 - 0.55), r, yy, 0.25, 0.0, 0.004)
        letters(m, "led_red", str(p), f - r * (w / 2 - 1.7), r, yy, 0.25, 0.0, 0.004)
        letters(m, "led_red", t, f + r * (w / 2 - 1.5), r, yy, 0.25, 0.04, 0.004)


def red_board(B, k, c, n, y, w, h):
    """Red board with the records of team and pool: white letters in two columns."""
    m, c, n = B.mesh(k), np.asarray(c, float), np.asarray(n, float)
    r = np.array([n[1], -n[0]])
    th = math.atan2(r[1], r[0])
    q = c + n * 0.05
    m.box("drywall_red", q[0], q[1], y, y + h, w, 0.1, th)
    f = c + n * 0.112
    letters(m, "plastic_white", "NORTHEASTERN", f, r, y + h - 0.36, 0.4, 0.05)
    letters(m, "plastic_white", "SWIMMING AND DIVING RECORDS", f, r, y + h - 0.76, 0.18, 0.05, 0.004)
    events = ("50 FREE", "100 FREE", "200 FREE", "100 BACK", "100 BREAST", "100 FLY")
    for s, title, times in ((-1, "TEAM", ("22.9", "49.8", "1:48.1", "53.6", "1:01.4", "53.4")), (1, "POOL", ("22.4", "48.9", "1:46.2", "52.6", "1:00.8", "52.3"))):
        a, e = f + r * s * w / 4, w / 4 - 0.28
        m.box("plastic_white", *(a - n * 0.006), y + h - 1.2, y + h - 1.18, 2 * e, 0.012, th)
        letters(m, "plastic_white", title, a, r, y + h - 1.07, 0.15, 0.05, 0.004)
        for i, (x, v) in enumerate(zip(events, times)):
            for word, side in ((x, -1), (v, 1)):
                letters(m, "plastic_white", word, a + r * side * (e - lettering(word, 0.15, 0.05)[1] / 2), r, y + h - 1.37 - i * 0.255, 0.15, 0.05, 0.004)


# ---------------------------------------------------------------- Solomon Court

def court_floor(fl):
    """Black keys, red lines, white volleyball lines, a black apron with the name behind both baselines."""
    c, L, W = np.array([CX, CZ]), CL, CW
    field = rect(CX - L / 2, CZ - W / 2, CX + L / 2, CZ + W / 2)
    apron = rect(CX - L / 2 - 2.0, CZ - W / 2 - 1.15, CX + L / 2 + 2.0, CZ + W / 2 + 1.15).difference(field)
    fl.inlays.append((apron, BLACK))
    fl.inlays.append((shapely.union_all([on_floor("NORTHEASTERN", (CX - L / 2 - 1.0, CZ), (0, -1), 1.05, 0.12), on_floor("NORTHEASTERN", (CX + L / 2 + 1.0, CZ), (0, 1), 1.05, 0.12)]), "plastic_white"))
    keys = [rect(CX - L / 2, CZ - 2.45, CX - L / 2 + 5.8, CZ + 2.45), rect(CX + L / 2 - 5.8, CZ - 2.45, CX + L / 2, CZ + 2.45)]
    fl.inlays.append((shapely.union_all(keys), BLACK))
    v = rect(CX - 9.0, CZ - 4.5, CX + 9.0, CZ + 4.5)                            # volleyball
    white = [ink(v.exterior, 0.05)] + [ink(LineString([(CX + s, CZ - 4.5), (CX + s, CZ + 4.5)]), 0.05) for s in (-3.0, 3.0)]
    fl.inlays.append((shapely.union_all(white), "plastic_white"))
    fl.inlays.append((K.court_lines(c, (1, 0), L, W, 0.06).intersection(field), LINE))
    # rose of the winds in the middle, its point to the north-east is red
    disc = K.disc(CX, CZ, 1.8, 40)
    star = lambda r0, r1, a0: Polygon([(CX + (r1 if i % 2 == 0 else r0) * math.cos(a0 + math.pi * i / 4), CZ + (r1 if i % 2 == 0 else r0) * math.sin(a0 + math.pi * i / 4)) for i in range(8)])
    fl.inlays += [(disc, BLACK), (K.ring(CX, CZ, 1.5, 1.6, 0, 360, 40), "plastic_white"), (star(0.32, 1.1, math.pi / 4), "plastic_grey"), (star(0.32, 1.42, 0.0), "plastic_white")]
    a = -math.pi / 4
    P = lambda r, t: (CX + r * math.cos(t), CZ + r * math.sin(t))
    fl.inlays.append((Polygon([P(0.0, 0), P(0.36, a - 0.7), P(1.46, a), P(0.36, a + 0.7)]), "plastic_red"))


BLACK, LINE = "rubber_black", "plastic_red"


def solomon(R):
    """What stands on the floor of the court."""
    B, k, m, y = R.B, R.key, R.mesh, R.y
    block = lambda e: e["n"][1] < -0.9 and abs((e["p"][1] + e["q"][1]) / 2 - 62.5) < 0.2
    ends = lambda e: abs(e["n"][0]) > 0.9
    wall_band(R, lambda e: RED if ends(e) else None, 0.0, 3.95, "metal_black", d=0.05)
    wall_band(R, lambda e: None if block(e) or ends(e) else "bld_arena_black", 0.0, 4.75, "metal_black", d=0.05)
    for g, h in stands():
        R.take_poly(g, h)
    for x, a in ((CX - CL / 2 - 0.75, math.pi / 2), (CX + CL / 2 + 0.75, -math.pi / 2)):
        R.put("hoop_basketball", (x, CZ), a, check=False)
        f = fwd(a)
        c = np.array([x, CZ]) + f * 0.35
        m.box("plastic_black", c[0], c[1], y + 4.0, y + 4.45, 0.66, 0.16, a)
        for s, rr in ((1, right(a)), (-1, -right(a))):
            letters(m, "led_red", "0:30", c + f * s * 0.086, -rr, y + 4.225, 0.22)
    # scorers in the middle of the south side, teams on both sides of them
    for x, t in ((64.4, "NORTHEASTERN"), (66.3, None), (71.1, None), (73.0, "SOLOMON COURT")):
        cloth_table(R, (x, 56.7), 0.0, 1.86, t)
        for d in (-0.45, 0.45):
            R.put("chair_shell_black", (x + d, 57.38), 0.0, pad=-0.05)
    B.prop("register_top", 66.2, 56.75, 0.0, y + 0.76, k)
    for x0 in (55.6, 75.2):
        for i in range(12):
            R.put("chair_shell_black", (x0 + 0.6 * i, 57.75), 0.0, pad=-0.05)
    for x in (52.2, 85.2):
        R.put("ball_cage", (x, 40.4), 0.0)
    R.put("ball_cage", (51.0, 58.6), 0.4)
    for p in ((87.6, 60.6), (88.9, 60.6)):
        R.put("mats_rolled", p, 0.0)
    for x, a in ((47.0, 58.8), (47.6, 39.4), (90.4, 39.6)):
        R.put("trash_bin", (x, a))
    R.put("barrier_steel", (54.0, 57.9), 0.0)
    R.put("barrier_steel", (83.4, 57.9), 0.0)
    R.on_wall("extinguisher", n=2)


def stands():
    """Plan areas of the stands with their height, so that nothing is laid inside them."""
    z0, z1 = CZ - CW / 2 - 2.28, CZ + CW / 2 + 2.78
    d = ROWS * TREAD
    out = [(rect(52.8, HZ0, PORTALS[0][0], z0), 3), (rect(PORTALS[0][1], HZ0, PORTALS[1][0], z0), 3), (rect(PORTALS[1][1], HZ0, 84.6, z0), 3)]
    out += [(rect(52.8, z1, 67.35, 68), 3), (rect(70.05, z1, 84.6, 68), 3), (rect(45, 41, 51.5, 55.6), 3), (rect(85.96, 41, 93, 55.6), 3)]
    out += [(rect(48.2, 30, 52.8, 32.5), 3), (rect(84.6, 30, 89.4, 32.5), 3), (rect(48.2, 64.4, 52.8, 68), 3), (rect(84.6, 64.4, 89.4, 68), 3)]
    return out


def court_hall(B):
    """Solomon Court above the floor: stands, red block, piers, trusses, lamps, boards, flags."""
    k = "court"
    m, C, rnd = B.mesh(k), B.col, B.rnd
    y, y2 = B.floors[1].y, B.floors[2].y
    top = y2 + B.floors[2].H
    hall = next(s for s in B.floors[1].spaces if s.section == "court")
    void = next(s for s in B.floors[2].spaces if s.void and s.section == "court")
    wz = lambda x: float(np.interp(x, (0.4, 101.9), (65.7, 67.1)))
    zn, zs = CZ - CW / 2 - 2.28, CZ + CW / 2 + 2.78                             # fronts of the long stands
    h7 = y + ROWS * RISE                                                      # promenade
    d7 = ROWS * TREAD
    step = "concrete_smooth"
    seat = "seats_arena_4"
    kw = dict(top=step)
    # north stand in three parts with an aisle in the middle of each, two gates below the promenade
    parts = ((52.8, PORTALS[0][0]), (PORTALS[0][1], PORTALS[1][0]), (PORTALS[1][1], 84.6))
    terrace(B, k, (0, zn), (1, 0), (0, -1), y, ROWS, TREAD, RISE, parts, last=zn - d7 - HZ0 - 0.07, **kw)
    for a, b in parts:
        c = (a + b) / 2
        aisle(B, k, (0, zn), (1, 0), (0, -1), y, ROWS, TREAD, RISE, c - 0.5, c + 0.5, mat=step, rail=1 if c < CX else -1)
        for i in range(ROWS):
            for s in (-3.5, -1.5, 1.5, 3.5):
                B.prop(seat, c + s, zn - (i + 1) * TREAD + 0.22, math.pi, y + (i + 1) * RISE, k)
        for x, s in ((a, 1), (b, -1)):                                        # rails down the sides
            if (x, s) not in ((52.8, 1), (84.6, -1)):
                B.railing(None, (x + s * 0.04, zn - 0.1), (x + s * 0.04, zn - d7), "rails", m, y=y + 0.3, y1=h7)
            else:
                B.railing(None, (x + s * 0.04, zn - 0.1), (x + s * 0.04, zn - d7 - 0.1), "rails", m, y=y + 0.3, y1=h7)
    for a, b in PORTALS:                                                     # bridges over the gates
        g = rect(a, HZ0 + 0.07, b, zn - d7)
        K.slab(B, k, g, h7, 0.32, step, "bld_arena_black", "bld_arena_black", [((a, zn - d7), (b, zn - d7))], "rails")
        c = (a + b) / 2
        letters(m, "plastic_white", "SOLOMON COURT" if a < CX else "NORTHEASTERN", (c, zn - d7 + 0.01), (1, 0), h7 - 0.16, 0.16, 0.05)
    # south stand on both sides of the red block; in front of it the tables of the press
    west, east = (52.8, BLOCK_X[0] - 0.07), (BLOCK_X[1] + 0.07, 84.6)
    for (a, b), (pa, pb), s in ((west, (BLOCK_X[0] - 0.07, 67.35), 1), (east, (70.05, BLOCK_X[1] + 0.07), -1)):
        o, u, v = (0, zs), (1, 0), (0, 1)
        terrace(B, k, o, u, v, y, 4, TREAD, RISE, [(a, b)], ends="l" if s > 0 else "r", **kw)
        terrace(B, k, o, u, v, y, ROWS, TREAD, RISE, [(a, b)], first=4, ends="l" if s > 0 else "r", **kw)
        terrace(B, k, o, u, v, y, 4, TREAD, RISE, [(pa, pb)], last=62.53 - zs - 4 * TREAD, ends="r" if s > 0 else "l", **kw)
        c = (a + b) / 2 - s * 0.15
        aisle(B, k, o, u, v, y, ROWS, TREAD, RISE, c - 0.55, c + 0.55, mat=step, rail=s)
        for i in range(ROWS):
            for q in (-3.6, -1.6, 1.6, 3.6):
                B.prop(seat, c + q, zs + (i + 1) * TREAD - 0.22, 0.0, y + (i + 1) * RISE, k)
        g = polygons(shapely.intersection(rect(a, zs + d7, b, 68), hall.poly))
        g = max(g, key=lambda p: p.area)
        m.flat(step, g, h7)
        C.box((a + b) / 2, (zs + d7 + 67.2) / 2, y, h7, b - a, 67.2 - zs - d7, 0, TAG["concrete"])
        xe = a if s > 0 else b
        q = [(xe, zs + d7), (xe, wz(xe))]
        m.facing("bld_arena_black", (xe, y, q[0][1]), (xe, y, q[1][1]), (xe, h7, q[1][1]), (xe, h7, q[0][1]), (-s, 0, 0), ((0, 0), (2, 0), (2, 3), (0, 3)))
        # tables of the press on three of the four steps, the ones in the way of the gate stay free
        for i in (1, 3):
            n = 2
            for j in range(n):
                x = pa + (pb - pa) * (j + 0.5) / n
                z, yy = zs + (i + 1) * TREAD - (0.32 if i < 3 else 0.6), y + (i + 1) * RISE
                m.box("plastic_black", x, z, yy, yy + 0.74, 2.0, 0.5, 0, "b")
                C.box(x, z, yy, yy + 0.74, 2.0, 0.5, 0, TAG["fabric"])
        B.railing(None, (pb - 0.04 if s > 0 else pa + 0.04, zs + 0.1), (pb - 0.04 if s > 0 else pa + 0.04, zs + 4 * TREAD), "rails", m, y=y + 0.3, y1=y + 4 * RISE)
        B.railing(None, (xe + s * 0.04, zs + 0.1), (xe + s * 0.04, zs + d7), "rails", m, y=y + 0.3, y1=h7)
        # from the promenade up to the platform of the cameras
        xp = BLOCK_X[0] - 0.02 if s > 0 else BLOCK_X[1] + 0.02
        zc = (zs + d7 + wz(xp)) / 2 + 0.02
        w = wz(xp) - zs - d7 - 0.24
        K.flight(B, k, (xp - s * 3.3, zc), (xp, zc), w, h7, y2, tread=step, side="bld_arena_black", rails="l" if s > 0 else "r", style="rails", closed=True, lip=0.05, nose=0.03, edge="road_marking_yellow")
        # and down to the floor at the far ends of both promenades
        x = xe
        for z, w_, r in ((zs + d7 + 0.98, 1.75, "l" if s > 0 else "r"), (HZ0 + 1.12, 1.9, "r" if s > 0 else "l")):
            K.flight(B, k, (x - s * 3.9, z), (x - s * 0.0, z), w_, y, h7, tread=step, side="bld_arena_black", rails=r, style="rails", closed=True, lip=0.05, nose=0.03, edge="road_marking_yellow")
    # stands behind the baskets: benches of orange-red plastic
    for x, s in ((51.5, -1), (85.96, 1)):
        o, u, v = (x, 0), (0, 1), (s, 0)
        wall = HX0 + 0.07 if s < 0 else HX1 - 0.07
        terrace(B, k, o, u, v, y, ROWS, 0.76, 0.40, [(41.0, 55.6)], last=abs(wall - x) - ROWS * 0.76, top="bld_arena_dark", front="bld_arena_black", side="bld_arena_black", edge="metal_brushed")
        for a in (45.1, 50.5):
            aisle(B, k, o, u, v, y, ROWS, 0.76, 0.40, a, a + 1.0, deep=0.27, mat="bld_arena_dark", rail=-1)
        for i in range(ROWS):
            for a, b in ((41.1, 45.0), (46.2, 50.4), (51.6, 55.5)):
                cx, yy = x + s * ((i + 1) * 0.76 - 0.2), y + (i + 1) * 0.40
                m.box("prop_orange_plastic", cx, (a + b) / 2, yy + 0.3, yy + 0.36, 0.3, b - a, 0)
                m.box("prop_orange_plastic", cx + s * 0.13, (a + b) / 2, yy + 0.36, yy + 0.5, 0.04, b - a, 0, "b")
                for t in (0.12, 0.5, 0.88):
                    m.box("metal_black", cx, a + (b - a) * t, yy, yy + 0.3, 0.2, 0.05, 0, "tb")
                C.box(cx, (a + b) / 2, yy, yy + 0.38, 0.3, b - a, 0, TAG["plastic"])
        for z in (41.04, 55.56):
            B.railing(None, (x + s * 0.1, z), (wall, z), "rails", m, y=y + 0.3, y1=y + ROWS * 0.4)
    # red block: black slashes and thin white lines, clock over its doors, board of the name
    zb = 62.53 - 0.006
    x0, x1 = BLOCK_X
    m_ = lambda pts, mat, o=0.0: _poster(m, mat, pts, zb - o)
    m_([(x0 - 0.07, y + 1.68), (67.2, y + 1.68), (67.2, 6.0), (x0 - 0.07, 6.0)], RED)
    m_([(70.2, y + 1.68), (x1 + 0.07, y + 1.68), (x1 + 0.07, 6.0), (70.2, 6.0)], RED)
    m_([(67.2, y + 2.2), (70.2, y + 2.2), (70.2, 6.0), (67.2, 6.0)], RED)
    for a, b in ((67.2, 67.6), (69.8, 70.2)):
        m_([(a, y), (b, y), (b, y + 2.2), (a, y + 2.2)], RED)
    for a, w, sl in ((63.0, 0.9, 1.5), (64.5, 0.35, 1.5), (71.3, 0.4, 1.5), (72.2, 1.1, 1.5)):
        m_([(a, y + 1.75), (a + w, y + 1.75), (a + w + sl, 5.95), (a + sl, 5.95)], "plastic_black", 0.01)
    for a, sl in ((64.15, 1.5), (65.2, 1.5), (71.0, 1.5), (73.55, 1.3)):
        m_([(a, y + 1.75), (a + 0.05, y + 1.75), (a + 0.05 + sl, 5.95), (a + sl, 5.95)], "plastic_white", 0.018)
    K.clock(B, k, (CX, zb - 0.014), (0, -1), 4.55, 0.36)
    letters(m, "plastic_white", "HOME OF THE HUSKIES", (CX, zb - 0.026), (-1, 0), 5.42, 0.42, 0.05)
    # platform of the cameras on the red block
    g = max(polygons(shapely.intersection(rect(x0 - 0.07, 62.53, x1 + 0.07, 68), void.poly)), key=lambda p: p.area)
    m.flat("bld_arena_floor", g, y2)
    C.flat(g, y2, TAG["concrete"])
    B.railing(None, (x0 - 0.02, 62.58), (x1 + 0.02, 62.58), "rails", m, y=y2)
    for x in (x0 - 0.02, x1 + 0.02):
        B.railing(None, (x, 62.58), (x, zs + d7 + 0.05), "rails", m, y=y2)
    for x in (65.4, CX, 72.0):
        for a in (0.4, 2.5, 4.6):
            m.tube("metal_black", (x + 0.42 * math.cos(a), y2, 63.6 + 0.42 * math.sin(a)), (x, y2 + 1.32, 63.6), 0.018, 5)
        m.box("plastic_black", x, 63.6, y2 + 1.34, y2 + 1.62, 0.2, 0.52, 0.1)
        m.tube("plastic_black", (x, y2 + 1.49, 63.36), (x, y2 + 1.49, 63.12), 0.08, 10, True)
        C.box(x, 63.6, y2, y2 + 1.6, 0.34, 0.5, 0, TAG["metal"])
    # upper walls: white at the ends; piers and flags on the long sides
    up = Upper(B, void, y2)
    wall_band(up, lambda e: BLOCK if abs(e["n"][0]) > 0.9 else None, 0.0, top - y2)
    lo = Upper(B, hall, y)
    side = lambda e: min(abs(e["p"][0] - x0), abs(e["p"][0] - x1)) < 0.3                   # the red block
    wall_band(lo, lambda e: None if abs(e["n"][0]) < 0.9 else RED if side(e) else BLOCK, 4.02, y2 - y)
    for x in TRUSSES:
        for z, s in ((HZ0 + 0.07, 1), (wz(x), -1)):
            base = h7 if 52.8 < x < 84.6 else y
            if s < 0 and x0 < x < x1:
                base = y2
            zc = z + s * 0.14
            m.box("int_wall_red", x, zc, base, 9.0, 0.56, 0.28, 0, "tb")
            m.box("metal_white", x, zc + s * 0.05, 8.72, 9.0, 0.7, 0.42, 0)
            C.box(x, zc, base, 9.0, 0.56, 0.28, 0, TAG["concrete"])
        big_truss(m, x, HZ0 + 0.07, wz(x), top)
    for a, b in zip(TRUSSES, TRUSSES[1:]):
        x = (a + b) / 2
        flag(m, (x, wz(x) - 0.02), (0, -1), 8.0, int(a))
    # words on the black walls, each between two red piers
    for x, t in ((57.1, "HOWL TOGETHER"), (80.3, "DEFEND THE DEN")):
        r = np.array([-1.0, wz(x - 1.0) - wz(x)])                            # this wall runs at a slight angle
        letters(m, "plastic_white", t, (x, wz(x) - 0.024), r / np.linalg.norm(r), 5.2, 0.4, 0.05)
    for x, t in ((57.1, "HOWL TOGETHER"), (68.7, "NORTHEASTERN"), (80.3, "DEFEND THE DEN")):
        letters(m, "plastic_white", t, (x, HZ0 + 0.07 + 0.024), (1, 0), 5.2, 0.4, 0.05)
    # lamps
    for a, b in zip(TRUSSES, TRUSSES[1:]):
        for z in (35.0, 43.6, 52.8, 61.6):
            highbay(B, k, (a + b) / 2, z, 9.25, 10.5, 52.0, 18.0, 0.3)
    for x in (51.3, 62.9, 74.5, 86.1):                                       # the part of their light that goes up to the white roof
        for z in (39.6, 57.4):
            B.light(x, 8.75, z, k, 38.0, 12.0, (0.86, 0.94, 1.0), (5.6, 8.6), direction=(0, 1, 0))
    # boards at the ends
    video(B, k, (HX1 - 0.09, CZ), (-1, 0), 6.1, 6.6, 3.0)
    score(B, k, (HX0 + 0.09, CZ), (1, 0), 6.3, 5.4, 2.3)
    for x, s, zz in ((HX1 - 0.09, -1, (39.8, 56.5, 62.6, 64.2)), (HX0 + 0.09, 1, (39.7, 52.4, 59.4, 61.0))):
        for z, w, year, c in zip(zz, ("BASKETBALL", "BASKETBALL", "VOLLEYBALL", "BASKETBALL"), ("2015", "2019", "", "1999"), (0, 1, 0, 1)):
            title(m, (x, z), (s, 0), 9.2, (w, "CONFERENCE", "CHAMPIONS"), year, c)
    for z, t in ((43.4, "35"), (41.9, "10")):                                  # shirts that are no longer given out
        jersey(B, k, (HX0 + 0.1, z), (1, 0), 9.6, t)
    # black curtains on frames beside the south stand
    for x in (52.68, 84.72):
        curtain(m, (x, zs + 0.3), (x, zs + d7 - 0.1), y + 0.03, 4.95, "int_fabric_charcoal", 0.3, 0.1)
        m.tube("metal_black", (x, 4.97, zs + 0.2), (x, 4.97, zs + d7), 0.03, 6, True)
        for z in (zs + 0.2, zs + d7 / 2, zs + d7):
            m.tube("metal_black", (x, y, z), (x, 4.97, z), 0.025, 6)
        C.box(x, zs + d7 / 2, y, 4.95, 0.12, d7 - 0.3, 0, TAG["fabric"])
    # things to find on the promenades, the platform and the end stands
    for x, z, yy in ((55.0, 31.1, h7), (66.8, 31.2, h7), (70.8, 31.2, h7), (79.0, 31.1, h7), (56.4, 65.5, h7), (80.9, 65.5, h7), (64.2, 65.2, y2), (72.9, 65.2, y2), (68.8, 64.8, y2),
                     (45.9, 47.0, y + 2.8), (45.9, 52.2, y + 2.8), (91.8, 47.0, y + 2.8), (91.8, 52.2, y + 2.8)):
        B.drop(x, z, yy, 0, x, k)


class Upper:
    """Looks like a Room to wall_band: the walls of an open hall on another storey."""

    def __init__(self, B, s, y):
        self.fl = next(f for f in B.floors.values() if s in f.spaces)
        self.s, self.mesh, self.y = s, B.mesh(s.section or self.fl.level), y


def _poster(m, mat, pts, z):
    """Flat shape on a wall that looks north; pts (x, y)."""
    p = [(x, yy, z) for x, yy in pts]
    m.facing(mat, *p, (0, 0, -1), tuple((x, -yy) for x, yy in pts))


def big_truss(m, x, z0, z1, top, h=1.85):
    """White steel truss with sloping ends."""
    a, b = top - 0.24, top - h
    n = 12
    P = lambda t, yy: (x, yy, z0 + (z1 - z0) * t)
    m.beam("metal_white", P(0, a), P(1, a), 0.2, 0.16, "e")
    m.beam("metal_white", P(0.0, b + 0.16), P(1.0, b + 0.16), 0.2, 0.16, "e")
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        c = (t0 + t1) / 2
        m.beam("metal_white", P(t0, b + 0.16), P(c, a), 0.08, 0.08, "e")
        m.beam("metal_white", P(c, a), P(t1, b + 0.16), 0.08, 0.08, "e")
        if i:
            m.beam("metal_white", P(t0, b + 0.16), P(t0, a), 0.07, 0.07, "e")


def flag(m, p, n, y, seed):
    """Plain flag of stripes on the wall between two piers."""
    n = np.asarray(n, float)
    r = np.array([n[1], -n[0]])
    c = np.asarray(p, float) + n * 0.03
    cols = (("plastic_red", "plastic_black", "plastic_white"), ("plastic_black", "plastic_red", "plastic_black"), ("plastic_white", "plastic_red", "plastic_white"))[seed % 3]
    th = math.atan2(r[1], r[0])
    for i, mat in enumerate(cols):
        q = c + r * (i - 1) * 0.6
        m.box(mat, q[0], q[1], y, y + 1.1, 0.6, 0.02, th)
    m.box("metal_black", c[0], c[1], y + 1.1, y + 1.14, 1.9, 0.03, th)


def title(m, p, n, y, words, year="", red=False):
    """Banner of cloth with a black border for a title, flat on a wall; y its upper edge."""
    p, n = np.asarray(p, float), np.asarray(n, float)
    r = np.array([n[1], -n[0]])
    th = math.atan2(r[1], r[0])
    m.box("plastic_black", *(p + n * 0.02), y - 2.05, y, 1.24, 0.024, th)
    m.box("fabric_red" if red else "int_fabric_white", *(p + n * 0.034), y - 1.98, y - 0.07, 1.1, 0.02, th)
    f, ink_ = p + n * 0.051, "plastic_white" if red else "plastic_red"
    for i, s in enumerate(words):
        letters(m, ink_, s, f, r, y - 0.26 - i * 0.2, 0.115, 0.05, 0.004)
    h = y - 0.2 - len(words) * 0.2
    m.box(ink_, *(p + n * 0.045), h - 0.02, h, 0.9, 0.012, th)
    if year:
        letters(m, ink_, year, f, r, h - 0.36, 0.34, 0.05, 0.004)


def jersey(B, k, p, n, y, num):
    """Banner in the shape of a shirt with a number."""
    m, n = B.mesh(k), np.asarray(n, float)
    r = np.array([n[1], -n[0]])
    c = np.asarray(p, float)
    pts = [(-0.4, -1.3), (0.4, -1.3), (0.4, -0.45), (0.62, -0.55), (0.72, -0.3), (0.4, 0.0), (0.16, 0.0), (0.0, -0.12), (-0.16, 0.0), (-0.4, 0.0), (-0.72, -0.3), (-0.62, -0.55), (-0.4, -0.45)]
    t = triangulate(Polygon(pts)).reshape(-1, 2)
    for s in (1, -1):
        pos = np.stack([c[0] + r[0] * t[:, 0] + n[0] * 0.01 * s, y + t[:, 1], c[1] + r[1] * t[:, 0] + n[1] * 0.01 * s], 1)
        nn = np.tile((n[0] * s, 0, n[1] * s), (len(pos), 1))
        m.tris("fabric_red", pos, nn, t, m._wind(pos, nn, np.arange(len(pos)).reshape(-1, 3)))
    letters(m, "plastic_white", num, c + n * 0.018, r, y - 0.78, 0.5)
    letters(m, "plastic_white", "HUSKIES", c + n * 0.018, r, y - 0.36, 0.11, 0.05)


def video(B, k, c, n, y, w, h):
    """Video board: dark frame, picture made of plain shapes and words."""
    m, c, n = B.mesh(k), np.asarray(c, float), np.asarray(n, float)
    r = np.array([n[1], -n[0]])
    th = math.atan2(r[1], r[0])
    q = c + n * 0.1
    m.box("plastic_black", q[0], q[1], y, y + h, w, 0.2, th)
    f = c + n * 0.206
    m.vrect("bld_led_screen", f - r * (w / 2 - 0.12), f + r * (w / 2 - 0.12), y + 0.12, y + h - 0.12)
    g = c + n * 0.212
    m.vrect("led_red", g - r * (w / 2 - 0.12), g - r * (w / 2 - 0.5), y + 0.12, y + h - 0.12)
    m.vrect("led_red", g + r * (w / 2 - 0.5), g + r * (w / 2 - 0.12), y + 0.12, y + h - 0.12)
    for t, a, yy, hh, mat in (("NORTHEASTERN", 0, h - 0.6, 0.44, "bld_led_white"), ("HOME", -1.7, h - 1.25, 0.26, "bld_led_white"), ("GUEST", 1.7, h - 1.25, 0.26, "bld_led_white"),
                              ("67", -1.7, 1.05, 0.9, "led_red"), ("64", 1.7, 1.05, 0.9, "led_red"), ("2ND  0:07", 0, 0.38, 0.3, "bld_led_amber")):
        letters(m, mat, t, g + r * a, r, y + yy, hh, 0.05)
    p = c + n * 1.2
    B.light(p[0], y + h / 2, p[1], k, 6.0, 9.0, (1.0, 0.75, 0.75), (3.0, 1.6), kind=0)


def score(B, k, c, n, y, w, h):
    """Black scoreboard."""
    m, c, n = B.mesh(k), np.asarray(c, float), np.asarray(n, float)
    r = np.array([n[1], -n[0]])
    th = math.atan2(r[1], r[0])
    q = c + n * 0.09
    m.box("plastic_black", q[0], q[1], y, y + h, w, 0.18, th)
    f = c + n * 0.189
    for a, t, s in ((-1.7, "HUSKIES", 0.2), (1.7, "GUEST", 0.2), (0, "PERIOD", 0.14), (-1.7, "FOULS", 0.12), (1.7, "FOULS", 0.12)):
        letters(m, "plastic_white", t, f + r * a, r, y + (h - 0.3 if s > 0.15 else h - 1.15 if a == 0 else 0.62), s, 0.05)
    for a, t, s, yy in ((-1.7, "67", 0.55, h - 0.86), (1.7, "64", 0.55, h - 0.86), (0, "0:07", 0.42, h - 0.55), (0, "2", 0.4, h - 1.55), (-1.7, "5", 0.3, 0.28), (1.7, "7", 0.3, 0.28)):
        letters(m, "led_red" if s > 0.35 else "bld_led_amber", t, f + r * a, r, y + yy, s)


# ---------------------------------------------------------------- rooms of Barletta

def racquetball(R):
    """Court for racquetball: maple floor with red lines, white walls, lamps let into the ceiling."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    L = lambda g: m.flat("plastic_red", g, y + 0.012)
    L(rect(x0 + 6.05, z0, x0 + 6.11, z1))
    L(rect(x0 + 7.57, z0, x0 + 7.63, z1))
    for z in (z0 + 0.46, z1 - 0.46):
        L(rect(x0 + 6.11, z - 0.025, x0 + 7.57, z + 0.025))
    for x in (x0 + 2.2, x0 + 6.0, x0 + 9.8):
        for z in (z0 + 1.7, z1 - 1.7):
            R.fixture((x, z), "panel", 0, 9.0)
    if R.rnd.random() < 0.7:
        for p in ((x0 + 3.0, z0 + 1.0), (x0 + 3.6, z0 + 1.7)):
            m.cylinder("plastic_blue", p[0], p[1], y, y + 0.06, 0.03, 6)


def racquet_lounge(R):
    for x in (11.2, 13.5):
        R.put("sofa_grey", (x, R.net.bounds[3] - 0.5), 0.0)
    R.put("vending", (15.2, R.net.bounds[1] + 0.5), math.pi)
    R.put("table_high", (17.9, 4.8))
    for a in range(3):
        R.put("stool_bar", np.array([17.9, 4.8]) + 0.62 * np.array([math.cos(a * 2.1), math.sin(a * 2.1)]), a, pad=-0.05)
    F.posters(R, 2)
    F.bins(R)


def coaches_lounge(R):
    """Sofas along the walls, round tables in the middle, a kitchen corner."""
    for c in ("black", "teal", "black"):
        R.on_wall("sofa_" + c, low=True)
    S.rounds(R.sub(rect(95.6, 59.4, 101.2, 65.6)), "table_round", "chair_cafe", 4, pitch=2.9, skip=0.0)
    S.things(R, "fridge", "sink_counter", "screen_tv", "plant_pot", "shelf_low", n=1)
    F.posters(R, 3)
    F.bins(R)


def ball_room(R):
    x0, z0, x1, z1 = R.net.bounds
    for i in range(3):
        R.put("ball_cage", (x1 - 0.42, z0 + 0.8 + i * 1.25), math.pi / 2)
    R.put("medicine_ball_rack", (x1 - 0.32, z1 - 1.5), -math.pi / 2)
    R.on_wall("shelf_lab", n=1)
    R.on_wall("mats_rolled", n=1)


def equipment(R):
    """Shelves with gear, balls, mats, a counter with a window of its own."""
    F.storage(R)
    R.on_wall("ball_cage", n=2)
    R.on_wall("mats_rolled", n=1)
    R.on_wall("washer", n=2, low=True)


def natatorium_lobby(R):
    """Desk of the pool, trophies of the swimmers, benches, view into the hall."""
    B, m, y = R.B, R.mesh, R.y
    R.put("desk_front", (5.2, 27.0), math.pi)
    R.put("chair_task", (5.2, 26.2), math.pi)
    letters(m, "plastic_red", "BARLETTA NATATORIUM", (8.93 - 0.01, 36.6), (0, 1), y + 2.6, 0.24, 0.05)
    letters(m, "plastic_red", "BARLETTA POOL", (7.6, ZF - 0.08), (-1, 0), y + 2.66, 0.2, 0.05)
    R.put("trophy_case", (3.4, 36.6), 0.0)
    R.put("trophy_case", (R.net.bounds[0] + 0.32, 28.6), math.pi / 2)
    seat_plank(R, (4.4, 31.6), 2.4, math.pi / 2)
    R.put("plant_pot", (1.0, 25.9))
    R.put("plant_pot", (1.0, 36.1))
    R.on_wall("kiosk_info", n=1, near=np.array([9.0, 27.0]))
    R.containers(3, 1, near=np.array([9.0, 28.5]))
    F.bins(R, np.array([1.0, 34.6]))
    F.posters(R, 3)


def concourse(R):
    """Behind the north stand: food table, shirts, pictures, benches."""
    B, m, y = R.B, R.mesh, R.y
    x0, z0, x1, z1 = R.net.bounds
    for x, t in ((67.0, "SNACKS"), (69.2, "SHIRTS")):
        cloth_table(R, (x, z1 - 0.95), math.pi, 1.86, None)
        q = np.array([x, z1 - 0.95])
        B.sign(m, t, q + (0, -0.39), (-1, 0), y + 0.44, 0.17, "int_text_white")
    for x in (66.6, 67.3):
        m.box(("cardboard", "plastic_red")[x > 67], x, z1 - 0.95, y + 0.76, y + 0.98, 0.42, 0.3, 0.1, "b")
    B.prop("register_top", 67.9, z1 - 0.95, math.pi, y + 0.76, R.key)
    for i in range(5):
        m.box(("fabric_red", "int_fabric_white", "int_fabric_charcoal")[i % 3], 68.5 + i * 0.35, z1 - 0.95, y + 0.76, y + 0.84 + 0.03 * (i % 3), 0.3, 0.42, 0, "b")
    for x in (66.8, 69.4):
        R.put("chair_shell_black", (x, z1 - 0.36), math.pi, pad=-0.03)
    for x in (55.4, 78.8, 84.4):
        seat_plank(R, (x, z1 - 0.45), 2.4, 0.0)
    for x in (50.4, 58.4, 80.6):
        e = [e for e in R.walls(3) if e.n[1] > 0.9]
        for w in e[:1]:
            s = (np.array([x, w.p[1]]) - w.p) @ w.d
            R.stand(w, "trophy_case", s)
    R.containers(3, 2, near=np.array([53.0, z1]))
    R.on_wall("water_fountain", n=2, near=np.array([72.0, z0]))
    R.on_wall("extinguisher", n=2)
    F.bins(R, np.array([76.5, z1]))
    F.bins(R, np.array([60.6, z1]))
    F.posters(R, 7)
    for x0_, x1_ in PORTALS:
        letters(m, "plastic_red", "SOLOMON COURT", ((x0_ + x1_) / 2, HZ0 - 0.08), (-1, 0), y + 2.66, 0.2, 0.05)


def east_lobby(R):
    R.on_wall("plant_pot", n=1, low=True)
    R.on_wall("trophy_case", n=1)


def barletta_upper(D):
    fl = D.fl
    lamp = dict(step=3.2, k=5.2)
    D.open_floor("lobby", "Upper Concourse", ceil_h=2.95, light=lamp, furnish=False)
    # wing over the racquetball courts
    D.area((16.9, 6.5, 20, 29.7), "corridor", "Studio Corridor", floor="rubber_floor", ceil_h=2.8, light=dict(k=5.0))
    D.area((9.5, 3.7, 20, 6.5), "lounge", "Studio Lounge", floor="rubber_floor", ceil_h=2.9, furnish=racquet_lounge)
    D.room((4, -1, 9.5, 6.5), "office", "Club Sports Office", 231, door=[(9.5, 5.2)], ceil_h=2.8)
    D.rooms(4, 16.9, 6.5, 24.8, 2, "dance", "Studio", ("A", "B"), door="e.8", along="z", ceil_h=0, ceil="ceiling_exposed", wall=WHITE, accent=(RED, "long"), glass=True, light=dict(kind="strip", step=3.2, k=5.0), opts=dict(glass_top=3.0))
    # over the lobby and along the north wall
    D.area((-1, 24, 9.0, ZG), "lobby", "Upper Lobby", ceil_h=3.0, light=lamp)
    D.area((9.0, 24.8, 20, 29.7), "corridor", "Studio Corridor", ceil_h=2.8, light=dict(k=5.0))
    D.rooms(20.0, 40.7, 25, 31.0, 3, "openoffice", "Aquatics Office", (221, 223, 225), door="s", ceil_h=2.75, opts=dict(one_door=True))
    void = D.void((-1, ZG, 40.7, 68), shaft=False, group="pool", section="pool", wall=BLOCK, ceil="int_concrete_white", ceil_h=0, light=False)
    # strip with windows on both sides
    strip = D.area((40.7, 24, 45.5, 58.4), "balcony", "Crossview Gallery", ceil_h=2.95, floor="vct_beige", light=dict(step=3.0, k=4.8), furnish=crossview, loot=0.9)
    D.shaft((40.7, 58.4, 41.95, 68))
    # round Solomon Court
    hall = hall_shape().union(rect(BLOCK_X[0], 62.5, BLOCK_X[1], 69))
    west = D.area((45.5, 24, 54.2, HZ0), "balcony", "Upper Concourse", ceil_h=2.95, light=lamp, furnish=False)
    mid = D.area((54.2, 24, 83.2, HZ0), "balcony", "Court Gallery", ceil_h=3.1, light=lamp, furnish=court_gallery)
    east = D.area([(83.2, 24), (93.1, 24), (93.1, 34.3), (89.4, 34.3), (89.4, HZ0), (83.2, HZ0)], "balcony", "Upper Concourse", ceil_h=2.95, light=lamp, furnish=False)
    void2 = D.void(hall, shaft=False, group="court", section="court", wall="int_tile_cream", ceil="metal_white", ceil_h=0, light=False)
    # offices of the coaches on the far side
    D.area((HX1, 31.0, 103, 34.4), "lobby", "Upper Concourse", ceil_h=2.9, light=lamp, furnish=False)
    cor = D.area((HX1, 34.3, 94.7, 68), "corridor", "Coaches' Corridor", ceil_h=2.8, light=dict(k=5.0))
    D.room((94.7, 34.4, 103, 41.2), "openoffice", "Basketball Offices", 251, door="w.4", ceil_h=2.8)
    D.room((94.7, 41.2, 103, 47.2), "conference", "Film Room", 253, door="w.5", ceil_h=2.8, furnish=film_room, dim=0.5)
    D.room((94.7, 47.2, 103, 53.4), "openoffice", "Volleyball Offices", 255, door="w.5", ceil_h=2.8)
    D.room((94.7, 53.4, 103, 57.8), "restroom", "All-Gender Restroom", 257, door="w.5")
    D.area((92.6, 57.8, 103, 68), "lounge", "Coaches' Lounge", ceil_h=2.9, floor="int_carpet_charcoal", group="circ", furnish=coaches_lounge)
    fl.open(mid, void2)
    for r, x, w in ((west, 50.0, 6.6), (east, 86.2, 4.6)):
        fl.door(r, void2, D.pt((x, HZ0)), w=w, h=(0.95, 2.6), style="window")
    for z in (36.6, 43.0, 53.4, 59.6):
        fl.door(cor if z < 57 else fl.at(93.6, 60.0), void2, D.pt((HX1, z)), w=3.6, h=(0.95, 2.6), style="window")
    for z in (44.0, 49.4, 54.6):
        fl.door(strip, void, D.pt((40.7, z)), w=4.2, h=(0.95, 2.6), style="window")
    for z in (36.6, 56.0):
        fl.door(strip, void2, D.pt((HX0, z)), w=3.6, h=(0.95, 2.6), style="window")
    # the gallery of the pool begins at the edge of the floor
    for s in fl.spaces:
        if s.group == "circ" and shapely.intersection(s.poly, LineString([(0, ZG), (40.6, ZG)])).length > 0.2:
            fl.open(s, void)
            s.opts["no_rail"] = True
    red, dark = patchwork(rect(-1, 24, 45.4, ZG).union(rect(45.4, 24, 97.4, 34.4)))
    fl.inlays[:0] = [(red, "int_floor_red"), (dark, "int_floor_grey")]
    D.set((9.5, 31.1, 40.4, 35.6), upper_pool)
    D.set((45.6, 25.8, 54.1, HZ0), upper_seats)
    D.set((83.4, 25.8, 92.8, HZ0), upper_seats)


def upper_pool(R):
    """Back of the gallery over the pool."""
    for x in (18.4, 26.0, 37.4):
        R.put("trophy_case", (x, 31.45), math.pi)
    for x in (22.0, 30.2):
        seat_plank(R, (x, 31.5), 2.2, 0.0)
    R.on_wall("water_fountain", n=1)
    R.on_wall("extinguisher", n=1)
    F.bins(R, np.array([34.0, 31.0]))
    F.posters(R, 5)


def crossview(R):
    """Between pool and court: benches at the windows, cases in the middle."""
    x0, z0, x1, z1 = R.net.bounds
    for z in (43.4, 52.2):
        R.put("trophy_case", ((x0 + x1) / 2, z - 0.24), 0.0)
        R.put("trophy_case", ((x0 + x1) / 2, z + 0.24), math.pi)
    for z in (39.4, 47.8, 56.0):
        seat_plank(R, ((x0 + x1) / 2, z), 2.2, math.pi / 2)
    R.on_wall("plant_pot", n=2, low=True)
    F.posters(R, 3)
    F.bins(R)


def court_gallery(R):
    """Open to the court: high tables along the rail, cases at the wall."""
    x0, z0, x1, z1 = R.net.bounds
    for x in (57.0, 63.0, 68.7, 74.4, 80.4):
        if R.put("table_high", (x, z1 - 0.75)):
            for d in (-0.6, 0.6):
                R.put("stool_bar", (x + d, z1 - 0.8), math.pi, pad=-0.03)
    for x in (59.0, 72.0, 78.0):
        R.put("trophy_case", (x, z0 + 0.34), math.pi)
    R.on_wall("vending", n=1)
    R.on_wall("water_fountain", n=1)
    F.posters(R, 5)
    F.bins(R)


def film_room(R):
    F.conference(R)
