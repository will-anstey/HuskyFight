"""Ruggles Station as it stands in December 2026: vaulted concourse above the tracks, stairs and elevators to the platforms, the covered
bus platform, the way in from Forsyth Street, the lower busway and the construction yard where the Columbus Avenue end was.

Everything is laid out in the station frame of outdoor_frame.py: s along the tracks (north-east), d across them (south-east).
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import outdoor_frame as F
import outdoor_site as B
from outdoor_mesh import COOL, NEUTRAL, WARM, dir_yaw, triangulate
from outdoor_parts import column, hbeam, railing, slab, slope_glass, stair, unit
from outdoor_text import text

K = "ruggles_station"
SHELL, HALL_, PLAT, BUS = (K, "shell"), (K, "concourse"), (K, "platforms"), (K, "busway")
Y1, Y0 = F.CONCOURSE, 0.0
SOFFIT = 3.15                                  # underside of the concourse deck
CEIL, ROOF, SPRING, RAD = 7.4, 8.4, 9.65, 5.5
AXIS = np.array([85.4, -8.2]), np.array([45.9, 60.1])          # middle of the vault (s, d), from the campus end to the broken end
AU = (AXIS[1] - AXIS[0]) / np.linalg.norm(AXIS[1] - AXIS[0])
AN = np.array([-AU[1], AU[0]])                  # across the vault, towards the south-west
AL = float(np.linalg.norm(AXIS[1] - AXIS[0]))
YAW = F.STATION_YAW
STEEL, DECKING, SKIN, TILE = "world_steel_blue", "world_deck_brown", "world_vault_skin", "world_brick_tile_dark"
# stairs: name -> (foot s, d middle, y foot, y top, direction in s, width, risers, going)
STAIRS = dict(
    orange_a=(31.8, 5.6, F.ORANGE_PLATFORM, Y1, 1, 2.3, 34, 0.28), orange_b=(70.6, 5.6, F.ORANGE_PLATFORM, Y1, -1, 2.3, 34, 0.28),
    esc_a=(31.8, 7.55, F.ORANGE_PLATFORM, Y1, 1, 1.15, 34, 0.28), esc_b=(70.6, 7.55, F.ORANGE_PLATFORM, Y1, -1, 1.15, 34, 0.28),
    rail_a=(34.0, 23.3, F.HIGH_PLATFORM, Y1, 1, 2.6, 33, 0.28), rail_b=(71.4, 23.3, F.HIGH_PLATFORM, Y1, -1, 2.6, 33, 0.28),
    track2_low=(92.2, 36.1, F.HIGH_PLATFORM, 0.0, -1, 2.6, 11, 0.28), track2_up=(87.9, 36.1, 0.0, Y1, -1, 2.6, 22, 0.28),
    walk=(52.4, 39.5, 0.0, Y1, 1, 2.3, 22, 0.28), island=(55.7, 57.4, 0.0, Y1, -1, 2.2, 22, 0.28))
# holes in the deck; they end 3 cm before the last riser, so that the edge of the deck is that riser
OPENINGS = [(30.4, 41.01, 4.35, 8.2), (61.39, 72.0, 4.35, 8.2), (32.6, 42.93, 21.9, 24.7), (62.47, 72.8, 21.9, 24.7), (82.05, 92.62, 34.6, 37.5), (51.0, 58.25, 38.25, 40.75),
            (49.85, 57.0, 56.2, 58.6)]
LOBBY_STAIR = (88.0, -8.3, -3.06)               # s middle, d of the foot, d of the top
LIFTS = [  # name, s, d, direction of the door in (s, d), stops
    ("Orange Line elevator", 51.3, 6.3, (-1, 0), [(-1, "B", F.ORANGE_PLATFORM), (1, "M", Y1)]),
    ("Commuter rail elevator", 52.4, 23.3, (-1, 0), [(-1, "B", F.HIGH_PLATFORM), (1, "M", Y1)]),
    ("Busway elevator", 64.4, 39.5, (0, 1), [(0, "G", 0.0), (1, "M", Y1)]),
    ("Forsyth Street elevator", 79.6, -5.2, (1, 0), [(0, "G", 0.0), (1, "M", Y1)])]
LIFT_HOLE = 1.32                                # half size of the shafts


def wp(s, y, d):
    x, z = F.st(s, d)
    return np.array([x, y, z])


def dirw(ds, dd):
    """Direction in the station frame as (x, z)."""
    return unit(F.ST * ds + F.SN * dd)


def lift_rect(l):
    return F.srect(l[1] - LIFT_HOLE, l[1] + LIFT_HOLE, l[2] - LIFT_HOLE, l[2] + LIFT_HOLE)


def ground_holes():
    """Openings in the terrain: the foot of the stair to platform 2 and the pits of the elevators that start at street level.
    The ground reaches a centimetre over the last riser of the stair."""
    return [F.srect(89.41, 92.75, 34.55, 37.7)] + [lift_rect(l).buffer(-0.12, join_style="mitre") for l in LIFTS if l[4][0][0] == 0]


def yard():
    """Ground of the construction yard at the broken end."""
    return Polygon([F.st(*p) for p in ((26, 69), (62, 69), (60, 92), (52, 104), (36, 104), (24, 92))])


class Station:
    def __init__(self, S, layout):
        self.S, self.l = S, layout
        S.names[K] = "Ruggles Station"
        S.section(SHELL, "exterior")
        S.section(HALL_, "exterior", 170, 1)
        S.section(PLAT, "exterior", 230, -1)
        S.section(BUS, "exterior", 230, 0)
        self.rng = np.random.default_rng(11)
        self.standing = set()

    # ---- tools -----------------------------------------------------------------------------------------------------
    def box(self, layer, mat, s, y, d, tag=None, skip="", mats=None, C=None):
        """Box from ranges (s0, s1), (y0, y1), (d0, d1). Local axes: +x = +d, -z = +s."""
        c = wp((s[0] + s[1]) / 2, (y[0] + y[1]) / 2, (d[0] + d[1]) / 2)
        self.S.box(layer, mat, c, ((d[1] - d[0]) / 2, (y[1] - y[0]) / 2, (s[1] - s[0]) / 2), yaw=YAW, tag=tag, skip=skip, mats=mats, C=C)

    def glass(self, layer, a, b, y0, y1, mat="glass_clear"):
        """One upright sheet between two points (x, z)."""
        A, B = np.array([(a[0], y0, a[1]), (b[0], y0, b[1])]), np.array([(a[0], y1, a[1]), (b[0], y1, b[1])])
        self.S.strip(layer, mat, A, B, tag="glass")

    def decal(self, layer, mat, geom, o, right, lift=0.012, up=(0, 1, 0)):
        """Flat shapes (x to the right, y up as seen by the viewer) on an upright or sloping plane."""
        o, r, u = np.asarray(o, float), np.asarray(right, float), np.asarray(up, float)
        n = np.cross(r, u)
        parts = [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > 1e-6]
        if not parts:
            return
        t, _ = triangulate(parts)
        e, f = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        a = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0] < 0
        t[a] = t[a][:, ::-1]
        v = t.reshape(-1, 2)
        self.S.mesh(layer, mat, o + v[:, :1] * r + v[:, 1:] * u + n * lift, n, v, np.arange(len(v)).reshape(-1, 3))

    def sign(self, layer, c, right, words, bg="metal_black", fg="metal_white", h=0.42, width=None, both=True, lit=False):
        """Hanging sign with raised lettering on one or both sides. c: middle of the panel, right: reading direction of the front in (x, z)."""
        S = self.S
        g, w = text(words, h * 0.52, 0.17)
        w = width or w + 0.4
        r = np.array([right[0], 0, right[1]])
        S.box(layer, bg, c, (w / 2, h / 2, 0.04), yaw=math.atan2(right[1], right[0]), tag=None)
        for sg in (1, -1) if both else (1,):
            n = np.cross(r * sg, (0, 1, 0))
            self.decal(layer, fg, g, np.asarray(c) - (0, h * 0.26, 0), r * sg, 0.05)
        if lit:
            S.light(layer, np.asarray(c) + np.cross(r, (0, 1, 0)) * 0.5, NEUTRAL, 1.2, 5)

    def lamp(self, layer, s, y, d, k=5.0, rng=12, size=(0.3, 1.6), color=COOL, along="s"):
        """Flat ceiling light with its LightDef."""
        a, b = (size[1] / 2, size[0] / 2) if along == "s" else (size[0] / 2, size[1] / 2)
        self.box(layer, "light_panel", (s - a, s + a), (y - 0.06, y), (d - b, d + b), skip="+y")
        self.S.light(layer, wp(s, y - 0.08, d), color, k, rng, kind=2, size=size)

    def flight(self, layer, name, mat="concrete_smooth", escalator=False, rails=True):
        s, d, y0, y1, sg, w, n, g = STAIRS[name]
        S = self.S
        run = (n - 1) * g
        v = dirw(sg, 0)
        stair(S, layer, "metal_grey" if escalator else mat, wp(s, y0, d), v, w, y1 - y0, g, n, sides="solid", nosing="tactile_yellow", side_mat="metal_panel_silver" if escalator else "concrete_panel",
              tag="metal" if escalator else "concrete")
        if rails:
            for side in (-1, 1):
                a, b = wp(s, y0 + (y1 - y0) / n, d + side * (w / 2 - 0.06)), wp(s + sg * run, y1, d + side * (w / 2 - 0.06))
                if escalator:
                    slope_glass(S, layer, a, b, 0.9, 8)
                    S.tube(layer, "rubber_black", np.array([a, b]) + (0, 0.94, 0), 0.045, 8)
                else:
                    railing(S, layer, "metal_brushed", [a, b], 0.98, rails=(0.98, 0.55), post=2.2)

    def guard(self, layer, pts, y, glass=True):
        """Railing around an opening: glass between posts, or bars. pts in (s, d)."""
        S = self.S
        P = np.array([wp(s, y, d) for s, d in pts])
        if not glass:
            railing(S, layer, "metal_galvanized", P, 1.07)
            return
        for a, b in zip(P[:-1], P[1:]):
            n = max(1, int(math.ceil(np.linalg.norm(b - a) / 1.6)))
            for k in range(n + 1):
                q = a + (b - a) * k / n
                key = tuple(np.round(q, 1))
                if key not in self.standing:                      # corners and meeting railings share one post
                    self.standing.add(key)
                    S.box(layer, "metal_brushed", q + (0, 0.55, 0), (0.025, 0.55, 0.025), yaw=YAW, skip="-y")
            for k in range(n):
                q, r = a + (b - a) * (k + 0.03) / n, a + (b - a) * (k + 0.97) / n
                self.glass(layer, q[[0, 2]], r[[0, 2]], y + 0.08, y + 1.0)
            S.beam(layer, "metal_brushed", a + (0, 1.08, 0), b + (0, 1.08, 0), 0.07, 0.05)
            m = (a + b) / 2
            S.cbox(K, m + (0, 0.55, 0), (0.05, 0.55, np.linalg.norm(b - a) / 2), dir_yaw(b[0] - a[0], b[2] - a[2]), "metal")

    def room(self, name, kind, floor, rect, y0, y1, n=1):
        """RoomDefs along s, several for long rooms because the boxes are not turned."""
        for k in range(n):
            a, b = rect[0] + (rect[1] - rect[0]) * k / n, rect[0] + (rect[1] - rect[0]) * (k + 1) / n
            c = np.array(F.srect(a, b, rect[2], rect[3]).exterior.coords)
            self.S.rooms[K].append(dict(name=name, type=kind, floor=floor, bounds=dict(min=[round(float(c[:, 0].min()), 2), y0, round(float(c[:, 1].min()), 2)],
                                                                                      max=[round(float(c[:, 0].max()), 2), y1, round(float(c[:, 1].max()), 2)])))

    # ---- build -----------------------------------------------------------------------------------------------------
    def build(self):
        self.deck()
        self.vault()
        self.wings()
        self.walls()
        self.stairs()
        self.lifts()
        self.platforms()
        self.bus_platform()
        self.lobby()
        self.front()
        self.lower()
        self.fit_out()
        self.yard()
        S = self.S
        S.floors[K] += [dict(level=-1, y=F.ORANGE_PLATFORM, ceiling=SOFFIT), dict(level=0, y=0.0, ceiling=2.95), dict(level=1, y=Y1, ceiling=CEIL)]

    def strip_poly(self, half, t0=-3.0, t1=AL + 4):
        """Area under the vault, half metres to both sides of its axis."""
        p = [AXIS[0] + AU * t + AN * w for t, w in ((t0, -half), (t1, -half), (t1, half), (t0, half))]
        return Polygon([F.st(*q) for q in p])

    def deck(self):
        """Concourse floor and bus platform in one plate, with ragged concrete where the south-east end was broken off."""
        S = self.S
        edge = [(92.6, 60.9), (71, 60.9), (66, 61.0), (64.2, 61.7), (60.5, 60.9), (57.4, 62.1), (53.6, 61.2), (49.8, 62.5), (46.4, 61.3), (42.2, 62.0), (38.0, 60.8), (33.2, 61.3), (24.4, 60.9)]
        g = Polygon([F.st(*p) for p in [(24.4, -1.3), (24.4, -0.8), (8.4, -0.8), (8.4, -10.3), (122.9, -10.3), (122.9, -0.8), (92.6, -0.8)] + edge]).buffer(0)
        holes = [F.srect(*o) for o in OPENINGS] + [F.srect(LOBBY_STAIR[0] - 3.6, LOBBY_STAIR[0] + 1.62, LOBBY_STAIR[1] - 0.1, LOBBY_STAIR[2] - 0.03)] + [lift_rect(l) for l in LIFTS]
        self.floor = g.difference(shapely.union_all(holes))
        slab(S, SHELL, self.floor, Y1, Y1 - SOFFIT, TILE, side="concrete_smooth", under="concrete_board", tag="tile", angle=YAW)
        # beams under the deck across the tracks
        rooms = [(a - 0.4, b + 0.4, c - 0.12, d + 0.12) for a, b, c, d in OPENINGS] + [(l[1] - LIFT_HOLE - 0.4, l[1] + LIFT_HOLE + 0.4, l[2] - LIFT_HOLE - 0.1, l[2] + LIFT_HOLE + 0.1) for l in LIFTS]
        for s in np.arange(30, 90, 11.5):                            # they stop at stairs and shafts
            at = 0.6
            for d0, d1 in sorted((c, d) for a, b, c, d in rooms if a < s < b) + [(60.4, 60.4)]:
                if d0 - at > 0.5:
                    S.beam(SHELL, "concrete_smooth", wp(s, SOFFIT - 0.14, at), wp(s, SOFFIT - 0.14, d0), 0.6, 0.28, skip="+y", tag="concrete")
                at = max(at, d1)
        # columns between the tracks and along the busway
        hole = shapely.union_all(holes).buffer(0.5)
        for s in np.arange(30, 90, 11.5):
            for d, r, y in ((3.05, 0.33, F.ORANGE_PLATFORM), (9.65, 0.33, F.ORANGE_PLATFORM), (20.95, 0.33, F.HIGH_PLATFORM), (25.65, 0.33, F.HIGH_PLATFORM), (43.6, 0.45, -0.1), (54.6, 0.45, -0.1), (60.0, 0.45, -0.1)):
                x, z = F.st(s, d)
                if not hole.contains(Point(x, z)):
                    column(S, PLAT if d < 30 else BUS, STEEL if d < 30 else "concrete_smooth", x, z, y, SOFFIT - 0.28, r, 14)

    def vault(self):
        """Barrel vault on round columns: metal skin, ribs, fan window at the campus end, open at the broken end."""
        S, n = self.S, 18
        phi = np.linspace(0, math.pi, n + 1)
        at = lambda t, w, y: wp(*(lambda q: (q[0], y, q[1]))(AXIS[0] + AU * t + AN * w))
        ts = np.linspace(0, AL, 13)
        for R, mat, sg in ((RAD + 0.22, SKIN, 1), (RAD, DECKING, -1)):
            P = np.array([[at(t, -math.cos(p) * R, SPRING + math.sin(p) * R) for p in phi] for t in ts])
            a, b = at(0, 1, 0) - at(0, 0, 0), np.array([0, 1.0, 0])
            N = np.array([[(-math.cos(p) * a + math.sin(p) * b) * sg for p in phi] for _ in ts])
            UV = np.array([[(p * R, t) for p in phi] for t in ts])
            m = n + 1
            i = np.arange((len(ts) - 1) * m).reshape(-1, m)[:, :-1].reshape(-1)
            T = np.r_[np.c_[i, i + 1, i + m + 1], np.c_[i, i + m + 1, i + m]]
            V, NN = P.reshape(-1, 3), N.reshape(-1, 3)
            if np.dot(np.cross(V[T[4, 1]] - V[T[4, 0]], V[T[4, 2]] - V[T[4, 0]]), NN[T[4, 0]]) < 0:
                T = T[:, ::-1]
            S.mesh(SHELL, mat, V, NN, UV.reshape(-1, 2), T, None if sg > 0 else (225, 20, 0, 128))
            if sg > 0:
                S.ctri(K, V[T], "metal")
        # cut edges of the skin
        for t, f in ((0, False), (AL, True)):
            A = np.array([at(t, -math.cos(p) * RAD, SPRING + math.sin(p) * RAD) for p in phi])
            B = np.array([at(t, -math.cos(p) * (RAD + 0.22), SPRING + math.sin(p) * (RAD + 0.22)) for p in phi])
            S.strip(SHELL, SKIN, A, B, flip=f)
        for t in np.r_[np.arange(0.15, AL, 3.25), AL + 1.6, AL + 3.0]:
            S.tube(SHELL, STEEL, [at(t, -math.cos(p) * (RAD - 0.16), SPRING + math.sin(p) * (RAD - 0.16)) for p in phi], 0.10, 6, caps=False)
        for sg in (-1, 1):
            S.beam(SHELL, STEEL, at(-0.1, sg * RAD, SPRING - 0.2), at(AL + 3.1, sg * RAD, SPRING - 0.2), 0.36, 0.5, tag="metal")
        hole = shapely.union_all([F.srect(*o) for o in OPENINGS] + [lift_rect(l) for l in LIFTS] + [F.srect(84, 90.5, -9, -2.5)]).buffer(0.5)
        self.posts = []
        for t in np.linspace(1.2, AL - 1.2, 13):
            for sg in (-1, 1):
                for dt in (0, 1.2, -1.2, 2.2, -2.2):
                    p = at(t + dt, sg * RAD, 0)
                    if not hole.contains(Point(p[0], p[2])):
                        column(S, SHELL, STEEL, p[0], p[2], Y1, SPRING - 0.44, 0.32, 14, tag="concrete")
                        self.posts.append(p[[0, 2]])
                        break
        # fan window
        o = at(0.1, 0, SPRING)
        r = unit(at(0, 1, 0) - at(0, 0, 0))
        spokes = np.linspace(0, math.pi, 10)
        e = lambda p, R: o + r * (-math.cos(p) * R) + (0, math.sin(p) * R, 0)
        for a, b in zip(spokes[:-1], spokes[1:]):
            for q in ([o, e(a, 2.6), e(b, 2.6)], [e(a, 2.7), e(a, RAD - 0.05), e((a + b) / 2, RAD - 0.05), e(b, RAD - 0.05), e(b, 2.7)]):
                S.flat(SHELL, "glass_tinted", q)
                S.ctri(K, [[q[0], q[i], q[i + 1]] for i in range(1, len(q) - 1)], "glass")
        for a in spokes[1:-1]:
            S.beam(SHELL, "metal_white", o, e(a, RAD), 0.1, 0.1, up=np.cross(r, (0, 1, 0)))
        for R in (2.65, RAD - 0.05):
            S.tube(SHELL, "metal_white", [e(a, R) for a in np.linspace(0, math.pi, 19)], 0.06, 6, caps=False)
        S.beam(SHELL, "metal_white", e(0, RAD), e(math.pi, RAD), 0.14, 0.2, tag="metal")
        # lattice glazing that slopes from the vault down to the roofs of the wings
        for sg in (-1, 1):
            for t0, t1 in zip(np.linspace(9.0, AL - 1, 23)[:-1], np.linspace(9.0, AL - 1, 23)[1:]):
                a, b, c, d = at(t0, sg * (RAD + 0.2), SPRING - 0.05), at(t1, sg * (RAD + 0.2), SPRING - 0.05), at(t1, sg * 8.0, ROOF + 0.02), at(t0, sg * 8.0, ROOF + 0.02)
                q = [a, b, c, d] if np.cross(b - a, c - b)[1] > 0 else [a, d, c, b]
                S.flat(SHELL, "glass_tinted", q)
                S.cquad(K, *q, "glass")
                S.beam(SHELL, "metal_white", a, d, 0.07, 0.09)
        self.at = at

    def wings(self):
        """Flat roofs on both sides of the vault with two pyramid skylights."""
        S = self.S
        area = F.srect(24.1, 92.9, -1.3, 60.6).difference(self.strip_poly(8.0, -30, AL + 30))
        sky = [F.srect(42.0, 48.2, 0.7, 6.9), F.srect(42.0, 48.2, 20.2, 26.4)]
        g = area.difference(shapely.union_all(sky))
        S.prism(SHELL, "roof_membrane", g, CEIL, ROOF, side="metal_panel_silver", tag="metal", angle=YAW)
        S.prism(SHELL, DECKING, g, CEIL, ROOF, top=False, bottom=True, walls=False, tag="metal", angle=YAW, C=(215, 20, 0, 128))
        self.roof = g
        for q in sky:
            c = np.array(q.exterior.coords)[:4]
            m = c.mean(0)
            top = np.array([m[0], ROOF + 3.0, m[1]])
            for a, b in zip(c, np.roll(c, -1, 0)):
                f = [np.array([a[0], ROOF, a[1]]), np.array([b[0], ROOF, b[1]]), top]
                f = f if np.cross(f[1] - f[0], f[2] - f[0])[1] > 0 else f[::-1]
                S.flat(SHELL, "glass_tinted", f)
                S.ctri(K, [f], "glass")
                S.beam(SHELL, "metal_white", (a[0], ROOF, a[1]), top, 0.1, 0.1)
                S.beam(SHELL, "metal_white", (a[0], ROOF + 0.05, a[1]), (b[0], ROOF + 0.05, b[1]), 0.12, 0.12)
        # roof columns of the wings
        for s in np.arange(28, 92, 10.4):
            for d in (9.9, 19.4, 29.4, 43.5, 52.5):
                x, z = F.st(s, d)
                if g.buffer(-0.7).contains(Point(x, z)) and self.floor.buffer(-0.7).contains(Point(x, z)):
                    column(S, HALL_, STEEL, x, z, Y1, CEIL, 0.24, 12)
        for s in np.arange(28.5, 92, 8.0):
            for d in np.arange(3, 60, 8.0):
                if g.buffer(-0.9).contains(Point(*F.st(s, d))):
                    self.lamp(HALL_, s, CEIL, d, 8.0, 13)

    def walls(self):
        """Side walls with a low sill and a band of windows; plywood across the broken end."""
        S = self.S
        for s, out in ((24.25, -1), (92.75, 1)):
            self.box(SHELL, "concrete_panel", (s - 0.15, s + 0.15), (Y1, Y1 + 0.95), (-1.3, 60.6), tag="concrete", skip="-y")
            self.box(SHELL, "metal_panel_silver", (s - 0.13, s + 0.13), (Y1 + 2.75, CEIL), (-1.3, 60.6), tag="metal", skip="+y")
            n = 24
            for k in range(n):
                a, b = -1.3 + 61.9 * k / n, -1.3 + 61.9 * (k + 1) / n
                self.box(SHELL, "metal_white", (s - 0.07, s + 0.07), (Y1 + 0.95, Y1 + 2.75), (a - 0.05, a + 0.05), skip="-y+y")
                self.glass(SHELL, F.st(s, a + 0.05), F.st(s, b - 0.05), Y1 + 0.95, Y1 + 2.75, "glass_tinted")
        # partition towards the bus platform: glass with wide openings
        gaps = [(27, 30), (46, 49.5), (62, 65)]
        vault = (LineString([F.st(20, -1.3), F.st(96, -1.3)]).intersection(self.strip_poly(6.3)))
        v = sorted(float(F.to_st(*c)[0]) for c in np.array(vault.coords))
        gaps.append((v[0], min(v[1], 92.4)))
        s = 24.4
        for a, b in sorted(gaps) + [(92.6, 92.6)]:
            n = max(1, int(math.ceil((a - s) / 2.4)))
            for k in range(n):
                p, q = s + (a - s) * k / n, s + (a - s) * (k + 1) / n
                if q - p < 0.3:
                    continue
                self.box(SHELL, "metal_white", (p - 0.05, p + 0.05), (Y1, CEIL), (-1.37, -1.23), skip="-y+y", tag="metal")
                self.box(SHELL, "metal_white", (p, q), (Y1, Y1 + 0.22), (-1.36, -1.24), skip="-y", tag="metal")
                self.glass(SHELL, F.st(p + 0.05, -1.3), F.st(q - 0.05, -1.3), Y1 + 0.22, Y1 + 2.4)
                self.glass(SHELL, F.st(p + 0.05, -1.3), F.st(q - 0.05, -1.3), Y1 + 2.5, CEIL)
                self.box(SHELL, "metal_white", (p, q), (Y1 + 2.4, Y1 + 2.5), (-1.36, -1.24))
            if a < 92.5:
                self.box(SHELL, "metal_white", (a - 0.06, a + 0.06), (Y1, CEIL), (-1.38, -1.22), skip="-y+y", tag="metal")
                if b - a < 5:
                    self.box(SHELL, "metal_white", (a, b), (Y1 + 2.4, Y1 + 2.55), (-1.36, -1.24), tag="metal")
                    self.glass(SHELL, F.st(a + 0.06, -1.3), F.st(b - 0.06, -1.3), Y1 + 2.55, CEIL)
            s = b
        # plywood wall with two gaps
        for a, b in ((24.4, 41.3), (43.0, 78.2), (79.9, 92.6)):
            self.box(HALL_, "world_plywood_orange", (a, b), (Y1, Y1 + 2.6), (59.45, 59.55), tag="wood", skip="-y")
            for y in (1.05, 1.9):
                S.tube(HALL_, "metal_white", [wp(a + 0.1, Y1 + y, 59.36), wp(b - 0.1, Y1 + y, 59.36)], 0.03, 6)
        out = dirw(-1, 0)
        self.sign(HALL_, wp(52, Y1 + 1.95, 59.40), out, "COLUMBUS AVENUE EXIT CLOSED", "tactile_yellow", "metal_black", 0.5, both=False)
        self.sign(HALL_, wp(66, Y1 + 1.95, 59.40), out, "DETOUR VIA FORSYTH STREET", "metal_white", "metal_black", 0.42, both=False)
        self.sign(HALL_, wp(35, Y1 + 1.95, 59.40), out, "DANGER  KEEP OUT", "metal_red", "metal_white", 0.42, both=False)
        self.guard(SHELL, [(24.6, 60.7), (37.5, 60.6)], Y1, glass=False)
        self.guard(SHELL, [(66.5, 60.7), (92.4, 60.7)], Y1, glass=False)

    def stairs(self):
        for n in STAIRS:
            self.flight(PLAT if n in ("orange_a", "orange_b", "esc_a", "esc_b", "rail_a", "rail_b", "track2_low") else BUS, n, "metal_galvanized" if n in ("walk", "island") else "concrete_smooth", n.startswith("esc"))
        for (s0, s1, d0, d1), top in zip(OPENINGS, (1, -1, 1, -1, -1, 1, -1)):
            # open on the side where the stair arrives
            a, b = (s1, s0) if top > 0 else (s0, s1)
            e = 0.08 * (1 if a > b else -1)
            self.guard(HALL_, [(a, d0 - 0.08), (b - e, d0 - 0.08), (b - e, d1 + 0.08), (a, d1 + 0.08)] if s1 < 92 else [(a, d0 - 0.08), (92.5, d0 - 0.08)], Y1)
            if s1 > 92:
                self.guard(HALL_, [(a, d1 + 0.08), (92.5, d1 + 0.08)], Y1)
        # walls of the pit in front of platform 2
        self.box(PLAT, "concrete_board", (89.3, 92.75), (F.HIGH_PLATFORM - 0.2, 1.1), (37.55, 37.8), tag="concrete")
        self.box(PLAT, "concrete_smooth", (91.9, 92.58), (F.HIGH_PLATFORM - 0.3, F.HIGH_PLATFORM), (34.6, 37.6), tag="concrete")
        for d in ((34.5, 34.82), (37.38, 37.6)):                  # the cracks between the stair and the walls beside it
            self.box(PLAT, "concrete_smooth", (89.3, 91.9), (F.HIGH_PLATFORM - 0.3, F.HIGH_PLATFORM), d, tag="concrete")
            self.box(PLAT, "concrete_smooth", (89.3, 89.41), (F.HIGH_PLATFORM, -0.004), d, tag="concrete")

    def lifts(self):
        """Glass shafts with an opening for the landing doors at every stop. The game draws cabs and doors."""
        S = self.S
        for name, s, d, door, stops in LIFTS:
            h, y0, y1 = LIFT_HOLE, stops[0][2] - 0.35, stops[-1][2] + 2.95
            c = np.array([s, d])
            u, v = np.array(door, float), np.array([-door[1], door[0]], float)
            P = lambda a, b: tuple(c + u * a + v * b)
            Q = lambda p, y: wp(p[0], y, p[1])
            r = h - 0.09
            for a, b in ((r, r), (r, -r), (-r, r), (-r, -r)):
                S.box(HALL_, "metal_brushed", Q(P(a, b), (y0 + y1) / 2), (0.07, (y1 - y0) / 2, 0.07), yaw=YAW, tag="metal")
            if stops[0][0] == 0:                                     # floor of the pit, where the terrain is open
                S.box(HALL_, "concrete_smooth", Q(P(0, 0), y0 - 0.04), (h + 0.05, 0.05, h + 0.05), yaw=YAW, tag="concrete")
                m, k = (y0 + stops[0][2] - 0.02) / 2, (stops[0][2] - 0.02 - y0) / 2
                for sg in (-1, 1):                                   # and its walls, or one would look through the glass into the ground
                    S.box(HALL_, "concrete_smooth", wp(s + sg * 1.215, m, d), (1.25, k, 0.035), yaw=YAW, tag="concrete")
                    S.box(HALL_, "concrete_smooth", wp(s, m, d + sg * 1.215), (0.035, k, 1.25), yaw=YAW, tag="concrete")
            wall = [(P(-r, -r), P(-r, r)), (P(-r, r), P(r, r)), (P(r, -r), P(-r, -r))]
            ys = sorted({y0, y1} | {q for _, _, y in stops for q in (y - 0.02, y + 1.15, y + 2.35)})
            for a, b in wall:
                for lo, hi in zip(ys[:-1], ys[1:]):
                    if hi - lo > 0.05:
                        self.glass(HALL_, F.st(*a), F.st(*b), lo + 0.03, hi - 0.03, "glass_tinted")
                    S.beam(HALL_, "metal_brushed", Q(a, lo), Q(b, lo), 0.08, 0.08)
            # front: frames beside and above the doors
            for (_, _, y), top in zip(stops, [q[2] - 0.6 for q in stops[1:]] + [y1]):
                for sg in (-1, 1):
                    m = (0.56 + r) / 2
                    S.box(HALL_, "metal_brushed", Q(P(r, sg * m), y + 1.1), ((0.03, 1.1, (r - 0.60) / 2) if door[1] else ((r - 0.60) / 2, 1.1, 0.03)), yaw=YAW, tag="metal")
                S.box(HALL_, "metal_brushed", Q(P(r, 0), (y + 2.2 + top) / 2), ((0.028, (top - y - 2.2) / 2, r - 0.02) if door[1] else (r - 0.02, (top - y - 2.2) / 2, 0.028)), yaw=YAW, tag="metal")
                S.light(HALL_, Q(P(r + 0.5, 0), y + 2.5), NEUTRAL, 2.0, 5)
            slab(S, HALL_, lift_rect((name, s, d)).buffer(0.08, join_style="mitre"), y1 + 0.1, 0.12, "metal_panel_silver", tag="metal", angle=YAW)
            # the cab stands with its front wall 0.05 m behind the landing doors
            yaw = dir_yaw(*dirw(*door))
            S.elevators[K].append(dict(id=0, name=name, position=[round(float(k), 3) for k in Q(P(0.22, 0), stops[0][2])], yaw=round(yaw, 4), width=1.9, depth=1.6, height=2.4, doorWidth=1.1,
                                       stops=[dict(level=l, name=n, y=y) for l, n, y in stops]))

    def platform(self, a, b, s0, s1, y, floor_mat, name):
        """Platform between two tracks, its edges parallel to the cars. a, b: tracks and distances of the edges from them."""
        S, l = self.S, self.l
        s = np.arange(s0, s1 + 0.01, (s1 - s0) / 32)

        def line(track, off):
            q = l.tracks[track]
            u, v = F.to_st(q[:, 0], q[:, 1])
            o = np.argsort(u)
            return np.interp(s, u[o], v[o]) + off
        da, db = line(*a), line(*b)
        A, B = np.array([wp(u, y, v) for u, v in zip(s, da)]), np.array([wp(u, y, v) for u, v in zip(s, db)])
        A2, B2 = np.array([wp(u, y, v + 0.61) for u, v in zip(s, da)]), np.array([wp(u, y, v - 0.61) for u, v in zip(s, db)])
        up = lambda P, h: np.c_[P[:, 0], np.full(len(P), h), P[:, 2]]
        f = np.cross(A[1] - A[0], A2[0] - A[0])[1] < 0
        S.strip(PLAT, "tactile_yellow", A, A2, flip=f, tag="concrete")
        S.strip(PLAT, floor_mat, A2, B2, flip=f, tag="concrete")
        S.strip(PLAT, "tactile_yellow", B2, B, flip=f, tag="concrete")
        for P, side in ((A, -1), (B, 1)):
            n = F.SN * side
            q = np.cross(P[1] - P[0], (0, 1, 0))
            S.strip(PLAT, "concrete_smooth", up(P, F.BALLAST), P, flip=q[0] * n[0] + q[2] * n[1] < 0, tag="concrete")
        for k, sg in ((0, -1), (-1, 1)):
            q = [up(A, F.BALLAST)[k], up(B, F.BALLAST)[k], B[k], A[k]]
            m = np.cross(q[1] - q[0], q[2] - q[1])
            S.flat(PLAT, "concrete_smooth", q if (m[0] * F.ST[0] + m[2] * F.ST[1]) * sg > 0 else q[::-1])
            S.cquad(K, *q, "concrete")
            # steps down to the track bed behind a gate-wide gap in the railing
            mid = (da[k] + db[k]) / 2
            n = int(math.ceil((y - F.BALLAST) / 0.178))
            run = (n - 1) * 0.28
            stair(S, PLAT, "concrete_smooth", wp(s[k] + sg * (run - 0.03), F.BALLAST, mid), dirw(-sg, 0), 1.5, y - F.BALLAST, 0.28, n, sides="solid", nosing="tactile_yellow")
            for lo, hi in ((da[k] + 0.1, mid - 0.8), (mid + 0.8, db[k] - 0.1)):
                railing(S, PLAT, "metal_galvanized", [wp(s[k] - sg * 0.08, y, lo), wp(s[k] - sg * 0.08, y, hi)])
        return s, da, db

    def platforms(self):
        """Island platforms of the Orange Line and of tracks 1 and 3, with their canopies outside the building."""
        S = self.S
        oy, cy = F.ORANGE_PLATFORM, F.HIGH_PLATFORM
        so, oa, ob = self.platform(("orange2", 1.58), ("orange1", -1.58), -32.1, 93.0, oy, "paver_grey", "Orange Line")
        sc, ca, cb = self.platform(("rail3", 1.72), ("rail1", -1.72), -31.8, 92.8, cy, "concrete_sidewalk", "Commuter rail")
        # gabled canopies on white curved arms
        for s0, s1, mid, half, y in ((-29.0, 23.6, lambda s: np.interp(s, so, (oa + ob) / 2), 4.4, oy), (-29.0, 23.6, lambda s: np.interp(s, sc, (ca + cb) / 2), 3.3, cy)):
            h = y + 3.55
            sv = np.linspace(s0, s1, 6)
            ridge = np.array([wp(s, h + 0.55, mid(s)) for s in sv])
            for sg in (-1, 1):
                eave = np.array([wp(s, h, mid(s) + sg * half) for s in sv])
                f = np.cross(ridge[1] - ridge[0], eave[0] - ridge[0])[1] < 0
                S.strip(PLAT, "roof_membrane", ridge, eave, flip=f, tag="metal")
                S.strip(PLAT, "metal_white", ridge - (0, 0.09, 0), eave - (0, 0.09, 0), flip=not f)
                S.beam(PLAT, "metal_white", eave[0] - (0, 0.04, 0), eave[-1] - (0, 0.04, 0), 0.1, 0.16)
            for s in np.arange(s0 + 3, s1 - 1, 11.5):
                c = wp(s, 0, mid(s))
                column(S, PLAT, "metal_white", c[0], c[2], y, h + 0.45, 0.12, 12, tag="metal")
                for sg in (-1, 1):
                    S.tube(PLAT, "metal_white", [wp(s, h - 1.0 + q * 1.05, mid(s) + sg * (half - 0.3) * math.sin(q * math.pi / 2)) for q in np.linspace(0, 1, 6)], 0.05, 6)
            for s in np.arange(s0 + 6, s1, 8.0):
                self.lamp(PLAT, s, h + 0.3, mid(s) + 0.9, 5.0, 12)
        # lights under the deck, name boards, seats
        for s in np.arange(27, 92, 8.0):
            for d in (2.6, 10.2):
                self.lamp(PLAT, s, SOFFIT - 0.02, d, 4.5, 11)
            for d in (20.6, 26.0):
                self.lamp(PLAT, s, SOFFIT - 0.02, d, 4.0, 10)
        for s in np.arange(-24, 92, 14.5):
            for y, mid, bg in ((oy, np.interp(s, so, (oa + ob) / 2), "train_orange"), (cy, np.interp(s, sc, (ca + cb) / 2), "train_purple")):
                if any(o[0] - 0.8 < s < o[1] + 0.8 and o[2] < mid < o[3] for o in OPENINGS) or 46 < s < 56:
                    continue
                for sg in (-1, 1):
                    S.box(PLAT, "metal_brushed", wp(s + sg * 0.9, y + 1.25, mid), (0.03, 1.25, 0.03), yaw=YAW, tag="metal")
                self.sign(PLAT, wp(s, y + 2.2, mid), dirw(1, 0), "RUGGLES", bg, "metal_white", 0.5, 2.0)
        for s, d, y in ((-20, 6.6, oy), (-6, 6.4, oy), (12, 6.3, oy), (47.4, 3.9, oy), (57.5, 8.9, oy), (80, 6.2, oy), (-9, 23.2, cy), (3, 23.2, cy), (57.8, 23.2, cy), (82, 23.0, cy)):
            for k in (-1, 1):
                p = wp(s, y, d + k * 0.36)
                S.put(PLAT, "bench_campus", *p, dir_yaw(*dirw(0, k)))
            q = wp(s + 1.6, y, d)
            S.put(PLAT, "trash_bin", *q, YAW)
            S.add_loot(K, *wp(s - 1.7, y, d), YAW)
        for s, d, y in ((44.5, 4.0, oy), (58.8, 4.0, oy), (76.5, 6.2, oy), (47.0, 21.6, cy), (78, 24.8, cy)):
            S.add_loot(K, *wp(s, y, d), YAW + 1.6)
        self.room("Orange Line platform", "platform", -1, (-32, 93, 1.5, 11.2), oy, 3.0, 6)
        self.room("Commuter rail platform", "platform", -1, (-32, 93, 19.8, 26.8), cy, 3.0, 6)

    def bus_platform(self):
        """Covered waiting area beside the upper busway: white portal frames, flat roof, railing towards the tracks."""
        S = self.S
        roof = F.srect(8.4, 122.6, -10.9, -1.35).difference(self.strip_poly(6.2, -30, AL))
        S.prism(BUS, "roof_membrane", roof, 7.6, 7.95, side="metal_white", tag="metal", angle=YAW)
        S.prism(BUS, "metal_white", roof, 7.6, 7.95, top=False, bottom=True, walls=False, tag="metal", angle=YAW)
        for s in np.linspace(9.2, 121.8, 9):
            inner = not 24 < s < 93
            if self.strip_poly(6.4, -30, AL).contains(Point(*F.st(s, -9.8))):
                s += 6.5 if s > 80 else -6.5
            for d in (-9.75,) + ((-2.35,) if inner else ()):
                S.tube(BUS, "metal_white", [wp(s, Y1, d), wp(s, 7.6, d)], 0.11, 10, caps=False)
                S.cbox(K, wp(s, (Y1 + 7.6) / 2, d), (0.1, (7.6 - Y1) / 2, 0.1), YAW, "metal")
            S.beam(BUS, "metal_white", wp(s, 7.42, -10.6), wp(s, 7.42, -1.5), 0.2, 0.34)
        for s in np.arange(13, 121, 9.0):
            if roof.buffer(-0.6).contains(Point(*F.st(s, -5.4))):
                self.lamp(BUS, s, 7.6, -5.4, 7.0, 13)
        # towards the tracks outside the concourse
        for a, b in ((8.5, 24.1), (92.9, 122.5)):
            self.box(BUS, "concrete_panel", (a, b), (Y1 - 0.63, Y1 + 1.05), (-2.12, -1.9), tag="concrete")
            n = max(1, int(round((b - a) / 2.4)))
            for k in range(n):
                p, q = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
                self.box(BUS, "metal_white", (p - 0.03, p + 0.03), (Y1 + 1.05, Y1 + 2.5), (-2.05, -1.98), skip="-y")
                self.glass(BUS, F.st(p + 0.04, -2.01), F.st(q - 0.04, -2.01), Y1 + 1.07, Y1 + 2.45)
        for s in (12.5, 19.5, 34, 41, 53, 58, 97.5, 104, 112, 118.5):
            p = wp(s, Y1, -2.55 if not 24 < s < 93 else -2.1)
            S.put(BUS, "bench_campus", *p, dir_yaw(*dirw(0, -1)))
            if int(s) % 2:
                S.add_loot(K, *wp(s + 1.5, Y1, -3.0), dir_yaw(*dirw(0, -1)))
        for s in (15.8, 44, 68.5, 108):
            S.put(BUS, "trash_bin", *wp(s, Y1, -2.4), YAW)
        for s, w in ((16, "SHUTTLES"), (38, "NORTHEASTERN UNIV"), (100, "BUSES")):
            self.sign(BUS, wp(s, 6.7, -6.0), dirw(0, 1), w, "metal_black", "metal_white", 0.42)
        self.room("Ruggles upper busway", "busway", 1, (8.4, 122.6, -10.3, -1.3), Y1, 7.6, 5)

    def lobby(self):
        """Way in from Forsyth Street under the busway: roof, dark tile, stair and escalators to the concourse."""
        S, l = self.S, self.l
        b = l.busway
        f = lambda xz: b.height(xz[:, 0], xz[:, 1])
        hole = l.passage
        over, road = b.poly().intersection(hole), b.poly(-4.1, 4.1)
        dn = lambda g: shapely.segmentize(g, 2.5)
        S.prism(SHELL, "asphalt", dn(over.intersection(road)), 0, 0, slope=f, walls=False, tag="asphalt", angle=YAW, C=(255, 60, 0, 128))
        strips = over.difference(road)
        S.prism(SHELL, "concrete_sidewalk", dn(strips), 0, 0.2, slope=f, walls=False, tag="concrete", angle=YAW)
        for d in (1,):
            e = shapely.line_merge(strips.boundary.intersection(road.buffer(0.02)))
            for g in shapely.get_parts(e):
                if g.geom_type == "LineString" and g.length > 0.2:
                    q = np.array(dn(g).coords)
                    m, u = (q[0] + q[1]) / 2, unit(q[1] - q[0])
                    S.strip(SHELL, "granite_curb", np.c_[q[:, 0], f(q), q[:, 1]], np.c_[q[:, 0], f(q) + 0.2, q[:, 1]], flip=not road.contains(Point(m + np.array([-u[1], u[0]]) * 0.1)))
        ceil = 2.95
        S.prism(SHELL, "concrete_smooth", over, ceil, ceil, top=False, bottom=True, walls=False, tag="concrete", angle=YAW, C=(200, 30, 0, 128))
        under = F.srect(71.9, 92.6, -10.35, -2.3).difference(F.srect(LOBBY_STAIR[0] - 3.6, LOBBY_STAIR[0] + 1.62, LOBBY_STAIR[1] - 0.1, LOBBY_STAIR[2] - 0.03)).difference(lift_rect(LIFTS[3]))
        S.prism(BUS, "metal_white", under, ceil + 0.05, ceil + 0.05, top=False, bottom=True, walls=False, tag="concrete", angle=YAW, C=(215, 20, 0, 128))
        # front edge of the bus platform above the passage
        self.box(SHELL, "concrete_smooth", (72.0, 92.5), (ceil, Y1 - 0.02), (-10.38, -10.3), skip="+y-y+x")
        # glazed tile on the walls
        for s, d in (((81.36, 81.41), (-19.2, -10.3)), ((92.35, 92.4), (-19.2, -3.0)), ((72.12, 72.17), (-10.05, -3.0)), ((72.1, 81.4), (-10.1, -10.05)), ((72.1, 92.4), (-2.98, -2.93))):
            self.box(BUS, "brick_grey_glazed", s, (0.0, ceil), d, skip="-y+y", tag="tile", C=(200, 60, 0, 110))
            self.box(BUS, STEEL, (s[0] - 0.02, s[1] + 0.02), (1.0, 1.12), (d[0] - 0.02, d[1] + 0.02))
        # stair and two escalators
        m, d0, d1 = LOBBY_STAIR
        n, g = 21, (d1 - d0) / 20
        for s, w, esc in ((m + 0.35, 2.5, False), (m - 1.75, 1.15, True), (m - 3.0, 1.15, True)):
            stair(S, BUS, "metal_grey" if esc else "concrete_smooth", wp(s, 0, d0), dirw(0, 1), w, Y1, g, n, sides="solid", nosing="tactile_yellow", side_mat="metal_panel_silver", tag="metal" if esc else "concrete")
            for sg in (-1, 1):
                a, c = wp(s + sg * (w / 2 - 0.05), 0.18, d0), wp(s + sg * (w / 2 - 0.05), Y1, d1)
                if esc:
                    slope_glass(S, BUS, a, c, 0.9, 5)
                    S.tube(BUS, "rubber_black", np.array([a, c]) + (0, 0.94, 0), 0.045, 8)
                else:
                    railing(S, BUS, "metal_brushed", [a, c], 0.98, rails=(0.98, 0.55), post=2.2)
        s0, s1 = m - 3.6, m + 1.83
        self.guard(HALL_, [(s0, d1), (s0, d0 - 0.18), (s1, d0 - 0.18), (s1, d1)], Y1)
        for s, d in ((84.2, -16.4), (89.8, -16.4), (84.2, -12.6), (89.8, -12.6), (75.5, -6.6), (83.5, -8.9), (78.5, -8.9)):
            self.lamp(BUS, s, ceil, d, 4.5, 11)
        # Back to back, so that neither hides the other.
        self.sign(BUS, wp(87, 2.6, -11.5), dirw(-1, 0), "ORANGE LINE  COMMUTER RAIL  BUSES", "metal_black", "metal_white", 0.36, 4.9, both=False)
        self.sign(BUS, wp(87, 2.6, -11.42), dirw(1, 0), "FORSYTH STREET", "metal_black", "metal_white", 0.36, 4.9, both=False)
        S.put(BUS, "kiosk_info", *wp(82.0, 0, -14.6), dir_yaw(*dirw(1, 0)))
        S.put(BUS, "vending", *wp(73.0, 0, -8.6), dir_yaw(*dirw(1, 0)))
        S.put(BUS, "vending", *wp(73.0, 0, -7.4), dir_yaw(*dirw(1, 0)))
        S.add_loot(K, *wp(74.0, 0, -8.0), dir_yaw(*dirw(-1, 0)), "vending")
        S.add_loot(K, *wp(76.6, 0, -4.2), YAW)
        S.add_loot(K, *wp(91.3, 0, -8.6), YAW)
        S.put(BUS, "bench_campus", *wp(91.8, 0, -13.5), dir_yaw(*dirw(-1, 0)))
        self.room("Forsyth Street lobby", "lobby", 0, (72, 92.5, -19.4, -2.9), 0.0, 2.95)

    def front(self):
        """Wall towards Forsyth Street: four double doors, bronze letters, an arched window and a painting of our own."""
        S = self.S
        d0, d1, top = -19.72, -19.3, 11.4
        for s, y in (((76.0, 81.5), (-0.6, top)), ((92.5, 106.0), (-0.6, top)), ((81.5, 92.5), (2.95, top))):
            self.box(SHELL, "stucco_cream", s, y, (d0, d1), tag="concrete", skip="" if y[0] > 0 else "-y")
        self.box(SHELL, "metal_panel_bronze", (75.9, 106.1), (top, top + 0.14), (d0 - 0.08, d1 + 0.08), tag="metal")
        # doors
        w, gap = 1.9, (11.0 - 4 * 1.9) / 5
        S_in = dirw(0, 1)
        for k in range(5):
            a = 81.5 + k * (w + gap)
            self.box(BUS, "metal_black", (a, a + gap), (0, 2.95), (-19.62, -19.4), tag="metal", skip="-y+y")
            if k < 4:
                m = a + gap + w / 2
                S.doors[K].append(dict(id=0, kind="double", position=[round(float(v), 3) for v in wp(m, 0, -19.5)], yaw=round(dir_yaw(*S_in), 4), width=w, height=2.3, prefab="door_glass_double", exterior=True))
                self.box(BUS, "metal_black", (a + gap, a + gap + w), (2.32, 2.42), (-19.58, -19.42), tag="metal")
                self.glass(BUS, F.st(a + gap, -19.5), F.st(a + gap + w, -19.5), 2.42, 2.95)
        # lettering and picture are drawn as seen from the street: right is -s
        r3 = np.array([-F.ST[0], 0, -F.ST[1]])
        o = wp(87.0, 0, d0)
        g, _ = text("RUGGLES", 0.72, 0.18)
        self.decal(SHELL, "metal_panel_bronze", shapely.affinity.translate(g, 0, 3.25), o, r3, 0.05)
        arch = shapely.union_all([shapely.box(-3.2, 4.6, 3.2, 7.4), Point(0, 7.4).buffer(3.2, 24).intersection(shapely.box(-4, 7.4, 4, 11))])
        self.decal(SHELL, "metal_white", arch.buffer(0.16), o, r3, 0.02)
        panes = arch.difference(shapely.union_all([shapely.box(-3.3, y - 0.05, 3.3, y + 0.05) for y in np.arange(5.6, 10.7, 1.0)] + [shapely.box(x - 0.05, 4, x + 0.05, 11) for x in np.arange(-2.4, 2.5, 0.8)]))
        self.decal(SHELL, "glass_opaque", panes, o, r3, 0.035)
        # our own painting: bands of light that run like tracks into a winter sun over dark hills
        wall = shapely.union_all([shapely.box(-18.7, 0.4, -5.9, 11.1), shapely.box(5.9, 0.4, 10.7, 11.1), shapely.box(-5.9, 4.3, 5.9, 11.1)]).difference(arch.buffer(0.7))
        self.decal(SHELL, "world_paint_navy", wall, o, r3, 0.012)
        sun = Point(-11.5, 6.6)
        for k, (R, m) in enumerate(((3.6, "world_paint_teal"), (2.7, "world_paint_gold"), (1.8, "world_paint_red"), (1.05, "world_paint_cream"))):
            self.decal(SHELL, m, sun.buffer(R, 32).intersection(wall), o, r3, 0.018 + 0.006 * k)
        x = np.linspace(-19, 11, 61)
        for k, (y, a, m) in enumerate(((1.2, 0.55, "world_paint_teal"), (1.9, 0.62, "world_paint_cream"), (2.6, 0.7, "world_paint_red"), (3.3, 0.8, "world_paint_gold"), (9.6, 0.5, "world_paint_teal"), (10.3, 0.42, "world_paint_cream"))):
            line = LineString(np.c_[x, y + a * np.sin(x * 0.23 + 0.35 * k) + 0.10 * np.maximum(x - 2, 0)])
            self.decal(SHELL, m, line.buffer(0.17 + 0.03 * (k % 3), cap_style="flat").intersection(wall), o, r3, 0.045 + 0.005 * k)
        for s in (79, 87, 95, 102):
            p = wp(s, 10.2, d0 - 1.0)
            S.beam(SHELL, "metal_black", wp(s, 10.4, d0), wp(s, 10.4, d0 - 1.0), 0.05, 0.05)
            S.box(SHELL, "light_warm", p, (0.12, 0.05, 0.2), yaw=YAW)
            S.light(SHELL, p - (0, 0.1, 0), WARM, 14.0, 13)

    def lower(self):
        """Street level under the deck: rail wall with mesh, bus bays, the lean-to roof that is left at the north-east side."""
        S = self.S
        self.box(BUS, "concrete_panel", (24.4, 92.6), (0.0, 1.05), (34.25, 34.55), tag="concrete", skip="-y")
        p = np.array([wp(24.5, 0, 34.4), wp(92.5, 0, 34.4)])
        S.strip(BUS, "world_chain_link", p + (0, 1.05, 0), p + (0, SOFFIT, 0))
        S.cbox(K, (p[0] + p[1]) / 2 + (0, 2.1, 0), (0.03, 1.05, 34.0), YAW, "metal")
        for s in np.arange(24.6, 92.5, 3.4):
            S.box(BUS, "metal_galvanized", wp(s, 2.1, 34.4), (0.025, 1.05, 0.025), yaw=YAW, skip="-y+y")
        # lean-to roof over the outer bus lane
        a, b = 66.0, 92.5
        q = lambda s, d, y: wp(s, y, d)
        hi, lo = 7.3, 5.4
        up = [q(a, 61.2, hi), q(b, 61.2, hi), q(b, 75.4, lo), q(a, 75.4, lo)]
        up = up if np.cross(up[1] - up[0], up[2] - up[1])[1] > 0 else up[::-1]
        S.flat(BUS, "roof_membrane", up)
        S.flat(BUS, DECKING, [v - (0, 0.22, 0) for v in up[::-1]])
        S.cquad(K, *up, "metal")
        for u, v in zip(up, np.roll(np.array(up), -1, 0)):
            S.flat(BUS, "metal_white", [u - (0, 0.22, 0), u, v, v - (0, 0.22, 0)], double=True)
        for s in np.linspace(a + 1, b - 1, 4):
            x, z = F.st(s, 74.4)
            column(S, BUS, "concrete_smooth", x, z, -0.1, lo + 0.0, 0.3, 14)
            S.beam(BUS, STEEL, q(s, 61.2, hi - 0.45), q(s, 75.2, lo - 0.42), 0.2, 0.4)
            x, z = F.st(s, 60.4)
            S.tube(BUS, STEEL, [(x, Y1, z), (x, hi - 0.3, z)], 0.14, 10)
        for s in np.arange(28, 92, 9.0):
            for d in (42.6, 56.8):
                self.lamp(BUS, s, SOFFIT - 0.02, d, 4.5, 11)
        for s in (72, 82, 90):
            self.lamp(BUS, s, 6.2, 66.5, 6.0, 13)
        low = self.low
        for s, w in ((30, "BUS BAY 1"), (41, "BUS BAY 2"), (60, "BUS BAY 3"), (71, "BUS BAY 4"), (82, "BUS BAY 5")):
            self.sign(BUS, wp(s, 2.7, 56.8), dirw(0, 1), w, "tactile_yellow", "metal_black", 0.34)
            S.put(BUS, "bench_campus", *low(s + 2.6, 57.3), dir_yaw(*dirw(0, -1)))
            S.add_loot(K, *low(s + 4.4, 57.3), dir_yaw(*dirw(0, -1)))
        for s, d in ((39.4, 57.4), (66.5, 57.4), (45, 41.9), (75, 41.9)):
            S.put(BUS, "trash_bin", *low(s, d), YAW)
        for s in (31.5, 36.5, 71, 77):
            S.put(BUS, "bench_campus", *wp(s, 0, 35.3), dir_yaw(*dirw(0, 1)))
        S.add_loot(K, *wp(48, 0, 36.2), YAW)
        S.add_loot(K, *wp(80, 0, 36.0), YAW)
        self.room("Ruggles lower busway", "busway", 0, (24.4, 92.6, 34.6, 60.5), 0.0, SOFFIT, 3)

    # ---- inside the concourse --------------------------------------------------------------------------------------
    def gates(self, a, b, lanes, bg):
        """Fare gates with open lanes between two points (s, d); glass closes what is left of the line."""
        S = self.S
        a, b = np.array(a, float), np.array(b, float)
        L, u = np.linalg.norm(b - a), (b - a) / np.linalg.norm(b - a)
        w = lanes * 1.3 + 0.3
        lead = (L - w) / 2
        if lead > 0.4:
            self.guard(HALL_, [a, a + u * (lead - 0.1)], Y1)
            self.guard(HALL_, [b - u * (lead - 0.1), b], Y1)
        yaw = dir_yaw(*dirw(*u))
        for k in range(lanes + 1):
            c = a + u * (lead + 0.15 + k * 1.3)
            S.box(HALL_, "metal_brushed", wp(c[0], Y1 + 0.52, c[1]), (0.75, 0.52, 0.13), yaw=yaw, tag="metal", skip="-y")
            S.box(HALL_, "plastic_black", wp(c[0], Y1 + 1.06, c[1]), (0.72, 0.02, 0.11), yaw=yaw)
            for sg in (-1, 1):
                q = wp(c[0], Y1 + 1.09, c[1]) + np.array([math.cos(yaw), 0, math.sin(yaw)]) * 0.55 * sg
                S.box(HALL_, "screen_on", q, (0.09, 0.02, 0.07), yaw=yaw)

    def fit_out(self):
        S = self.S
        f = lambda s, d: wp(s, Y1, d)
        # paid area of the Orange Line
        self.gates((74.0, 0.2), (74.0, 13.2), 8, "train_orange")
        self.guard(HALL_, [(74.0, 13.2), (64.2, 13.2)], Y1)
        self.guard(HALL_, [(62.4, 13.2), (27.0, 13.2), (27.0, -0.6)], Y1)
        # paid area of tracks 1 and 3
        self.guard(HALL_, [(43.4, 20.0), (61.9, 20.0)], Y1)
        self.guard(HALL_, [(43.4, 20.0), (43.4, 21.7)], Y1)
        self.guard(HALL_, [(61.9, 20.0), (61.9, 21.7)], Y1)
        self.guard(HALL_, [(43.4, 24.9), (43.4, 28.2)], Y1)
        self.guard(HALL_, [(61.9, 24.9), (61.9, 28.2)], Y1)
        self.gates((43.4, 28.2), (61.9, 28.2), 5, "train_purple")
        # signs
        for s, d, r, w, bg in ((75.5, 6.8, (0, 1), "ORANGE LINE", "train_orange"), (73.0, 6.8, (0, -1), "EXIT  FORSYTH ST  BUSES", "metal_black"), (52.6, 29.4, (-1, 0), "COMMUTER RAIL  TRACKS 1 & 3", "train_purple"),
                               (79.8, 33.6, (0, 1), "COMMUTER RAIL  TRACK 2", "train_purple"), (60.6, 36.4, (-1, 0), "LOWER BUSWAY", "metal_black"), (78.0, 1.2, (1, 0), "FORSYTH STREET  UPPER BUSWAY", "metal_black"),
                               (45.0, 54.4, (-1, 0), "BUS ISLAND", "metal_black")):
            c = wp(s, Y1 + 2.95, d)
            self.sign(HALL_, c, dirw(*r), w, bg, "metal_white", 0.46, lit=True)
            for sg in (-1, 1):
                v = np.array([*dirw(*r)]) * 1.2 * sg
                S.beam(HALL_, "metal_grey", c + (v[0], 0.2, v[1]), c + (v[0], CEIL - Y1 - 2.95, v[1]), 0.025, 0.025)
        # shops along the north-east wall: shutters, one open coffee counter
        for k, (d0, d1) in enumerate(((9.0, 14.8), (15.2, 21.8), (22.2, 28.6), (45.0, 51.5))):
            s0 = 88.3
            open_ = k == 1
            for d in (d0, d1):
                self.box(HALL_, STEEL, (s0, 92.6), (Y1, CEIL), (d - 0.08, d + 0.08), tag="metal", skip="-y+y")
            self.box(HALL_, STEEL, (s0 + 0.01, s0 + 0.12), (Y1 + 2.7, CEIL), (d0 + 0.08, d1 - 0.08), tag="metal", skip="+y+x-x")
            if not open_:
                n = 24
                A = np.array([wp(s0 + 0.05 + 0.02 * (i % 2), Y1 + 2.7 * i / n, d0 + 0.08) for i in range(n + 1)])
                B = np.array([wp(s0 + 0.05 + 0.02 * (i % 2), Y1 + 2.7 * i / n, d1 - 0.08) for i in range(n + 1)])
                g = np.cross(A[1] - A[0], B[0] - A[0])
                S.strip(HALL_, "metal_galvanized", A, B, flip=g[0] * F.ST[0] + g[2] * F.ST[1] < 0)
                S.cbox(K, wp(s0 + 0.08, Y1 + 1.35, (d0 + d1) / 2), ((d1 - d0) / 2, 1.35, 0.08), YAW, "metal")
                continue
            m = (d0 + d1) / 2
            for q in (-1.9, 0.0):
                S.put(HALL_, "counter_food", *f(s0 + 1.0, m + q), dir_yaw(*dirw(-1, 0)))
            S.put(HALL_, "register", *f(s0 + 1.0, m + 1.5) + (0, 0.0, 0), dir_yaw(*dirw(-1, 0)))
            self.box(HALL_, "wood_panel_oak", (92.1, 92.5), (Y1, Y1 + 2.7), (d0 + 0.1, d1 - 0.1), tag="wood", skip="-y")
            for q in (-2.2, 0, 2.2):
                self.box(HALL_, "screen_on", (92.05, 92.1), (Y1 + 1.75, Y1 + 2.45), (m + q - 0.6, m + q + 0.6))
            self.box(HALL_, "wood_panel_walnut", (s0 - 0.06, s0), (Y1 + 2.75, Y1 + 3.45), (d0 + 0.1, d1 - 0.1))
            g, _ = text("HARBOR BEAN COFFEE", 0.34, 0.17)
            self.decal(HALL_, "metal_white", g, wp(s0 - 0.06, Y1 + 2.93, m), np.array([F.SN[0], 0, F.SN[1]]) * -1, 0.012)
            self.lamp(HALL_, 90.4, Y1 + 2.95, m - 1.5, 4.0, 8, color=WARM)
            self.lamp(HALL_, 90.4, Y1 + 2.95, m + 1.5, 4.0, 8, color=WARM)
            self.box(HALL_, DECKING, (s0 + 0.12, 92.5), (Y1 + 2.95, Y1 + 3.05), (d0 + 0.08, d1 - 0.08))
            S.add_loot(K, *f(91.2, m - 2.4), dir_yaw(*dirw(1, 0)))
            S.add_loot(K, *f(91.2, m + 1.0), dir_yaw(*dirw(1, 0)))
            self.room("Harbor Bean Coffee", "cafe", 1, (s0, 92.6, d0, d1), Y1, Y1 + 2.95)
        for s, d in ((86.2, 16.6), (86.4, 19.8)):
            S.put(HALL_, "table_cafe", *f(s, d))
            for a in (0.4, 3.5):
                S.put(HALL_, "chair_cafe", *(f(s, d) + (math.sin(a) * 0.62, 0, -math.cos(a) * 0.62)), a + math.pi)
        # round service booth with a green band
        x, z = F.st(70.6, 16.6)
        for r, y0, y1, m in ((1.45, 0, 1.05, "metal_white"), (1.47, 1.05, 1.22, "train_green"), (1.55, 2.35, 2.75, "metal_white")):
            S.tube(HALL_, m, [(x, Y1 + y0, z), (x, Y1 + y1, z)], r, 20)
        ang = np.linspace(0, 2 * math.pi, 13)
        for a, b in zip(ang[:-1], ang[1:]):
            self.glass(HALL_, (x + math.cos(a) * 1.4, z + math.sin(a) * 1.4), (x + math.cos(b) * 1.4, z + math.sin(b) * 1.4), Y1 + 1.22, Y1 + 2.35)
        S.cbox(K, (x, Y1 + 0.6, z), (1.3, 0.62, 1.3), 0.4, "metal")
        S.light(HALL_, (x, Y1 + 2.2, z), NEUTRAL, 3.0, 7)
        # upright stone of our own on a low plinth
        x, z = F.st(56.5, 32.6)
        S.box(HALL_, "granite_dark", (x, Y1 + 0.1, z), (0.7, 0.1, 0.7), yaw=YAW + 0.3, tag="concrete", skip="-y")
        prof = [(0.0, 0.42, 0.24, 0.0), (0.5, 0.46, 0.27, 0.05), (1.05, 0.38, 0.23, 0.12), (1.55, 0.27, 0.18, 0.10), (1.95, 0.12, 0.10, 0.02)]
        rings = [[(x + math.cos(a) * w * (1 + 0.12 * math.sin(3 * a + h)) + o, Y1 + 0.2 + h, z + math.sin(a) * t) for a in np.linspace(0, 2 * math.pi, 9)] for h, w, t, o in prof]
        for a, b in zip(rings[:-1], rings[1:]):
            S.strip(HALL_, "granite_grey", np.array(a), np.array(b), flip=True)
        S.flat(HALL_, "granite_grey", rings[-1][:-1][::-1])
        S.cbox(K, (x, Y1 + 1.1, z), (0.36, 0.9, 0.24), 0.0, "concrete")
        # hanging work along the vault: coloured rods that rise and fall like a wave
        for k, t in enumerate(np.arange(14, 62, 0.8)):
            y = SPRING + 1.9 + 0.9 * math.sin(t * 0.29)
            w = 1.5 * math.cos(t * 0.21)
            a, b = self.at(t, w - 0.9, y + 0.25 * math.sin(t)), self.at(t, w + 0.9, y - 0.25 * math.sin(t))
            S.tube(HALL_, ("world_paint_gold", "world_paint_red", "world_paint_teal", "world_paint_cream")[k % 4], [a, b], 0.045, 6)
            if k % 3 == 0:
                S.tube(HALL_, "metal_grey", [(a + b) / 2, self.at(t, w, SPRING + math.sqrt(RAD ** 2 - w * w) - 0.05)], 0.008, 4, caps=False)
        # dome pendants under the ribs
        for t in np.arange(7, AL - 3, 6.5):
            for w in (-2.4, 2.4):
                p = self.at(t, w, SPRING + 0.35)
                S.tube(HALL_, "metal_grey", [p, self.at(t, w, SPRING + 4.8)], 0.015, 5, caps=False)
                S.tube(HALL_, STEEL, [p, p + (0, 0.28, 0)], 0.3, 12)
                S.box(HALL_, "light_warm", p - (0, 0.03, 0), (0.18, 0.03, 0.18))
                S.light(HALL_, p - (0, 0.1, 0), NEUTRAL, 9.0, 13)
        # furniture and loot
        free = self.floor.buffer(-0.6)
        for s, d, r in ((25.6, 16, (1, 0)), (25.6, 19, (1, 0)), (25.6, 31, (1, 0)), (25.6, 34.4, (1, 0)), (25.6, 46, (1, 0)), (39, 44.6, (0, 1)), (72.0, 30.6, (-1, 0)), (86.0, 31, (-1, 0)), (91.6, 41.6, (-1, 0)), (91.6, 55, (-1, 0))):
            if free.contains(Point(*F.st(s, d))):
                S.put(HALL_, "bench_campus", *f(s, d), dir_yaw(*dirw(*r)))
        for s, d in ((25.4, 24.2), (25.4, 25.5), (25.4, 40.5)):
            S.put(HALL_, "vending", *f(s + 0.3, d), dir_yaw(*dirw(1, 0)))
            S.add_loot(K, *f(s + 1.3, d), dir_yaw(*dirw(-1, 0)), "vending")
        for s, d in ((77.6, 14.4), (66.4, 41.6), (45.8, 34.6)):
            S.put(HALL_, "kiosk_info", *f(s, d), YAW + 1.2)
        for s, d, k in ((25.6, 21.6, "bin"), (91.6, 32.8, "bin"), (91.7, 43.4, "bin")):
            S.add_loot(K, *f(s, d), dir_yaw(*dirw(1 if s > 50 else -1, 0)), k)
        for s, d in ((25.5, 37.2), (79.4, 20.6), (69.2, 45.0), (86.8, 24.8)):
            S.put(HALL_, "trash_bin", *f(s, d), YAW)
        for s, d in ((29, 11), (45, 11.4), (58, 1.4), (70.5, 11.6), (30.5, 28), (38.5, 33), (47, 31.6), (66.8, 27), (76.4, 26.4), (86.8, 6.0), (89, 53.8), (70.4, 52.6), (32, 53.6), (60.6, 55.4), (78.8, 41.0), (43.4, 46.6), (55.6, 45.4)):
            if free.contains(Point(*F.st(s, d))):
                S.add_loot(K, *f(s, d), self.rng.uniform(0, 6.28))
        for s, d in ((38, 50.6), (60, 51.4), (75, 48.5), (34, 40.4)):          # something to hide behind in the open middle
            S.put(HALL_, "barrier", *f(s, d), YAW + self.rng.uniform(-0.6, 0.6))
            S.put(HALL_, "cone", *f(s + 1.7, d + 0.4), 0.3)
        self.room("Ruggles concourse", "concourse", 1, (24.4, 92.6, -1.3, 60.5), Y1, 15.2, 3)

    def low(self, s, d):
        """A point on the ground below the hall and in the yard: the road there lies 15 cm lower than the walks."""
        x, z = F.st(s, d)
        return x, self.S.furniture.p.y(x, z), z

    def yard(self):
        """Construction site at the broken end: soil heaps, barriers, a drill rig and a fence with two gaps."""
        S = self.S
        import outdoor_rail
        r = S.rail
        low, garage = self.low, self.l.plans["renaissance_garage"].footprint.buffer(0.7)      # the garage stands in the eastern half
        for s, d, R, h in ((31.5, 77, 3.2, 1.7), (38.5, 85.5, 2.4, 1.2), (30.5, 88.5, 2.0, 1.0), (43.5, 76.6, 1.9, 0.9)):
            r.heap(np.array(F.st(s, d)), R, h, "dirt", 0.0)
            q = next((v for v in ((s + R + 0.8, d + 0.6), (s - R - 0.8, d - 0.4))[::-1 if s == 31.5 else 1] if not garage.contains(Point(F.st(*v)))), None)
            if q:
                S.add_loot(K, *low(*q), YAW)
        x, y, z = low(31.0, 95.0)
        B.excavator(S, BUS, x, y, z, YAW + 2.2, -0.6)
        # broken stumps of the old columns
        for s, d, h in ((40, 72.5, 1.3), (47, 73.0, 0.7), (54, 72.0, 2.2)):
            x, z = F.st(s, d)
            S.tube(BUS, "concrete_board", [(x, -0.2, z), (x + 0.06, h, z)], 0.45, 12)
            S.cbox(K, (x, h / 2, z), (0.4, h / 2, 0.4), 0.0, "concrete")
            for a in np.linspace(0, 6.28, 7)[:-1]:
                S.tube(BUS, "world_weathering_steel", [(x + math.cos(a) * 0.32, h - 0.05, z + math.sin(a) * 0.32), (x + math.cos(a) * 0.42, h + 0.55, z + math.sin(a) * 0.36)], 0.014, 5)
        # drill rig
        x, z = F.st(37.6, 77.8)
        S.box(BUS, "metal_black", (x, 0.45, z), (1.5, 0.45, 2.2), yaw=YAW + 0.5, tag="metal")
        S.box(BUS, "tactile_yellow", (x, 1.55, z), (1.2, 0.65, 1.7), yaw=YAW + 0.5, tag="metal")
        c, s_ = math.cos(YAW + 0.5), math.sin(YAW + 0.5)
        m = np.array([x + s_ * 2.0, 0, z - c * 2.0])
        S.beam(BUS, "metal_grey", m + (0, 0.3, 0), m + (0, 11.5, 0), 0.42, 0.42, tag="metal")
        S.tube(BUS, "metal_galvanized", [m + (s_ * 0.35, 0.0, -c * 0.35), m + (s_ * 0.35, 10.5, -c * 0.35)], 0.14, 10)
        S.beam(BUS, "metal_grey", np.array([x, 1.9, z]), m + (0, 6.0, 0), 0.16, 0.16)
        for s, d, y in ((28.5, 71.5, 0.4), (36, 70.6, 0.0), (44, 70.8, 0.1), (57.5, 71.2, -0.1), (59.5, 73.6, 1.4), (34.6, 91.0, 1.3)):
            S.put(BUS, "barrier", *low(s, d), YAW + math.pi / 2 + y)


def build(S, layout, ground):
    st = Station(S, layout)
    st.build()
    return st
