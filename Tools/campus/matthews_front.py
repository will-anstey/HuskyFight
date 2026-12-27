"""Matthews Arena: entrance hall, lobby, ticket office and the brick pavilion on St. Botolph Street. See matthews.py."""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union

import matthews_plan as M
from interior_geom import rect, triangulate
from matthews_base import *  # noqa: F401,F403
from matthews_base import lathe

XA, XB, ZE, ZV = 41.25, 51.85, 13.2, -26.5          # lobby: hall side, outer side, end wall, step up to the entrance hall
XM, SPAN = (XA + XB) / 2, (XB - XA) / 2
SPRING, CROWN, HIGH = L + 3.9, L + 5.2, 10.6        # the flat vault; ceiling of the entrance hall
RV = (SPAN ** 2 + (CROWN - SPRING) ** 2) / (2 * (CROWN - SPRING))
BAYS = [-24.0, -18.667, -13.333, -8.0, -2.667, 2.667, 8.0]
RIBS = [5.333 * k for k in range(-4, 3)]
FX, FZ, FTOP = 45.0, M.FRONT[1], 11.4               # pavilion: axis, front, top
DECK, HTOP = 7.2, 8.0                               # head building
WHITE, TRIM, CREAM = "plaster_cream", "bld_gold", "bld_terracotta"
GREY = "brick_grey_glazed"
EAST = (XA, 13.8, 48.35, 23.6)                      # hall in front of the east stair


def bow(r=RV, n=14):
    """Line of the vault: (s, y) from left to right."""
    a = math.asin(SPAN / RV)
    return [(r * math.sin(t), CROWN - RV + r * math.cos(t)) for t in np.linspace(-a, a, n + 1)]


class Front(Base):
    OPEN = dict(hall=45.0, front=60.0, annex=45.0)       # beyond this the doorways are closed, the inside is no longer drawn

    def lobby(self):
        key = "lobby"
        m, B, C, o = self.m(key, "lobby", 70.0, 1), self.B, self.C, self.ext["front"]
        self.flat(m, "int_terrazzo_warm", unary_union([rect(XA, -37.05, XB, ZE), rect(38.1, -37.05, XA, -24.5), *[rect(40.8, z - 1.2, XA, z + 1.2) for z in PORTAL], *[rect(40.8, s * 19.45 - 0.575, XA, s * 19.45 + 0.575) for s in (-1, 1)], rect(42.6, ZE, 43.8, 13.8)]), L, True, TILE)
        # flat vault on transverse arches
        v = np.array(bow())
        for (a, ya), (b, yb) in zip(v, v[1:]):
            k = [np.array([-x / RV, -(y - CROWN + RV) / RV, 0]) for x, y in ((a, ya), (b, yb))]
            p = [(XM + a, ya, ZV), (XM + b, yb, ZV), (XM + b, yb, ZE), (XM + a, ya, ZE)]
            nr = [k[0], k[1], k[1], k[0]]
            m.tris(WHITE, p, nr, [(a, 0), (b, 0), (b, ZE - ZV), (a, ZE - ZV)], m._wind(p, nr, [(0, 1, 2), (0, 2, 3)]))
            C.quad(*p, CONC)
        band = Polygon(bow() + bow(RV - 0.18)[::-1])
        for z in RIBS + [ZV + 0.25]:
            vsolid(m, WHITE, band, (XM, z), (0.0, -1.0), -0.25, 0.25, True)
            for x, s in ((XA, 1), (XB, -1)):
                self.solid(m, WHITE, x, z - 0.27, x + s * 0.16, z + 0.27, L, SPRING - 0.42, "tb")
                self.solid(m, "granite_grey", x, z - 0.31, x + s * 0.20, z + 0.31, L, L + 0.32, "b", col=False)
                for y, d in ((SPRING - 0.42, 0.20), (SPRING - 0.30, 0.25), (SPRING - 0.14, 0.31)):      # capital in three steps
                    self.solid(m, TRIM, x, z - 0.24 - d / 3, x + s * d, z + 0.24 + d / 3, y, y + 0.14, col=False)
        # wall towards the ice hall: ways in, pictures above them
        ways = [(ZE - z - 1.2, ZE - z + 1.2, L, L + 2.5) for z in PORTAL] + [(ZE + 19.45 - 0.575, ZE + 19.45 + 0.575, L, L + 2.2)]
        m.face(WHITE, (XA, ZE), (XA, M.HALL[1]), L, SPRING, sorted(ways), 0.0)
        for i, z in enumerate(PORTAL):
            self.lunette(m, (XA, z), (1.0, 0.0), L + 2.66, i)
        for z, t in ((PORTAL[0], "SECTIONS 1 - 20"), (PORTAL[1], "SECTIONS 1 - 20"), (-19.45, "BALCONY  31 - 56")):
            self.write(m, t, (XA, z), (1, 0), L + (2.36 if z == -19.45 else 2.585), 0.10, "int_text_accent")
        for z in (-13.333, -2.667, 2.667):
            B.prop("trophy_case", XA + 0.27, z, PI / 2, L, key)
        # end wall with two counters and the way to the east stair
        shape = Polygon([(-SPAN, L), (SPAN, L), *bow()[::-1]])
        vpoly(m, WHITE, shape.difference(rect(XM - 43.8, L, XM - 42.6, L + 2.2)), (XM, ZE), (0.0, -1.0))
        self.wx(ZE, XA, XB, -1, L, SPRING, 0.4, None, None, [(42.6, 43.8, L, L + 2.2)])
        for x in (46.3, 50.0):
            B.prop("stand_concession", x, ZE - 0.66, 0.0, L, key)
            B.light(x, L + 2.3, ZE - 1.7, key, 3.0, 5.0, (1.0, 0.86, 0.66), (1.6, 0.3))
        for z in BAYS:                                                              # white bowls on rods
            y = L + 3.55
            lathe(m, "light_warm", XM, z, [(0.34, y + 0.10), (0.33, y + 0.02), (0.27, y - 0.08), (0.15, y - 0.15), (0.0, y - 0.17)], 16)
            m.cylinder("brass", XM, z, y + 0.10, y + 0.14, 0.35, 16)
            m.beam("brass", (XM, y + 0.12, z), (XM, CROWN, z), 0.025, 0.025, "e")
            B.light(XM, y - 0.24, z, key, 13.0, 12.0, (1.0, 0.91, 0.78), (0.6, 0.6))
        for z in (-16.0, -5.333, 10.0):
            B.prop("bench_campus_wood", XB - 0.48, z, -PI / 2, L, key)
        self.room("Lobby", "lobby", 1, rect(XA, ZV, XB, ZE), L, L + 5)
        self.head(m, o)
        self.entrance(m)
        self.east()

    def lunette(self, m, p, n, y, i):
        """Half-round painting of our own above a way in: a frozen harbour by night, or a winter morning in the hills."""
        r, f = 1.02, lambda g, mat, d: vpoly(m, mat, g.intersection(Polygon(arc(0, y, r))), p, n, d)
        vsolid(m, TRIM, Polygon(arc(0, y, r + 0.08) ).union(rect(-r - 0.08, y - 0.07, r + 0.08, y)).difference(Polygon(arc(0, y, r))), p, n, 0.0, 0.05)
        sky, far, near = (("int_wall_navy", "int_wall_slate", "bld_sign_white"), ("int_wall_sky", "int_wall_petrol", "bld_sign_white"))[i]
        f(rect(-2, y, 2, y + 2), sky, 0.010)
        f(disc(-0.35 if i else 0.42, y + 0.66, 0.13, 20), "int_wall_mustard" if i else "bld_sign_white", 0.014)
        f(Polygon([(-1.1, y), (-1.1, y + 0.36), (-0.7, y + 0.52), (-0.36, y + 0.34), (0.05, y + 0.50 + 0.12 * i), (0.4, y + 0.33), (0.8, y + 0.45), (1.1, y + 0.3), (1.1, y)]), far, 0.018)
        f(Polygon([(-1.1, y), (-1.1, y + 0.16), (-0.4, y + 0.24), (0.3, y + 0.12), (1.1, y + 0.22), (1.1, y)]), near, 0.022)
        for x in (-0.62, -0.5, 0.55, 0.7):
            f(Polygon([(x - 0.07, y + 0.15), (x + 0.07, y + 0.15), (x, y + 0.40)]), "int_wall_green" if i else "bld_arena_dark", 0.026)

    def head(self, m, o):
        """Lobby wing outside: pale painted brick with round-headed windows."""
        x1, z1, zf = M.HEAD[2], M.HEAD[3], M.HALL[1]
        b, d, f, G = o.base, o.near, o.far, -0.7
        glass = [(z1 - z, L + 0.95, L + 2.35, 1.3) for z in BAYS[1:5] + BAYS[6:]]
        side = [(z1 - 2.67 - 0.55, z1 - 2.67 + 0.55, L, L + 2.15)]
        self.pierced((x1, z1), (1.0, 0.0), z1 - zf, G, HTOP, 0.45, GREY, WHITE, b, m, glass, side, (L, SPRING), "concrete_smooth", BRICK)
        for c, s, k, r in glass:
            self.glazing(d, (x1, z1), (1.0, 0.0), c, s, k, r, 0.24)
            vpoly(o.mid, "bld_glass_dark", arch(c, s, k, r), (x1, z1), (1.0, 0.0), -0.2)
            vsolid(d, "concrete_smooth", rect(c - r - 0.1, s - 0.14, c + r + 0.1, s), (x1, z1), (1.0, 0.0), 0.0, 0.07)
            vsolid(d, "concrete_smooth", Polygon(arc(c, k, r + 0.16, 16)).difference(Polygon(arc(c, k, r + 0.02, 16))), (x1, z1), (1.0, 0.0), 0.0, 0.03)
        walls = [((XA, M.HEAD2[3]), (0.0, 1.0), 7.5, [(45 - XA - 0.8, 45 - XA + 0.8, L, L + 2.25)]), ((48.75, M.HEAD2[3]), (1.0, 0.0), M.HEAD2[3] - z1, []), ((48.75, z1), (0.0, 1.0), x1 - 48.75, [])]
        for p, n, w, holes in walls:
            self.pierced(p, n, w, G, HTOP, 0.4, GREY, None, b, None, (), holes, reveal="concrete_smooth", tag=BRICK)
        for p, n, a, c, y0, y1 in [((x1, z1), (1.0, 0.0), *side[0]), (*walls[0][:2], *walls[0][3][0])]:
            vpoly(o.shut, "bld_panel_slate", rect(a, y0, c, y1), p, n, -0.24)
        # roof with a low parapet
        deck = unary_union([rect(XA, zf, x1 - 0.3, z1 - 0.3), rect(XA, 0, 48.45, M.HEAD2[3] - 0.3)])
        self.flat(b, "roof_membrane", deck, DECK, True, CONC)
        for p, q in (((x1 - 0.3, zf), (x1 - 0.3, z1 - 0.3)), ((x1 - 0.3, z1 - 0.3), (48.45, z1 - 0.3)), ((48.45, z1 - 0.3), (48.45, M.HEAD2[3] - 0.3)), ((48.45, M.HEAD2[3] - 0.3), (XA, M.HEAD2[3] - 0.3))):
            b.vrect(GREY, p, q, DECK, HTOP, 0.0)
        for r in ((x1 - 0.34, zf, x1 + 0.05, z1 + 0.05), (48.41, z1 - 0.34, x1 - 0.34, z1 + 0.05), (48.41, z1 + 0.05, 48.80, M.HEAD2[3] + 0.05), (XA, M.HEAD2[3] - 0.34, 48.41, M.HEAD2[3] + 0.05)):
            self.solid(b, "concrete_smooth", *r, HTOP, HTOP + 0.08, col=False)
        for x, z, w, h in ((45.2, -14.0, 2.6, 1.5), (46.0, -3.0, 1.8, 1.2), (45.0, 17.5, 2.0, 1.3)):
            self.solid(b, "bld_panel_silver", x - w / 2, z - w / 2, x + w / 2, z + w / 2, DECK, DECK + h, "b", METAL)
            for y in np.arange(DECK + 0.3, DECK + h - 0.2, 0.16):
                self.solid(d, "bld_louver", x - w / 2 - 0.02, z - w / 2 + 0.15, x + w / 2 + 0.02, z + w / 2 - 0.15, y, y + 0.06, "tb", col=False)
        f.box(GREY, (XA + x1) / 2, (zf + z1) / 2, G, HTOP, x1 - XA, z1 - zf, 0.0, "b")
        f.box(GREY, (XA + 48.75) / 2, (z1 + M.HEAD2[3]) / 2, G, HTOP, 7.5, M.HEAD2[3] - z1, 0.0, "b")

    def entrance(self, m):
        """High hall behind the great arch, and the ticket office."""
        B, z0 = self.B, -37.05
        shape = Polygon([(-SPAN, L), (SPAN, L), *bow()[::-1]])
        over = rect(-SPAN, L, SPAN, HIGH).difference(shape)
        vpoly(m, WHITE, over, (XM, ZV), (0.0, -1.0))
        for t in triangulate(over):
            self.C.tri(*[(XM - s, y, ZV) for s, y in t], CONC)
        self.wz(XA, z0, M.HALL[1], 1, L, HIGH, 0.15, WHITE, WHITE, [(-33.6, -30.6, L + 1.0, L + 2.2), (-29.3, -28.3, L, L + 2.15)], ko=m, ki=m, reveal="wood_oak")
        self.wz(XB, z0, M.HALL[1], -1, L, HIGH, 0.45, WHITE, None, ko=m)
        self.flat(m, WHITE, rect(XA, z0, XB, ZV), HIGH, False, CONC)
        for y, h, d in ((HIGH - 0.35, 0.35, 0.22), (HIGH - 0.55, 0.12, 0.10), (SPRING + 1.55, 0.18, 0.09)):      # cornices
            for r in ((XA, z0, XA + d, ZV), (XB - d, z0, XB, ZV), (XA + d, ZV - d, XB - d, ZV)):
                self.solid(m, TRIM if h < 0.2 else WHITE, *r, y, y + h, col=False)
        y = 6.6                                                                     # ring of eight bowls
        for i in range(8):
            a = PI * i / 4
            x, z = XM + 1.25 * math.cos(a), -31.8 + 1.25 * math.sin(a)
            lathe(m, "light_warm", x, z, [(0.20, y + 0.10), (0.19, y), (0.11, y - 0.09), (0.0, y - 0.11)], 10)
            e = a + PI / 4
            m.beam("brass", (x, y + 0.14, z), (XM + 1.25 * math.cos(e), y + 0.14, -31.8 + 1.25 * math.sin(e)), 0.05, 0.05, "e")
            m.beam("brass", (x, y + 0.14, z), (XM, y + 1.5, -31.8), 0.025, 0.025, "e")
        m.beam("brass", (XM, y + 1.5, -31.8), (XM, HIGH, -31.8), 0.04, 0.04, "e")
        B.light(XM, y - 0.25, -31.8, "lobby", 34.0, 15.0, (1.0, 0.91, 0.78), (1.6, 1.6))
        self.raised(m, "TICKETS", (XA, -32.1), (1, 0), L + 2.42, 0.26, "bld_arena_red", 0.02, 0.08)
        self.raised(m, "MATTHEWS ARENA", (XM, ZV), (0, -1), CROWN + 0.62, 0.62, TRIM, 0.03, 0.10)
        for x in (43.6, 46.55, 49.5):
            self.flat(m, "rubber_floor", rect(x - 0.9, -36.8, x + 0.9, -34.9), L + 0.008)
        # ticket office
        self.wz(38.1, z0, -24.5, 1, L, L + 3.0, 0.35, WHITE, None, ko=m)
        self.wx(z0, 38.1, 41.1, 1, L, L + 3.0, 0.35, WHITE, None, ko=m)
        self.wx(-24.5, 38.1, 41.1, -1, L, L + 3.0, 0.4, WHITE, None, ko=m)
        self.flat(m, "acoustic_tile", rect(38.1, z0, 41.1, -24.5), L + 3.0, False, CONC)
        self.solid(m, "wood_oak", 40.45, -33.6, 41.1, -30.6, L, L + 0.98, "b", WOOD)
        self.solid(m, "wood_dark", 40.4, -33.65, 41.42, -30.55, L + 0.98, L + 1.02, tag=WOOD)
        for z in (-32.6, -31.6):
            m.beam("brass", (41.17, L + 1.02, z), (41.17, L + 2.2, z), 0.04, 0.04)
            B.prop("register_top", 40.7, z - 0.5, PI / 2, L + 1.02, "lobby")
        B.prop("chair_task", 39.7, -32.1, PI / 2, L, "lobby")
        B.prop("cabinet_file", 38.45, -35.4, PI / 2, L, "lobby")
        B.prop("desk_office", 39.4, -25.0, 0.0, L, "lobby")
        for z in (-34.0, -28.0):
            self.tube_light("lobby", 39.6, z, L + 2.98, PI / 2, 5.0, 8.0)
        self.room("Entrance Hall", "lobby", 1, rect(XA, z0, XB, ZV), L, L + 6)
        self.room("Ticket Office", "office", 1, rect(38.1, z0, 41.1, -24.5), L, L + 3)

    def east(self):
        """Side hall in front of the east stair, with vending machines."""
        key, (x0, z0, x1, z1), h = "east hall", EAST, L + 3.2
        m, B = self.m(key, key, 40.0, 1), self.B
        self.flat(m, "int_terrazzo_warm", rect(x0, z0, x1, z1), L, True, TILE)
        self.flat(m, "int_terrazzo_warm", rect(44.2, z1, 45.8, M.HEAD2[3]), L, True, TILE)
        self.flat(m, "acoustic_tile", rect(x0, z0, x1, z1), h, False, CONC)
        self.wz(x0, z0, z1, 1, L, h, 0.1, WHITE, None, [(19.45 - 0.575, 19.45 + 0.575, L, L + 2.2)], ko=m, kr=self.none, col=False)
        self.wz(x1, z0, z1, -1, L, h, 0.2, WHITE, None, ko=m, col=False)
        self.wx(z1, x0, x1, -1, L, h, 0.2, WHITE, None, [(44.2, 45.8, L, L + 2.25)], ko=m, kr=self.none, col=False)
        self.wx(z0, x0, x1, 1, L, h, 0.2, WHITE, None, [(42.6, 43.8, L, L + 2.2)], ko=m)
        for x, d in ((42.6, 1), (43.8, -1)):
            m.vrect(WHITE, *((x, 13.8), (x, ZE))[::d], L, L + 2.2)
        self.flat(m, WHITE, rect(42.6, ZE, 43.8, 13.8), L + 2.2, False)
        for z in (16.2, 21.2):
            self.tube_light(key, 44.8, z, h - 0.02, 0.0, 5.5, 9.0)
        B.prop("bench_campus_wood", x1 - 0.48, 18.6, -PI / 2, L, key)
        B.prop("notice_board", x1 - 0.03, 21.4, -PI / 2, L, key)
        self.write(m, "BALCONY  31 - 56", (x0, 19.45), (1, 0), L + 2.4, 0.13, "int_text_accent")
        self.room("East Hall", "corridor", 1, rect(*EAST), L, h)
