"""Matthews Arena: the brick front with the great arch, the arcade with the red doors, steps, and the annex with the locker rooms.
See matthews.py."""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union

import interior_kit as kit
import matthews_plan as M
from interior_geom import rect, triangulate
from matthews_base import *  # noqa: F401,F403
from matthews_base import lathe
from matthews_front import FTOP, FX, FZ

G = -0.7                                                     # walls go this deep into the ground
BRICKS, STONE, WHITE = "brick_red", "bld_terracotta", "stucco_cream"
SILL, RISE = 3.75, 6.3                                       # the great arch: sill and springing
AX0, AX1, AZ0, AZ1 = M.ANNEX[0] + 0.4, M.ANNEX[2], M.ANNEX[1] + 0.4, M.ANNEX[3] - 0.4      # inside of the annex
LOW = F0 + 3.1                                               # ceiling of the locker rooms
LANE = (-6.9, -2.9)


class Annex(Base):
    # -- brick front ---------------------------------------------------------------------------------------------------
    def pavilion(self):
        o, m = self.ext["front"], self.m("lobby")
        b, d, f = o.base, o.near, o.far
        x0, x1, zb, n, p = M.FRONT[0], M.FRONT[2], M.FRONT[3], (0.0, -1.0), (FX, FZ)
        front = rect(-(x1 - FX), G, FX - x0, FTOP).difference(unary_union([rect(-2.9, G - 1, 2.9, L + 2.7), arch(0, SILL, RISE, 3.70, 28)]))
        vpoly(b, BRICKS, front, p, n)
        steps = [(3.70, 3.46, 0.07, 0.00), (3.46, 3.24, -0.10, 0.07), (3.24, 3.02, -0.24, -0.10), (3.02, 2.85, -0.38, -0.24)]      # rings, each farther back
        for i, (r, q, a, _) in enumerate(steps):
            vsolid(b, STONE if i % 2 == 0 else "bld_terracotta_dark", arch(0, SILL, RISE, r, 28).difference(arch(0, SILL - 1, RISE, q, 28)), p, n, -0.5, a)
        for r, a in ((3.58, 0.07), (3.13, -0.24)):                                  # beads on two of the rings
            for t in np.linspace(0, PI, 40 if r > 3.5 else 34):
                vsolid(d, STONE, disc(r * math.cos(t), RISE + r * math.sin(t), 0.055, 6), p, n, a, a + 0.05)
        back = -2.75
        vrim(b, "plaster_cream", [(2.85, SILL), *arc(0, RISE, 2.85, 28), (-2.85, SILL)], p, n, back, -0.5, (0, RISE), False)
        b.flat(STONE, rect(FX - 2.95, FZ + 0.3, FX + 2.95, FZ - back), SILL, True)
        vsolid(b, STONE, rect(-3.85, SILL - 0.22, 3.85, SILL), p, n, 0.0, 0.14)
        vsolid(b, STONE, arch(0, SILL, RISE, 2.86, 28).difference(arch(0, SILL - 1, RISE, 2.60, 28)), p, n, back - 0.2, back + 0.12)
        # window at the back of the recess, seen from the entrance hall too
        w = (-37.45, -37.05)
        holes = [(-1.95 * k - 0.86, -1.95 * k + 0.86, L, L + 2.25) for k in (-1, 0, 1)]
        cut = unary_union([rect(a, c, e, g) for a, e, c, g in holes])
        inner = rect(-(51.85 - FX), L, FX - 41.25, 10.6).difference(unary_union([cut, arch(0, SILL + 2.4, RISE, 2.60, 28)]))
        vpoly(m, "plaster_cream", affinity.scale(inner, -1, 1, origin=(0, 0)), (FX, w[1]), (0.0, 1.0))
        vpoly(b, "bld_panel_charcoal", rect(-2.6, SILL, 2.6, SILL + 2.4), (FX, w[0]), n)
        for s in np.linspace(-1.95, 1.95, 4):
            vsolid(d, "bld_panel_slate", rect(s - 0.5, SILL + 0.25, s + 0.5, SILL + 2.1), (FX, w[0]), n, 0.0, 0.03)
        self.glazing(b, (FX, w[0]), n, 0.0, SILL + 2.4, RISE, 2.60, 0.10, "window_frame_dark", 4, 0.6, fan=8)
        vrim(m, "plaster_cream", [(2.6, SILL + 2.4), *arc(0, RISE, 2.6, 28), (-2.6, SILL + 2.4), (2.6, SILL + 2.4)], (FX, w[0]), n, -0.4, -0.2, (0, RISE + 0.6), False)
        # porch with the three doors
        vpoly(b, "granite_grey", rect(-2.9, L, 2.9, L + 2.7).difference(cut), (FX, w[0]), n)
        for a, e, c, g in holes:
            vrim(b, "metal_black", [(a, c), (a, g), (e, g), (e, c)], (FX, w[0]), n, -0.4, 0.0, ((a + e) / 2, 1), False)
            vpoly(o.shut, "bld_glass_dark", rect(a, c, e, g), (FX, w[0]), n, -0.3)
        self.wx(w[0], FX - 2.9, FX + 2.9, -1, G, L + 2.75, 0.4, None, None, [(FX + a, FX + e, c, g) for a, e, c, g in holes], tag=BRICK)
        for x, s in ((FX - 2.9, 1), (FX + 2.9, -1)):
            b.vrect("granite_grey", *((x, FZ), (x, w[0]))[::-s], G, L + 2.7, 0.0)
        porch = rect(FX - 2.9, FZ, FX + 2.9, w[1])
        self.flat(b, "granite_grey", porch, L, True, TILE)
        b.vrect("granite_grey", (FX + 2.9, FZ), (FX - 2.9, FZ), G, L, 0.0)
        self.flat(b, "plaster_cream", porch, L + 2.7, False)
        for x in (43.4, 46.6):
            b.cylinder("metal_black", x, -38.8, L + 2.62, L + 2.7, 0.17, 12)
            b.disc("light_warm", x, L + 2.615, -38.8, 0.15, 12, up=False)
            self.B.light(x, L + 2.5, -38.8, "lobby", 5.0, 7.0, (1.0, 0.86, 0.66), (0.3, 0.3))
        # solid parts
        for a, c, y0, y1 in ((x0, FX - 2.9, G, FTOP), (FX + 2.9, x1, G, FTOP), (FX - 2.9, FX + 2.9, L + 2.7, SILL)):
            self.C.box((a + c) / 2, (FZ + w[1]) / 2, y0, y1, c - a, w[1] - FZ, 0.0, BRICK)
        k = np.array(arc(0, RISE, 2.86, 10))
        for a, c in zip(k, k[1:]):
            self.C.box(FX - (a[0] + c[0]) / 2, (FZ + w[1]) / 2, min(a[1], c[1]), FTOP, abs(a[0] - c[0]), w[1] - FZ, 0.0, BRICK)
        self.C.box(FX, (w[0] + w[1]) / 2, SILL, SILL + 2.4, 5.8, 0.4, 0.0, WOOD)
        # sides, back, roof
        for x, s in ((x0, -1), (x1, 1)):
            self.wz(x, FZ, zb, s, G, FTOP, 0.4, BRICKS, None, ko=b, tag=BRICK)
            for z in (-36.4, -32.2, -28.0):
                q = (x, z)
                vsolid(d, STONE, arch(0, 3.4, 6.2, 1.02, 14).difference(arch(0, 3.55, 6.2, 0.86, 14)), q, (float(s), 0.0), 0.0, 0.06)
                vpoly(d, "brick_dark", arch(0, 3.55, 6.2, 0.86, 14), q, (float(s), 0.0), 0.012)
        self.wx(zb, x0, x1, 1, 6.0, FTOP, 0.4, BRICKS, None, ko=b, tag=BRICK)
        self.flat(b, "roof_membrane", rect(x0 + 0.4, FZ + 0.4, x1 - 0.4, zb - 0.4), FTOP - 0.6, True, CONC)
        for s, x in ((1, x0 + 0.4), (-1, x1 - 0.4)):
            b.vrect(BRICKS, *((x, zb - 0.4), (x, FZ + 0.4))[::s], FTOP - 0.6, FTOP, 0.0)
        b.vrect(BRICKS, (x0 + 0.4, FZ + 0.4), (x1 - 0.4, FZ + 0.4), FTOP - 0.6, FTOP, 0.0) if False else b.face(BRICKS, (x1 - 0.4, FZ + 0.4), (x0 + 0.4, FZ + 0.4), FTOP - 0.6, FTOP, [], 0.0)
        for r in ((x0 - 0.08, FZ - 0.08, x1 + 0.08, FZ + 0.42), (x0 - 0.08, FZ + 0.42, x0 + 0.42, zb), (x1 - 0.42, FZ + 0.42, x1 + 0.08, zb)):
            self.solid(b, "bld_curb_cream", *r, FTOP, FTOP + 0.12, col=False)
        vsolid(d, "granite_grey", unary_union([rect(-(x1 - FX) - 0.06, G, -2.9, 0.62), rect(2.9, G, FX - x0 + 0.06, 0.62)]), p, n, 0.0, 0.06)
        # name, ornament, flag
        self.raised(d, "MATTHEWS ARENA", (FX, FZ), n, SILL - 0.68, 0.46, "metal_black", 0.05, italic=True, gap=0.03)
        self.raised(d, "NORTHEASTERN UNIVERSITY", (FX, FZ), n, 10.62, 0.40, "bld_curb_cream", 0.03, 0.22)
        shield = Polygon([(-0.42, 10.28), (-0.36, 9.55), (0, 9.12), (0.36, 9.55), (0.42, 10.28)])
        vsolid(d, STONE, shield, p, n, 0.0, 0.20)
        for i in range(3):                                                          # snow crystal on the keystone
            vsolid(d, "bld_terracotta_dark", affinity.rotate(rect(-0.26, 9.82, 0.26, 9.88), 60 * i, origin=(0, 9.85)), p, n, 0.20, 0.23)
        a, e = np.array([FX, 11.2, FZ - 0.02]), np.array([FX, 14.6, FZ - 2.5])
        d.tube("metal_white", a, e, 0.045, 8)
        lathe(d, "bld_gold", e[0], e[2], [(0.0, e[1] + 0.16), (0.07, e[1] + 0.13), (0.10, e[1] + 0.06), (0.07, e[1] - 0.01), (0.0, e[1] - 0.04)], 10)
        self.banner(d, e - (e - a) * 0.03, (a - e) / np.linalg.norm(a - e) * 1.5, np.array([0.0, -2.5, 0.25]))
        f.box(BRICKS, (x0 + x1) / 2, (FZ + zb) / 2, G, FTOP, x1 - x0, zb - FZ, 0.0, "b")
        vpoly(f, STONE, arch(0, SILL, RISE, 3.7, 12).difference(arch(0, SILL - 1, RISE, 2.85, 12)), p, n, 0.05)
        vpoly(f, "bld_glass_dark", unary_union([arch(0, SILL, RISE, 2.85, 12), rect(-2.9, L, 2.9, L + 2.7)]), p, n, 0.03)

    def banner(self, m, o, hoist, fly):
        """Flag of the United States on a pole: o the upper end of the hoist, `hoist` along the pole, `fly` the way it hangs."""
        N = 9
        side = np.cross(hoist, fly)
        side /= np.linalg.norm(side)

        def P(u, v):                                                                # u down the hoist, v along the fly
            return o + hoist * u + fly * v + side * 0.09 * math.sin(v * 7.5 + u * 1.2) * min(1.0, v * 3)

        def patch(mat, u0, u1, v0, v1, lift=0.0, k=N):
            for s in (1, -1):
                n = side * s
                for i in range(k):
                    a, b = v0 + (v1 - v0) * i / k, v0 + (v1 - v0) * (i + 1) / k
                    q = [P(u0, a) + n * lift, P(u1, a) + n * lift, P(u1, b) + n * lift, P(u0, b) + n * lift]
                    nr = np.tile(n, (4, 1))
                    m.tris(mat, q, nr, [(a, u0), (a, u1), (b, u1), (b, u0)], m._wind(np.array(q), nr, [(0, 1, 2), (0, 2, 3)]))
        for i in range(13):
            patch("fabric_red" if i % 2 == 0 else "bld_sign_white", i / 13, (i + 1) / 13, 0.4 if i < 7 else 0.0, 1.0)
        patch("bld_board_cap", 0.0, 7 / 13, 0.0, 0.4, 0.0, 4)
        for r in range(9):
            for c in range(6 if r % 2 == 0 else 5):
                u, v = 7 / 13 * (r + 1) / 10, 0.4 * (c + (0.5 if r % 2 == 0 else 1.0)) / 6
                patch("bld_sign_white", u - 0.016, u + 0.016, v - 0.010, v + 0.010, 0.006, 1)

    # -- arcade and steps ----------------------------------------------------------------------------------------------
    def outside(self):
        o, m, C = self.ext["hall"], self.m("bowl"), self.C
        b, d, f = o.base, o.near, o.far
        x0, z0, x1, z1 = M.PORCH
        doors = [(x1 - x, TOP, TOP + 2.35, 0.75) for x in M.RED_X]
        mid = x1 - 3.05
        crown = unary_union([rect(0, 5.3, x1 - x0, 5.5), rect(mid - 7.4, 5.4, mid + 7.4, 5.8), rect(mid - 4.7, 5.4, mid + 4.7, 6.1)])
        self.pierced((x1, z0), (0.0, -1.0), x1 - x0, G, 5.4, 0.4, WHITE, "bld_arena_white", b, m, doors, (), (TOP, 5.0), tag=CONC, top=crown, blind=True)
        for c, s, k, r in doors:
            vsolid(d, "bld_curb_cream", arch(c, s, k, r + 0.17, 16).difference(arch(c, s - 1, k, r + 0.01, 16)), (x1, z0), (0.0, -1.0), 0.0, 0.06)
            vsolid(b, "bld_sign_red", Polygon(arc(c, k, r, 16)), (x1, z0), (0.0, -1.0), -0.3, -0.16, True)
            for a in (45, 90, 135):
                t = math.radians(a)
                d.beam("bld_curb_cream", (x1 - c, k, z0 + 0.15), (x1 - c - r * math.cos(t), k + r * math.sin(t), z0 + 0.15), 0.04, 0.03, "e")
            vpoly(o.shut, "bld_sign_red", rect(c - r, s, c + r, k), (x1, z0), (0.0, -1.0), -0.3)
            vpoly(f, "bld_sign_red", arch(c, s, k, r, 6), (x1, z0), (0.0, -1.0), 0.03)
        for x, s in ((x0, -1), (x1, 1)):
            self.wz(x, z0, z1, s, G, 5.4, 0.4, WHITE, None, ko=b)
        self.solid(b, "bld_curb_cream", x0 - 0.06, z0 - 0.06, x1 + 0.06, z0 + 0.45, 5.4, 5.47, "", col=False) if False else None
        self.flat(b, "roof_membrane", rect(x0, z0 + 0.4, x1, z1), 5.2, True, CONC)
        b.face(WHITE, (x0, z0 + 0.4), (x1, z0 + 0.4), 5.2, 5.4, [], 0.0) if False else None
        vpoly(b, WHITE, affinity.scale(unary_union([crown, rect(0, 5.2, x1 - x0, 5.4)]), -1, 1, origin=(0, 0)), (x1, z0 + 0.4), (0.0, 1.0))
        vrim(b, "bld_curb_cream", [q for q in list(crown.exterior.coords)[:-1] if q[1] > 5.35][::-1] if False else [(x1 - x0, 5.5), (mid + 7.4, 5.5), (mid + 7.4, 5.8), (mid + 4.7, 5.8), (mid + 4.7, 6.1), (mid - 4.7, 6.1), (mid - 4.7, 5.8), (mid - 7.4, 5.8), (mid - 7.4, 5.5), (0, 5.5)], (x1, z0), (0.0, -1.0), -0.4, 0.05)
        f.box(WHITE, (x0 + x1) / 2, (z0 + z1) / 2, G, 5.6, x1 - x0, z1 - z0, 0.0, "b")
        # vestibule behind the red doors
        a0, a1, za = x0 + 0.4, x1 - 0.4, z0 + 0.4
        self.flat(m, "rubber_floor", unary_union([rect(a0, za, a1, z1), *[rect(x - 0.75, z0, x + 0.75, za) for x in M.RED_X], *[rect(h[0], z1, h[1], -Z1) for h in self.ARCADE]]), TOP, True, CONC)
        self.flat(m, "bld_arena_white", rect(a0, za, a1, z1), 5.0, False, CONC)
        self.wx(z1, a0, a1, -1, TOP, 5.0, 0.1, "bld_arena_white", None, self.ARCADE, ko=m, kr=self.none, col=False)
        for x, s in ((a0, 1), (a1, -1)):
            self.wz(x, za, z1, s, TOP, 5.0, 0.1, "bld_arena_white", None, ko=m, col=False)
        for x in (-3.5, 3.05, 9.6):
            self.lamp("bowl", x, (za + z1) / 2, 5.0, 9.0, 10.0)
        self.write(m, "WELCOME TO MATTHEWS ARENA", (3.05, z1), (0, -1), TOP + 2.95, 0.24, "int_text_accent")
        self.room("Red Door Entrance", "lobby", 1, rect(a0, za, a1, z1), TOP, 5.0)
        # wide steps with handrails
        n, tread, land = 8, 0.33, 1.6
        s0, s1 = M.RED_X[0] - 1.9, M.RED_X[-1] + 1.9
        for i in range(n):
            z = z0 - land - tread * i
            self.solid(b, "concrete_smooth", s0, z, s1, z0 if i == 0 else z + tread, -0.3, TOP - TOP / n * i, "b" if i == 0 else "bk")
        foot = z0 - land - tread * (n - 1)
        for x in (s0 + 0.15, *[(p + q) / 2 for p, q in zip(M.RED_X, M.RED_X[1:])], s1 - 0.15):
            self.rail(d, [(x, z0 - land + 0.15), (x, foot)], TOP, 0.92, (0.5,), 1.3, "metal_black", TOP / n, 0.045)
            self.rail(d, [(x, z0 - 0.3), (x, z0 - land + 0.15)], TOP, 0.92, (0.5,), 1.3, "metal_black", None, 0.045) if x in (s0 + 0.15, s1 - 0.15) else None
        # doors in the long walls with steps along the wall
        for name, side in (("north stair", -1), ("alley a", 1), ("alley b", -1)):
            q = next(k for k in M.DOORS if k["name"] == name)
            s = -1 if q["z"] < 0 else 1
            zw, x = s * 24.05, q["x"]
            h = q["w"] / 2 + 0.25
            self.solid(b, "concrete_smooth", x - h, zw, x + h, zw + s * 1.6, -0.3, TOP, "b")
            for i in range(1, n):
                a = x + side * (h + 0.30 * (i - 1))
                self.solid(b, "concrete_smooth", a, zw, a + side * 0.30, zw + s * 1.6, -0.3, TOP - TOP / n * i, "b")
            e = x + side * (h + 0.30 * (n - 1))
            self.rail(d, [(x - side * h, zw + s * 0.1), (x - side * h, zw + s * 1.54), (x + side * h, zw + s * 1.54)], TOP, 0.95, (0.5,), 1.2, "metal_black")
            self.rail(d, [(x + side * h, zw + s * 1.54), (e, zw + s * 1.54)], TOP, 0.95, (0.5,), 1.2, "metal_black", TOP / n)
            self.flat(b, "concrete_smooth", rect(x - q["w"] / 2, zw - s * 0.45, x + q["w"] / 2, zw), TOP, True, CONC)
        for r in ((-37.5, -24.05, -35.7, -25.45), (-37.5, 24.05, -35.7, 25.45), (52.3, 1.7, 53.5, 3.6), (43.8, 24.05, 46.2, 25.5), (-56.0, 3.8, -53.2, 6.6), (42.0, FZ - 0.55, 48.0, FZ)):
            self.solid(b, "concrete_smooth", *r, -0.3, L, "b")
        for s in (-1, 1):
            self.flat(b, "concrete_smooth", rect(-37.17, s * 23.6, -36.07, s * 24.05), L, True, CONC)
        self.flat(b, "concrete_smooth", rect(51.85, 2.12, 52.3, 3.22), L, True, CONC)
        for name in ("west tower", "south tower", "alley a", "alley b", "north stair", "lobby side", "stair hall"):      # lamps over the doors
            q = next(k for k in M.DOORS if k["name"] == name)
            v = -np.array([math.sin(q["yaw"]), -math.cos(q["yaw"])])
            c = np.array([q["x"], q["z"]]) + v * 0.34
            y = q["y"] + q["h"] + 0.32
            d.box("metal_black", c[0], c[1], y, y + 0.16, 0.34, 0.24, q["yaw"])
            d.box("light_warm", c[0], c[1], y - 0.02, y, 0.28, 0.18, q["yaw"], "t")
            self.B.light(c[0], y - 0.12, c[1], "roof", 5.0, 7.0, (1.0, 0.84, 0.62), (0.3, 0.2))
        # shed at the car park
        a, e, c, g = M.SHED
        self.solid(b, "bld_siding", a, e, c, g, -0.3, 2.9, "b", METAL)
        self.solid(b, "bld_panel_charcoal", a - 0.12, e - 0.12, c + 0.12, g + 0.12, 2.9, 3.04, "", METAL)
        self.solid(d, "bld_garage_dark", -50.6, e - 0.02, -47.6, e, 0.0, 2.4, "k", col=False)
        f.box("bld_siding", (a + c) / 2, (e + g) / 2, -0.3, 3.0, c - a, g - e, 0.0, "b")

    # -- annex: locker rooms, garage of the ice machine ------------------------------------------------------------------
    def annex(self):
        key = "locker rooms"
        m, B, C, o = self.m(key, key, 45.0, 0), self.B, self.C, self.ext["annex"]
        b, d, f = o.base, o.near, o.far
        x0, z0, x1, z1 = M.ANNEX
        a0, _, a1, a2 = M.ANNEX2
        r0, r1 = M.ROLLER
        top, tile, wall = 7.4, "tile_subway", "cmu_painted"
        # outside
        self.wz(x0, z0, z1, -1, G, top, 0.4, WHITE, None, [(r0, r1, 0.0, 3.0)], ko=b, kr=m, reveal="bld_arena_white")
        self.wx(z0, x0, x1, -1, G, top, 0.4, WHITE, None, ko=b)
        hz = M.HALL[1]
        self.wz(x1, z0, hz, 1, G, top, 0.4, WHITE, None, ko=b)
        C.wall((x1 - 0.2, z0), (x1 - 0.2, hz), F0, G, 0.4, BRICK)
        b.face(WHITE, (x1 - 0.32, z0 + 0.32), (x1 - 0.32, hz), top - 0.4, top, [], 0.0)
        self.wx(z1, x0, a0, 1, G, top, 0.4, WHITE, None, [(-55.4, -53.8, L, L + 2.25)], ko=b, kr=m, reveal="bld_arena_white")
        self.wx(z1, a0, x1, 1, 3.4, top, 0.4, WHITE, None, ko=b)
        self.wz(a0, z1, a2, -1, G, 3.7, 0.4, WHITE, None, ko=b)
        self.wx(a2, a0, a1, 1, G, 3.7, 0.4, WHITE, None, ko=b)
        self.flat(b, "roof_membrane", rect(x0 + 0.3, z0 + 0.3, x1, z1 - 0.3), top - 0.4, True, CONC)
        self.flat(b, "roof_membrane", rect(a0 + 0.3, z1, a1, a2 - 0.3), 3.4, True, CONC)
        for r, y in (((x0 - 0.05, z0 - 0.05, x0 + 0.32, z1 + 0.05), top), ((x0 + 0.32, z0 - 0.05, x1 + 0.05, z0 + 0.32), top), ((x1 - 0.32, z0 + 0.32, x1 + 0.05, hz), top), ((x0 + 0.32, z1 - 0.32, x1, z1 + 0.05), top), ((a0 - 0.05, z1, a0 + 0.32, a2 + 0.05), 3.7), ((a0 + 0.32, a2 - 0.32, a1, a2 + 0.05), 3.7)):
            self.solid(b, "bld_panel_charcoal", *r, y - 0.02, y + 0.10, "b", col=False)
        for x in (x0 + 0.3,):
            b.vrect(WHITE, (x, z1 - 0.3), (x, z0 + 0.3), top - 0.4, top) if False else b.face(WHITE, (x, z1 - 0.3), (x, z0 + 0.3), top - 0.4, top, [], 0.0)
        for x, z, w in ((-52.0, -20.0, 2.4), (-47.5, -11.0, 1.8)):
            self.solid(b, "bld_panel_silver", x - w / 2, z - w / 2, x + w / 2, z + w / 2, top - 0.4, top + 1.1, "b", METAL)
        for z in (-25.2, -21.4, -17.6, -13.8, -10.0, 0.6):                          # small windows of the upper floor
            vsolid(d, "bld_frame_bronze", rect(-0.62, 4.5, 0.62, 5.9), (x0, z), (-1.0, 0.0), 0.0, 0.03)
            vpoly(d, "bld_glass_dark", rect(-0.55, 4.57, 0.55, 5.83), (x0, z), (-1.0, 0.0), 0.04)
        for x in (-55.0, -50.8, -46.6):
            vsolid(d, "bld_frame_bronze", rect(-0.62, 4.5, 0.62, 5.9), (x, z0), (0.0, -1.0), 0.0, 0.03)
            vpoly(d, "bld_glass_dark", rect(-0.55, 4.57, 0.55, 5.83), (x, z0), (0.0, -1.0), 0.04)
        vsolid(d, "bld_sign_red", rect(-(z1 - z0) / 2, 3.35, (z1 - z0) / 2, 3.60), (x0, (z0 + z1) / 2), (-1.0, 0.0), 0.0, 0.02)
        vpoly(o.shut, "bld_garage_dark", rect(-1.75, 0.0, 1.75, 3.0), (x0, (r0 + r1) / 2), (-1.0, 0.0), -0.3)
        vpoly(o.shut, "bld_panel_slate", rect(-0.8, L, 0.8, L + 2.25), (-54.6, z1), (0.0, 1.0), -0.3)
        self.solid(b, "metal_galvanized", x0 + 0.05, r0 - 0.1, x0 + 0.42, r1 + 0.1, 2.72, 3.05, "", METAL)      # the rolled-up door
        self.solid(b, "bld_panel_charcoal", -56.4, z1, -52.8, z1 + 2.4, 2.75, 2.85, "", METAL)                # awning of the players' door
        self.solid(b, "bld_panel_charcoal", -56.4, z1 + 2.34, -52.8, z1 + 2.42, 2.45, 2.85, "", METAL)
        self.raised(d, "MATTHEWS ARENA", (-54.6, z1 + 2.42), (0, 1), 2.55, 0.20, "bld_sign_white", 0.01, 0.08)
        for x in (-56.3, -52.9):
            self.solid(d, "metal_black", x - 0.04, z1 + 2.26, x + 0.04, z1 + 2.34, 0.0, 2.75, "tb", METAL)
        B.light(-54.6, 2.6, z1 + 1.2, key, 6.0, 7.0, (1.0, 0.86, 0.66), (0.6, 0.6))
        f.box(WHITE, (x0 + x1) / 2, (z0 + z1) / 2, G, top, x1 - x0, z1 - z0, 0.0, "b")
        f.box(WHITE, (a0 + a1) / 2, (z1 + a2) / 2, G, 3.7, a1 - a0, a2 - z1, 0.0, "b")
        # ramp for the ice machine
        l0, l1 = LANE
        xr, xl = AX0, -47.2
        ln = math.hypot(xl - xr, F0)
        q = [(xr, 0.0, l0), (xl, F0, l0), (xl, F0, l1), (xr, 0.0, l1)]
        nr = np.tile(np.array([-F0, xl - xr, 0]) / ln, (4, 1))
        m.tris("rubber_floor", q, nr, [(0, 0), (ln, 0), (ln, 4), (0, 4)], m._wind(np.array(q), nr, [(0, 1, 2), (0, 2, 3)]))
        C.quad(*q, CONC)
        self.flat(m, "concrete_smooth", rect(x0, r0, AX0, r1), 0.0, True, CONC)
        self.flat(m, "rubber_floor", rect(xl, l0, AX1 + 0.45, l1), F0, True, CONC)
        self.flat(m, "bld_arena_white", rect(AX0, l0, -46.5, l1), 3.3, False, CONC)
        self.flat(m, "bld_arena_white", rect(-46.5, l0, AX1, l1), LOW, False, CONC)
        self.wz(-46.5, l0, l1, -1, LOW, 3.3, 0.2, "bld_arena_white", None, ko=m)
        self.wz(AX0, l0, l1, 1, F0, 3.3, 0.1, wall, None, [(r0, r1, 0.0, 3.0)], ko=m, kr=self.none, col=False)
        C.wall((AX0 - 0.2, l0), (AX0 - 0.2, l1), F0, -0.02, 0.4, CONC)
        self.wx(l0, AX0, AX1, 1, F0, 3.3, 0.3, wall, tile, [(-43.6, -42.0, F0, F0 + 2.3)], ko=m, ki=m, reveal="bld_arena_white")
        self.wx(l1, AX0, AX1, -1, F0, 3.3, 0.15, wall, wall, [(-47.0, -42.6, F0, F0 + 2.9)], ko=m, ki=m, reveal="bld_arena_white")
        for x in (-55.0, -50.0, -44.5):
            self.tube_light(key, x, (l0 + l1) / 2, (LOW if x > -46 else 3.3) - 0.02, 0.0, 6.0, 10.0)
        self.write(m, "HUSKIES  -  THIS WAY TO THE ICE", (-50.5, l0), (0, 1), 1.5, 0.32, "int_text_accent")
        # foyer of the players' door with stairs down to the garage
        gx0, gz0 = -52.4, l1 + 0.15
        h = 3.3
        self.flat(m, "rubber_floor", unary_union([rect(AX0, gz0, gx0, AZ1), rect(-55.4, AZ1, -53.8, z1)]), L, True, CONC)
        self.flat(m, "concrete_polished", unary_union([rect(gx0, gz0, AX1, AZ1), rect(-47.0, l1, -42.6, gz0), rect(-46.2, AZ1, -44.6, z1)]), F0, True, CONC)
        self.flat(m, "bld_arena_white", rect(AX0, gz0, AX1, AZ1), h, False, CONC)
        self.wz(AX0, gz0, AZ1, 1, L, h, 0.1, wall, None, ko=m, col=False)
        self.wx(AZ1, AX0, AX1, -1, F0, h, 0.4, wall, None, [(-55.4, -53.8, L, L + 2.25), (-46.2, -44.6, F0, F0 + 2.3)], ko=m, kr=self.none, tag=CONC)
        self.wx(AZ1, -47.0, AX1, -1, F0, h, 0.4, None, None, [(-46.2, -44.6, F0, F0 + 2.3)], ko=m, kr=m, reveal="bld_arena_white", col=False)     # jambs of the way to the cooling plant
        for a, e in ((gz0, 1.1), (3.2, AZ1)):
            self.wz(gx0, a, e, 1, F0, L, 0.1, wall, None, ko=m)
        self.wz(gx0, gz0, 1.0, -1, L, h, 0.12, wall, wall, ko=m, ki=m)
        self.wz(AX1, gz0, AZ1, -1, F0, h, 0.1, wall, None, ko=m, col=False)
        kit.flight(B, key, np.array([-48.1, 2.15]), np.array([gx0, 2.15]), 2.1, F0, L, "bld_arena_step", "bld_arena_grey", "lr", "rails", "bld_arena_white", closed=True)
        for x in (-55.2, -50.0, -44.6):
            self.tube_light(key, x, 0.3, h - 0.02, 0.0, 7.0, 11.0)
        self.write(m, "LOCKER ROOMS", (gx0, -0.8), (-1, 0), L + 2.0, 0.24, "int_text_accent")
        B.prop("ice_resurfacer", -44.9, 0.3, 0.0, F0, key)
        self.room("Players' Entrance", "lobby", 1, rect(AX0, gz0, gx0, AZ1), L, h)
        self.room("Ice Machine Garage", "mech", 0, rect(gx0, gz0, AX1, AZ1), F0, h)
        self.room("Ramp", "corridor", 0, rect(AX0, l0, AX1, l1), F0, h)
        self.plant(m, key, a0 + 0.4, AX1, z1, a2 - 0.4)
        self.lockers(m, key)

    def plant(self, m, key, x0, x1, z0, z1):
        """Cooling plant for the ice."""
        B, h, wall = self.B, 3.1, "cmu_painted"
        self.flat(m, "concrete_polished", rect(x0, z0, x1, z1), F0, True, CONC)
        self.flat(m, "bld_arena_white", rect(x0, z0, x1, z1), h, False, CONC)
        self.wz(x0, z0, z1, 1, F0, h, 0.2, wall, None, ko=m)
        self.wz(x1, z0, z1, -1, F0, h, 0.1, wall, None, ko=m, col=False)
        self.wx(z1, x0, x1, -1, F0, h, 0.2, wall, None, ko=m)
        self.wx(z0, x0, x1, 1, F0, h, 0.1, wall, None, [(-46.2, -44.6, F0, F0 + 2.3)], ko=m, kr=self.none, col=False)
        for i, z in enumerate((6.6, 8.6)):                                          # two compressors with motors
            self.solid(m, "concrete_smooth", -43.9, z - 0.65, -41.6, z + 0.65, F0, F0 + 0.15, "b")
            m.tube("bld_board_kick", (-43.6, F0 + 0.75, z), (-42.6, F0 + 0.75, z), 0.42, 16, True)
            m.tube("metal_grey", (-42.6, F0 + 0.72, z), (-41.8, F0 + 0.72, z), 0.30, 14, True)
            self.solid(m, "metal_grey", -43.5, z - 0.3, -41.9, z + 0.3, F0 + 0.15, F0 + 0.4, "b", col=False)
            self.C.box(-42.7, z, F0, F0 + 1.2, 1.9, 0.9, 0.0, METAL)
            m.tube("metal_white", (-43.1, F0 + 1.1, z), (-43.1, F0 + 4.2, z), 0.09, 10)
        m.tube("metal_white", (-43.1, F0 + 4.2, 5.0), (-43.1, F0 + 4.2, z1), 0.13, 10)
        m.tube("bld_board_kick", (-43.5, F0 + 4.0, 5.0), (-43.5, F0 + 4.0, z1), 0.10, 10)
        m.tube("metal_white", (-46.2, F0 + 0.95, z1 - 0.75), (-42.6, F0 + 0.95, z1 - 0.75), 0.55, 18, True)      # brine tank
        for x in (-45.6, -43.2):
            self.solid(m, "metal_grey", x - 0.1, z1 - 1.2, x + 0.1, z1 - 0.3, F0, F0 + 0.6, "b", col=False)
        self.C.box(-44.4, z1 - 0.75, F0, F0 + 1.5, 3.6, 1.1, 0.0, METAL)
        self.solid(m, "bld_panel_grey", x0, 7.0, x0 + 0.45, 9.4, F0, F0 + 2.1, "b", METAL)
        for i in range(3):
            m.box("bld_panel_slate", x0 + 0.455, 7.4 + 0.8 * i, F0 + 0.2, F0 + 1.95, 0.01, 0.72, 0.0)
        for z in (5.6, 9.4):
            self.tube_light(key, -45.4, z, h - 0.02, 0.0, 7.0, 10.0)
        self.room("Ice Plant", "mech", 0, rect(x0, z0, x1, z1), F0, h)

    def lockers(self, m, key):
        """Corridor behind the hall, two locker rooms, training room."""
        B, C, tile, wall = self.B, self.C, "tile_subway", "cmu_painted"
        xc, za, zb = -43.9, AZ0, LANE[0] - 0.3
        self.flat(m, "rubber_floor", unary_union([rect(AX0, za, AX1, zb), rect(-43.6, zb, -42.0, LANE[0]), rect(AX1, -17.2, AX1 + 0.45, -15.6)]), F0, True, CONC)
        self.flat(m, "acoustic_tile", rect(AX0, za, AX1, zb), LOW, False, CONC)
        hz = M.HALL[1]
        self.wz(AX1, hz, zb, -1, F0, LOW, 0.1, wall, None, [(-17.2, -15.6, F0, F0 + 2.3)], ko=m, kr=self.none, col=False)
        self.wz(AX1 - 0.4, za, hz, -1, F0, LOW, 0.1, wall, None, ko=m, col=False)
        m.face(wall, (AX1 - 0.4, hz), (AX1, hz), F0, LOW, [], 0.0)
        self.wx(za, AX0, AX1, 1, F0, LOW, 0.4, tile, None, ko=m)
        self.wz(AX0, za, zb, 1, F0, LOW, 0.4, tile, None, ko=m)
        rooms = [("Home Locker Room", -16.2, zb, (-13.0, -11.4), "bld_arena_red"), ("Visitors' Locker Room", -24.0, -16.35, (-20.9, -19.3), "bld_board_kick"), ("Training Room", za, -24.15, (-26.4, -25.0), "bld_arena_grey")]
        self.wz(xc, za, zb, 1, F0, LOW, 0.15, wall, tile, [(*r[3], F0, F0 + 2.25) for r in rooms], ko=m, ki=m, reveal="bld_arena_white")
        for z in (-16.2, -24.0):
            self.wx(z, AX0, xc - 0.15, 1, F0, LOW, 0.15, tile, tile, ko=m, ki=m)
        for z in (-25.5, -20.5, -14.5, -9.5):
            self.tube_light(key, (xc + AX1) / 2, z, LOW - 0.02, PI / 2, 5.0, 8.0)
        for name, a, e, door, band in rooms:
            zm, w = (a + e) / 2, xc - 0.15
            self.solid(m, band, AX0, a, w, a + 0.012, F0 + 1.95, F0 + 2.15, "k", col=False)
            self.solid(m, band, AX0, e - 0.012, w, e, F0 + 1.95, F0 + 2.15, "f", col=False)
            for x in (-55.5, -51.0, -46.5):
                self.tube_light(key, x, zm, LOW - 0.02, 0.0, 7.0, 10.0)
            self.write(m, name.upper(), (xc, sum(door) / 2), (1, 0), F0 + 2.5, 0.12, "int_text_accent")
            self.room(name, "locker" if "Locker" in name else "gym", 0, rect(AX0, a, w, e), F0, LOW)
            if "Locker" in name:                                                    # open stalls with a bench round the room
                n = 12
                for s, z in ((1, a), (-1, e)):
                    for i in range(n):
                        x = AX0 + 0.75 + (w - AX0 - 1.0) * i / n
                        self.solid(m, "wood_oak", x - 0.03, z, x + 0.03, z + s * 0.55, F0, F0 + 1.9, "b", col=False)
                    y0, y1 = AX0 + 0.72, AX0 + 0.78 + (w - AX0 - 1.0) * (n - 1) / n
                    self.solid(m, "wood_oak", y0, z, y1, z + s * 0.62, F0 + 0.40, F0 + 0.46, "", WOOD)
                    self.solid(m, "wood_oak", y0, z, y1, z + s * 0.50, F0 + 1.68, F0 + 1.72, "", WOOD)
                    C.box((y0 + y1) / 2, z + s * 0.3, F0, F0 + 0.4, y1 - y0, 0.5, 0.0, WOOD)
                self.solid(m, "bld_board_white", -54.0, zm - 1.1, -48.0, zm + 1.1, F0, F0 + 0.012, "b", col=False)
                B.prop("whiteboard_wall_notes", AX0 + 0.04, zm, PI / 2, F0, key)
                B.prop("rack_sticks", w - 0.35, e - 1.2, -PI / 2, F0, key)
                B.prop("bucket_pucks", w - 0.5, a + 0.6, 0.0, F0, key)
            else:
                for x in (-55.6, -52.6):                                             # treatment tables
                    self.solid(m, "metal_grey", x - 0.8, zm - 0.3, x + 0.8, zm + 0.3, F0, F0 + 0.7, "b", col=False)
                    self.solid(m, "leather_black", x - 0.95, zm - 0.36, x + 0.95, zm + 0.36, F0 + 0.7, F0 + 0.8, "", PLASTIC)
                    C.box(x, zm, F0, F0 + 0.7, 1.7, 0.6, 0.0, METAL)
                B.prop("bike_exercise", -49.4, zm, 0.0, F0, key)
                B.prop("bike_exercise", -48.2, zm, 0.0, F0, key)
        self.room("Locker Room Corridor", "corridor", 0, rect(xc, za, AX1, zb), F0, LOW)

    # -- loot ----------------------------------------------------------------------------------------------------------
    def loot(self):
        B, E = self.B, -Z1 + 0.33
        put = lambda pts, y, kind=0, yaw=0.0: [B.drop(x, z, y, kind, yaw) for x, z in pts]
        put([(x, s * 23.0) for x in (-29, -19.5, -7, 0, 7, 19.5, 29) for s in (-1, 1)], TOP)                 # behind the lower seats
        put([(x, s * 23.0) for x in (-27, -13.6, 0, 13.6, 27) for s in (-1, 1)] + [(s * 40.2, z) for s in (-1, 1) for z in (-9, 9)], BALCONY)
        put([(x, s * 21.4) for x in (-26, -12, 3, 16, 27) for s in (-1, 1)] + [(39.6, -12), (39.6, 12), (39.6, 0), (-39.6, 12)], F0)
        put([(-9.5, -W - 0.75), (-4.5, -W - 0.75), (4.5, -W - 0.75), (9.5, -W - 0.75), (-3.2, W + 0.75), (3.2, W + 0.75)], F0 + 0.012)
        put([(0, 0), (-20, 5), (20, -5), (28.6, 0), (-28.6, 0)], YI)
        put([(46.5, -21), (43, -16), (50.6, -10.7), (46.5, -5.3), (43, 0), (50.6, 5.3), (46.5, 9.5), (43.5, -30), (49.8, -34), (39.4, -28.6), (39.4, -34.5), (44, 22), (47, 15.5)], L)
        put([(-5, -25.4), (3, -25.4), (11, -25.4)], TOP)
        put([(-56.5, 1), (-53.6, -1.5)], L)
        put([(-50, -1), (-42.5, 2.4), (-46.2, 5.2), (-45.4, 9.4), (-56.5, -11.7), (-49, -11.7), (-45.2, -9), (-56.5, -20.2), (-49, -20.2), (-46, -23), (-57, -25.8), (-51, -26.8), (-42.5, -9), (-42.5, -23)], F0)
        put([(-25.8, E), (-8.6, E), (8.6, E), (25.6, E)], F0, 1, PI)
        put([(-12.4, -E), (4.6, -E), (30.0, -E)], F0, 1, 0.0)
        put([(41.6, 5.33 + 6.6), (41.6, -22.6)], L, 1, PI / 2)
        put([(48.0, 17.0), (48.0, 20.2)], L, 3, -PI / 2)
        put([(-27.6, E), (12.4, E)], F0, 3, PI)
        put([(-44.4, z) for z in (-8.4, -10.4, -18.0, -22.6)], F0, 2, -PI / 2)
        put([(-41.5, z) for z in (-11.0, -12.0, -20.0, -21.0, -25.0)], F0, 2, -PI / 2)
