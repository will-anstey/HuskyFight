"""Matthews Arena: corner stairs, concourse, roof, screens and the walls of the ice hall. See matthews.py."""
import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union

import interior_kit as kit
import matthews_plan as M
from interior_geom import polygons, rect, triangulate
from matthews_base import *  # noqa: F401,F403


class Hall(Base):
    # -- stairs in the four corners ------------------------------------------------------------------------------------
    def towers(self):
        """Square stairs round an open well: concourse, lobby or street door, lower walkway, balcony."""
        S, w, B = TOWER - 0.15, 1.35, self.B
        names = {(1, -1): "North Stair", (1, 1): "East Stair", (-1, 1): "South Stair", (-1, -1): "West Stair"}
        ys = [F0, F0 + 1.2, L, TOP, TOP + 1.35, TOP + 2.70, TOP + 4.05, BALCONY]
        at = {"O": (0, 0), "E": (S - w, 0), "S": (0, S - w), "I": (S - w, S - w)}   # landings: outer corner, end wall, side wall, inner corner
        for (sx, sz), name in names.items():
            key = name.lower()
            m = self.m(key, key)
            P = lambda a, b: np.array([sx * (X1 - b), sz * (Z1 - a)])               # a from the long wall, b from the end wall
            sq = lambda a, b: rect(*P(a, b), *P(a + w, b + w))
            order = ["S", "O", "E", "I"] if sx > 0 else ["E", "O", "S", "I"]
            self.flat(m, "bld_arena_floor", rect(*P(0, 0), *P(TOWER, TOWER)), F0, True, CONC)
            for i, y in enumerate(ys):
                a, b = at[order[i % 4]]
                if i:
                    kit.prism(B, key, sq(a, b), y - 0.16, y, "bld_arena_step", "bld_arena_step", "bld_arena_white", tag=CONC)
                    self.C.flat(sq(a, b), y - 0.16, CONC)
                if i < 7:
                    a1, b1 = at[order[(i + 1) % 4]]
                    c, e = np.array([a, b]) + w / 2, np.array([a1, b1]) + w / 2
                    t = (e - c) / np.hypot(*(e - c)) * w / 2
                    p, q = P(*(c + t)), P(*(e - t))
                    d, mid = q - p, P(S / 2, S / 2) - (p + q) / 2
                    kit.flight(B, key, p, q, w - 0.10, y, ys[i + 1], "bld_arena_step", "bld_arena_grey", "r" if d[0] * mid[1] - d[1] * mid[0] > 0 else "l", "rails", "bld_arena_white")
            self.rail(m, [P(S - w, S - w), P(S - w, S) if sx > 0 else P(S, S - w)], BALCONY, 1.0, (0.35, 0.68), 1.0)
            # walls towards the hall with doorways at ice level, at the lower walkway and in the balcony
            lo, hi, y1 = S - w + 0.12, S - 0.12, BALCONY + 2.75
            up = [(lo, hi, y, y + 2.2) for y in (TOP, BALCONY)]
            foot = [(0.12, w - 0.12, F0, F0 + 2.2)]
            span = lambda f, h: (*sorted((f(h[0]), f(h[1]))), h[2], h[3])
            zc, xc = (lambda a: sz * (Z1 - a)), (lambda b: sx * (X1 - b))
            self.wz(xc(TOWER), *sorted((zc(0), zc(TOWER))), -sx, F0, y1, 0.15, "bld_arena_white", "cmu_painted", [span(zc, h) for h in up + (foot if sx > 0 else [])], ko=m, ki=m)
            self.wx(zc(TOWER), *sorted((xc(0), xc(S))), -sz, F0, y1, 0.15, "bld_arena_white", "cmu_painted", [span(xc, h) for h in up + (foot if sx < 0 else [])], ko=m, ki=m)
            self.flat(m, "bld_arena_white", rect(*P(0, 0), *P(S, S)), y1 - 0.15, False, CONC)
            self.flat(m, "bld_arena_grey", rect(*P(0, 0), *P(TOWER, TOWER)), y1, True, CONC)
            for y, a, b in ((F0 + 2.7, S / 2, S / 2), (TOP + 3.0, S / 2, S / 2)):
                p = P(a, b)
                B.light(p[0], y, p[1], key, 5.0, 8.0, size=(0.3, 0.3), kind=0)
            p = P(S / 2, S / 2)
            self.lamp(key, p[0], p[1], y1 - 0.15, 8.0, 11.0)
            self.room(name, "stair", 1, rect(*P(0, 0), *P(TOWER, TOWER)), TOP, TOP + 3)
            for n, p in (((-sx, 0), (xc(TOWER), zc((lo + hi) / 2))), ((0, -sz), (xc((lo + hi) / 2), zc(TOWER)))):
                self.write(m, "BALCONY", p, n, TOP + 2.38, 0.13, "int_text_accent")
                B.prop("sign_exit_wall", p[0] + n[0] * 0.01, p[1] + n[1] * 0.01, math.atan2(n[0], -n[1]), BALCONY - 0.02, key)

    # -- concourse at ice level ----------------------------------------------------------------------------------------
    RESTROOM = [(-1.6, -0.4, F0, F0 + 2.2), (6.5, 7.7, F0, F0 + 2.2)]
    ARCADE = [(x - 0.9, x + 0.9, TOP, TOP + 2.5) for x in (-2.05, 3.05, 8.15)]

    def concourse(self):
        key = "concourse"
        m, B = self.m(key, "concourse", None, 0), self.B
        self.flat(m, "concrete_polished", HALL.difference(ring(CONCOURSE)).difference(CORNERS).difference(rect(-X1, TUNNEL[0], -A - 0.05, TUNNEL[1])), F0, True, CONC)
        ways = unary_union([rect(x - 1.11, -Z1, x + 1.11, Z1) for x in VOM] + [rect(-X1, TUNNEL[0], -A, TUNNEL[1])])
        self.riser(m, "cmu_painted", CONCOURSE, F0, L - 0.2, ways, inward=False)
        self.riser(m, "bld_sign_red", CONCOURSE + 0.006, F0 + 1.25, F0 + 1.45, ways.buffer(0.02), inward=False, tag=None)
        # the ceiling steps up with the rows above
        tun = rect(-X1, TUNNEL[0] - 0.2, -A, TUNNEL[1] + 0.2)
        for k in range(5, LOWN):
            cut = PORTAL_CUT if k > 5 else tun
            self.flat(m, "bld_arena_white", ring(low_d(k + 1)).difference(ring(low_d(k))).difference(cut).intersection(HALL), low_y(k) - 0.2, False, CONC)
            self.riser(m, "bld_arena_white", low_d(k + 1), low_y(k) - 0.2, low_y(k + 1) - 0.2, PORTAL_CUT.union(tun) if k == 5 else PORTAL_CUT, inward=False)
        self.flat(m, "bld_arena_white", HALL.difference(ring(low_d(LOWN))).difference(unary_union([CORNERS, PORTAL_CUT])), TOP - 0.2, False, CONC)
        for s in (-1, 1):                                                           # which seats, and what lies behind the opening
            for x in VOM:
                near = sorted(self.blocks, key=lambda b: (b[0] > 30, abs(b[2][0] - x) + (abs(b[2][1] - s * 18) > 6) * 50))[:2]
                t = "SECTIONS %d - %d" % tuple(sorted(b[0] for b in near)) if x else "TEAM BENCHES" if s < 0 else "PENALTY BOXES"
                self.write(m, t, (x, s * (W + CONCOURSE + 0.15)), (0, s), L - 0.1, 0.12, "int_text_accent")
        c = np.array(ring(CONCOURSE + 1.9).exterior.coords)
        k = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
        n = round(k[-1] / 6.0)
        for i in range(n):
            s = k[-1] * (i + 0.5) / n
            p = np.array([np.interp(s, k, c[:, 0]), np.interp(s, k, c[:, 1])])
            if TUNNEL_CUT.buffer(0.8).contains(Point(p)):
                continue
            y = L - 0.2 if PORTAL_CUT.buffer(0.7).contains(Point(p)) else low_y(5 + int((dist(p) - CONCOURSE) / TREAD)) - 0.2
            o = outward(p)
            self.tube_light(key, p[0], p[1], y - 0.02, math.atan2(o[0], -o[1]))
        # food stands, bins, benches along the outer wall
        for x, s in ((-23.5, -1), (22.5, -1), (-22.0, 1), (-7.2, 1), (7.2, 1), (22.0, 1)):
            B.prop("stand_concession", x, s * (Z1 - 0.66), PI if s < 0 else 0.0, F0, key)
            B.light(x, F0 + 2.3, s * (Z1 - 1.6), key, 3.0, 5.0, (1.0, 0.86, 0.66), (1.6, 0.3))
        for x, s, name, off in ((-19.5, -1, "trash_bin", 0.3), (18.6, -1, "trash_bin", 0.3), (-18.2, 1, "trash_bin", 0.3), (-3.6, 1, "recycling_bin", 0.3), (10.6, 1, "trash_bin", 0.3), (25.4, 1, "recycling_bin", 0.3),
                                (-15.0, 1, "bench_campus_wood", 0.42), (14.6, 1, "bench_campus_wood", 0.42), (-14.8, -1, "bench_campus_wood", 0.42), (0.0, 1, "water_fountain", 0.02), (-11.0, -1, "notice_board", 0.03), (17.4, 1, "notice_board", 0.03)):
            B.prop(name, x, s * (Z1 - off), PI if s < 0 else 0.0, F0, key)
        self.room("Concourse", "corridor", 0, rect(-20, -Z1, 20, -W - 6.2), F0, F0 + 2.4)
        self.room("Concourse, Alley Side", "corridor", 0, rect(-20, W + 6.2, 20, Z1), F0, F0 + 2.4)
        self.restrooms()

    def restrooms(self):
        """Below the arcade, entered from the concourse."""
        key, x0, xm, x1, B = "restrooms", -6.5, 3.05, 12.6, self.B
        r = self.m(key, "restrooms", 30.0, 0)
        z0, z1, h, mat = M.PORCH[1] + 0.4, -24.05, F0 + 2.75, "tile_subway"
        g = rect(x0, z0, x1, z1)
        self.flat(r, "tile_white", unary_union([g, *[rect(h[0], z1, h[1], -Z1) for h in self.RESTROOM]]), F0, True, TILE)
        self.flat(r, "acoustic_tile", g, h, False, CONC)
        self.wx(z0, x0, x1, 1, F0, h, 0.2, mat, None, ko=r, tag=TILE)
        self.wz(x0, z0, z1, 1, F0, h, 0.2, mat, None, ko=r, tag=TILE)
        self.wz(x1, z0, z1, -1, F0, h, 0.2, mat, None, ko=r, tag=TILE)
        self.wz(xm - 0.07, z0, z1, -1, F0, h, 0.14, mat, mat, ko=r, ki=r, tag=TILE)
        self.wx(z1, x0, x1, -1, F0, h, 0.1, mat, None, self.RESTROOM, ko=r, kr=self.none, col=False)
        for a, b, who, t, x in ((x0, xm - 0.15, "Men's Restroom", "MEN", -1.0), (xm + 0.15, x1, "Women's Restroom", "WOMEN", 7.1)):
            for j in range(4):
                for n, d in (("stall", 0.78), ("toilet", 0.38)):
                    B.prop(n, a + 0.6 + j * 0.97, z0 + d, PI, F0, key)
            for j in range(3):
                B.prop("sink_counter", b - 0.77 - j * 1.52, z0 + 0.29, PI, F0, key)
                B.prop("mirror_wall", b - 0.77 - j * 1.52, z0 + 0.01, PI, F0, key)
            for c in (a + 2.4, b - 2.4):
                self.tube_light(key, c, (z0 + z1) / 2, h - 0.02, 0.0, 4.5, 8.0)
            self.room(who, "restroom", 0, rect(a, z0, b, z1), F0, F0 + 2.6)
            self.write(self.m("concourse"), t, (x, -Z1), (0, 1), F0 + 2.42, 0.13, "int_text_accent")

    # -- roof ----------------------------------------------------------------------------------------------------------
    def roof(self):
        m, o, C = self.m("roof", "roof"), self.ext["hall"], self.C
        b = o.base
        x0, x1, e = -41.25 - 0.30, 41.25 + 0.30, 24.05 + 0.40
        ye, k, trim = EAVE - 0.40 * SLOPE, math.hypot(1, SLOPE), "bld_panel_charcoal"
        sheet = lambda kk, mat, c, n, uv: kk.tris(mat, c, np.tile(n, (4, 1)), uv, kk._wind(c, np.tile(n, (4, 1)), [(0, 1, 2), (0, 2, 3)]))
        for s in (-1, 1):
            n = np.array([0, 1, s * SLOPE]) / k
            c = [(x0, ye, s * e), (x1, ye, s * e), (x1, RIDGE, 0), (x0, RIDGE, 0)]
            for kk in (b, o.far):
                sheet(kk, "roof_shingle", c, n, [(x0, 0), (x1, 0), (x1, -e * k), (x0, -e * k)])
            C.quad(*c, CONC)
            zs = np.linspace(Z1, 0, 7)                                              # boards seen from inside
            for a, d in zip(zs, zs[1:]):
                sheet(m, "wood_ply", [(-X1, under(a), s * a), (X1, under(a), s * a), (X1, under(d), s * d), (-X1, under(d), s * d)], -n, [(0, a * k), (2 * X1, a * k), (2 * X1, d * k), (0, d * k)])
            C.quad((-X1, under(Z1), s * Z1), (X1, under(Z1), s * Z1), (X1, under(0), 0), (-X1, under(0), 0), WOOD)
            b.beam(trim, (x0, ye - 0.12, s * (e - 0.02)), (x1, ye - 0.12, s * (e - 0.02)), 0.05, 0.26)
            sheet(b, trim, [(x0, ye - 0.24, s * e), (x1, ye - 0.24, s * e), (x1, ye - 0.24, s * 24.05), (x0, ye - 0.24, s * 24.05)], (0, -1.0, 0), [(0, 0), (83, 0), (83, .4), (0, .4)])
            for x in (x0 + 0.02, x1 - 0.02):                                        # rake boards
                b.beam(trim, (x, ye - 0.10, s * e), (x, RIDGE - 0.10, 0), 0.06, 0.30)
        b.beam(trim, (x0, RIDGE + 0.02, 0), (x1, RIDGE + 0.02, 0), 0.5, 0.06)
        for x in (8.0, 17.0, 26.0):                                                 # square ventilators on the street side
            z, y = -3.6, RIDGE - 3.6 * SLOPE
            b.box("bld_panel_silver", x, z, y - 0.7, y + 1.05, 1.7, 1.7, 0.0, "b")
            b.box("bld_louver", x, z, y + 1.05, y + 1.75, 1.45, 1.45, 0.0, "b")
            b.box("bld_panel_silver", x, z, y + 1.75, y + 1.9, 1.9, 1.9)
            C.box(x, z, y - 0.7, y + 1.9, 1.7, 1.7, 0.0, METAL)
        b.tube("metal_white", (-41.2, RIDGE, 0), (-41.2, RIDGE + 6.0, 0), 0.05, 6)

    def rafters(self):
        """Trusses, purlins, lamps, ducts, banners and the flag."""
        m, B, blk = self.m("roof"), self.B, "bld_arena_black"
        top = lambda z: under(z) - 0.42
        low = lambda z: top(z) - 2.3
        for x in FRAMES:
            for s in (-1, 1):
                m.beam(blk, (x, top(23.5), s * 23.5), (x, top(0), 0), 0.20, 0.22, "e")
                m.beam(blk, (x, low(21.6), s * 21.6), (x, low(0), 0), 0.20, 0.22, "e")
                z = np.linspace(21.6, 0, 9)
                for i, a in enumerate(z[:-1]):
                    d = z[i + 1]
                    m.beam(blk, (x, low(a), s * a), (x, top(a), s * a), 0.10, 0.10, "e")
                    p, q = ((low(a), a), (top(d), d)) if i % 2 == 0 else ((top(a), a), (low(d), d))
                    m.beam(blk, (x, p[0], s * p[1]), (x, q[0], s * q[1]), 0.12, 0.12, "e")
                m.box("bld_arena_red", x, s * 21.6, 8.30, 8.75, 0.5, 0.5, 0.0)      # head of the column
        for s in (-1, 1):
            for z in np.arange(1.6, 23.4, 3.05):                                    # purlins
                m.beam(blk, (-X1, under(z) - 0.16, s * z), (X1, under(z) - 0.16, s * z), 0.12, 0.26, "e")
            m.beam(blk, (FRAMES[0], low(10.8), s * 10.8), (FRAMES[-1], low(10.8), s * 10.8), 0.12, 0.12, "e")
            for i, (a, d) in enumerate(zip(FRAMES, FRAMES[1:])):                    # braces in the plane of the lower chords
                p, q = (10.8, 0.1) if i % 2 else (0.1, 10.8)
                m.beam(blk, (a, low(p), s * p), (d, low(q), s * q), 0.09, 0.09, "e")
            m.tube("metal_grey", (-X1 + 1, 10.7, s * 19.6), (X1 - 1, 10.7, s * 19.6), 0.42, 12, True)      # air duct
            for x in np.arange(-36, 37, 6.0):
                m.cylinder("metal_grey", x, s * 19.3, 10.10, 10.35, 0.16, 8)
        m.beam(blk, (FRAMES[0], low(0), 0), (FRAMES[-1], low(0), 0), 0.14, 0.16, "e")
        for x in FRAMES:                                                            # lamps over the ice: groups of four bells
            for z in (-8.1, 0.0, 8.1) if abs(x) < 20 else (-6.5, 6.5):
                y = low(z) - 0.9
                for i in range(4):
                    c = x + (i - 1.5) * 0.85
                    m.cylinder("metal_grey", c, z, y + 0.18, y + 0.52, 0.16, 8)
                    m.cylinder("metal_white", c, z, y - 0.02, y + 0.20, 0.27, 12)
                    m.disc("bld_lamp_arena", c, y, z, 0.25, 12, up=False)
                m.beam(blk, (x - 1.6, y + 0.58, z), (x + 1.6, y + 0.58, z), 0.06, 0.08)
                m.beam(blk, (x, y + 0.6, z), (x, low(z), z), 0.05, 0.05, "e")
                B.light(x, y - 0.1, z, "roof", 260.0, 34.0, (1.0, 0.98, 0.94), (1.02, 0.55), kind=1)
        spots = [(x, s * 18.4, low(18.0) - 0.25) for x in FRAMES for s in (-1, 1)] + [(s * 38.6, z, 9.6) for s in (-1, 1) for z in (-8.0, 8.0)]
        for x, z, y in spots:                                                       # and over the balcony
            m.cylinder("metal_white", x, z, y, y + 0.3, 0.24, 12)
            m.disc("bld_lamp_arena", x, y + 0.01, z, 0.22, 12, up=False)
            m.beam(blk, (x, y + 0.3, z), (x, under(z) - 0.1, z), 0.03, 0.03, "e")
            B.light(x, y - 0.1, z, "roof", 24.0, 14.0, (1.0, 0.97, 0.92), (1.15, 0.7), kind=1)
        i = 0
        for x in FRAMES[1:-1]:                                                      # banners below the trusses
            for z in (-5.6, -4.0, -2.4, 2.4, 4.0, 5.6):
                B.prop(("banner_rafters", "banner_rafters_b", "banner_rafters_c")[i % 3], x, z, PI / 2 if x < 0 else -PI / 2, low(z) - 0.12, "roof")
                i += 1
        self.flag(m, -11.4, 0.0, low(0) - 0.35, 2.9, 4.6)
        for s in (-1, 1):                                                           # loudspeakers
            c, y = np.array([s * 6.4, s * 10.2]), 11.4
            for a in np.radians(np.arange(0, 360, 60)):
                v = np.array([math.cos(a), math.sin(a)])
                p, q = c + v * 0.75, c + v * 0.982
                m.box("plastic_black", p[0], p[1], y, y + 0.95, 0.62, 0.45, a + PI / 2)
                m.box("plastic_grey", q[0], q[1], y + 0.12, y + 0.83, 0.48, 0.015, a + PI / 2)
            m.cylinder("metal_grey", c[0], c[1], y + 0.9, y + 1.0, 0.95, 12)
            m.beam(blk, (c[0], y + 1.0, c[1]), (c[0], low(c[1]) + 0.4, c[1]), 0.05, 0.05, "e")

    def flag(self, m, x, z, y, w, h):
        """Flag of the United States, hung upright: the canton is at the top left on both sides."""
        t, c0 = w / 13, y - h * 0.40
        for s in (1, -1):
            n, p = (float(s), 0.0), (x + s * 0.006, z)
            for i in range(13):
                a = -w / 2 + i * t
                vpoly(m, "fabric_red" if i % 2 == 0 else "bld_sign_white", rect(a, y - h, a + t, c0 if i < 7 else y), p, n)
            vpoly(m, "bld_board_cap", rect(-w / 2, c0, -w / 2 + 7 * t, y), p, n)
            for r in range(9):
                for c in range(6 if r % 2 == 0 else 5):
                    cx, cy = -w / 2 + 7 * t * (r + 1) / 10, y - h * 0.40 * (c + (0.5 if r % 2 == 0 else 1.0)) / 6
                    vpoly(m, "bld_sign_white", Polygon([(cx + q * math.cos(b), cy + q * math.sin(b)) for q, b in ((0.055 if k % 2 == 0 else 0.022, math.radians(90 + 36 * k)) for k in range(10))]), p, n, 0.004)
        m.beam("metal_grey", (x, y + 0.03, z - w / 2 - 0.1), (x, y + 0.03, z + w / 2 + 0.1), 0.05, 0.05)
        for e in (-1, 1):
            m.beam("metal_grey", (x, y, z + e * w * 0.45), (x, y + 0.6, z + e * w * 0.45), 0.02, 0.02, "e")

    # -- scoreboards ---------------------------------------------------------------------------------------------------
    def screen(self, m, p, n, w, h, y, depth=0.35):
        """Black case with a dark screen; returns two functions that write and paint on it."""
        n = np.asarray(n, float)
        yaw, c = math.atan2(n[0], -n[1]), np.asarray(p, float) - n * depth / 2
        m.box("bld_arena_black", c[0], c[1], y - 0.12, y + h + 0.12, w + 0.24, depth, yaw)
        self.C.box(c[0], c[1], y - 0.12, y + h + 0.12, w + 0.24, depth, yaw, METAL)
        vpoly(m, "bld_led_screen", rect(-w / 2, y, w / 2, y + h), p, n, 0.006)

        def put(s, cx, cy, size, mat="bld_led_white", space=0.04):
            g, k = lettering(s, size, space)
            vpoly(m, mat, affinity.translate(g, cx - k / 2, y + cy), p, n, 0.018)

        def fill(x0, y0, x1, y1, mat):
            vpoly(m, mat, rect(x0, y + y0, x1, y + y1), p, n, 0.012)
        return put, fill

    def scoreboards(self):
        m, amber, deep = self.m("balcony"), "bld_led_amber", "bld_led_crimson"
        z, y, w, h = -14.2, 8.0, 15.2, 4.1                                          # above the team benches, 50 x 13.5 ft
        put, fill = self.screen(m, (0, z), (0, 1), w, h, y)
        for r in ((-7.5, 3.35, 7.5, 4.0), (-7.3, 1.05, -2.6, 3.15), (2.6, 1.05, 7.3, 3.15)):
            fill(*r, deep)
        put("MATTHEWS ARENA", 0, 3.50, 0.36)
        for x, n, g, s in ((-4.95, "HUSKIES", "3", "31"), (4.95, "VISITORS", "2", "27")):
            put(n, x, 2.60, 0.36)
            put(g, x, 1.22, 1.15)
            put("SHOTS " + s, x, 0.36, 0.34)
        put("11", -0.86, 1.95, 0.95, amber)
        put("26", 0.86, 1.95, 0.95, amber)
        for a in (2.16, 2.56):
            fill(-0.09, a, 0.09, a + 0.18, amber)
        put("PERIOD 3", 0, 1.25, 0.38)
        put("NOR'EASTER WARNING", 0, 0.40, 0.21, amber)
        for x in (-6.0, -2.0, 2.0, 6.0):
            m.beam("bld_arena_black", (x, y + h, z - 0.18), (x, under(z) - 0.2, z - 0.18), 0.09, 0.09, "e")
        self.B.light(0, y + 2, z + 0.8, "balcony", 14.0, 16.0, (1.0, 0.72, 0.62), (8.0, 3.5), direction=(0, -0.35, 0.94))
        put, fill = self.screen(m, (-A - EDGE + 0.34, 0), (1, 0), 6.0, 1.05, BF - 0.90, 0.30)      # clock on the balcony front at the far end
        put("PERIOD 3", 0, 0.10, 0.13)
        put("11", -0.36, 0.42, 0.44, amber)
        put("26", 0.36, 0.42, 0.44, amber)
        for x, n in ((-2.4, "19"), (2.4, "7")):
            put("PENALTY", x, 0.74, 0.13)
            put(n, x, 0.24, 0.34, "bld_led_red")
        for a in (0.52, 0.70):
            fill(-0.03, a, 0.03, a + 0.06, amber)
        w = self.m("roof")                                                          # section numbers on the wall behind the balcony
        for num, c, _ in self.blocks:
            if num < 31:
                continue
            if abs(outward(c[:2])[0]) > 0.75:
                p, n = (math.copysign(X1, c[0]), float(np.clip(c[1] * 1.05, -17, 17))), (-math.copysign(1, c[0]), 0.0)
            else:
                p, n = (float(np.clip(c[0] * 1.08, -34, 34)), math.copysign(Z1, c[1])), (0.0, -math.copysign(1, c[1]))
            vpoly(w, "bld_sign_white", rect(-0.32, BALCONY + 2.35, 0.32, BALCONY + 2.83), p, n, 0.012)
            self.raised(w, str(num), p, n, BALCONY + 2.45, 0.28, "bld_arena_black", 0.004, gap=0.018)

    # -- walls of the hall ---------------------------------------------------------------------------------------------
    def hall_walls(self):
        """The outer walls, from the concourse floor to the roof. Materials change with the storey inside."""
        c, w, t = self.m("concourse"), self.m("roof"), M.WALL
        x0, z0, x1, z1 = M.HALL
        doors = {d["name"]: d for d in M.DOORS}
        op = lambda n: (doors[n]["x"] - doors[n]["w"] / 2, doors[n]["x"] + doors[n]["w"] / 2, doors[n]["y"], doors[n]["y"] + doors[n]["h"])
        lower = [(F0, TOP - 0.2, c, "cmu_painted"), (TOP - 0.2, BALCONY - 0.6, self.m("bowl"), "bld_arena_white")]
        street = self.RESTROOM + self.ARCADE + [op("north stair"), op("west tower")]
        alley = [op("south tower"), op("alley a"), op("alley b")]
        within = lambda holes, y0, y1: [h for h in holes if h[2] < y1 - 0.05 and h[3] > y0 + 0.05]
        for z, s, holes in ((z0, -1, street), (z1, 1, alley)):
            for y0, y1, k, mat in lower + [(BALCONY - 0.6, under(Z1), w, "bld_arena_white")]:
                self.wx(z, x0, x1, s, y0, y1, t, None, mat, within(holes, y0, y1), ki=k, reveal="bld_arena_white")
        # ends: inside in the same bands, the gable above in two tones with a red line, as it was
        ne = [(z - 1.2, z + 1.2, L, L + 2.5) for z in PORTAL] + [(sz * 19.45 - 0.575, sz * 19.45 + 0.575, L, L + 2.2) for sz in (-1, 1)]
        sw = [(TUNNEL[0], TUNNEL[1], F0, F0 + 3.1), (-17.2, -15.6, F0, F0 + 2.3)]
        self.ends = {1: ne, -1: sw}
        for x, s, holes in ((x1, 1, ne), (x0, -1, sw)):
            y2 = EAVE - 0.5
            for y0, y1, k, mat in lower + [(BALCONY - 0.6, y2, w, "bld_arena_dark")]:
                self.wz(x, z0 + t, z1 - t, s, y0, y1, t, None, mat, within(holes, y0, y1), ki=k, reveal="bld_arena_white")
            p, n = (x - s * t, 0.0), (float(-s), 0.0)
            g = Polygon([(-Z1, y2), (Z1, y2), (Z1, under(Z1)), (0, under(0)), (-Z1, under(Z1))])
            for a, b, mat in ((0, 11.6, "bld_arena_dark"), (11.6, 11.85, "bld_sign_red"), (11.85, 40, "bld_arena_white")):
                vpoly(w, mat, g.intersection(rect(-30, a, 30, b)), p, n)
            for a in (-14.0, -7.0, 0.0, 7.0, 14.0):                                  # posts in the gable
                w.box("bld_arena_grey", p[0] - s * 0.09, a, 11.85, under(a) - 0.05, 0.18, 0.25, 0.0, "tb")
            for q in triangulate(g):
                self.C.tri(*[(x - s * t / 2, v[1], v[0]) for v in q], CONC)
        self.faces(street, alley)

    def faces(self, street, alley):
        """Street and alley side: painted wall in bays, strips of brown brick, small windows, light metal siding below the eave."""
        o, G = self.ext["hall"], -0.7
        b, d, f = o.base, o.near, o.far
        x0, z0, x1, z1 = M.HALL
        white, brown = "stucco_cream", "brick_dark"
        rows = [(G, 0.8, white), (0.8, 2.15, brown), (2.15, 4.7, white), (4.7, 5.55, brown), (5.55, 8.35, white), (8.35, EAVE - 0.2, "bld_siding")]
        edges = [-40.8, *FRAMES, 40.8]
        a0, a1 = M.PORCH[0], M.PORCH[2]
        for z, s, holes in ((z0, -1, street), (z1, 1, alley)):
            end, back = (M.FRONT[0] if s < 0 else x1), ("f" if s > 0 else "k")
            holes = [h for h in holes if h not in self.RESTROOM and h not in self.ARCADE]
            covered = lambda x, y, r: s < 0 and y < 5.6 and a0 - r < x < a1 + r        # behind the arcade
            for y0, y1, mat in rows:
                hs = [h for h in holes if h[2] < y1 - 0.02 and h[3] > y0 + 0.02] + ([(a0, a1, G, 5.55)] if s < 0 and y0 < 5.5 else [])
                self.wx(z, x0, end, s, y0, y1, 0.2, mat, None, hs, ko=b, kr=self.none, col=False)
            for h in holes:
                r = -s * 0.22
                self.wx(z + r, h[0], h[1], s, h[2], h[3], 0.01, "bld_panel_slate", None, ko=o.shut, col=False)
            f.face(white, (x0, z) if s > 0 else (end, z), (end, z) if s > 0 else (x0, z), G, EAVE - 0.2)
            out = lambda mat, xa, xb, ya, yb, t: self.solid(d, mat, xa, z, xb, z + s * t, ya, yb, back, col=False)
            for x in edges:                                                         # piers
                if x < end - 0.3 and not covered(x, 0, 0.5):
                    out(white, x - 0.45, x + 0.45, G, 8.35, 0.14)
                elif covered(x, 0, 0.5):
                    out(white, x - 0.45, x + 0.45, 6.2, 8.35, 0.14)
            for y0, y1 in ((2.15, 2.45), (4.45, 4.7), (5.55, 5.8), (8.05, 8.45)):
                for a, c in [(x0, a0), (a1, end)] if s < 0 and y0 < 5.5 else [(x0, end)]:
                    out(white, a, c, y0, y1, 0.08)
            for a, c in zip(edges, edges[1:]):
                for u in (0.30, 0.70):
                    x = a + (c - a) * u
                    for y in (3.05, 6.45):
                        if x > end - 0.6 or covered(x, y, 0.5) or any(h[0] - 0.4 < x < h[1] + 0.4 and h[2] < y + 0.8 and h[3] > y for h in holes):
                            continue
                        out("bld_frame_bronze", x - 0.25, x + 0.25, y, y + 0.75, 0.03)
                        out("bld_glass_dark", x - 0.19, x + 0.19, y + 0.06, y + 0.69, 0.045)
            for x in np.arange(x0 + 0.3, end, 0.6):                                 # ribs of the siding
                d.box("bld_siding", x, z + s * 0.025, 8.45, EAVE - 0.2, 0.07, 0.05, 0.0, back + "tb")
        g = Polygon([(-24.05, 6.4), (24.05, 6.4), (24.05, EAVE - 0.1), (0, RIDGE - 0.1), (-24.05, EAVE - 0.1)])
        red = Polygon([(-24.05, EAVE - 0.1), (-24.05, EAVE - 1.0), (0, RIDGE - 1.15), (24.05, EAVE - 1.0), (24.05, EAVE - 0.1), (0, RIDGE - 0.1)])
        for k in (b, f):
            vpoly(k, white, g, (x1, 0), (1.0, 0.0))
            vpoly(k, white, g.difference(red), (x0, 0), (-1.0, 0.0))
            vpoly(k, "bld_sign_red", red, (x0, 0), (-1.0, 0.0))
            vpoly(k, white, unary_union([rect(M.ANNEX2[3], G, 24.05, 6.4), rect(M.ANNEX2[1], 3.4, M.ANNEX2[3], 6.4)]), (x0, 0), (-1.0, 0.0))
        # olive steel frame that stands in front of the south-west gable
        col, x, u = "bld_arena_olive", x0 - 0.75, 0.24
        yr = lambda z: EAVE + (24.05 - abs(z)) * SLOPE - 1.6
        foot = lambda z: 7.0 if z < 3.9 else 3.4 if z < 11.9 else -0.3
        posts = (-19.0, -12.0, -5.5, 0.0, 5.5, 12.0, 19.0)
        for z in posts:
            b.beam(col, (x, foot(z), z), (x, yr(z), z), u, u)
        for y in (9.4, 12.6, 15.8, 18.8):
            r = min(19.0, 24.05 - max(0.0, y + 1.6 - EAVE) / SLOPE)
            b.beam(col, (x, y, -r), (x, y, r), 0.2, 0.2)
        for a, c in zip(posts, posts[1:]):
            a, c = (a, c) if abs(a) > abs(c) else (c, a)                            # from the outer foot to the inner head
            b.beam(col, (x - 0.12, max(foot(a), foot(c)) + 0.4, a), (x - 0.12, min(yr(a), yr(c)) - 0.2, c), 0.16, 0.16)
        for z in (12.6, 19.0):                                                      # raking legs on the car park side
            b.beam(col, (x - 4.4, -0.2, z), (x, yr(z) - 0.6, z), u, u)
            for h in (3.2, 6.6):
                t = (h + 0.2) / (yr(z) - 0.4)
                d.beam(col, (x - 4.4 + 4.4 * t, h, z), (x, h, z), 0.15, 0.15)
            self.solid(d, "concrete_smooth", x - 4.9, z - 0.5, x - 3.9, z + 0.5, -0.5, 0.25)
            self.C.wall((x - 4.0, z), (x, z), -0.3, 2.6, 0.25, METAL)
