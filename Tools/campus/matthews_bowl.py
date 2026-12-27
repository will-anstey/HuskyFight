"""Matthews Arena: ice, boards, benches, lower seats, balcony. See matthews.py."""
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


class Bowl(Base):
    # -- ice -----------------------------------------------------------------------------------------------------------
    def ice(self):
        m = self.m("ice", "ice")
        sheet, used, out = ring(0.0), [], []

        def lay(mat, g):
            g = g.intersection(sheet)
            if used:
                g = g.difference(unary_union(used))
            g = shapely.set_precision(g, 1e-4)
            used.append(g)
            out.append((mat, g))
        hoop = lambda x, z, r, w, n=64: disc(x, z, r + w / 2, n).difference(disc(x, z, r - w / 2, n))
        goal = A - 3.35
        red, blue = "ice_rink_red", "ice_rink_blue"
        lay(red, rect(-0.15, -W, 0.15, W).difference(disc(0, 0, 4.545, 64)))
        for s in (-1, 1):
            lay(blue, rect(s * 7.62, -W, s * 7.92, W))
            lay(red, rect(s * goal - 0.025, -W, s * goal + 0.025, W))
            half = rect(s * goal, -3, s * (goal - 4), 3)
            lay(red, hoop(s * goal, 0, 1.83, 0.05).intersection(half))
            lay("ice_rink_light", disc(s * goal, 0, 1.805, 64).intersection(half))
            for z in (-6.7, 6.7):
                x = s * (goal - 6.1)
                lay(red, disc(x, z, 0.305, 24))
                lay(red, hoop(x, z, 4.57, 0.05))
                for a in (-1, 1):
                    for b in (-1, 1):
                        lay(red, unary_union([rect(x + a * 0.61, z + b * 0.23, x + a * 1.83, z + b * 0.28), rect(x + a * 0.61, z + b * 0.23, x + a * 0.66, z + b * 1.14)]))
                    for b in (-0.86, 0.86):
                        lay(red, rect(x + b - 0.025, z + a * 4.6, x + b + 0.025, z + a * 5.2))
                lay(red, disc(s * 6.1, z, 0.305, 24))
        lay(blue, hoop(0, 0, 4.57, 0.05))
        lay(red, hoop(0, W, 3.05, 0.05).intersection(rect(-4, W - 4, 4, W)))
        # the middle: a snow crystal of our own
        twig = lambda x, k: [affinity.translate(affinity.rotate(rect(0, -0.10, k, 0.10), s * 55, origin=(0, 0)), x, 0) for s in (-1, 1)]
        arm = unary_union([rect(0.3, -0.15, 3.6, 0.15), *twig(1.25, 1.25), *twig(2.25, 0.85)])
        for i in range(6):
            lay(red if i % 2 else "ice_rink_black", affinity.rotate(arm, 60 * i, origin=(0, 0)).difference(disc(0, 0, 0.75, 24)))
        lay(blue, disc(0, 0, 0.15, 16))
        lay(red, disc(0, 0, 0.62, 24).difference(disc(0, 0, 0.42, 24)))
        g, w = lettering("MATTHEWS ARENA", 0.72, 0.06)
        for s in (-1, 1):
            t = affinity.translate(g, -w / 2, -0.36)
            lay("ice_rink_black", shapely.transform(t, lambda v, s=s: np.stack([v[:, 0] * s, -v[:, 1] * s + s * 9.6], 1)))
        out.append(("ice_rink", shapely.set_precision(sheet.difference(unary_union(used)), 1e-4)))
        for mat, g in out:
            for p in polygons(g):
                if p.area > 1e-5:
                    m.flat(mat, p, YI)
        m.flat("ice_rink", ring(0.09), YI - 0.015)                                   # closes the hairlines between the colours
        self.C.flat(sheet, YI, ICE)
        for s in (-1, 1):
            self.B.prop("goal_hockey", s * goal, 0, -s * PI / 2, YI, "ice")
            self.C.box(s * (goal + 0.42), 0.0, YI, YI + 1.2, 0.84, 1.86, 0.0, PLASTIC)      # nobody climbs into the net
        self.room("The Ice", "sports", 0, rect(-20, -11, 20, 11), YI, YI + 3)

    # -- boards and glass ----------------------------------------------------------------------------------------------
    def boards(self):
        m, B = self.m("ice"), self.B
        h, half = YI + 1.07, 0.56
        gates = [("n", x) for x in (-11.45, -1.9, 1.9, 11.45)] + [("s", x) for x in (-4.35, 4.35)]
        cut = [rect(x - half, (-1 if k == "n" else 1) * (W - 0.3), x + half, (-1 if k == "n" else 1) * (W + 0.3)) for k, x in gates]
        cut = unary_union(cut + [rect(A - 0.3, 3.6 - half, A + 0.3, 3.6 + half), rect(-A - 0.3, TUNNEL[0] + 0.25, -A + 0.6, TUNNEL[1] - 0.25)])
        body = ring(0.10).difference(ring(0.0))
        cap = "bld_board_cap"
        for g, y0, y1, side, top, low in ((body, YI - 0.03, h, "bld_board_white", "", None), (ring(0.0).difference(ring(-0.012)), YI, YI + 0.20, "bld_board_kick", None, None),
                                          (ring(0.125).difference(ring(-0.025)), h, h + 0.045, cap, None, cap)):
            for p in polygons(g.difference(cut)):
                kit.prism(B, "ice", p, y0, y1, side, top, low, collide=False)
        for p in polygons(body.difference(cut)):
            kit.prism_col(B, p, F0 - 0.02, h + 0.045, PLASTIC)
        self.flat(m, "rubber_floor", body.intersection(cut), F0 + 0.012, True, CONC)
        for k, x in gates:                                                          # doors stand open against the outside of the boards
            s = -1 if k == "n" else 1
            side = -1 if abs(x) > 5 or k == "s" else 1
            B.prop("boards_gate", x + (half + 0.03) * math.copysign(1, x) * -side, s * (W + 0.58), PI / 2, F0, "ice")
        B.prop("boards_gate", A + 0.58, 3.6 - half - 0.03, 0.0, F0, "ice")
        for z, s in ((TUNNEL[0] + 0.25, -1), (TUNNEL[1] - 0.25, 1)):                # the wide gate for the resurfacer
            self.solid(m, "bld_board_white", -A - 0.14, z - 0.05, -A - 1.80, z + 0.05, F0 + 0.04, h, "t", PLASTIC)
            self.solid(m, cap, -A - 0.12, z - 0.07, -A - 1.82, z + 0.07, h, h + 0.045, tag=PLASTIC)
        # glass: chords of about 1.2 m between steel posts, higher round the ends, none in front of the team benches
        d, y0, r = 0.05, h + 0.045, R0 + 0.05
        lines = [("n", (-CX, -W - d), (-BENCH, -W - d)), ("n", (BENCH, -W - d), (CX, -W - d)), ("s", (-CX, W + d), (-4.35 - half, W + d)), ("s", (-4.35 + half, W + d), (4.35 - half, W + d)),
                 ("s", (4.35 + half, W + d), (CX, W + d)), ("e", (A + d, -CZ), (A + d, 3.6 - half)), ("e", (A + d, 3.6 + half), (A + d, CZ)), ("e", (-A - d, TUNNEL[1] - 0.25), (-A - d, CZ))]
        runs = []
        for k, a, b in lines:
            n = max(1, round(math.dist(a, b) / 1.22))
            runs.append((k, [np.array(a) + (np.array(b) - a) * i / n for i in range(n + 1)]))
        for sx, sz, a in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            p = [np.array((sx * CX + r * math.cos(v), sz * CZ + r * math.sin(v))) for v in np.radians(np.linspace(a, a + 90, 13))]
            runs.append(("c", [q for q in p if not (sx < 0 and sz < 0) or q[1] < TUNNEL[0] + 0.2]))
        for k, pts in runs:
            top = y0 + (2.30 if k in "ec" else 1.52)
            for p in pts:
                o = outward(p)
                m.box("bld_frame_silver", p[0], p[1], y0, top + 0.01, 0.045, 0.05, math.atan2(o[1], o[0]), "b")
            for a, b in zip(pts, pts[1:]):
                n = -outward((a + b) / 2)
                if -(b - a)[1] * n[0] + (b - a)[0] * n[1] < 0:
                    a, b = b, a
                u = (b - a) / np.hypot(*(b - a)) * 0.028
                a, b = a + u, b - u
                m.vrect("glass_clear", a, b, y0 + 0.005, top)
                self.C.quad((a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], top, b[1]), (a[0], top, a[1]), GLASS)
        k = 0                                                                       # adverts with invented names
        for x, z, yaw in [(x, -W + 0.004, PI) for x in (-20.4, -17.0, 17.0, 20.4)] + [(x, W - 0.004, 0.0) for x in (-20.0, -16.5, -12.6, -9.0, 9.0, 12.6, 16.5, 20.0)] + [(A - 0.004, z, -PI / 2) for z in (-2.9, -0.2)]:
            B.prop("boards_ad_" + "abcdef"[k % 6], x, z, yaw, YI + 0.63, "ice")
            k += 1

    # -- lower seats ---------------------------------------------------------------------------------------------------
    def bowl(self):
        m, B = self.m("bowl", "lower seats"), self.B
        cut = {}
        for k in range(LOWN + 1):
            v = (VOMS if k < 5 else []) + ([ZONES] if k < 2 else []) + ([TUNNEL_CUT] if k < 6 else [PORTAL_CUT])
            cut[k] = unary_union(v)
        self.low = {}
        for k in range(LOWN):
            g = ring(low_d(k + 1)).difference(ring(low_d(k))).difference(cut[k]).intersection(HALL)
            self.low[k] = g
            self.flat(m, "bld_arena_floor", g, low_y(k), True, CONC)
            y0 = low_y(k - 1) if k else F0
            if k == 2:
                self.riser(m, "bld_arena_step", low_d(k), F0, low_y(k), cut[k], ZONES)
                self.riser(m, "bld_arena_step", low_d(k), y0, low_y(k), cut[k].union(ZONES))
            else:
                self.riser(m, "bld_arena_step", low_d(k), y0, low_y(k), unary_union([cut[k], TUNNEL_CUT, *VOMS]))
        for s, h in ((-1, BENCH + 0.12), (1, BOX + 0.12)):                           # ends of the two rows that stop beside the benches and boxes
            for e in (-1, 1):
                for k in (0, 1):
                    a, b = (e * h, s * (W + low_d(k))), (e * h, s * (W + low_d(k + 1)))
                    a, b = (a, b) if e * s > 0 else (b, a)
                    m.vrect("bld_arena_step", a, b, F0, low_y(k), 0.0)
                    self.C.quad((a[0], F0, a[1]), (b[0], F0, b[1]), (b[0], low_y(k), b[1]), (a[0], low_y(k), a[1]), CONC)
        walk = HALL.difference(ring(low_d(LOWN))).difference(CORNERS).difference(PORTAL_CUT)
        self.flat(m, "bld_arena_floor", walk, TOP, True, CONC)
        self.riser(m, "bld_arena_step", low_d(LOWN), low_y(LOWN - 1), TOP, PORTAL_CUT)
        self.room("Lower Walkway", "corridor", 1, rect(-20, -Z1, 20, -W - 8.8), TOP, TOP + 2.5)
        # aisles with half steps
        self.low_aisles = aisles(False)
        for a in self.low_aisles:
            for k in range(LOWN):
                self.steps("bowl", a.intersection(self.low[k]), low_d(k), low_y(k), LOWR)
            for q in polygons(a.intersection(ring(LOW0).difference(ring(LOW0 - 0.32))).difference(cut[0])):
                if q.area > 0.25:                                                   # first step from the walkway
                    kit.prism(B, "bowl", q, F0, F0 + 0.25, "bld_arena_step", tag=CONC)
        # rail in front of the first row
        for k, zone in ((0, None), (2, ZONES)):
            ln = LineString(list(ring(low_d(k) + 0.06).exterior.coords)).difference(cut[k].buffer(0.03))
            ln = ln.difference(unary_union([a.buffer(0.02) for a in self.low_aisles])) if zone is None else ln.intersection(zone.buffer(-0.1))
            for s in getattr(ln, "geoms", [ln]):
                if s.length > 0.3:
                    self.rail(m, s.simplify(0.01).coords, low_y(k), 0.88)
        # ways out below the seats, between white cheek walls
        for x in VOM:
            for s in (-1, 1):
                d0, z = low_d(2) if x == 0 else LOW0, s * (W + CONCOURSE)
                for e in (-1, 1):
                    self.wedge(m, (x + e * 1.025, s * (W + d0)), (x + e * 1.025, z), 0.15, F0, low_y(2 if x == 0 else 0) + 0.85, L + 0.85, "bld_arena_white")
                self.wx(z, x - 1.1, x + 1.1, -s, L - 0.2, L + 0.85, 0.15, "bld_arena_white", "bld_arena_white", ko=m, ki=m)
                for y, up in ((L + 0.85, True), (L - 0.2, False)):
                    m.flat("bld_arena_white", rect(x - 1.1, z, x + 1.1, z + s * 0.15), y, up)
                B.prop("sign_exit_wall", x, z - s * 0.01, 0.0 if s > 0 else PI, L + 0.42 - 2.45, "bowl")
                self.keep.append(rect(x - 1.3, z - s * 0.1, x + 1.3, z + s * 0.2))
        x = -A - low_d(6)
        for z in (TUNNEL[0] - 0.1, TUNNEL[1] + 0.1):
            self.wedge(m, (-A - LOW0, z), (x, z), 0.2, F0, low_y(0) + 0.85, low_y(6) + 0.85, "bld_arena_white")
        self.wz(x, TUNNEL[0] - 0.2, TUNNEL[1] + 0.2, 1, low_y(6) - 0.2, low_y(6) + 0.85, 0.15, "bld_arena_white", "bld_arena_white", ko=m, ki=m)
        for y, up in ((low_y(6) + 0.85, True), (low_y(6) - 0.2, False)):
            m.flat("bld_arena_white", rect(x - 0.15, TUNNEL[0] - 0.2, x, TUNNEL[1] + 0.2), y, up)
        self.keep.append(rect(x - 0.2, TUNNEL[0] - 0.25, x + 0.1, TUNNEL[1] + 0.25))
        self.write(m, "LOCKER ROOMS", (x, sum(TUNNEL) / 2), (1, 0), low_y(6) + 0.36, 0.26, "bld_arena_red" if False else "int_text_accent")
        # ways in from the lobby, level with it
        for z in PORTAL:
            g = rect(CX, z - 1.2, X1, z + 1.2).difference(ring(low_d(6)))
            self.flat(m, "rubber_floor", g, L, True, CONC)
            self.flat(m, "bld_arena_white", g, L - 0.2, False, CONC)
            x0 = float(g.bounds[0])
            for e in (-1, 1):
                self.wedge(m, (x0 + 0.02, z + e * 1.275), (X1, z + e * 1.275), 0.15, L - 0.2, L + 1.25, TOP + 1.05, "bld_arena_white")

    def steps(self, key, g, d0, y0, rise):
        """One row of an aisle: a half step at its back and a slope for the feet."""
        for p in polygons(g.intersection(ring(d0 + TREAD - 0.02).difference(ring(d0 + TREAD - 0.46)))):
            if p.area > 0.2:
                kit.prism(self.B, key, p, y0, y0 + rise / 2, "bld_arena_step", collide=False)
        f = lambda p: y0 + np.clip((dist(p) - d0) / TREAD, 0, 1) * rise
        for q in polygons(g):
            if q.area < 0.5:
                continue
            for t in triangulate(q):
                y = f(t)
                self.C.tri(*[(t[i][0], y[i], t[i][1]) for i in range(3)], CONC)
            c = np.array(shapely.simplify(q, 0.01).exterior.coords)
            for a, b in zip(c, c[1:]):
                ya, yb = float(f(a)), float(f(b))
                if max(ya, yb) > y0 + 0.03:
                    self.C.quad((a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], yb, b[1]), (a[0], ya, a[1]), CONC)

    # -- team benches and penalty boxes --------------------------------------------------------------------------------
    def benches(self):
        m, B = self.m("ice"), self.B
        d1, h = 1.75, F0 + 1.10

        def low(x0, z0, x1, z1):
            self.solid(m, "bld_board_white", x0, z0, x1, z1, F0, h, "t", PLASTIC)
            self.solid(m, "bld_board_cap", x0 - 0.02, z0 - 0.02, x1 + 0.02, z1 + 0.02, h, h + 0.04, col=False)
        zn, zs = -W - d1, W + d1
        for a, b in ((-BENCH, -1.0), (1.0, BENCH)):
            low(a, zn - 0.10, b, zn)
        for x in (-BENCH, BENCH):
            low(x - 0.05, zn, x + 0.05, -W - 0.13)
        for x in (-1.0, 1.0):
            low(x - 0.05, zn, x + 0.05, zn + 0.70)
        for s, n in ((-1, "Visitors' Bench"), (1, "Home Bench")):
            for i in range(4):
                B.prop("bench_players", s * (3.35 + 2.42 * i), -W - 1.28, PI, F0, "ice")
            self.room(n, "sports", 0, rect(s * 1.2, zn, s * (BENCH - 0.1), -W - 0.2), F0, F0 + 2.4)
        for a, b in ((-BOX, -2.8), (-1.6, 1.6), (2.8, BOX)):
            low(a, zs, b, zs + 0.10)
        for x in (-BOX, -1.6, 1.6, BOX):
            low(x - 0.05, W + 0.13 if abs(x) > 2 else W + 0.13, x + 0.05, zs)
        for s, n in ((-1, "Visitors' Penalty Box"), (1, "Home Penalty Box")):
            B.prop("bench_penalty", s * 4.15, W + 1.38, 0.0, F0, "ice")
            self.room(n, "sports", 0, rect(s * 1.7, W + 0.2, s * (BOX - 0.1), zs - 0.05), F0, F0 + 2.4)
        B.prop("desk_timekeeper", 0.0, W + 0.60, 0.0, F0, "ice")
        # floor at ice level: walkway round the boards, behind the benches, in the ways out
        mats = [rect(-BENCH, zn, BENCH, -W - 0.10), rect(-BOX, W + 0.10, BOX, zs)]
        for g in mats:
            self.flat(m, "rubber_floor", g, F0 + 0.012, True, CONC)
        lane = rect(-X1, TUNNEL[0], -A - 0.05, TUNNEL[1])
        walk = ring(LOW0).union(ZONES.intersection(ring(low_d(2)))).difference(ring(0.10))
        self.flat(m, "bld_arena_floor", walk.difference(unary_union([lane, *mats])), F0, True, CONC)
        self.flat(m, "rubber_floor", lane.difference(ring(0.10)), F0, True, CONC)
        for x in VOM:
            for s in (-1, 1):
                self.flat(m, "bld_arena_floor", rect(x - 0.95, s * (W + (low_d(2) if x == 0 else LOW0)), x + 0.95, s * (W + CONCOURSE)), F0, True, CONC)

    # -- balcony -------------------------------------------------------------------------------------------------------
    def balcony(self):
        m = self.m("balcony", "balcony")
        self.bal = {}
        for j in range(BALN):
            g = ring(bal_d(j + 1)).difference(ring(bal_d(j) if j else EDGE + 0.2)).intersection(HALL)
            self.bal[j] = g
            self.flat(m, "bld_arena_floor", g, bal_y(j), True, CONC)
            if j:
                self.riser(m, "bld_arena_step", bal_d(j), bal_y(j - 1), bal_y(j))
        back = HALL.difference(ring(bal_d(BALN))).difference(CORNERS)
        self.flat(m, "bld_arena_floor", back, BALCONY, True, CONC)
        self.riser(m, "bld_arena_step", bal_d(BALN), bal_y(BALN - 1), BALCONY)
        self.bal[BALN] = back.intersection(rect(-CX, -Z1, CX, Z1))                  # last row along the sides
        for s, n in ((1, "Balcony, Street End"), (-1, "Balcony, Far End")):
            self.room(n, "corridor", 2, rect(s * (X1 - 2.2), -Z1 + 5.3, s * X1, Z1 - 5.3), BALCONY, BALCONY + 2.5)
        # front: white band with the red rail on it, sloping ceiling below
        lo, hi, white = BF - 0.60, BF + 0.14, "bld_board_white"
        self.riser(m, white, EDGE, lo, hi)
        self.flat(m, white, ring(EDGE + 0.2).difference(ring(EDGE)), hi, True, CONC)
        self.riser(m, white, EDGE + 0.2, BF, hi, inward=False)
        for a, b in ((EDGE, BAL0), (BAL0, bal_d(2)), (bal_d(2), bal_d(4)), (bal_d(4), bal_d(BALN))):
            self.lift(m, "bld_arena_white", ring(b).difference(ring(a)).intersection(HALL), soffit, False, CONC)
        self.flat(m, "bld_arena_white", back, float(soffit(20.0)), False, CONC)
        ln = np.array(ring(EDGE + 0.1).exterior.coords)[:-1][::3]
        for a, b in zip(ln, np.roll(ln, -1, 0)):
            self.rail(m, [a, b], hi, 0.90, (0.30, 0.60), 1.5)
        self.bal_aisles = aisles(True)
        for a in self.bal_aisles:
            for j in range(BALN):
                self.steps("balcony", a.intersection(self.bal[j]).difference(ring(bal_d(j))), bal_d(j), bal_y(j), BALR)
        # the name on the side of the team benches, as it was
        self.raised(m, "NORTHEASTERN UNIVERSITY", (0, -W - EDGE), (0, 1), BF - 0.43, 0.38, "bld_sign_red", 0.012, 0.10, gap=0.002)
        self.raised(m, "MATTHEWS ARENA", (0, W + EDGE), (0, -1), BF - 0.43, 0.38, "bld_sign_red", 0.012, 0.10, gap=0.002)
        y = float(soffit(5.2)) - 0.04
        for s in (-1, 1):                                                           # lamps below the balcony
            for x in (-17.1, -5.7, 5.7, 17.1):
                self.lamp("balcony", x + 2.85, s * (W + 5.2), y, 7.0, 11.0)
            for z in (-6.0, 6.0):
                self.lamp("balcony", s * (A + 5.2), z, y, 7.0, 11.0)
            for z in (-1, 1):
                self.lamp("balcony", s * (CX + 9.7), z * (CZ + 9.7), y, 7.0, 11.0)

    # -- seats ---------------------------------------------------------------------------------------------------------
    def seats(self):
        """Rows of folding seats; every block between two aisles becomes a place on the map."""
        self.count, blocks = 0, {}
        rows = [("bowl", self.low_aisles, self.low[k], low_d(k), low_y(k)) for k in range(LOWN)]
        rows += [("balcony", self.bal_aisles, self.bal[j], bal_d(j), bal_y(j)) for j in range(BALN + 1)]
        for key, ways, g, d, y in rows:
            line = d + TREAD - 0.20
            free = g.difference(unary_union([a.buffer(0.03) for a in ways] + self.keep)).buffer(0.01)
            shapely.prepare(free)
            marks = sorted(along(a.centroid.coords[0]) for a in ways)
            for piece in range(8):
                run = []
                for p, n in self.places(piece, line):
                    t = np.array([-n[1], n[0]])
                    ok = shapely.contains(free, Polygon([p + t * 0.235 + n * 0.16, p - t * 0.235 + n * 0.16, p - t * 0.235 - n * 0.44, p + t * 0.235 - n * 0.44]))
                    if ok:
                        run.append((p, n))
                        blocks.setdefault((key, sum(v < along(p) for v in marks) % len(marks)), []).append((*p, y))
                    if not ok or len(run) == 4:
                        self.put(key, run, y)
                        run = []
                self.put(key, run, y)
        for key, first in (("bowl", 1), ("balcony", 31)):
            for i, b in enumerate(sorted(k[1] for k in blocks if k[0] == key)):
                a = np.array(blocks[key, b])
                self.room(f"Section {first + i}", "seating", 1 if key == "bowl" else 2, MultiPoint(a[:, :2]).minimum_rotated_rectangle.buffer(0.3, join_style="mitre"), a[:, 2].min(), a[:, 2].max() + 2.2)
                self.blocks.append((first + i, a[a[:, 2] >= a[:, 2].max() - 0.5].mean(0), a.mean(0)))

    def places(self, piece, d):
        """Middle and outward direction of every seat on one straight or corner of the ring."""
        corner = {1: (1, 1, 0), 3: (-1, 1, 90), 5: (-1, -1, 180), 7: (1, -1, 270)}
        if piece in corner:
            sx, sz, a = corner[piece]
            n = int((R0 + d) * PI)
            for i in range(n):
                t = math.radians(a) + PI / 2 * (i + 0.5) / n
                v = np.array([math.cos(t), math.sin(t)])
                yield np.array([sx * CX, sz * CZ]) + v * (R0 + d), v
        else:
            c, h, v = {0: ((A + d, 0), CZ, (1, 0)), 2: ((0, W + d), CX, (0, 1)), 4: ((-A - d, 0), CZ, (-1, 0)), 6: ((0, -W - d), CX, (0, -1))}[piece]
            v, n = np.array(v, float), int(4 * h)
            for i in range(n):
                yield np.array(c) + np.array([-v[1], v[0]]) * (i + 0.5 - n / 2) * 0.5, v

    def put(self, key, run, y):
        if not run:
            return
        self.count += len(run)
        yaw = lambda n: math.atan2(-n[0], n[1])                                     # looks towards the ice
        if len(run) == 4:
            p, n = np.mean([r[0] for r in run], 0), np.mean([r[1] for r in run], 0)
            self.B.prop("seats_arena_4", *p, yaw(n), y, key)
        else:
            for p, n in run:
                self.B.prop("seat_arena", *p, yaw(n), y, key)

    # -- columns -------------------------------------------------------------------------------------------------------
    def columns(self):
        m, q = self.m("balcony", "balcony"), R0 + 4.0
        for s in (-1, 1):
            for x in FRAMES:
                self.column(m, x, s * 21.6, F0, 8.5, 0.34)
                self.column(m, x, s * (CZ + math.sqrt(q ** 2 - max(0, abs(x) - CX) ** 2)), low_y(2) - 0.02, float(soffit(4.0)) + 0.05, 0.24)
            for z in (-11.0, -2.2, 2.2, 11.0):
                self.column(m, s * (CX + math.sqrt(q ** 2 - max(0, abs(z) - CZ) ** 2)), z, low_y(2) - 0.02, float(soffit(4.0)) + 0.05, 0.24)

    def column(self, m, x, z, y0, y1, w):
        """Steel post: two flanges and a web."""
        o = outward((x, z))
        yaw = math.atan2(o[0], -o[1])
        f = np.array([math.sin(yaw), -math.cos(yaw)])
        for s in (-1, 1):
            c = np.array([x, z]) + f * s * (w / 2 - 0.015)
            m.box("bld_arena_red", c[0], c[1], y0, y1, w, 0.03, yaw, "b")
        m.box("bld_arena_red", x, z, y0, y1, 0.03, w - 0.06, yaw, "bfkt")
        self.C.box(x, z, y0, y1, w, w, yaw, METAL)
        self.keep.append(Point(x, z).buffer(w * 0.72 + 0.03, 3))
