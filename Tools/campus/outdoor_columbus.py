"""840 Columbus Avenue as it stands in December 2026: concrete core with a tower crane, bare steel frame around its foot.

The lowest five levels can be walked on; how far the steel has come is a guess, no source tells it.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

import outdoor_site as B
from outdoor_mesh import dir_yaw
from outdoor_parts import hbeam, railing, slab, stair, truss, unit
from outdoor_site import At

K = "columbus_840"
FRAME, SITE, HIGH, CABIN = (K, "frame"), (K, "site"), (K, "high"), (K, "cabin")
LOT = [(39.4, 317.9), (51.5, 305.2), (60.4, 296.2), (106.4, 360.0), (58.6, 390.3), (25.6, 335.5), (30.7, 330.2)]
FRONT = unit(np.array([60.4 - 25.6, 296.2 - 335.5]))              # along Columbus Avenue to the north-east
AX, BX = (-17.5, -8.83, -0.17, 8.5), (9.0, 18.0, 27.0, 36.0, 45.0)      # column lines: a along the avenue, b into the lot
CORE = (AX[1] + 0.3, AX[2] - 0.3, 20.0, 34.0)
LEVELS = [0.15, 4.65, 8.10, 11.55, 15.00, 18.45, 21.90, 25.35]
WALK, TOP, CRANE = 5, 75.0, (14.6, 27.0)
STEEL, WARM = "world_steel_primer", (1.0, 0.80, 0.55)
STAIRS = [(1.0, 19.0, 1), (3.3, 26.4, -1), (1.0, 20.6, 1), (3.3, 26.4, -1)]       # a, b at the foot, direction of climbing along b
WIDE = 1.5


class Tower:
    def __init__(self, S, l):
        self.S, self.l, self.P = S, l, S.furniture.p
        S.names[K] = "840 Columbus Avenue"
        S.section(FRAME, "exterior")
        S.section(SITE, "exterior", 420)
        S.section(HIGH, "exterior")
        S.section(CABIN, "exterior", 90, 0)
        self.y = float(np.median([self.P.y(*p) for p in LOT]))
        self.t = At(S, FRAME, 43.0, self.y, 315.85, dir_yaw(FRONT[1], -FRONT[0]))
        self.rng = np.random.default_rng(84)

    def build(self):
        t = self.t
        self.core()
        self.steel()
        self.decks()
        self.crane()
        self.lot()
        self.P.block(t.rect(-18.5, 9.5, 8, 46), 60)
        self.P.block(t.rect(CRANE[0] - 1.6, CRANE[0] + 1.6, CRANE[1] - 1.6, CRANE[1] + 1.6), 60)

    # ---- concrete core ---------------------------------------------------------------------------------------------
    def core(self):
        S, t, rng = self.S, self.t, self.rng
        a0, a1, b0, b1 = CORE
        S.prism(FRAME, "concrete_board", t.rect(*CORE), self.y - 0.3, self.y + TOP, tag="concrete")
        for y in np.arange(LEVELS[1] - 0.3, TOP - 6, 3.45):       # construction joint of every storey
            for c, h in (((a0, y, (b0 + b1) / 2), (0.02, 0.035, (b1 - b0) / 2)), ((a1, y, (b0 + b1) / 2), (0.02, 0.035, (b1 - b0) / 2)), (((a0 + a1) / 2, y, b0), ((a1 - a0) / 2, 0.035, 0.02)), (((a0 + a1) / 2, y, b1), ((a1 - a0) / 2, 0.035, 0.02))):
                t.box("concrete_smooth", c, h, C=(150, 120, 0, 90))
        for k, y in enumerate(np.r_[LEVELS[0], np.arange(LEVELS[1], TOP - 8, 3.45)]):
            for b, sg, a in ((24.0, 1, a1), (30.0, 1, a1), (27.0, -1, a0)):
                t.box("rubber_black", (a, y + 1.12, b), (0.026, 1.12, 0.62))
                if k % 3 != 1:
                    for h in (0.55, 1.1):
                        t.box("wood_ply", (a + sg * 0.05, y + h, b), (0.02, 0.06, 0.78))
        # climbing formwork, bars of the next pour
        ring = lambda o: t.rect(a0 - o, a1 + o, b0 - o, b1 + o)
        for y, o in ((TOP - 7.0, 1.7), (TOP - 3.4, 2.0), (TOP + 0.1, 2.0)):
            slab(S, HIGH, ring(o).difference(ring(0.02)), self.y + y, 0.12, "wood_ply", side=B.YELLOW, under="metal_galvanized", tag="wood")
            P = t.pts([(a, y, b) for a, b in ((a0 - o, b0 - o), (a1 + o, b0 - o), (a1 + o, b1 + o), (a0 - o, b1 + o), (a0 - o, b0 - o))])
            railing(S, HIGH, B.YELLOW, P, 1.1, rails=(1.1, 0.55), post=2.4, r=0.03)
            for p, q in zip(P[:-1], P[1:]):
                S.strip(HIGH, "world_chain_link", np.array([p, q]), np.array([p, q]) + (0, 1.1, 0))
        bars = [(a, b) for a in np.linspace(a0 + 0.2, a1 - 0.2, 11) for b in (b0 + 0.18, b1 - 0.18)] + [(a, b) for b in np.linspace(b0 + 0.9, b1 - 0.9, 15) for a in (a0 + 0.18, a1 - 0.18)]
        for a, b in bars:
            t.tube("rail_steel", [(a, TOP, b), (a + rng.uniform(-.05, .05), TOP + 1.5, b + rng.uniform(-.05, .05))], 0.018, 4, layer=HIGH, caps=False)

    # ---- steel -----------------------------------------------------------------------------------------------------
    def steel(self):
        S, t = self.S, self.t
        inside = lambda a, b: CORE[0] - 0.5 < a < CORE[1] + 0.5 and CORE[2] - 0.5 < b < CORE[3] + 0.5
        for a in AX:
            for b in BX:
                if not inside(a, b):
                    hbeam(S, FRAME, STEEL, t.p(a, 0.0, b), t.p(a, LEVELS[-1] + 1.0, b), 0.36, 0.36, 0.03, up=tuple(t.R @ np.array([0, 0, 1.0])))
                    t.hull((a, LEVELS[-1] / 2 + 0.5, b), (0.18, LEVELS[-1] / 2 + 0.5, 0.18), "metal")
                    t.box("metal_grey", (a, 0.17, b), (0.32, 0.025, 0.32))
        seg = [((a, b0), (a, b1)) for a in AX for b0, b1 in zip(BX[:-1], BX[1:])] + [((a0, b), (a1, b)) for b in BX for a0, a1 in zip(AX[:-1], AX[1:])]
        sub = [((a0 + (a1 - a0) * f, b0), (a0 + (a1 - a0) * f, b1)) for a0, a1 in zip(AX[:-1], AX[1:]) for b0, b1 in zip(BX[:-1], BX[1:]) for f in (1 / 3, 2 / 3)]
        for i, y in enumerate(LEVELS[1:], 1):
            holes = [self.hole(j) for j in range(len(STAIRS)) if j + 1 == i]
            solid = shapely.union_all([t.rect(*CORE).buffer(0.05), *holes])
            for s, (w, d) in [(q, (0.20, 0.46)) for q in seg] + [(q, (0.13, 0.32)) for q in sub]:
                for g in shapely.get_parts(LineString([t.xz(*s[0]), t.xz(*s[1])]).difference(solid)):
                    if g.length < 0.8:
                        continue
                    p, q = np.array(g.coords)
                    e, yy = unit(q - p) * 0.19, self.y + y - 0.17 - d / 2
                    hbeam(S, FRAME, STEEL, (p[0] + e[0], yy, p[1] + e[1]), (q[0] - e[0], yy, q[1] - e[1]), w, d, 0.018, tag="metal" if i >= WALK and d > 0.4 else None)
        for y0, y1 in zip(LEVELS[1:-1], LEVELS[2:]):               # wind bracing in the end bays
            for b in (BX[0], BX[-1]):
                S.tube(FRAME, STEEL, [t.p(AX[1], y0, b), t.p(AX[2], y1 - 0.4, b)], 0.09, 6)

    @staticmethod
    def flight(i):
        """Risers and length of the stair from level i to the next."""
        n = int(round((LEVELS[i + 1] - LEVELS[i]) / 0.1725))
        return n, (n - 1) * 0.28

    def hole(self, i):
        a, b, sg = STAIRS[i]
        return self.t.rect(a - 0.1, a + WIDE + 0.1, *sorted((b + sg * 0.3, b + sg * (self.flight(i)[1] + 0.015))))

    # ---- floors ----------------------------------------------------------------------------------------------------
    def decks(self):
        S, t = self.S, self.t
        outer, core = t.rect(AX[0] - 0.35, AX[-1] + 0.35, BX[0] - 0.35, BX[-1] + 0.35), t.rect(*CORE)
        slab(S, FRAME, outer.buffer(0.6, join_style="mitre").difference(core), self.y + LEVELS[0], 0.45, "concrete_smooth", tag="concrete", angle=t.yaw)
        for i in range(1, WALK):
            y0, y1 = LEVELS[i - 1], LEVELS[i]
            (a, b, sg), (n, run) = STAIRS[i - 1], self.flight(i - 1)
            slab(S, FRAME, outer.difference(core.union(self.hole(i - 1))), self.y + y1, 0.16, "concrete_smooth", side="metal_galvanized", under="metal_panel_silver", tag="concrete", angle=t.yaw)
            stair(S, FRAME, "metal_galvanized", t.p(a + WIDE / 2, y0, b), t.dir(0, sg), WIDE, y1 - y0, 0.28, n, nosing="tactile_yellow", side_mat=STEEL)
            for e in (0.05, WIDE - 0.05):
                railing(S, FRAME, "metal_galvanized", t.pts([(a + e, y0 + 0.17, b), (a + e, y1, b + sg * run)]), 1.05, rails=(1.05, 0.55), post=1.4)
            self.guard([(a - 0.18, y1, b + sg * run), (a - 0.18, y1, b + sg * 0.2), (a + WIDE + 0.18, y1, b + sg * 0.2), (a + WIDE + 0.18, y1, b + sg * run)])
            q = [(AX[0] - 0.25, BX[0] - 0.25), (AX[-1] + 0.25, BX[0] - 0.25), (AX[-1] + 0.25, BX[-1] + 0.25), (AX[0] - 0.25, BX[-1] + 0.25), (AX[0] - 0.25, BX[0] - 0.25)]
            for k, ((a0, b0), (a1, b1)) in enumerate(zip(q[:-1], q[1:])):
                f = lambda s: (a0 + (a1 - a0) * s, y1, b0 + (b1 - b0) * s)
                for s0, s1 in ((0.0, 0.42), (0.56, 1.0)) if (k + i) % 4 == 2 else ((0.0, 1.0),):      # one gap for deliveries on every level
                    self.guard([f(s0), f(s1)], net=True, last=s1 < 1)
        lo, hi = outer.bounds[:2], outer.bounds[2:]
        for i in range(WALK):
            y, top = self.y + LEVELS[i], self.y + LEVELS[i + 1] - 0.65
            S.floors[K].append(dict(level=i, y=round(y, 3), ceiling=round(top, 3)))
            S.rooms[K].append(dict(name=f"840 Columbus, level {i + 1}", type="construction", floor=i, bounds=dict(min=[round(lo[0], 2), round(y, 2), round(lo[1], 2)], max=[round(hi[0], 2), round(top, 2), round(hi[1], 2)])))
            self.fill(i, LEVELS[i])

    def guard(self, pts, net=False, last=True):
        """Posts with two planks and a toe board, orange net along the outer edge. last=False: the next piece brings the end post."""
        S, P = self.S, self.t.pts(pts)
        for j, (p, q) in enumerate(zip(P[:-1], P[1:])):
            l, yaw, m = np.linalg.norm(q - p), dir_yaw(q[0] - p[0], q[2] - p[2]), (p + q) / 2
            n = max(1, int(math.ceil(l / 2.4)))
            for k in range(n + (last and j == len(P) - 2)):
                S.box(FRAME, "metal_galvanized", p + (q - p) * k / n + (0, 0.55, 0), (0.032, 0.55, 0.032), yaw=yaw, skip="-y")
            for h, w in ((1.05, 0.07), (0.58, 0.07), (0.09, 0.09)):
                S.box(FRAME, "wood_ply", m + (0, h, 0), (0.018, w, l / 2), yaw=yaw)
            if net:
                for f in (False, True):
                    S.strip(FRAME, "world_net_orange", np.array([p, q]) + (0, 0.2, 0), np.array([p, q]) + (0, 0.98, 0), flip=f)
            S.cbox(K, m + (0, 0.55, 0), (0.04, 0.55, l / 2), yaw, "wood")

    def fill(self, i, y):
        """Building material as cover, lamps on cables, loot."""
        S, t, rng = self.S, self.t, self.rng
        stairs = [t.rect(a - 1.2, a + WIDE + 1.2, *sorted((b - sg * 1.8, b + sg * 9.2))) for j, (a, b, sg) in enumerate(STAIRS) if j in (i, i - 1)]
        full = shapely.union_all([t.rect(CORE[0] - 1.3, CORE[1] + 1.3, CORE[2] - 1.3, CORE[3] + 1.3), *stairs])
        put, tries, kinds = [], 0, ["boards", "blocks", "timber", "rebar", "boards", "blocks", "duct", "barrier"]
        while len(put) < 11 and tries < 400:
            tries += 1
            a, b = rng.uniform(AX[0] + 1.4, AX[-1] - 1.4), rng.uniform(BX[0] + 1.6, BX[-1] - 1.6)
            if any(abs(a - u) < 1.0 and abs(b - v) < 1.0 for u in AX for v in BX) or any(math.hypot(a - u, b - v) < 4.2 for u, v in put) or full.contains(Point(t.xz(a, b))):
                continue
            k, q, w = kinds[len(put) % len(kinds)], t.p(a, y, b), t.yaw + (0 if rng.random() < 0.5 else math.pi / 2) + rng.normal(0, 0.08)
            if k == "duct":
                d = At(S, FRAME, *q, w)
                d.box("metal_galvanized", (0, 0.42, 0), (0.42, 0.34, 1.5), tag="metal")
                for e in (-1.1, 1.1):
                    d.box("wood_dark", (0, 0.04, e), (0.5, 0.04, 0.06))
            elif k == "barrier":
                S.put(FRAME, "barrier", *q, w)
            else:
                B.stack(S, FRAME, *q, w, k, float(rng.uniform(0.75, 1.35)), int(rng.integers(1, 999)))
            put.append((a, b))
        for n, (a, b) in enumerate(put[:4 if i else 3]):
            for _ in range(30):
                e = np.clip(np.array([a, b]) + unit(rng.normal(size=2)) * 2.1, (AX[0] + 0.8, BX[0] + 0.8), (AX[-1] - 0.8, BX[-1] - 0.8))
                if not full.contains(Point(t.xz(*e))) and all(math.hypot(e[0] - u, e[1] - v) > 1.9 for u, v in put) and not any(abs(e[0] - u) < 0.6 and abs(e[1] - v) < 0.6 for u in AX for v in BX):
                    S.add_loot(K, *t.p(e[0], y, e[1]), float(rng.uniform(0, 6)))
                    break
        h = LEVELS[i + 1] - 0.80
        for a in (-13.2, 6.4):
            S.tube(FRAME, "rubber_black", t.pts([(a, h + 0.12 - 0.10 * (k % 2), b) for k, b in enumerate(np.linspace(BX[0] + 1, BX[-1] - 1, 17))]), 0.012, 4, caps=False)
            for b in (13.5, 22.5, 31.5, 40.5):
                t.box("plastic_black", (a, h - 0.02, b), (0.03, 0.05, 0.03))
                t.box("light_warm", (a, h - 0.13, b), (0.045, 0.06, 0.045))
                S.light(FRAME, t.p(a, h - 0.25, b), WARM, 6.0, 9.5)

    # ---- tower crane -----------------------------------------------------------------------------------------------
    def crane(self):
        S, t, Y = self.S, self.t, B.YELLOW
        (a, b), top = CRANE, 88.0
        t.box("concrete_smooth", (a, 0.35, b), (2.4, 0.5, 2.4), tag="concrete")
        truss(S, HIGH, Y, t.p(a, 0.8, b), t.p(a, top, b), 1.9, 1.9, 2.6, 0.14, 0.07)
        t.hull((a, top / 2, b), (0.95, top / 2, 0.95), "metal")
        c = At(S, HIGH, *t.p(a, top, b), t.yaw + 0.62)            # turned a little out of the axis of the building
        c.box("metal_grey", (0, 0.3, 0), (1.25, 0.3, 1.25))
        c.box(Y, (0, 1.3, 0), (0.9, 0.75, 0.9))
        c.box(B.WHITE_, (1.65, 1.06, -0.9), (0.65, 1.0, 1.0))
        c.box("glass_opaque", (1.65, 1.15, -1.91), (0.6, 0.75, 0.02))
        c.box("glass_opaque", (2.31, 1.15, -0.9), (0.02, 0.65, 0.85))
        truss(S, HIGH, Y, c.p(0, 2.4, -0.8), c.p(0, 2.4, -47.0), 1.3, 1.35, 2.2, 0.10, 0.055)
        truss(S, HIGH, Y, c.p(0, 2.2, 0.8), c.p(0, 2.2, 14.5), 1.3, 0.9, 2.2, 0.10, 0.055)
        truss(S, HIGH, Y, c.p(0, 2.0, 0), c.p(0, 9.5, 0.25), 1.0, 1.0, 1.9, 0.10, 0.055)
        for h, z in ((3.1, -16), (3.1, -34), (2.8, 13.8)):
            for s in (-0.3, 0.3):
                c.tube("metal_black", [(s, 9.4, 0.2), (s * 1.6, h, z)], 0.03, 5)
        for z in (12.2, 13.0, 13.8):
            c.box("concrete_smooth", (0, 1.0, z), (0.95, 1.35, 0.34))
        c.box("metal_grey", (0, 1.62, -27.0), (0.75, 0.12, 0.8))
        hook = -46.0
        for s in (-0.25, 0.25):
            c.tube("metal_black", [(s, 1.6, -27.0), (s * 0.6, hook + 1.4, -27.0)], 0.02, 4, caps=False)
        c.box(Y, (0, hook + 1.0, -27.0), (0.28, 0.45, 0.14))
        c.tube("metal_black", [(0, hook + 0.6, -27.0), (0, hook + 0.05, -27.0)], 0.05, 6)
        for q in ((0, 9.8, 0.3), (0, 3.4, -46.8), (0, 3.0, 14.4)):
            c.box("led_red", q, (0.13, 0.13, 0.13))
        S.light(HIGH, c.p(0, 10.2, 0.3), (1.0, 0.1, 0.06), 8.0, 14)

    # ---- the lot ---------------------------------------------------------------------------------------------------
    def lot(self):
        S, P, t, y = self.S, self.P, self.t, self.P.y
        pts = [np.array(q) for q in Polygon(LOT).buffer(-0.45, join_style="mitre").exterior.coords[:-1]]
        near = lambda q: min(range(len(pts)), key=lambda k: np.linalg.norm(pts[k] - q))
        i = near((25.6, 335.5))
        pts = pts[i:] + pts[:i]
        if np.linalg.norm(pts[1] - (58.6, 390.3)) < 3:             # walk along Columbus Avenue first
            pts = [pts[0]] + pts[1:][::-1]
        k = near((60.4, 296.2))
        front, rest = pts[:k + 1], pts[k:] + [pts[0]]
        line, r = LineString(front), LineString(rest)
        g = line.length * 0.40
        B.hoarding(S, K, SITE, front, "world_steel_blue", y, gaps=[(g, g + 6.4)], seed=11)
        B.gate(S, K, SITE, *[np.array(line.interpolate(v).coords[0]) for v in (g, g + 6.4)], y, 1.2)
        B.mesh_fence(S, K, SITE, rest, y, gaps=[(34, 38.2), (r.length - 30, r.length - 26)], screen="fabric_navy")
        for a, b, op in ((-27.0, 57.0, True), (-15.5, 60.5, False)):
            x, z = t.xz(a, b)
            B.trailer(S, K, SITE, CABIN, x, y(x, z), z, t.yaw, op)
            P.block(Point(x, z).buffer(3.6), 3.3)
        for a, b, w, m, op in ((0.5, 61.0, math.pi / 2, "world_paint_navy", True), (4.5, 55.0, 0.15, "world_paint_red", False), (-29.0, 22.0, 0.06, "world_plywood_orange", False), (-29.0, 29.6, 0.0, "world_paint_teal", True)):
            x, z = t.xz(a, b)
            B.container(S, SITE, x, y(x, z), z, t.yaw + w, m, op)
        x, z = t.xz(-29.0, 42.0)
        B.excavator(S, SITE, x, y(x, z), z, t.yaw + 2.6, 0.5)
        for a, b, rx, rz, h, m in ((-34.5, 49.5, 3.6, 3.0, 1.9, "dirt"), (-24.2, 48.6, 2.8, 2.4, 1.4, "gravel_ballast"), (13.5, 45.5, 2.0, 3.0, 1.4, "world_gravel_path")):
            x, z = t.xz(a, b)
            B.mound(S, SITE, m, x, z, y(x, z) - 0.03, rx, rz, h, int(abs(a * 7)) % 97, yaw=a)
        for a, b, w, k, h in ((-23.4, 13.5, 0.1, "timber", 1.2), (-23.6, 18.5, 0.0, "boards", 1.3), (13.6, 14.6, 1.5, "rebar", 0.3), (12.8, 17.2, 1.6, "rebar", 0.3), (14.2, 36.4, 0.2, "blocks", 1.1), (12.7, 37.0, 0.3, "blocks", 0.9), (-12.0, 51.6, 1.4, "timber", 1.0), (-3.0, 50.6, 0.2, "boards", 1.1)):
            x, z = t.xz(a, b)
            B.stack(S, SITE, x, y(x, z), z, t.yaw + w, k, h, int(abs(a * 10)))
        x, z = t.xz(16.8, 9.5)
        B.pipes(S, SITE, x, y(x, z), z, t.yaw + 0.2, 3)
        for a, b in ((-36.6, 58.4), (-35.3, 58.8), (-34.0, 59.2)):
            x, z = t.xz(a, b)
            B.toilet(S, SITE, x, y(x, z), z, t.yaw + 0.3, "plastic_blue" if a < -36 else "plastic_grey")
        for a, b, w in ((-21.5, 6.6, 2.2), (10.8, 50.0, 3.9)):
            x, z = t.xz(a, b)
            B.light_tower(S, SITE, x, y(x, z), z, t.yaw + w)
        for name, a, b, w in (("barrier", -9.2, 3.2, 0.1), ("barrier", 3.8, 3.0, -0.15), ("barrier", -20.5, 36.0, 1.5), ("barrier", 11.2, 11.0, 1.4), ("cone", -8.5, 5.0, 0), ("cone", -7.6, 6.2, 0), ("cone", 2.8, 5.4, 0), ("cone", 2.2, 7.0, 0), ("cone", -21.0, 40.0, 0), ("dumpster", -22.6, 24.0, 1.6)):
            x, z = t.xz(a, b)
            S.put(SITE, name, x, y(x, z), z, t.yaw + w)
        for a, b in ((-25.0, 11.8), (-26.4, 25.6), (13.0, 19.4), (17.0, 12.6), (-31.8, 46.4), (-8.0, 54.0), (7.4, 58.4), (11.4, 41.0)):
            x, z = t.xz(a, b)
            S.add_loot(K, x, y(x, z), z, a)


def build(S, layout, ground):
    w = Tower(S, layout)
    w.build()
    return w
